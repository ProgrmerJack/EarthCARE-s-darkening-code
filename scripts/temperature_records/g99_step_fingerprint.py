"""G99 (docs/analysis_plan.md, pre-registered 2026-11-27T11:57:00Z; sha256 in docs/prereg_hashes.txt): at which levels, where and in
which month is the late-2017 reanalysis temperature step, and which observing-system change does its pattern match?
Inputs: ERA5 monthly T (data/raw/era5_monthly era5_pl_* for 850/700, era5_plt_* for 500-50), MERRA-2 M2IMNPASM T subsets
(data/extract/m2_tlev, scripts/acquisition/fetch_merra2_levels.py), JRA-3Q tmp-pres (data/extract/jra3q_tlev, fetch_jra3q.py --levels), IGRA v2.2
monthly means (archived), G6 stations; ERA5 land-sea mask.
Interpretations of the registration fixed before any value was seen (2026-11-27):
- level comparisons in the fingerprints use the 60S-60N series of (a);
- H_sonde's "grows with height" uses MERRA-2 - sonde (b) as primary (ERA5 and JRA-3Q - sonde reported); non-decreasing |step| over
  700, 500, 300, 200, 100 hPa;
- H_RO's month prediction uses the best month of the dated largest-|step| series of (a) MERRA-2 - ERA5;
- "|step| at 850-500 >= |step| at 200-100" compares the largest |step| in each group.
.venv/bin/python scripts/temperature_records/g99_step_fingerprint.py -> outputs/g99/result.json (+ run_log.json)
"""
import json, sys, zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g6_sonde_t700 as g6  # noqa: E402
from g95_sounder_bias import fit_step, network  # noqa: E402
from darkening.config import OUT, ROOT, RAW  # noqa: E402
from darkening import runlog  # noqa: E402

OD = OUT / "g99"; NSUR, SEED = 2000, 99
LEVELS = [850, 700, 500, 300, 200, 100, 50]
MONTHS = g6.MONTHS
K17 = list(MONTHS.strftime("%Y-%m")).index("2017-11")
SCAN = [i for i, m in enumerate(MONTHS.strftime("%Y-%m")) if "2015-01" <= m <= "2020-12"]
BANDS = {"60S-30S": (-60, -30), "30S-0": (-30, 0), "0-30N": (0, 30), "30N-60N": (30, 60)}


def to_month_index(da):
    tn = "valid_time" if "valid_time" in da.dims else "time"
    da = da.rename({tn: "time"}) if tn != "time" else da
    da = da.assign_coords(time=pd.DatetimeIndex(da.time.values).to_period("M").to_timestamp())
    return da.sel(time=slice(MONTHS[0], MONTHS[-1]))


def norm(da):
    ren = {c: n for c, n in (("latitude", "lat"), ("longitude", "lon"), ("pressure_level", "lev"), ("level", "lev")) if c in da.dims}
    da = da.rename(ren)
    lon = np.round(da.lon.values % 360, 6); lon[lon >= 360] = 0.0   # MERRA-2's -180 + k*0.625 wraps 0 to 359.9999999 (v1 failure, fixed)
    da = da.assign_coords(lon=lon).sortby("lon").sortby("lat")
    return da.sel(lat=slice(-60, 60))


def era5():
    """850/700 hPa from the CDS files (era5_pl_*); 500-50 hPa for 2023-2024 from CDS (era5_plt_2023-2024) and for 2003-2022 from NCAR GDEX d633001 (data/raw/era5_gdex_plt, fetch_era5_monthly.py
    --gdex), bit-identical to CDS where both exist (2003-2005 at 500 hPa: max |diff| 0.0 K, checked 2026-11-27)."""
    fs = sorted((RAW / "era5_monthly").glob("era5_pl_*.nc")) + [RAW / "era5_monthly" / "era5_plt_2023-2024.nc"]   # GDEX d633001 ends 2022
    parts = []
    for f in sorted((RAW / "era5_gdex_plt").glob("era5_t_*_*.nc")):
        if f.name.startswith("era5_t_700_"):
            continue
        v = xr.open_dataset(f)["T"].rename({"level": "pressure_level"})
        parts.append(norm(to_month_index(v.drop_vars([c for c in v.coords if c not in v.dims]))))
    for f in fs:
        d = xr.open_dataset(f)
        v = d["t"]
        v = v.drop_vars([c for c in v.coords if c not in v.dims])
        parts.append(norm(to_month_index(v)))
    by_lev = {}
    for p in parts:
        for L in p.lev.values:
            if int(L) in LEVELS:
                by_lev.setdefault(int(L), []).append(p.sel(lev=L, drop=True))
    return {L: xr.concat(v, "time").sortby("time") for L, v in by_lev.items()}


def stack(path, pat):
    fs = sorted(path.glob(pat))
    d = xr.open_mfdataset(fs, combine="by_coords")["t"]
    d = norm(to_month_index(d))
    return {int(L): d.sel(lev=L, drop=True) for L in d.lev.values}


def lsm_on(grid):
    m = xr.open_dataset(RAW / "era5_invariant" / "era5_lsm.nc").lsm.squeeze(drop=True)
    m = m.rename({"latitude": "lat", "longitude": "lon"}).sortby("lat")
    return m.sel(lat=grid.lat, lon=grid.lon, method="nearest").assign_coords(lat=grid.lat, lon=grid.lon)


def deseason(da):
    return da.groupby("time.month") - da.groupby("time.month").mean()


def regional(da, lsm):
    a = deseason(da).drop_vars("month")
    w = np.cos(np.deg2rad(a.lat)) * xr.ones_like(lsm)
    out = {}
    for sname, sm in (("all", lsm.notnull()), ("ocean", lsm < 0.5), ("land", lsm >= 0.5)):
        out[sname] = a.where(sm).weighted(w.where(sm, 0)).mean(("lat", "lon"))
        for b, (lo, hi) in BANDS.items():
            bm = sm & (a.lat >= lo) & (a.lat < hi)
            if sname != "all":
                out[f"{b}_{sname}"] = a.where(bm).weighted(w.where(bm, 0)).mean(("lat", "lon"))
    return {k: v.reindex(time=MONTHS).compute().values for k, v in out.items()}


def igra(level):
    out = {}
    for h in ("00", "12"):
        with zipfile.ZipFile(RAW / "igra2" / f"temp_{h}z-mly.txt.zip") as z:
            txt = z.read(z.namelist()[0]).decode("ascii", "replace")
        code = f"{level:4d}"
        recs = [(l[0:11], int(l[12:16]), int(l[17:19]), int(l[25:31])) for l in txt.splitlines()
                if l[20:24] == code and 2003 <= int(l[12:16]) <= 2024]
        df = pd.DataFrame(recs, columns=["id", "y", "m", "v"]); df = df[df.v > -9000]
        df["t"] = pd.to_datetime(dict(year=df.y, month=df.m, day=1))
        out[h] = df.pivot_table(index="t", columns="id", values="v").reindex(MONTHS) / 10.0 + 273.15
    return out


def surrogates(y, rng, n):
    t = np.arange(len(y)) / 120.0; ok = np.isfinite(y)
    r = y[ok] - np.polyval(np.polyfit(t[ok], y[ok], 1), t[ok])
    r1 = float(np.corrcoef(r[:-1], r[1:])[0, 1]); sd = float(r.std())
    e = np.empty((n, len(y))); e[:, 0] = rng.standard_normal(n)
    for i in range(1, len(y)):
        e[:, i] = r1 * e[:, i - 1] + np.sqrt(1 - r1 ** 2) * rng.standard_normal(n)
    return np.where(ok, e * sd, np.nan), r1


def step_test(y, rng):
    s, tt = fit_step(y, K17); sur, r1 = surrogates(y, rng, NSUR)
    p = float(np.mean([abs(fit_step(x, K17)[1]) >= abs(tt) for x in sur]))
    return {"step_K": s, "t": tt, "p_surrogate": p, "lag1": r1}


def dating(y, rng):
    ts = np.array([fit_step(y, k)[1] for k in SCAN]); i = int(np.argmax(np.abs(ts)))
    sur, _ = surrogates(y, rng, NSUR)
    mx = np.array([np.max(np.abs([fit_step(x, k)[1] for k in SCAN])) for x in sur])
    return {"best_month": MONTHS[SCAN[i]].strftime("%Y-%m"), "t_max": float(ts[i]), "step_at_best": fit_step(y, SCAN[i])[0],
            "p_sup_surrogate": float(np.mean(mx >= abs(ts[i]))),
            "t_at_2017_11": float(ts[SCAN.index(K17)])}


def station_level(fields, L, st, boxes, wts):
    s = igra(L)
    an = pd.concat([g6.deseason(s[h].reindex(columns=st.index)) for h in s]).groupby(level=0).mean().reindex(MONTHS)
    lat = xr.DataArray(st.lat.values, dims="s"); lon = xr.DataArray(st.lon.values % 360, dims="s")
    out = {}
    for p, f in fields.items():
        v = f.sel(lat=lat, lon=lon, method="nearest").compute().transpose("time", "s")
        v = pd.DataFrame(v.values, index=pd.DatetimeIndex(v.time.values), columns=st.index).reindex(MONTHS)
        out[p] = network(g6.deseason(v.where(an.notnull())) - an, boxes, wts)
    return out, int(an.notna().any().sum())


def main():
    OD.mkdir(parents=True, exist_ok=True)
    E = era5(); M = stack(ROOT / "data" / "extract" / "m2_tlev", "m2_tlev_*.nc"); J = stack(ROOT / "data" / "extract" / "jra3q_tlev", "jra3q_tlev_*.nc")
    for name, d in (("era5", E), ("merra2", M), ("jra3q", J)):
        miss = [L for L in LEVELS if L not in d]; n = {L: int(d[L].time.size) for L in d}
        if miss or any(v != len(MONTHS) for v in n.values()):
            raise SystemExit(f"{name}: missing levels {miss} or months {n}")
    ver = {}
    # (v1) new 700 hPa fields reproduce stored ones
    old = xr.open_mfdataset(sorted((ROOT / "data" / "extract" / "m2imnpasm").glob("m2imnpasm_*.nc")), combine="by_coords").T.sel(lev=700.0)
    old = norm(to_month_index(old))
    old = old.sel(lat=M[700].lat, lon=M[700].lon, method="nearest").assign_coords(lat=M[700].lat, lon=M[700].lon)
    ver["v1_merra2_700_max_abs_diff_K"] = float(np.abs(old - M[700]).max().compute())
    ver["v1_era5_700_from_stored_files"] = True
    ver["v1_pass"] = ver["v1_merra2_700_max_abs_diff_K"] < 0.01
    lsm = {"era5": lsm_on(E[700]), "merra2": lsm_on(M[700]), "jra3q": lsm_on(J[700])}
    R = {p: {L: regional(d[L], lsm[p]) for L in LEVELS} for p, d in (("era5", E), ("merra2", M), ("jra3q", J))}
    rng = np.random.default_rng(SEED)
    A = {}
    for p in ("merra2", "jra3q"):
        A[p] = {L: {r: step_test(R[p][L][r] - R["era5"][L][r], rng) for r in R[p][L]} for L in LEVELS}
    ver["v2_merra2_minus_era5_ocean_700_step"] = A["merra2"][700]["ocean"]["step_K"]
    ver["v2_pass"] = abs(A["merra2"][700]["ocean"]["step_K"] - 0.189) <= 0.005
    # (b) product - raw sonde
    g6j = json.loads((OUT / "g6" / "sonde_t700.json").read_text()); st = pd.DataFrame(g6j["stations"]).set_index("id")
    bl = np.floor(st.lat.values / 5) * 5 + 2.5; bo = np.floor((st.lon.values % 360) / 5) * 5 + 2.5
    boxes = np.array([f"{a:+.1f}_{b:.1f}" for a, b in zip(bl, bo)])
    wts = pd.Series({k: float(np.cos(np.deg2rad(float(k.split("_")[0])))) for k in np.unique(boxes)})
    B, nst = {}, {}
    for L in LEVELS:
        net, nst[L] = station_level({"era5": E[L], "merra2": M[L], "jra3q": J[L]}, L, st, boxes, wts)
        B[L] = {p: step_test(v, rng) for p, v in net.items()}
    ver["v3_era5_minus_raw_sonde_700_step"] = B[700]["era5"]["step_K"]
    ver["v3_pass"] = abs(B[700]["era5"]["step_K"] - 0.073) <= 0.005
    res = {"registration": "G99", "verification": ver, "n_stations_with_data_by_level": nst}
    if not (ver["v1_pass"] and ver["v2_pass"] and ver["v3_pass"]):
        res["stopped"] = "verification failed"; res["a_product_minus_era5"] = A; res["b_product_minus_sonde"] = B
        (OD / "result.json").write_text(json.dumps(res, indent=1, default=float)); print(json.dumps(ver, indent=1, default=float)); return
    # (2) dating
    D = {}
    for p in ("merra2", "jra3q"):
        cand = [(abs(v["step_K"]), L, r) for L in LEVELS for r, v in A[p][L].items()]
        _, Lb, rb = max(cand)
        D[p] = {"largest": {"level": Lb, "region": rb, **dating(R[p][Lb][rb] - R["era5"][Lb][rb], rng)},
                "700_ocean": dating(R[p][700]["ocean"] - R["era5"][700]["ocean"], rng)}
    # fingerprints
    def fp(p):
        a = {L: abs(A[p][L]["all"]["step_K"]) for L in LEVELS}
        so, sl = A[p][700]["ocean"]["step_K"], A[p][700]["land"]["step_K"]
        ratio = so / sl if sl != 0 else np.inf
        bands = {k: A[p][700][k]["step_K"] for k in A[p][700] if "_" in k}
        bm = D[p]["largest"]["best_month"]
        bs = [abs(B[L][p]["step_K"]) for L in (700, 500, 300, 200, 100)]
        ro = {"upper_ge_700": max(a[200], a[100]) >= a[700], "ocean_land_ratio_0p5_2": bool(0.5 <= ratio <= 2),
              "month_2017_10_to_2018_02": "2017-10" <= bm <= "2018-02"}
        sonde = {"sonde_step_grows_with_height": all(bs[i + 1] >= bs[i] for i in range(4)),
                 "land_ge_2x_ocean_700": abs(sl) >= 2 * abs(so) and np.sign(sl) == np.sign(so),
                 "30N60N_land_largest_band": max(bands, key=lambda k: abs(bands[k])) == "30N-60N_land"}
        sat = {"ocean_ge_land_700": abs(so) >= abs(sl), "lower_ge_upper": max(a[850], a[700], a[500]) >= max(a[200], a[100])}
        lab = lambda d: "consistent" if all(d.values()) else "inconsistent"
        return {"H_RO": {**ro, "label": lab(ro)}, "H_sonde": {**sonde, "label": lab(sonde)}, "H_sat": {**sat, "label": lab(sat)},
                "ocean_over_land_700": ratio, "abs_step_by_level_all": a, "band_steps_700": bands,
                "sonde_abs_steps_700_to_100": dict(zip((700, 500, 300, 200, 100), bs))}
    res.update({"a_product_minus_era5": A, "b_product_minus_sonde": B, "dating": D,
                "fingerprint_primary_merra2": fp("merra2"), "fingerprint_jra3q": fp("jra3q")})
    (OD / "result.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: res[k] for k in ("verification", "dating", "fingerprint_primary_merra2", "fingerprint_jra3q")}, indent=1, default=float))
    runlog.write(OD, {"inputs": ["ERA5 monthly T 850-50", "MERRA-2 M2IMNPASM T (OPeNDAP)", "JRA-3Q tmp-pres", "IGRA2 monthly", "ERA5 LSM"]},
                 {"seed": SEED})


if __name__ == "__main__":
    main()
