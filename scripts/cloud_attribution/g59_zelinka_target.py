"""G59 (docs/analysis_plan.md, pre-registered 2026-11-18T11:33:51Z; tracker task B): where do this project and Zelinka et al. (2026,
Commun. Earth Environ., doi:10.1038/s43247-026-03461-8) part ways at 40-60 degrees?

Stages (.venv/bin/python scripts/cloud_attribution/g59_zelinka_target.py build | verify | run [--workers N]):
  build   two passes over data/extract/fbct42_ta_4a (Jan 2003 - Apr 2022, 60 S - 60 N): calendar-month climatologies (kernels
          and upper-layer amount, 2003-2014 for G59 and the whole period for the stage0c reproduction), then per-month 1-degree
          maps -> outputs/g59/maps.nc (gitignored cache).
  verify  (v1) FBCT identity on 12 test months; (v2) stage0c ta_only_trend reproduced (time and clim kernels) within 0.005;
          (v3) the split C = R_low,unobsc + O + R_hi + V is exact in the band series. Computes no band trend of a G59 quantity.
  run     refuses unless verify passed: Part A trends, split and decisions; Part B (their regression) on both targets.
Units: W m-2, positive down (an increase = less reflection = darkening); trends per decade.
CHOICES (registration silent): low = press_layer index 0, 1 (900, 740 hPa); K-bar from months with f_k > 0 and finite sw_k;
types with f_k > 0 and no K-bar contribute 0 (counted); Part B 5-degree boxes = mean of the ocean 1-degree cells in the box; a box
needs >= 75 % valid months; CCF standardisation by the 2003-2014 SD of the anomalies; predictions carry no intercept.
"""
import json, os, sys, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
from darkening.config import ROOT, OUT  # noqa: E402
from darkening.grids import land_fraction_1deg  # noqa: E402
from darkening.stats import linear_trend, zone_weights  # noqa: E402
from darkening import runlog  # noqa: E402

OD = OUT / "g59"
EX = ROOT / "data" / "extract"
SRC = EX / "fbct42_ta_4a"
MONTHS = pd.date_range("2003-01-01", "2022-04-01", freq="MS")
BASE = (2003, 2014)
LOW, UP = [0, 1], [2, 3, 4, 5, 6]
R60 = slice(30, 150)                      # 1-degree rows -59.5..59.5
LAT1 = np.arange(-59.5, 60.0, 1.0); LON1 = np.arange(0.5, 360.0, 1.0)
A_END = "2022-03"


def mfile(t):
    return SRC / f"fbct42_ta_4a_{t.year}{t.month:02d}.nc"


def read_month(t):
    with xr.open_dataset(mfile(t)) as d:
        d = d.isel(time=0, lat=R60)
        f = d.amount.values.astype(np.float64) / 100.0              # (6 od, 7 p, 120, 360)
        sw = d.sw.values.astype(np.float64)
        clr, al, ins = (d[v].values.astype(np.float64) for v in ("clr_sw", "all_sw", "insol"))
    return f, sw, clr, al, ins


# ---------------------------------------------------------------------------------------------- build
def pass1(t):
    f, sw, clr, _, _ = read_month(t)
    k = clr[None, None] - sw
    fin = np.isfinite(k)
    pos = fin & (f > 0)
    U = f[:, UP].sum((0, 1))
    return t.month, t.year, np.where(fin, k, 0.0), fin, np.where(pos, k, 0.0), pos, U


_CLIM = {}


def _init(path):
    z = np.load(path)
    _CLIM.update({k: z[k] for k in z.files})


def pass2(t):
    clim = _CLIM
    m = t.month - 1
    f, sw, clr, al, ins = read_month(t)
    k = clr[None, None] - sw
    U = f[:, UP].sum((0, 1)); oneU = 1.0 - U
    with np.errstate(invalid="ignore", divide="ignore"):
        Ln = f[:, LOW] / oneU[None, None]
    # stage0c reproduction (whole-period climatologies; low types only)
    kw = clim["kw"][m][:, LOW]
    kl = k[:, LOW]
    kf = np.where(np.isnan(kl) & (f[:, LOW] > 0), kw, kl)
    def s0(kk):
        terms = np.where(np.isnan(kk), 0.0, kk) * Ln
        allnan = np.isnan(terms).all((0, 1))
        v = (1 - clim["uw"][m]) * np.nansum(terms, (0, 1))
        return np.where(allnan | ~np.isfinite(U), np.nan, v)
    s0_time, s0_clim = s0(kf), s0(kw)
    # G59 quantities (2003-2014 climatologies)
    kb = clim["kb"][m]
    miss = int(((f > 0) & np.isnan(kb)).sum())
    kbz = np.where(np.isnan(kb), 0.0, kb)
    C = clr - al
    R_low = (kbz[:, LOW] * f[:, LOW]).sum((0, 1)); R_hi = (kbz[:, UP] * f[:, UP]).sum((0, 1))
    with np.errstate(invalid="ignore"):
        tl = kbz[:, LOW] * Ln
        R_lu = np.where(np.isnan(tl).all((0, 1)), np.nan, (1 - clim["ub"][m]) * np.nansum(tl, (0, 1)))
    kact = np.where(np.isnan(k) & (f > 0), kbz, np.where(np.isnan(k), 0.0, k))
    Q_low = (kact[:, LOW] * f[:, LOW]).sum((0, 1))
    bad = ~np.isfinite(C) | ~np.isfinite(U)
    out = {"C": C, "R_low": R_low, "R_hi": R_hi, "R_low_unobsc": R_lu, "Q_low": Q_low, "insol": ins, "s0_time": s0_time, "s0_clim": s0_clim}
    out = {kk: np.where(bad, np.nan, v).astype(np.float32) for kk, v in out.items()}
    out["s0_time"] = s0_time.astype(np.float32); out["s0_clim"] = s0_clim.astype(np.float32); out["insol"] = ins.astype(np.float32)
    return out, miss


def build(workers):
    OD.mkdir(parents=True, exist_ok=True)
    sh = (12, 6, 7, 120, 360)
    kw_s, kw_n, kb_s, kb_n = (np.zeros(sh) for _ in range(4))
    uw_s, uw_n, ub_s, ub_n = (np.zeros((12, 120, 360)) for _ in range(4))
    with ProcessPoolExecutor(workers) as ex:
        for mo, yr, kfin, fin, kpos, pos, U in ex.map(pass1, MONTHS, chunksize=2):
            i = mo - 1
            kw_s[i] += kfin; kw_n[i] += fin
            okU = np.isfinite(U)
            uw_s[i] += np.where(okU, U, 0); uw_n[i] += okU
            if BASE[0] <= yr <= BASE[1]:
                kb_s[i] += kpos; kb_n[i] += pos
                ub_s[i] += np.where(okU, U, 0); ub_n[i] += okU
    with np.errstate(invalid="ignore"):
        clim = {"kw": kw_s / np.where(kw_n > 0, kw_n, np.nan), "kb": kb_s / np.where(kb_n > 0, kb_n, np.nan),
                "uw": uw_s / np.where(uw_n > 0, uw_n, np.nan), "ub": ub_s / np.where(ub_n > 0, ub_n, np.nan)}
    del kw_s, kw_n, kb_s, kb_n
    import tempfile
    maps, misses = {}, []
    with tempfile.TemporaryDirectory(dir=OD) as td:          # climatology handed to the workers once, removed afterwards
        cp = Path(td) / "clim.npz"
        np.savez(cp, **clim); del clim
        with ProcessPoolExecutor(min(workers, 4), initializer=_init, initargs=(str(cp),)) as ex:
            for out, miss in ex.map(pass2, MONTHS, chunksize=2):
                misses.append(miss)
                for k, v in out.items():
                    maps.setdefault(k, []).append(v)
    ds = xr.Dataset({k: (("time", "lat", "lon"), np.stack(v)) for k, v in maps.items()}, coords={"time": MONTHS, "lat": LAT1, "lon": LON1})
    ds.attrs["types_with_amount_but_no_kbar_total"] = int(sum(misses))
    ds.to_netcdf(OD / "maps.nc")
    runlog.write(OD / "build_log", {"inputs": ["data/extract/fbct42_ta_4a"]}, {"stage": "build", "months": len(MONTHS)})
    print("build done", ds.attrs, flush=True)


# ---------------------------------------------------------------------------------------------- helpers
def ocean1():
    lf = land_fraction_1deg().sel(lat=slice(-60, 60))
    assert np.allclose(lf.lat.values, LAT1) and np.allclose(lf.lon.values, LON1)
    return lf.values < 0.5


def band_mean(x, mask):
    """Area-weighted mean over mask cells with finite values, per month (x: time, lat, lon numpy)."""
    w = zone_weights(xr.DataArray(LAT1, dims="lat")).values[:, None] * np.ones((1, 360))
    w = np.where(mask, w, 0.0)[None]
    ok = np.isfinite(x)
    return np.where(ok, x * w, 0).sum((1, 2)) / np.where(ok, w, 0).sum((1, 2))


def anom(series, times):
    """Anomaly against the 2003-2014 calendar-month climatology."""
    s = pd.Series(series, index=times)
    base = s[(s.index.year >= BASE[0]) & (s.index.year <= BASE[1])]
    clim = base.groupby(base.index.month).mean()
    return (s - clim.reindex(s.index.month).values).values


BANDS1 = {"40-60S": (-60, -40), "40-60N": (40, 60), "20S-20N": (-20, 20), "60S-60N": (-60, 60)}


def band_mask(lo, hi, oc):
    return oc & ((LAT1 >= lo) & (LAT1 <= hi))[:, None]


# ---------------------------------------------------------------------------------------------- verify
def verify():
    import stage0c_swcre_low as s0
    res = {}
    # v1 identity
    oc = ocean1(); diffs = []
    for t in MONTHS[::19][:12]:
        f, sw, clr, al, _ = read_month(t)
        sumf = f.sum((0, 1))
        rec = (1 - sumf) * clr + np.nansum(f * sw, (0, 1))
        d = np.abs(rec - al)[oc & np.isfinite(rec) & np.isfinite(al)]
        diffs.append(float(d.mean()))
    res["v1_identity_mean_abs_W_m2"] = {"per_month": diffs, "max": max(diffs), "pass": bool(max(diffs) < 0.05)}
    # v2 stage0c ta_only_trend
    ds = xr.open_dataset(OD / "maps.nc")
    t1 = "2022-04"
    ta, _ = s0.load("fbct_ta_4a")
    ref = {}
    for kern in ("time", "clim"):
        tr, _ = s0.ta_only_trend(ta, t1, kernel=kern)
        ref[kern] = float(tr["slope"])
    sel = (ds.time >= np.datetime64("2003-07-01")) & (ds.time <= np.datetime64("2022-04-01"))
    ins = ds.insol.sel(time=sel).values.astype(np.float64)
    insbar = np.nanmean(ins, 0)
    w = zone_weights(xr.DataArray(LAT1, dims="lat")).values
    wfull = zone_weights(xr.DataArray(np.arange(-89.5, 90, 1.0), dims="lat")).values
    frac60 = float(w.sum() / wfull.sum())
    here = {}
    for kern in ("time", "clim"):
        x = ds[f"s0_{kern}"].sel(time=sel).values.astype(np.float64) * insbar[None] / ins
        ser = band_mean(x, np.ones((120, 360), bool)) * frac60
        s = pd.Series(ser, index=ds.time.sel(time=sel).values)
        d = s - s.groupby(s.index.month).transform("mean")
        here[kern] = float(linear_trend(d.values)["slope"])
    res["v2_stage0c"] = {"reference": ref, "here": here, "abs_diff": {k: abs(ref[k] - here[k]) for k in ref},
                         "pass": bool(all(abs(ref[k] - here[k]) < 0.005 for k in ref))}
    # v3 exact split on band series (no trend computed)
    worst = 0.0
    for b, (lo, hi) in BANDS1.items():
        m = band_mask(lo, hi, oc)
        C, Rl, Rh, Rlu = (band_mean(ds[v].values.astype(np.float64), m) for v in ("C", "R_low", "R_hi", "R_low_unobsc"))
        O = Rl - Rlu; V = C - Rl - Rh
        worst = max(worst, float(np.nanmax(np.abs(C - (Rlu + O + Rh + V)))))
    res["v3_split_exact_max_abs"] = {"value": worst, "pass": bool(worst < 1e-6)}
    res["types_with_amount_but_no_kbar_total"] = int(ds.attrs.get("types_with_amount_but_no_kbar_total", -1))
    res["pass"] = all(v["pass"] for v in res.values() if isinstance(v, dict) and "pass" in v)
    (OD / "verify.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
    runlog.write(OD / "verify_log", {"inputs": ["outputs/g59/maps.nc", "data/extract/fbct_ta_4a"]}, {"stage": "verify"})


# ---------------------------------------------------------------------------------------------- run
def tr(series):
    t = linear_trend(series)
    return {"slope": float(t["slope"]), "ci95": float(t["ci95"]), "lo": float(t["slope"] - t["ci95"]), "hi": float(t["slope"] + t["ci95"])}


def part_a(ds, oc):
    sel = ds.time <= np.datetime64(f"{A_END}-01")
    times = pd.DatetimeIndex(ds.time.sel(time=sel).values)
    X = {v: ds[v].sel(time=sel).values.astype(np.float64) for v in ("C", "R_low", "R_hi", "R_low_unobsc", "Q_low", "insol")}
    out = {}
    for norm in (False, True):
        fac = (np.nanmean(X["insol"], 0)[None] / X["insol"]) if norm else 1.0
        res = {}
        for b, (lo, hi) in BANDS1.items():
            m = band_mask(lo, hi, oc)
            s = {v: anom(band_mean(X[v] * fac, m), times) for v in ("C", "R_low", "R_hi", "R_low_unobsc", "Q_low")}
            s["O"] = s["R_low"] - s["R_low_unobsc"]; s["V"] = s["C"] - s["R_low"] - s["R_hi"]; s["V_low"] = s["Q_low"] - s["R_low"]
            T = {k: tr(v) for k, v in s.items()}
            G = T["C"]["slope"] - T["R_low_unobsc"]["slope"]
            shares = {k: (T[k]["slope"] / G if G else None) for k in ("O", "R_hi", "V")}
            r = {"trends": T, "gap": G, "gap_shares": shares}
            if not norm and b in ("40-60S", "40-60N"):
                c, z = T["C"], T["R_low_unobsc"]
                c_ex = c["lo"] > 0 or c["hi"] < 0
                if z["slope"] >= 0.5 * c["slope"] and (z["lo"] > 0 or z["hi"] < 0) and np.sign(z["slope"]) == np.sign(c["slope"]):
                    lab = "their target captures the darkening"
                elif c_ex and ((z["lo"] <= 0 <= z["hi"]) or np.sign(z["slope"]) != np.sign(c["slope"])):
                    lab = "their target misses it"
                else:
                    lab = "partly"
                main = [k for k, v in shares.items() if v is not None and v > 0.5]
                r["decision"] = lab; r["gap_mainly"] = main[0] if main else None
                vl = T["V_low"]["slope"]
                r["transfer_creep_share_of_V_low"] = {"share": [0.40, 0.74, 1.19], "W_m2_per_dec": [0.40 * vl, 0.74 * vl, 1.19 * vl],
                                                      "note": "arithmetic transfer of the section-4 binning share; not measured in the bands"}
            res[b] = r
        out["insolation_normalised" if norm else "primary_no_normalisation"] = res
    return out


def to5(x1):
    """(T, 120, 360) 1-degree ocean anomalies -> (T, 24, 72) 5-degree box means (NaN where no finite cell)."""
    T = x1.shape[0]
    a = x1.reshape(T, 24, 5, 72, 5)
    with np.errstate(invalid="ignore"):
        return np.nanmean(a, (2, 4))


def anom_field(x, times):
    out = np.full_like(x, np.nan)
    yrs, mos = times.year.values, times.month.values
    base = (yrs >= BASE[0]) & (yrs <= BASE[1])
    for m in range(1, 13):
        sm = mos == m
        with np.errstate(invalid="ignore"):
            out[sm] = x[sm] - np.nanmean(x[sm & base], 0)
    return out


def detrend(a):
    T = a.shape[0]; t = np.arange(T, dtype=float)
    ok = np.isfinite(a)
    tm = np.where(ok, t[:, None, None], np.nan); tbar = np.nanmean(tm, 0); abar = np.nanmean(a, 0)
    s = np.nansum((a - abar) * (tm - tbar), 0) / np.nansum((tm - tbar) ** 2, 0)
    return a - abar - s * (t[:, None, None] - tbar)


def box_trend(a):
    T = a.shape[0]; t = np.arange(T, dtype=float) / 120.0
    ok = np.isfinite(a); tm = np.where(ok, t[:, None, None], np.nan)
    tbar = np.nanmean(tm, 0); abar = np.nanmean(a, 0)
    return np.nansum((a - abar) * (tm - tbar), 0) / np.nansum((tm - tbar) ** 2, 0)


def ols_boxes(y, X, use):
    """Per box OLS of y[t] on [1, X[:, t]] over months `use` & finite; NaN if < 75 % of `use` months valid."""
    nb_lat, nb_lon = y.shape[1:]
    coef = np.full((X.shape[0], nb_lat, nb_lon), np.nan)
    for i in range(nb_lat):
        for j in range(nb_lon):
            ok = use & np.isfinite(y[:, i, j]) & np.isfinite(X[:, :, i, j]).all(0)
            if ok.sum() < 0.75 * use.sum():
                continue
            A = np.column_stack([np.ones(ok.sum()), X[:, ok, i, j].T])
            coef[:, i, j] = np.linalg.lstsq(A, y[ok, i, j], rcond=None)[0][1:]
    return coef


CCF = ["SST_era5", "EIS_era5", "SSTadv_era5", "RH700_era5", "omega700_era5", "WS_era5", "aer_cams_aod"]
LAT5 = np.arange(-57.5, 60, 5.0); LON5 = np.arange(2.5, 360, 5.0)
REG5 = {"40-60S": ((-60, -40), (0, 360)), "40-60N": ((40, 60), (0, 360)), "NA_10-50N_280-350E": ((10, 50), (280, 350)),
        "NP_10-50N_130-250E": ((10, 50), (130, 250)), "60S-60N": ((-60, 60), (0, 360))}


def reg_mask5(la, lo):
    return ((LAT5 > la[0]) & (LAT5 < la[1]))[:, None] & ((LON5 > lo[0]) & (LON5 < lo[1]))[None, :]


def wmean5(x2, mask):
    w = np.cos(np.radians(LAT5))[:, None] * np.ones((1, 72))
    ok = mask & np.isfinite(x2)
    return float((x2 * w)[ok].sum() / w[ok].sum()) if ok.any() else float("nan")


def series5(x3, mask):
    w = np.cos(np.radians(LAT5))[:, None] * np.ones((1, 72)); w = np.where(mask, w, 0)[None]
    ok = np.isfinite(x3)
    return np.where(ok, x3 * w, 0).sum((1, 2)) / np.where(ok, w, 0).sum((1, 2))


def part_b(ds, oc):
    sel = ds.time <= np.datetime64(f"{A_END}-01")
    times = pd.DatetimeIndex(ds.time.sel(time=sel).values)
    c = xr.open_dataset(OUT / "g5" / "ccf5.nc")
    assert np.allclose(c.lat.values, LAT5) and np.allclose(c.lon.values, LON5)
    ct = pd.DatetimeIndex(c.time.values)
    idx = [ct.get_loc(pd.Timestamp(t.year, t.month, 1)) for t in times]
    Xr = np.stack([c[v].transpose("time", "lat", "lon").values.astype(np.float64)[idx] for v in CCF])     # (7, T, 24, 72)
    Xa = np.stack([anom_field(x, times) for x in Xr])
    base = (times.year >= BASE[0]) & (times.year <= BASE[1])
    sd = np.nanstd(Xa[:, base], 1)
    Xs = Xa / sd[:, None]
    Xd = np.stack([detrend(x) for x in Xs])
    yrs = sorted(set(times.year))
    out = {"ccfs": CCF, "targets": {}}
    for tname, var in (("R_low_unobsc", "R_low_unobsc"), ("C", "C")):
        x1 = ds[var].sel(time=sel).values.astype(np.float64)
        x1 = np.where(oc[None], anom_field(x1, times), np.nan)
        ya = to5(x1); yd = detrend(ya)
        allm = np.ones(len(times), bool)
        coef = ols_boxes(yd, Xd, allm)
        pred = np.full_like(ya, np.nan)
        for Y in yrs:
            lo_, hi_ = Y - 2, Y + 2
            if lo_ < yrs[0]: lo_, hi_ = yrs[0], yrs[0] + 4
            if hi_ > yrs[-1]: lo_, hi_ = yrs[-1] - 4, yrs[-1]
            keep = ~((times.year >= lo_) & (times.year <= hi_))
            cy = ols_boxes(yd, Xd, keep)
            sm = times.year == Y
            pred[sm] = np.einsum("kij,ktij->tij", cy, Xs[:, sm])
        trend_obs_box, trend_pred_box = box_trend(np.where(np.isfinite(pred), ya, np.nan)), box_trend(pred)
        ctr = {v: coef[k] * box_trend(Xs[k]) for k, v in enumerate(CCF)}
        R = {}
        for rname, (la, lo) in REG5.items():
            m = reg_mask5(la, lo) & np.isfinite(coef[0])
            so = series5(np.where(np.isfinite(pred), ya, np.nan), m); sp = series5(pred, m)
            contrib = {v: wmean5(ctr[v], m) for v in CCF}
            R[rname] = {"observed": tr(so), "reconstructed_oos": tr(sp), "contributions_fullfit": contrib,
                        "sum_contributions": float(sum(contrib.values())), "n_boxes": int(m.sum())}
        m60 = reg_mask5(*REG5["60S-60N"]) & np.isfinite(trend_obs_box) & np.isfinite(trend_pred_box)
        w = (np.cos(np.radians(LAT5))[:, None] * np.ones((1, 72)))[m60]
        a, b = trend_obs_box[m60], trend_pred_box[m60]
        am, bm = np.average(a, weights=w), np.average(b, weights=w)
        pcorr = float(np.average((a - am) * (b - bm), weights=w) / np.sqrt(np.average((a - am) ** 2, weights=w) * np.average((b - bm) ** 2, weights=w)))
        out["targets"][tname] = {"regions": R, "pattern_corr_60S_60N_trend_maps": pcorr}
    z = out["targets"]["R_low_unobsc"]
    na, npac = z["regions"]["NA_10-50N_280-350E"], z["regions"]["NP_10-50N_130-250E"]
    pos = lambda d: sorted(d["contributions_fullfit"].items(), key=lambda kv: -kv[1])
    b1 = pos(na)[0][0] == "aer_cams_aod" and na["contributions_fullfit"]["aer_cams_aod"] >= 0.5 * na["reconstructed_oos"]["slope"]
    b2 = set(k for k, _ in pos(npac)[:2]) == {"aer_cams_aod", "SST_era5"}
    b3 = z["pattern_corr_60S_60N_trend_maps"] >= 0.5
    out["checks"] = {"b1_NA_sulphate_largest_and_half": bool(b1), "b2_NP_SST_and_sulphate_top2": bool(b2), "b3_pattern_corr_ge_0.5": bool(b3),
                     "reproduced": bool(sum([b1, b2, b3]) >= 2)}
    dec = {}
    for bnd in ("40-60S", "40-60N"):
        r = out["targets"]["C"]["regions"][bnd]
        o, p = r["observed"]["slope"], r["reconstructed_oos"]["slope"]
        if np.sign(p) == np.sign(o) and abs(p) >= 0.5 * abs(o):
            lab = "their method reconstructs the CERES darkening"
        elif np.sign(p) != np.sign(o) or abs(p) <= 0.25 * abs(o):
            lab = "fails"
        else:
            lab = "partial"
        dec[bnd] = {"label": lab if out["checks"]["reproduced"] else lab + " (reported without reading: their attribution not reproduced)",
                    "observed": o, "reconstructed": p, "sulphate_contribution": r["contributions_fullfit"]["aer_cams_aod"]}
    out["decisions_target_C"] = dec
    return out


def run():
    v = OD / "verify.json"
    if not v.exists() or not json.loads(v.read_text()).get("pass"):
        raise SystemExit("G59 run refused: verify missing or not passed")
    ds = xr.open_dataset(OD / "maps.nc"); oc = ocean1()
    res = {"part_A": part_a(ds, oc)}
    res["part_B"] = part_b(ds, oc)
    (OD / "result.json").write_text(json.dumps(res, indent=1, default=float))
    for b in ("40-60S", "40-60N"):
        r = res["part_A"]["primary_no_normalisation"][b]
        print(b, r["decision"], "gap mainly", r["gap_mainly"], {k: round(v["slope"], 3) for k, v in r["trends"].items()})
    print("B checks", res["part_B"]["checks"]); print("B decisions", res["part_B"]["decisions_target_C"])
    runlog.write(OD, {"inputs": ["outputs/g59/maps.nc", "outputs/g5/ccf5.nc", "outputs/g59/verify.json"]}, {"stage": "run"})


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    st = sys.argv[1] if len(sys.argv) > 1 else ""
    w = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 6
    if st == "build":
        build(w)
    elif st == "verify":
        verify()
    elif st == "run":
        run()
    else:
        raise SystemExit("usage: g59_zelinka_target.py build | verify | run [--workers N]")
