"""G75 (docs/analysis_plan.md, pre-registered 2026-11-24T11:00:53Z; sha256 in docs/prereg_hashes.txt): CERES Terra + Aqua against ScaRaB-3
by sun-angle bin (G50/G50-P matching and the item-5 albedo ratio, geometry insolation primary), weighted by the sun-angle distribution of
40-60 S reflected SW (SSF1deg-Hour Aqua SH), compared with the gain drift the southern residual needs (G73b).

Reuses scripts/radiometry/g50p_scene.py (month_samples_alb, read_matches, record, sun_factor, series_alb, alb_info, orbit_drop, terciles, _init) and
changes nothing there. Heavy: run as its own capped systemd unit.
.venv/bin/python scripts/radiometry/g75_scarab_sun_angle_transfer.py [--workers 6] -> outputs/g75/result.json (+ run_log.json)
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g50p_scene as gp  # noqa: E402
from darkening.config import OUT  # noqa: E402
from darkening.grids import land_fraction_1deg  # noqa: E402
from darkening import runlog  # noqa: E402

OD = OUT / "g75"
BINS = [(0, 30), (30, 40), (40, 50), (50, 60), (60, 70), (70, 80)]
BN = [f"Z{a}-{b}" for a, b in BINS]
SATS = gp.SATS
NEED, NEED_LO = 1.59, 0.94          # G73b: southern gain drift needed, % per decade (point, lower end)
WORKERS = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 6


def process75(p):
    """gp.process with the sun-angle bin sets (and the sets needed to reproduce G50-P item 5)."""
    masks_ = gp._W["masks"]
    s = gp.month_samples_alb(p)
    if s is None:
        return None
    ok = np.isfinite(s["F"]) & (s["sza"] < 80) & (s["cov"] >= 50)
    s = {k: v[ok] for k, v in s.items()}
    if not ok.any():
        return None
    iy, ix = np.rint(s["lat"] + 29.5).astype(int), np.rint(s["lon"] - 0.5).astype(int)
    cell = iy * gp.NX + ix
    day = s["t"].astype("datetime64[D]")
    hour = ((s["t"] - day) // np.timedelta64(1, "h")).astype(int)
    isoc = masks_["ocean_30S-30N"][cell]
    F = s["F"]
    out = {"month": str(p), "sat": {}}
    for sat in SATS:
        C, I = gp.read_matches(sat, day, hour, iy, ix, None)
        m = np.isfinite(C) & (C > 0)
        sets = {"ocean": m & isoc, "ocean_sza_lt40": m & isoc & (s["sza"] < 40), "ocean_sza_ge40": m & isoc & (s["sza"] >= 40)}
        for (a, b), nm in zip(BINS, BN):
            sets[nm] = m & isoc & (s["sza"] >= a) & (s["sza"] < b)
        good = np.isfinite(I) & (I > 0)
        aok = good & np.isfinite(s["alb"]) & (s["alb"] > 0)
        wI = np.where(aok, (F / np.where(aok, s["alb"], 1)) / np.where(good, I, 1), np.nan)
        IF2 = gp.sun_factor(s["t"]) * np.cos(np.deg2rad(s["sza"]))
        wI2 = np.where(good & (IF2 > 0), IF2 / np.where(good, I, 1), np.nan)
        out["sat"][sat] = {"sets": {k: gp.record(mk, F, C, day, wI, wI2) for k, mk in sets.items()}}
        out["sat"][sat]["partition_ok"] = bool(sum(sets[nm].sum() for nm in BN) == sets["ocean"].sum())
    return out


def south_shares():
    lf = land_fraction_1deg().sortby("lat").sortby("lon")
    lat = np.arange(-59.5, -40, 1.0); lon = np.arange(0.5, 360, 1.0)
    lf = lf.reindex(lat=lat, lon=lon, method="nearest", tolerance=1e-6).values
    ocean = lf < 0.1
    w = np.repeat(np.cos(np.deg2rad(lat))[:, None], 360, 1)
    files = sorted(gp.SH_DIR.glob("*/ssf1deg_hour_aqua_sh_*.nc"))
    acc = np.zeros(len(BINS)); over80 = 0.0
    for f in files:
        with xr.open_dataset(f) as ds:
            assert np.allclose(ds.lat.values, lat) and np.allclose(ds.lon.values, lon)
            C = ds["all_toa_sw"].values[0].astype(np.float64); I = ds["toa_sw_insol"].values[0].astype(np.float64)
            z = ds["sza_cent_footprint"].values[0].astype(np.float64)
        base = ocean[None] & np.isfinite(C) & (C > 0) & np.isfinite(I) & (I > 0) & np.isfinite(z)
        wc = C * w[None]
        for k, (a, b) in enumerate(BINS):
            acc[k] += wc[base & (z >= a) & (z < b)].sum()
        over80 += wc[base & (z >= 80)].sum()
    sh = acc / acc.sum()
    return {"n_granules": len(files), "shares": {BN[k]: float(sh[k]) for k in range(len(BINS))},
            "share_of_flux_at_sza_ge80_excluded": float(over80 / (acc.sum() + over80))}, sh


def implied(sh, T):
    tot = 0.0; var = 0.0; miss = []
    for k, nm in enumerate(BN):
        t = T[nm]
        if t.get("T") is None:
            miss.append(nm); continue
        tot += sh[k] * t["T"]; var += (sh[k] * t["ci95"]) ** 2
    msh = float(sum(sh[BN.index(nm)] for nm in miss))
    ci = float(np.sqrt(var))
    return {"D": tot, "ci95": ci, "lo": tot - ci, "hi": tot + ci, "bins_without_T": miss, "share_without_T": msh,
            "primary_valid": bool(msh <= 0.05)}


def main():
    OD.mkdir(parents=True, exist_ok=True)
    drop = gp.orbit_drop(); tid, _ = gp.terciles()
    M = {}
    with ProcessPoolExecutor(WORKERS, initializer=gp._init, initargs=(drop, tid)) as ex:
        for p, r in zip(gp.MONTHS, ex.map(process75, gp.MONTHS)):
            if r is not None:
                M[p] = r
                print(p, "ocean matches", {s: r["sat"][s]["sets"]["ocean"]["n"] for s in SATS}, flush=True)
    res = {"verification": {}, "orbits_dropped": len(drop), "months_with_matches": len(M)}
    ref = json.loads((OUT / "g50p" / "scene.json").read_text())["item5_albedo_ratio"]
    rv = {"comb_A": (gp.alb_info(M, SATS, "ocean", "A")["T"], ref["combined"]["T"]),
          "comb_B": (gp.alb_info(M, SATS, "ocean", "B")["T"], ref["variant_5b_I_F_from_geometry_S0cosSZA"]["combined"]["T"]),
          "ge40_A": (gp.alb_info(M, SATS, "ocean_sza_ge40", "A")["T"], ref["sza_ge40"]["T"]),
          "ge40_B": (gp.alb_info(M, SATS, "ocean_sza_ge40", "B")["T"], ref["variant_5b_I_F_from_geometry_S0cosSZA"]["sza_ge40"]["T"])}
    res["verification"]["v1_reproduces_g50p_item5"] = {"values": rv, "pass": bool(all(abs(a - b) <= 0.005 for a, b in rv.values()))}
    res["verification"]["v2_bins_partition_ocean"] = {"pass": bool(all(r["sat"][s]["partition_ok"] for r in M.values() for s in SATS))}
    sinfo, sh = south_shares()
    res["south"] = sinfo
    res["verification"]["v3_shares_sum_1"] = {"sum": float(sh.sum()), "pass": bool(abs(sh.sum() - 1) < 1e-9)}
    ok = all(v["pass"] for v in res["verification"].values())
    print(json.dumps(res["verification"], indent=1, default=float), flush=True)
    if not ok:
        (OD / "result.json").write_text(json.dumps(res, indent=1, default=float)); print("verification failed; stopping"); return
    clean = lambda t: {k: t.get(k) for k in ("T", "ci95", "lo", "hi", "n_years", "valid_months")}
    bins = {}
    for v in ("B", "A"):
        for key, sats in (("combined", SATS), ("aqua", ("aqua",)), ("terra", ("terra",))):
            bins[f"{v}_{key}"] = {nm: clean(gp.alb_info(M, sats, nm, v)) for nm in BN}
    res["bin_T"] = bins
    res["implied"] = {k: implied(sh, T) for k, T in bins.items()}
    P = res["implied"]["B_combined"]
    if not P["primary_valid"]:
        res["decision"] = "primary void (a bin with share > 5 % has no T)"
    elif P["lo"] > -NEED_LO:
        res["decision"] = "a CERES-ScaRaB drift at southern sun angles cannot carry the southern residual"
    elif P["D"] <= -NEED:
        res["decision"] = "it could carry it"
    else:
        res["decision"] = "undetermined"
    (OD / "result.json").write_text(json.dumps(res, indent=1, default=float))
    print("shares", {k: round(v, 3) for k, v in sinfo["shares"].items()}, "ge80", round(sinfo["share_of_flux_at_sza_ge80_excluded"], 4))
    for k, T in bins.items():
        print(k, {nm: (None if t["T"] is None else (round(t["T"], 2), round(t["ci95"], 2))) for nm, t in T.items()})
    for k, v in res["implied"].items():
        print("implied", k, round(v["D"], 3), "±", round(v["ci95"], 3), "missing", v["bins_without_T"])
    print("decision:", res["decision"])
    runlog.write(OD, {"inputs": ["data/extract/scarab_l2b", "data/extract/ssf1deg_hour_terra", "data/extract/ssf1deg_hour_aqua",
                                 "data/extract/ssf1deg_hour_aqua_sh", "outputs/g50p/scene.json", "outputs/g50/orbit_median_lw.csv"]},
                 {"workers": WORKERS, "bins": BINS})


if __name__ == "__main__":
    main()
