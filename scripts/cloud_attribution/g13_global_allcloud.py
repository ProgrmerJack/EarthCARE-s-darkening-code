"""G13: how much of Earth's all-cloud SW darkening does sonde-checked meteorology explain? (pre-registered in
docs/analysis_plan.md, 2026-11-05 20:13 UTC; text sha256 in outputs/logs/prereg_hashes.txt)

Code path: scripts/reproductions/g5_ccf_ensemble.py ridge_box unchanged (7 CCFs, 5 x 5, fold-centred CV), all 40 members, applied
first to the G5 low-cloud target (pre-registered check: ensemble mean 0.155 +- 0.001, else stop) and then to the
all-cloud SW CRE target (FBCT42 clr - all, merged and normalised exactly as G10 T10, 60 S - 60 N).
Member sets: primary = G6b-consistent EIS (era5, merra2; 16 members), G6 set (+ jra3q; 24), all 40.
Output: outputs/g13/allcloud.json, outputs/g13/allcloud_boxes.nc
Usage: python scripts/cloud_attribution/g13_global_allcloud.py [--workers N]   (post hoc: --posthoc-era5 -> outputs/g13/posthoc_era5_bands.json)
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import itertools, json, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g5_ccf_ensemble as g5
from g5_ccf_ensemble import anomalies, box_trend, month_index, to5, ALPHAS, CCFS, EIS_SRC, AER_SRC, MET_SRC, T0, T1, TT0, TT1
from g10_sh_cloudtypes import merged
from g7_residual_aerosol import wcorr
from darkening.config import RAW, OUT
from darkening.stats import zone_weights, linear_trend
from darkening import runlog

OD = OUT / "g13"
SETS = {"primary_g6b": ["era5", "merra2"], "g6_set": ["era5", "merra2", "jra3q"], "all_40": EIS_SRC}
SEED, NROT = 20261106, 1000
WORKERS = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 3


def members():
    return {f"{e}|{a}|{o}": [f"SST_{o}", f"EIS_{e}", f"RH700_{o}", f"omega700_{o}", f"SSTadv_{o}", f"WS_{o}", f"aer_{a}"]
            for e, a, o in itertools.product(EIS_SRC, AER_SRC, MET_SRC)}


def fit_boxes(tgt, ccf, mem):
    """Per member: map [lat, lon] of the CV-alpha reconstructed trend and [lat, lon, ccf] contributions (G5 fit logic)."""
    keys = sorted(set(sum(mem.values(), [])))
    y_dt, y_a = anomalies(tgt)
    Xd, Xt, sd = {}, {}, {}
    for k in keys:
        d, a = anomalies(ccf[k]); s = d.std("time"); s = s.where(s > 0)
        Xd[k] = (d / s).sel(time=y_dt.time).transpose("time", "lat", "lon").values.astype(np.float64)
        Xt[k] = box_trend(a / s).transpose("lat", "lon").values
        sd[k] = s.transpose("lat", "lon").values
    yv = y_dt.transpose("time", "lat", "lon").values.astype(np.float64)
    nlat, nlon = yv.shape[1:]
    g = {"y": yv, "Xd": Xd, "Xt": Xt, "sd": sd, "members": mem}
    with Pool(WORKERS, initializer=g5._init, initargs=(g,)) as pool:
        out = [r for r in pool.imap_unordered(g5.ridge_box, [(i, j) for i in range(nlat) for j in range(nlon)], chunksize=8) if r is not None]
    C = {m: np.full((nlat, nlon, len(CCFS)), np.nan) for m in mem}
    for i, j, r in out:
        for m in mem:
            k, contrib = r[m]
            C[m][i, j] = contrib[k]
    obs = box_trend(y_a).transpose("lat", "lon").values
    return C, obs


def recon(Cm):
    """Total reconstructed trend per box; boxes that were not fitted stay NaN (not 0)."""
    return np.where(np.isnan(Cm).all(2), np.nan, np.nansum(Cm, 2))


def area(v, lat, mask=None):
    w = np.broadcast_to(zone_weights(lat).values[:, None], v.shape)
    ok = np.isfinite(v) & (mask if mask is not None else True)
    return float(np.sum(v[ok] * w[ok]) / w[ok].sum())


def frac60(lat):
    wfull = zone_weights(xr.DataArray(np.arange(-87.5, 90, 5.0), dims="lat")).values
    return float(zone_weights(lat).values.sum() / wfull.sum())


def gmst_trend():
    had = pd.read_csv(RAW / "hadcrut5" / "HadCRUT.5.1.0.0.analysis.summary_series.global.monthly.csv")
    had.index = pd.PeriodIndex(had.Time, freq="M")
    h = had.loc[pd.Period(TT0, "M"):pd.Period(TT1, "M"), "Anomaly (deg C)"].values
    gis = pd.read_csv(RAW / "gistemp" / "GLB.Ts+dSST.csv", skiprows=1, na_values="***")
    mon = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    s = gis.set_index("Year")[mon].stack(); s.index = pd.PeriodIndex([f"{y}-{mon.index(m) + 1:02d}" for y, m in s.index], freq="M")
    g = s.astype(float).loc[pd.Period(TT0, "M"):pd.Period(TT1, "M")].values
    return {"hadcrut5": linear_trend(h), "gistemp": linear_trend(g)}


def allcloud_target(t5):
    """All-cloud SW CRE target (FBCT42 clr - all, merged and normalised as G10 T10), 5-degree, 60 S - 60 N (used by main and G96)."""
    f, ins = merged(lambda d: {"cre": d.clr_sw - d.all_sw}, lat=(-60.0, 60.0))
    cre_n = f["cre"] * ins.sel(time=slice(TT0, TT1)).mean("time") / ins.where(ins > 0)
    return to5(month_index(cre_n.compute())).sel(time=slice(T0, T1)).reindex(lat=t5.lat, lon=t5.lon, method="nearest", tolerance=0.01)


def main():
    OD.mkdir(parents=True, exist_ok=True)
    ccf = xr.open_dataset(g5.OD / "ccf5.nc"); t5 = xr.open_dataset(g5.OD / "target5.nc").swcre_low
    mem = members(); lat = t5.lat; fr = frac60(lat)
    # pre-registered code-path check on the G5 low-cloud target
    C5, obs5 = fit_boxes(t5, ccf, mem)
    rec5 = np.mean([area(recon(C5[m]), lat) * fr for m in mem])
    print(f"check: G5 target through the G13 path, ensemble mean {rec5:.4f} (G5 0.1555)", flush=True)
    if abs(rec5 - 0.1555) > 0.001:
        raise SystemExit("G13 code path does not reproduce G5: stop (pre-registered check)")
    # all-cloud target
    tgt = allcloud_target(t5)
    C, obs = fit_boxes(tgt, ccf, mem)
    obs_g = area(obs, lat) * fr
    if not obs_g > 0:
        raise SystemExit(f"observed all-cloud trend {obs_g:+.3f} is not a darkening: stop (pre-registered check)")
    la = lat.values
    regions = {"60S-60N": np.ones(obs.shape, bool), "NH": np.broadcast_to(la[:, None] > 0, obs.shape),
               "SH": np.broadcast_to(la[:, None] < 0, obs.shape)}
    for b in range(-60, 60, 10):
        regions[f"{b}..{b + 10}"] = np.broadcast_to(((la >= b) & (la < b + 10))[:, None], obs.shape)
    gm = gmst_trend()
    res = {"check_g5_reconstruction": rec5, "frac60": fr, "gmst_trend_K_per_dec": {k: {"slope": v["slope"], "ci95": v["ci95"]} for k, v in gm.items()}}
    ccf_aer = {a: -box_trend(anomalies(ccf[a])[1]).transpose("lat", "lon").values for a in ("aer_cams_aod", "aer_m2_aod")}
    w2 = zone_weights(lat).broadcast_like(t5.isel(time=0, drop=True)).values
    shifts = np.random.default_rng(SEED).integers(1, obs.shape[1], NROT)
    maps = {}
    for sname, eis in SETS.items():
        ms = [m for m in mem if m.split("|")[0] in eis]
        r = {"n_members": len(ms)}
        for rname, mask in regions.items():
            scale = fr if rname == "60S-60N" else 1.0
            o = area(obs, lat, mask) * scale
            rec = np.array([area(recon(C[m]), lat, mask) * scale for m in ms])
            r[rname] = {"observed": o, "reconstructed_mean": float(rec.mean()), "reconstructed_sd": float(rec.std(ddof=1)),
                        "reconstructed_min": float(rec.min()), "reconstructed_max": float(rec.max()),
                        "fraction_explained": float(rec.mean() / o), "fraction_min": float(np.min(rec / o)), "fraction_max": float(np.max(rec / o))}   # min/max of the ratio (review fix: o < 0 swapped them)
        g = r["60S-60N"]
        r["by_ccf_60S60N"] = {c: float(np.mean([area(C[m][:, :, k], lat) * fr for m in ms])) for k, c in enumerate(CCFS)}
        fe = g["fraction_explained"]
        r["verdict"] = ("meteorology explains most" if fe >= 0.5 and g["fraction_min"] >= 0.33
                        else "meteorology explains a minority" if fe < 0.5 and g["fraction_max"] < 0.5 else "mixed")
        R = obs - np.nanmean([recon(C[m]) for m in ms], 0)
        R = np.where(np.isfinite(obs), R, np.nan)
        maps[sname] = R
        r["residual_NH_SH_unscaled"] = {"NH": area(R, lat, regions["NH"]), "SH": area(R, lat, regions["SH"])}
        r["residual_vs_sulphate_decline"] = {}
        for a, tr in ccf_aer.items():
            rr = wcorr(R, tr, w2); null = np.array([wcorr(R, np.roll(tr, s, axis=1), w2) for s in shifts])
            r["residual_vs_sulphate_decline"][a] = {"r": rr, "p_rotation": float(np.mean(np.abs(null) >= abs(rr)))}
        r["apparent_response_per_K"] = {k: {"observed": g["observed"] / v["slope"], "reconstructed": g["reconstructed_mean"] / v["slope"]} for k, v in gm.items()}
        res[sname] = r
        print(f"{sname:12s} 60S-60N obs {g['observed']:+.3f} recon {g['reconstructed_mean']:+.3f} [{g['reconstructed_min']:+.3f},{g['reconstructed_max']:+.3f}] "
              f"frac {fe:+.2f} -> {r['verdict']} | NH {r['NH']['observed']:+.3f}/{r['NH']['reconstructed_mean']:+.3f} SH {r['SH']['observed']:+.3f}/{r['SH']['reconstructed_mean']:+.3f}", flush=True)
    (OD / "allcloud.json").write_text(json.dumps(res, indent=1, default=float))
    xr.Dataset({"obs_trend": (("lat", "lon"), obs), **{f"residual_{k}": (("lat", "lon"), v) for k, v in maps.items()},
                "recon_trend": (("member", "lat", "lon"), np.stack([recon(C[m]) for m in mem]))},
               coords={"lat": lat.values, "lon": t5.lon.values, "member": list(mem)}).to_netcdf(OD / "allcloud_boxes.nc")
    runlog.write(OD / "log", {"inputs": ["outputs/g5/ccf5.nc", "outputs/g5/target5.nc", "data/extract/fbct42_ta_4a",
                                         "data/extract/fbct42_n20_1b", "data/raw/hadcrut5", "data/raw/gistemp"]})


def posthoc_era5():
    """Post-hoc (2026-11-28, after G96/G102 placed the late-2017 step in MERRA-2; not registered): band and 60S-60N reconstruction
    statistics for the ERA5-EIS members alone, from the committed per-member box trends (allcloud_boxes.nc). Verification: the same
    code on the primary set (ERA5 + MERRA-2 EIS) must reproduce outputs/g13/allcloud.json to 1e-9."""
    d = xr.open_dataset(OD / "allcloud_boxes.nc"); lat = d.lat; fr = frac60(lat); la = lat.values
    obs = d.obs_trend.values; ref = json.loads((OD / "allcloud.json").read_text())["primary_g6b"]
    regions = {"60S-60N": np.ones(obs.shape, bool)}
    for b in range(-60, 60, 10):
        regions[f"{b}..{b + 10}"] = np.broadcast_to(((la >= b) & (la < b + 10))[:, None], obs.shape)

    def stats(eis):
        ms = [m for m in d.member.values if m.split("|")[0] in eis]; out = {"n_members": len(ms)}
        for rn, mask in regions.items():
            sc = fr if rn == "60S-60N" else 1.0; o = area(obs, lat, mask) * sc
            rec = np.array([area(d.recon_trend.sel(member=m).values, lat, mask) * sc for m in ms])
            out[rn] = {"observed": o, "reconstructed_mean": float(rec.mean()), "reconstructed_min": float(rec.min()),
                       "reconstructed_max": float(rec.max()), "fraction_explained": float(rec.mean() / o)}
        return out
    chk = stats(("era5", "merra2"))
    dmax = max(abs(chk[r][k] - ref[r][k]) for r in regions for k in ("observed", "reconstructed_mean", "reconstructed_min", "reconstructed_max"))
    res = {"label": "post hoc, not registered (2026-11-28)", "verification": {"max_abs_diff_primary_vs_committed": dmax, "pass": bool(dmax <= 1e-9)}}
    if res["verification"]["pass"]:
        res["era5_eis"] = stats(("era5",))
    (OD / "posthoc_era5_bands.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res["verification"]))
    for r, v in res.get("era5_eis", {}).items():
        if isinstance(v, dict):
            print(f"{r:9s} obs {v['observed']:+.3f} rec {v['reconstructed_mean']:+.3f} [{v['reconstructed_min']:+.3f}, {v['reconstructed_max']:+.3f}] (primary {ref[r]['reconstructed_mean']:+.3f})")


if __name__ == "__main__":
    posthoc_era5() if "--posthoc-era5" in sys.argv else main()
