"""G90 (docs/analysis_plan.md, pre-registered 2026-11-25T05:28:43Z; sha256 in docs/prereg_hashes.txt): is the sonde-consistent CCF
residual of the low-cloud trend patterned like local warming? G7's construction (`--g6b` member set) and rotation test, with SST
trend maps in place of the aerosol maps.
.venv/bin/python scripts/cloud_attribution/g90_residual_warming.py  -> outputs/g90/result.json (+ run_log.json)
"""
import json, sys
from pathlib import Path

import numpy as np
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
from g7_residual_aerosol import wcorr, SEED, NROT  # noqa: E402
from g5_ccf_ensemble import anomalies, box_trend  # noqa: E402
from darkening.config import OUT  # noqa: E402
from darkening.grids import land_fraction_1deg  # noqa: E402
from darkening.stats import zone_weights  # noqa: E402
from darkening import runlog  # noqa: E402

OD = OUT / "g90"


def rot_test(Rv, tr, w, shifts):
    r = wcorr(Rv, tr, w)
    null = np.array([wcorr(Rv, np.roll(tr, s, axis=1), w) for s in shifts])
    return {"r": r, "p_rotation": float(np.mean(np.abs(null) >= abs(r))), "null_sd": float(null.std())}


def main():
    OD.mkdir(parents=True, exist_ok=True)
    cons = [p for p, c in json.loads((OUT / "g6b" / "cuon.json").read_text())["decision"]["consistent"].items() if c]
    rb = xr.open_dataset(OUT / "g5" / "recon_boxes.nc")
    mem = [m for m in rb.member.values if m.split("|")[0] in cons]
    R = (rb.obs_trend - rb.recon_trend.sel(member=mem).mean("member")).transpose("lat", "lon")
    lat = R.lat; w = zone_weights(lat).broadcast_like(R).values; Rv = R.values
    lf = land_fraction_1deg().sel(lat=slice(-60, 60))
    ocean5 = (lf < 0.5).coarsen(lat=5, lon=5).mean().values >= 0.5
    ccf = xr.open_dataset(OUT / "g5" / "ccf5.nc")
    rng = np.random.default_rng(SEED); shifts = rng.integers(1, R.lon.size, NROT)
    res = {"registration": "G90", "eis_sources": cons, "n_members": len(mem), "verification": {}}
    ok = np.isfinite(Rv)
    mean_un = float(np.sum(Rv[ok] * w[ok]) / w[ok].sum())
    g7ref = json.loads((OUT / "g7" / "residual_aerosol_g6b.json").read_text())["residual_mean_60S60N_unscaled"]
    res["verification"]["v1_matches_g7_g6b"] = {"here": mean_un, "g7": g7ref, "pass": bool(abs(mean_un - g7ref) <= 1e-6)}
    maps = {k: box_trend(anomalies(ccf[k])[1]).transpose("lat", "lon").values for k in ("SST_era5", "SST_merra2")}
    z = (maps["SST_era5"] - np.nanmean(maps["SST_era5"])) / np.nanstd(maps["SST_era5"])
    inj = rot_test(np.where(ocean5, Rv + 0.5 * z, np.nan), maps["SST_era5"], w, shifts)
    res["verification"]["v2_injection"] = {**inj, "pass": bool(inj["r"] > 0 and inj["p_rotation"] < 0.05)}
    ok_all = all(v["pass"] for v in res["verification"].values())
    print(json.dumps(res["verification"], indent=1, default=float), flush=True)
    if not ok_all:
        (OD / "result.json").write_text(json.dumps(res, indent=1, default=float)); print("verification failed; stopping"); return
    tests = {}
    for k, tr in maps.items():
        tests[k] = {name: rot_test(np.where(mask, Rv, np.nan), tr, w, shifts)
                    for name, mask in (("ocean", ocean5), ("all", np.ones_like(ocean5, bool)))}
    res["tests"] = tests
    pos = lambda k: tests[k]["ocean"]["r"] > 0 and tests[k]["ocean"]["p_rotation"] < 0.05
    res["decision"] = ("warming-patterned residual" if pos("SST_era5") and pos("SST_merra2") else
                       "not warming-patterned" if not pos("SST_era5") and not pos("SST_merra2") else "mixed")
    # descriptive
    m = ocean5 & np.isfinite(Rv) & np.isfinite(maps["SST_era5"])
    x, y, ww = maps["SST_era5"][m], Rv[m], w[m]
    xm, ym = np.sum(ww * x) / ww.sum(), np.sum(ww * y) / ww.sum()
    res["slope_R_on_SST_W_per_K"] = float(np.sum(ww * (x - xm) * (y - ym)) / np.sum(ww * (x - xm) ** 2))
    bands = {}
    for lo in range(-60, 60, 10):
        sel = (lat.values >= lo) & (lat.values < lo + 10)
        vv, wv = Rv[sel], w[sel]; okb = np.isfinite(vv)
        bands[f"{lo}..{lo + 10}"] = float(np.sum(vv[okb] * wv[okb]) / wv[okb].sum())
    res["R_by_band"] = bands
    hi = np.abs(lat.values) >= 35
    tot = np.sum(np.where(ok, Rv * w, 0)); part = np.sum(np.where(ok & hi[:, None], Rv * w, 0))
    res["share_of_residual_abs_lat_ge35"] = float(part / tot)
    res["residual_mean_60S60N_unscaled"] = mean_un
    # CMIP6 forced SST trend map (multi-model mean of the G23 models, as G88)
    import glob
    ft = []
    for p in sorted(glob.glob(str(OUT / "g23" / "ccf_*.nc"))):
        x_ = xr.open_dataset(p)["SST"].assign_coords(lat=ccf.lat, lon=ccf.lon)
        ft.append(box_trend(anomalies(x_)[1]).transpose("lat", "lon").values)
    res["descriptive_forced_sst_map"] = rot_test(np.where(ocean5, Rv, np.nan), np.nanmean(np.stack(ft), 0), w, shifts)
    (OD / "result.json").write_text(json.dumps(res, indent=1, default=float))
    for k, v in tests.items():
        print(k, {n: (round(t["r"], 3), t["p_rotation"]) for n, t in v.items()})
    print("forced SST map (descriptive):", round(res["descriptive_forced_sst_map"]["r"], 3), res["descriptive_forced_sst_map"]["p_rotation"])
    print("slope R on SST %.3f W m-2 per K | share |lat|>=35: %.2f" % (res["slope_R_on_SST_W_per_K"], res["share_of_residual_abs_lat_ge35"]))
    print("R by band:", {k: round(v, 3) for k, v in bands.items()})
    print("DECISION:", res["decision"])
    runlog.write(OD, {"inputs": ["outputs/g5/recon_boxes.nc", "outputs/g5/ccf5.nc", "outputs/g6b/cuon.json", "outputs/g23/ccf_*.nc"]}, {"seed": SEED})


if __name__ == "__main__":
    main()
