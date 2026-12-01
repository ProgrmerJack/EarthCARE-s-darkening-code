"""G71 (docs/analysis_plan.md, pre-registered 2026-11-19T05:08:11Z; sha256 in docs/prereg_hashes.txt): is the concentration of the
southern step at 150 E-150 W (G70b) present in single-satellite CERES records without geostationary input (SSF1deg Terra, Aqua)?

All-sky reflected SW R on 40-60 S ocean cells finite in EBAF, SSF1deg Terra and Aqua (2011-2019); window step 2017-19 minus 2011-14
(G35 interval) of region means and of the month-by-month difference region minus rest. Darkening = fall of R.
.venv/bin/python scripts/southern_shift/g71_geo_free_sectors.py -> outputs/g71/result.json (+ run_log.json)
"""
import json, sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g27_outside_checks as g27  # noqa: E402
import g35_independent_step as g35  # noqa: E402
from darkening.config import OUT, RAW  # noqa: E402
from darkening.grids import land_fraction_1deg  # noqa: E402
from darkening.stats import zone_weights  # noqa: E402
from darkening import runlog  # noqa: E402

OD = OUT / "g71"
EBAF = RAW / "ceres_ebaf_ed4.2.1" / "CERES_EBAF_Edition4.2.1_200003-202605.nc"
T0, T1 = "2011-01", "2019-12"
BEFORE, AFTER = ("2011-01", "2014-12"), ("2017-01", "2019-12")
G65_C_S = 1.0783962430693237
REGIONS = {"P": (150.0, 210.0), "H": (80.0, 200.0)}


def deseason(x, month):
    x = np.asarray(x, float).copy()
    for m in range(1, 13):
        s = month == m
        x[s] -= x[s].mean()
    return x


def wstep(x, lab):
    b = x[(lab >= BEFORE[0]) & (lab <= BEFORE[1])]; a = x[(lab >= AFTER[0]) & (lab <= AFTER[1])]
    r = g35.step(b, a)
    return {"step": r["step"], "ci95": r["ci95"]}


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    OD.mkdir(parents=True, exist_ok=True)
    R = {}
    for inst in ("terra", "aqua"):
        ds = g27.c_stack(inst).sel(time=slice(T0, T1))
        R[inst] = ds.all_toa_sw_reg
    lat, lon = R["terra"].lat.values, R["terra"].lon.values
    times = pd.DatetimeIndex(R["terra"].time.values)
    assert (pd.DatetimeIndex(R["aqua"].time.values) == times).all() and times.size == 108
    eb = xr.open_dataset(EBAF)
    et = pd.DatetimeIndex(eb.time.values)
    idx = [int(np.where((et.year == t.year) & (et.month == t.month))[0][0]) for t in times]
    E = eb.toa_sw_all_mon.isel(time=idx).sel(lat=slice(lat[0], lat[-1])).values.astype(np.float64)
    assert np.allclose(eb.lat.sel(lat=slice(lat[0], lat[-1])).values, lat) and np.allclose(eb.lon.values, lon)
    X = {"ebaf": E, "terra": R["terra"].values.astype(np.float64), "aqua": R["aqua"].values.astype(np.float64)}
    lf = land_fraction_1deg().reindex(lat=lat, lon=lon, method="nearest", tolerance=1e-6).values
    band = ((lat >= -60) & (lat <= -40))[:, None] & (lf < 0.5)
    common = np.isfinite(X["ebaf"]) & np.isfinite(X["terra"]) & np.isfinite(X["aqua"]) & band[None]
    w = zone_weights(xr.DataArray(lat, dims="lat")).values[:, None] * np.ones((1, lon.size))
    lab = np.array([f"{t.year}-{t.month:02d}" for t in times]); month = times.month.values

    def rmean(x, m):
        ww = np.where(common & m[None], w[None], 0.0)
        return (np.where(ww > 0, x, 0) * ww).sum((1, 2)) / ww.sum((1, 2))

    res = {"verification": {}, "cells_band": int(band.sum()), "common_cell_months_share": float(common.sum() / (band.sum() * times.size))}
    allm = np.ones_like(band)
    full = {k: rmean(v, allm) for k, v in X.items()}
    v1 = {k: float(full[k].mean() / full["ebaf"].mean() - 1) for k in ("terra", "aqua")}
    res["verification"]["v1_mean_R_rel_to_ebaf"] = {"values": v1, "pass": bool(all(abs(v) <= 0.05 for v in v1.values()))}
    se = wstep(deseason(full["ebaf"], month), lab)
    res["verification"]["v2_ebaf_band_step_R"] = {"step": se["step"], "minus_g65_C": -G65_C_S,
                                                  "pass": bool(se["step"] < 0 and abs(se["step"] + G65_C_S) <= 0.3)}
    print(json.dumps(res["verification"], indent=1, default=float), flush=True)
    if not all(v["pass"] for v in res["verification"].values()):
        (OD / "result.json").write_text(json.dumps(res, indent=1, default=float)); print("verification failed; stopping"); return
    out = {}
    for rn, (l0, l1) in REGIONS.items():
        inr = ((lon >= l0) & (lon < l1))[None, :] & np.ones((lat.size, 1), bool)
        o = {}
        for k, x in X.items():
            a, b = rmean(x, inr), rmean(x, ~inr)
            o[k] = {"region": wstep(deseason(a, month), lab), "rest": wstep(deseason(b, month), lab),
                    "D_region_minus_rest": wstep(deseason(a - b, month), lab), "band": wstep(deseason(full[k], month), lab)}
        out[rn] = o
    res["steps_R"] = out
    P = out["P"]; de = P["ebaf"]["D_region_minus_rest"]["step"]
    iv = {k: (P[k]["D_region_minus_rest"]["step"] - P[k]["D_region_minus_rest"]["ci95"],
              P[k]["D_region_minus_rest"]["step"] + P[k]["D_region_minus_rest"]["ci95"]) for k in ("terra", "aqua")}
    if all(hi < 0 for lo, hi in iv.values()):
        dec = "the Pacific concentration is in the geostationary-free records"
    elif all(lo > de / 2 for lo, hi in iv.values()):
        dec = "the concentration is not in the geostationary-free records"
    else:
        dec = "undetermined"
    res["decision"] = dec; res["D_EBAF_P"] = de
    (OD / "result.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: v for k, v in res.items() if k != "verification"}, indent=1, default=float))
    runlog.write(OD, {"inputs": ["data/extract/ssf1deg_terra", "data/extract/ssf1deg_aqua", str(EBAF.relative_to(RAW.parent.parent))]}, {})


if __name__ == "__main__":
    main()
