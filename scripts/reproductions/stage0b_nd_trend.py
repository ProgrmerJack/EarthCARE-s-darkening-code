"""Stage 0b: reproduce the Aqua-MODIS droplet-number trend of Yuan et al. 2026 (NatComm 17:6322).

Target: ocean-mean N_d trend -2.95 +- 0.23 cm-3 dec-1 (95%), oceans 60S-60N, 2003-2023; climatology 62 cm-3.
Yuan derive N_d "using equation 11 from ref. 49 [Grosvenor et al. 2018] ... from the original level-3 data"
without pixel filtering. Constants used here are the ones Grosvenor et al. 2018 state for their Fig. 11
(k = 0.8, f_ad = 1, c_w at 283 K / 850 hPa); Yuan do not state theirs, so the absolute level may differ and
the relative trend (%/dec) is reported alongside. Pre-specified tolerance: +-0.5 cm-3 dec-1.
Sensitivity variants (reported, not used for pass/fail): strict ocean (land fraction == 0); 3.7-um r_e.
Output: outputs/stage0/nd_trend.json (+ run_log.json)
--terra: the same N_d trend from Terra MODIS (MOD08_M3 C6.1), the cross-check of the Stage 0b-swap result
(added 2026-10-29); output outputs/stage0/nd_trend_terra.json. Terra and Aqua differ in overpass time (10:30 vs
13:30 local), so the levels differ; the trend comparison is the test.
"""
import sys
import json
import xarray as xr

from darkening.config import ROOT, OUT
from darkening.grids import land_fraction_1deg
from darkening.modis import droplet_number
from darkening.stats import area_mean, deseasonalize, linear_trend
from darkening import runlog

SAT = "mod08_m3" if "--terra" in sys.argv else "myd08_m3"
EXTRACT = ROOT / "data" / "extract" / SAT
PUBLISHED, TOL = -2.95, 0.5


def nd_series(ds, mask, re_var="Cloud_Effective_Radius_Liquid_Mean_Mean", tau_var="Cloud_Optical_Thickness_Liquid_Mean_Mean"):
    nd = droplet_number(ds[tau_var], ds[re_var])
    return area_mean(nd, mask)


def main():
    files = sorted(EXTRACT.glob(f"{SAT}_20*.nc"))
    ds = xr.open_mfdataset(files, combine="by_coords").sel(time=slice("2003-01", "2023-12"))
    n_months = ds.time.size
    if n_months != 252:
        raise SystemExit(f"expected 252 months 2003-2023, found {n_months}")
    lf = land_fraction_1deg()
    lat60 = abs(ds.lat) <= 60
    variants = {
        "main": (lf < 0.5) & lat60,
        "strict_ocean": (lf == 0) & lat60,
    }
    res = {}
    for name, mask in variants.items():
        s = nd_series(ds, mask).compute()
        tr = linear_trend(deseasonalize(s).values)
        res[name] = {**tr, "climatology_cm3": float(s.mean()), "relative_pct_per_dec": 100 * tr["slope"] / float(s.mean())}
    s37 = nd_series(ds, variants["main"], "Cloud_Effective_Radius_37_Liquid_Mean_Mean", "Cloud_Optical_Thickness_37_Liquid_Mean_Mean").compute()
    tr = linear_trend(deseasonalize(s37).values)
    res["re37"] = {**tr, "climatology_cm3": float(s37.mean()), "relative_pct_per_dec": 100 * tr["slope"] / float(s37.mean())}
    res["published"] = {"slope": PUBLISHED, "ci95": 0.23, "climatology_cm3": 62, "relative_pct_per_dec": 100 * PUBLISHED / 62,
                        "source": "Yuan et al. 2026 NatComm 17:6322, Results"}
    res["main"]["within_tolerance"] = abs(res["main"]["slope"] - PUBLISHED) <= TOL
    for k, v in res.items():
        print(f"{k:13s} slope {v['slope']:+.2f} +- {v.get('ci95', float('nan')):.2f} cm-3/dec  clim {v['climatology_cm3']:.1f}  rel {v['relative_pct_per_dec']:+.2f} %/dec")
    print("main within tolerance:", res["main"]["within_tolerance"])
    out = OUT / "stage0"
    tag = "_terra" if SAT == "mod08_m3" else ""
    (out / f"nd_trend{tag}.json").write_text(json.dumps(res, indent=1, default=float))
    runlog.write(out / f"nd_trend{tag}_log", {"extracts": str(EXTRACT.relative_to(ROOT)), "manifest": f"data/extract/{SAT}/MANIFEST.json",
                                         "n_files": len(files)})


if __name__ == "__main__":
    main()
