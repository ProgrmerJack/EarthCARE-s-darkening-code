"""P1-A T1: does an independent instrument system show the same fixed-tau darkening?

Same decomposition (scripts/stage0c_diag_decomposition.decompose) applied separately to CERES-FBCT
Terra+Aqua Ed4A (MODIS imager, CERES FM1/FM3) and NOAA-20 Ed1B (VIIRS imager, CERES FM6) over the
common months May 2018 - Apr 2022 (48 months). Climatologies are computed within each product over this
window. Decision rule (docs/analysis_plan.md P1-A): disagreement of the brightness-term trends larger than
their combined 95% CI suggests an artefact. With 4 years the CIs are wide; reported regardless.
The NOAA-20 record alone (May 2018 - Jul 2024) is reported as well.
Output: outputs/p1a/t1_instrument_independence.json
"""
import json, sys
import numpy as np
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(__import__("pathlib").Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
from stage0c_diag_decomposition import decompose
from darkening.config import ROOT, OUT
from darkening.stats import area_mean, deseasonalize, linear_trend, zone_weights
from darkening import runlog

WINDOWS = {"ta_common": ("fbct42_ta_4a", "2018-05", "2022-04"), "n20_common": ("fbct42_n20_1b", "2018-05", "2022-04"),
           "n20_full": ("fbct42_n20_1b", "2018-05", "2024-07")}


def trends(name, t0, t1):
    ds = xr.open_mfdataset(sorted((ROOT / "data" / "extract" / name).glob("*.nc")), combine="by_coords").sel(time=slice(t0, t1))
    terms = decompose(ds); terms.pop("_n_flux_filled")
    lat60 = (abs(ds.lat) <= 60).broadcast_like(ds.clr_sw.isel(time=0, drop=True))
    w = zone_weights(ds.lat); frac = float(w.where(abs(ds.lat) <= 60).sum() / w.sum())
    out, series = {}, {}
    for k, v in terms.items():
        s = (area_mean(v.where(lat60), lat60) * frac).compute()
        tr = linear_trend(deseasonalize(s).values)
        out[k] = {"slope": tr["slope"], "ci95": tr["ci95"]}
        series[k] = deseasonalize(s)
    return out, series


def main():
    res, ser = {}, {}
    for key, (name, t0, t1) in WINDOWS.items():
        res[key], ser[key] = trends(name, t0, t1)
        for k, v in res[key].items():
            print(f"{key:11s} {k:22s} {v['slope']:+.3f} +- {v['ci95']:.3f}", flush=True)
    b_ta, b_n = res["ta_common"]["brightness"], res["n20_common"]["brightness"]
    diff = b_ta["slope"] - b_n["slope"]; comb = float(np.hypot(b_ta["ci95"], b_n["ci95"]))
    r = float(np.corrcoef(ser["ta_common"]["brightness"].values, ser["n20_common"]["brightness"].values)[0, 1])
    res["comparison"] = {"brightness_trend_diff": diff, "combined_ci95": comb, "artefact_flag": abs(diff) > comb,
                         "monthly_brightness_anomaly_correlation": r}
    print(res["comparison"])
    out = OUT / "p1a"; out.mkdir(parents=True, exist_ok=True)
    (out / "t1_instrument_independence.json").write_text(json.dumps(res, indent=1, default=float))
    runlog.write(out / "t1_log", {k: f"data/extract/{v[0]}" for k, v in WINDOWS.items()})


if __name__ == "__main__":
    main()
