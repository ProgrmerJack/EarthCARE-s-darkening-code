"""G64 (docs/analysis_plan.md, pre-registered 2026-11-18T17:58:33Z): how much did the 40-60 S ocean contribute to the measured rise in
Earth's absorbed sunlight and net energy uptake?

.venv/bin/python scripts/southern_shift/g64_energy_share.py  -> outputs/g64/result.json (verification v1-v3 inside; the reading is made only if they pass).
Weights: darkening.stats.zone_weights (WGS84 band areas; matches EBAF's global means, stats.py docstring). The registration's v1 says
"cos-weighted"; the area weights of the Quantities paragraph are used for both (clarification recorded with the result).
"""
import json, sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g35_independent_step as g35  # noqa: E402
from darkening.config import RAW, OUT  # noqa: E402
from darkening.grids import land_fraction_1deg  # noqa: E402
from darkening.stats import zone_weights, linear_trend  # noqa: E402
from darkening import runlog  # noqa: E402

OD = OUT / "g64"
EBAF = RAW / "ceres_ebaf_ed4.2.1" / "CERES_EBAF_Edition4.2.1_200003-202605.nc"
EPOCHS = {"E1_allan_merchant": (("2001-01", "2014-12"), ("2015-01", "2023-12")), "E2_step_windows": (("2011-01", "2014-12"), ("2017-01", "2019-12"))}
TREND = ("2003-07", "2024-06")
DRIFT = 0.0035          # reflected-SW fraction per decade (half-width 0.35 W m-2 dec-1 of the global MODIS-CERES comparison of Loeb et al., CERES STM Oct 2026, on ~99 W m-2)


def main():
    OD.mkdir(parents=True, exist_ok=True)
    d = xr.open_dataset(EBAF)
    t = pd.DatetimeIndex([pd.Timestamp(x.year, x.month, 1) for x in pd.DatetimeIndex(d.time.values)])
    F = {"ASR": (d.solar_mon - d.toa_sw_all_mon).values, "OLR": d.toa_lw_all_mon.values, "NET": d.toa_net_all_mon.values,
         "CRE_SW": (d.toa_sw_clr_t_mon - d.toa_sw_all_mon).values, "ASR_clr": (d.solar_mon - d.toa_sw_clr_t_mon).values,
         "SWup": d.toa_sw_all_mon.values}
    lat = d.lat.values
    w = zone_weights(xr.DataArray(lat, dims="lat")).values[:, None] * np.ones((1, d.lon.size)); W = w.sum()
    lf = land_fraction_1deg().reindex(lat=d.lat, lon=d.lon, method="nearest", tolerance=1e-6).values
    ocean = lf < 0.5
    band = lambda lo, hi: ((lat >= lo) & (lat <= hi))[:, None] * np.ones((1, d.lon.size), bool)
    R = {"40-60S_ocean": band(-60, -40) & ocean, "40-60S_all": band(-60, -40), "40-60N_ocean": band(40, 60) & ocean,
         "20S-20N": band(-20, 20), "60S-60N": band(-60, 60), "globe": np.ones_like(ocean, bool),
         "polar_S": (lat < -60)[:, None] * np.ones((1, d.lon.size), bool), "polar_N": (lat > 60)[:, None] * np.ones((1, d.lon.size), bool)}
    contrib = {r: {q: pd.Series(np.nansum(F[q] * np.where(m, w, 0)[None], (1, 2)) / W, index=t) for q in F} for r, m in R.items()}
    # verification
    res = {"verification": {}}
    g = {"ASR": (d.gsolar_mon - d.gtoa_sw_all_mon).values, "OLR": d.gtoa_lw_all_mon.values, "NET": d.gtoa_net_all_mon.values,
         "CRE_SW": (d.gtoa_sw_clr_t_mon - d.gtoa_sw_all_mon).values}
    v1 = {q: float(np.nanmax(np.abs(contrib["globe"][q].values - g[q]))) for q in g}
    res["verification"]["v1_vs_ebaf_global_max_abs"] = {"values": v1, "pass": bool(max(v1.values()) < 0.01)}
    v2 = max(float(np.nanmax(np.abs((contrib["60S-60N"][q] + contrib["polar_S"][q] + contrib["polar_N"][q] - contrib["globe"][q]).values))) for q in F)
    res["verification"]["v2_partition_exact"] = {"max_abs": v2, "pass": bool(v2 < 1e-9)}
    dse = lambda s: s - s[(s.index.year >= 2001) & (s.index.year <= 2023)].groupby(s[(s.index.year >= 2001) & (s.index.year <= 2023)].index.month).mean().reindex(s.index.month).values
    out = {}
    for en, (b, a) in EPOCHS.items():
        dt = ((pd.Timestamp(a[0]) + (pd.Timestamp(a[1]) - pd.Timestamp(a[0])) / 2) - (pd.Timestamp(b[0]) + (pd.Timestamp(b[1]) - pd.Timestamp(b[0])) / 2)).days / 3652.5
        E = {}
        for r in R:
            E[r] = {}
            for q in F:
                s = dse(contrib[r][q])
                st = g35.step(s[b[0]:b[1]].values, s[a[0]:a[1]].values)
                E[r][q] = {"change": st["step"], "ci95": st["ci95"]}
            E[r]["radiometric_systematic_SW"] = DRIFT * dt * float(contrib[r]["SWup"].mean())
        gl = E["globe"]
        for r in R:
            for q in ("ASR", "NET", "CRE_SW", "OLR"):
                E[r][q]["share_of_global"] = E[r][q]["change"] / gl[q]["change"] if gl[q]["change"] else None
        out[en] = {"decades_between_centres": dt, "regions": E}
    a, b = TREND
    tr = {r: {q: {k: float(v) for k, v in linear_trend(dse(contrib[r][q])[a:b].values).items() if k in ("slope", "ci95")} for q in ("ASR", "NET", "CRE_SW", "OLR", "ASR_clr")} for r in R}
    out["E3_trend_2003_07_2024_06"] = tr
    res["epochs"] = out
    nE1 = out["E1_allan_merchant"]["regions"]["globe"]["NET"]["change"]
    res["verification"]["v3_global_net_E1_vs_allan_merchant"] = {"here": nE1, "theirs": 0.6, "pass": bool(abs(nE1 - 0.6) <= 0.3)}
    res["verification"]["pass"] = all(v["pass"] for v in res["verification"].values() if isinstance(v, dict))
    if res["verification"]["pass"]:
        s = out["E1_allan_merchant"]["regions"]["40-60S_ocean"]["ASR"]; gch = out["E1_allan_merchant"]["regions"]["globe"]["ASR"]["change"]
        lo, hi = (s["change"] - s["ci95"]) / gch, (s["change"] + s["ci95"]) / gch
        res["reading"] = "material" if lo > 0.10 else "small" if hi < 0.10 else "uncertain"
        res["reading_share_interval_E1_ASR"] = [lo, hi]
    (OD / "result.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res["verification"], indent=1, default=float))
    for en in EPOCHS:
        print("==", en)
        for r in ("globe", "40-60S_ocean", "40-60N_ocean", "20S-20N", "60S-60N"):
            e = out[en]["regions"][r]
            print(f"{r:13s} " + "  ".join(f"{q} {e[q]['change']:+.3f}±{e[q]['ci95']:.3f} ({e[q]['share_of_global']*100:+.0f}%)" for q in ("ASR", "CRE_SW", "OLR", "NET"))
                  + f"  sys {e['radiometric_systematic_SW']:.3f}")
    print("reading:", res.get("reading"), res.get("reading_share_interval_E1_ASR"))
    runlog.write(OD, {"inputs": [str(EBAF.relative_to(RAW.parent.parent))]}, {"stage": "run"})


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    main()
