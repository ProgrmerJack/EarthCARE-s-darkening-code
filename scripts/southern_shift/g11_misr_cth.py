"""G11: does MISR stereo see the 40-60 S low/mid cloud shift of the FBCT (MODIS cloud-top pressure) split?
(pre-registered in docs/analysis_plan.md, 2026-11-05 02:06 UTC; text sha256 in outputs/logs/prereg_hashes.txt)

MISR MIL3MCOD best-camera CTH x OD histograms (data/extract/misr_cod): class fraction = class counts / total counts
(primary) and / histogram sum (share of retrieved cloud); classes low < 3 km (hbin 1-6), mid 3-7 km (hbin 7-9),
high >= 7 km (hbin 10-15), no-retrieval height (hbin 0). FBCT42 Terra+Aqua amounts: low 900/740, mid 620/500,
high 375/245/95 hPa. Band 40-60 S equal-area; deseasonalised; OLS trends with AR(1) 95 % CI, % per decade.
Periods: primary Jul 2003 - Dec 2019, sensitivity Jul 2003 - Apr 2022.
Output: outputs/g11/misr_cth.json
"""
import json, sys
from pathlib import Path

import numpy as np
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
from g5_ccf_ensemble import month_index
from darkening.config import ROOT, OUT
from darkening.stats import zone_weights, linear_trend, deseasonalize
from darkening import runlog

EX = ROOT / "data" / "extract"
OD = OUT / "g11"
BAND = (-60.0, -40.0)
MISR_CLS = {"low": list(range(1, 7)), "mid": [7, 8, 9], "high": list(range(10, 16)), "noretr": [0]}
FBCT_CLS = {"low": [900.0, 740.0], "mid": [620.0, 500.0], "high": [375.0, 245.0, 95.0]}
PERIODS = {"primary_2003-07_2019-12": ("2003-07", "2019-12"), "sensitivity_2003-07_2022-04": ("2003-07", "2022-04")}


def band_mean(x):
    w = zone_weights(x.lat).broadcast_like(x.isel(time=0, drop=True))
    ok = x.notnull()
    return ((x * w).where(ok).sum(("lat", "lon")) / w.where(ok).sum(("lat", "lon"))).compute()


def trend(s, a, b):
    s = month_index(s).sel(time=slice(a, b))
    t = linear_trend(deseasonalize(s).values)
    return {"slope": float(t["slope"]), "ci95": float(t["ci95"]), "excludes0": bool(abs(t["slope"]) > t["ci95"])}


def main():
    m = xr.open_mfdataset(sorted((EX / "misr_cod").glob("misr_cod_*.nc")), combine="by_coords").sel(lat=slice(*BAND))
    hist = m.hist.astype("float64"); tot = m.total.astype("float64").where(m.total > 0)
    hsum = hist.sum(("hbin", "odbin")).where(lambda v: v > 0)
    misr = {}
    for c, bins in MISR_CLS.items():
        cnt = hist.isel(hbin=bins).sum(("hbin", "odbin"))
        misr[c] = band_mean(100 * cnt / tot)
        misr[c + "_share"] = band_mean(100 * cnt / hsum)
    misr["cloud_total"] = band_mean(100 * hsum / tot)
    f = xr.open_mfdataset(sorted((EX / "fbct42_ta_4a").glob("*.nc")), combine="by_coords").sel(lat=slice(*BAND), time=slice("2003-01", "2022-04"))
    fb = {c: band_mean(f.amount.sel(press_layer=ls).sum(("od_bin", "press_layer"), min_count=1)) for c, ls in FBCT_CLS.items()}
    out = {"band": BAND, "misr_classes_hbin": MISR_CLS, "fbct_classes_hPa": FBCT_CLS, "units": "% cloud fraction per decade",
           "n_misr_months": int(m.time.size)}
    for pname, (a, b) in PERIODS.items():
        r = {"misr": {k: trend(v, a, b) for k, v in misr.items()}, "fbct": {k: trend(v, a, b) for k, v in fb.items()}}
        mi, fbt = r["misr"], r["fbct"]
        fb_shift = fbt["mid"]["slope"] < 0 and fbt["mid"]["excludes0"] and fbt["low"]["slope"] > 0 and fbt["low"]["excludes0"]
        misr_shift = mi["mid"]["slope"] < 0 and mi["mid"]["excludes0"] and mi["low"]["slope"] > 0 and mi["low"]["excludes0"]
        misr_none = (not (mi["mid"]["slope"] < 0 and mi["mid"]["excludes0"])) and (not (mi["low"]["slope"] > 0 and mi["low"]["excludes0"]))
        if misr_shift:
            v = "shift confirmed by MISR"
        elif fb_shift and misr_none:
            v = "shift is a MODIS artefact"
        else:
            v = "undecided"
        r["fbct_shift_significant"] = bool(fb_shift)
        r["verdict"] = v
        out[pname] = r
        print(pname, "FBCT", {k: round(x["slope"], 2) for k, x in fbt.items()}, "MISR", {k: round(x["slope"], 2) for k, x in mi.items()}, "->", v, flush=True)
    OD.mkdir(parents=True, exist_ok=True)
    (OD / "misr_cth.json").write_text(json.dumps(out, indent=1, default=float))
    runlog.write(OD / "log", {"inputs": ["data/extract/misr_cod", "data/extract/fbct42_ta_4a"]})


if __name__ == "__main__":
    main()
