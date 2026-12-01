"""G19: is the mid-latitude all-cloud SW CRE trend a cloud darkening or a clear-sky brightening?
(pre-registered in docs/analysis_plan.md, 2026-11-10 05:10 UTC; sha256 in docs/prereg_hashes.txt)

d(CRE)/dt = d(clr)/dt - d(all)/dt for band means of reflected TOA SW, Jul 2003-Jun 2024, CERES FBCT (G13 merge) and
EBAF Ed4.2.1, raw and S-bar/S-normalised (as G13). Bands 40-60 S, 40-60 N, 20 S-20 N.
Output: outputs/g19/clearsky_split.json
"""
import json, sys
from pathlib import Path

import numpy as np
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
from g5_ccf_ensemble import month_index, TT0, TT1
from g10_sh_cloudtypes import merged
from darkening.config import RAW, OUT
from darkening.stats import zone_weights, linear_trend, deseasonalize
from darkening import runlog

OD = OUT / "g19"
BANDS = {"40-60S": (-60, -40), "40-60N": (40, 60), "20S-20N": (-20, 20)}


def band_mean(x, b):
    x = x.sel(lat=slice(*b))
    w = zone_weights(x.lat).broadcast_like(x.isel(time=0, drop=True))
    ok = x.notnull()
    return ((x * w).where(ok).sum(("lat", "lon")) / w.where(ok).sum(("lat", "lon"))).compute()


def trend(s):
    s = month_index(s).sel(time=slice(TT0, TT1))
    t = linear_trend(deseasonalize(s).values)
    return {"slope": float(t["slope"]), "ci95": float(t["ci95"])}


def split(fields, ins):
    out = {}
    for norm in ("raw", "normalised"):
        f = fields
        if norm == "normalised":
            fac = ins.sel(time=slice(TT0, TT1)).mean("time") / ins.where(ins > 0)
            f = {k: v * fac for k, v in fields.items()}
        out[norm] = {}
        for bn, b in BANDS.items():
            clr, al = trend(band_mean(f["clr"], b)), trend(band_mean(f["all"], b))
            cre = trend(band_mean(f["clr"] - f["all"], b))
            r = {"cre_trend": cre, "clear_sky_term": clr, "all_sky_term": {"slope": -al["slope"], "ci95": al["ci95"]},
                 "clear_sky_share": clr["slope"] / cre["slope"]}
            if bn != "20S-20N":
                sh = r["clear_sky_share"]; a = r["all_sky_term"]
                r["verdict"] = ("cloud darkening" if sh < 0.2 and a["slope"] - a["ci95"] > 0
                                else "mostly clear-sky" if sh >= 0.5 else "partial")
            out[norm][bn] = r
            print(norm, bn, {k: (round(v["slope"], 3) if isinstance(v, dict) else (round(v, 3) if isinstance(v, float) else v))
                             for k, v in r.items()}, flush=True)
    return out


def main():
    OD.mkdir(parents=True, exist_ok=True)
    f, ins = merged(lambda d: {"clr": d.clr_sw, "all": d.all_sw}, lat=(-60.0, 60.0))
    res = {"fbct": split({k: month_index(v) for k, v in f.items()}, month_index(ins))}
    eb = xr.open_dataset(sorted((RAW / "ceres_ebaf_ed4.2.1").glob("CERES_EBAF_Edition4.2.1_*.nc"))[0])
    eb = eb.assign_coords(lon=eb.lon % 360).sortby("lon").sortby("lat").sel(lat=slice(-60, 60))
    res["ebaf"] = split({"clr": month_index(eb.toa_sw_clr_c_mon), "all": month_index(eb.toa_sw_all_mon)}, month_index(eb.solar_mon))
    res["verdict_primary_fbct_raw"] = {b: res["fbct"]["raw"][b]["verdict"] for b in ("40-60S", "40-60N")}
    (OD / "clearsky_split.json").write_text(json.dumps(res, indent=1, default=float))
    runlog.write(OD / "log", {"inputs": ["data/extract/fbct42_ta_4a", "data/extract/fbct42_n20_1b", "data/raw/ceres_ebaf_ed4.2.1"]})


if __name__ == "__main__":
    main()
