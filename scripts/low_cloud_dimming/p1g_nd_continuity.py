"""P1-G: is the Aqua MODIS N_d decline instrumental? (pre-registered in docs/analysis_plan.md, 2026-10-29 18:55 UTC)

NASA continuity product CLDPROP_M3 v1.1 (same algorithm for Aqua MODIS and SNPP/NOAA-20 VIIRS, shared channels only).
N_d by Grosvenor 2018 eq. 11 (darkening.modis.droplet_number, as Stage 0b) for the standard (MODIS 2.1 / VIIRS 2.25 um),
3.7 um and 1.6 um retrievals; oceans 60S-60N (land fraction < 0.5), area mean, deseasonalised ln N_d.
Trends in % per decade with AR(1)-adjusted 95 % CIs; the paired test is the trend of the monthly difference
ln N_d(Aqua) - ln N_d(SNPP) over their common months (Feb 2012 - Dec 2023). For reference, the operational
MYD08/MOD08 (C6.1) series are evaluated over the same months.
Decision (pre-registered): Aqua 2.1-um drift if the Aqua - SNPP standard-retrieval difference trend < 0 with CI
excluding 0 and |difference| larger than for 3.7 um; physical/Terra-artefact if consistent with 0; else inconclusive.
Usage: python scripts/low_cloud_dimming/p1g_nd_continuity.py   Output: outputs/p1g/nd_continuity.json
"""
import json
import numpy as np
import xarray as xr

from darkening.config import ROOT, OUT
from darkening.grids import land_fraction_1deg
from darkening.modis import droplet_number
from darkening.stats import area_mean, deseasonalize, linear_trend
from darkening import runlog

T0, T1 = "2012-02", "2023-12"
RETR = {"standard": ("Cloud_Optical_Thickness_Liquid_Mean_Mean", "Cloud_Effective_Radius_Liquid_Mean_Mean"),
        "re37": ("Cloud_Optical_Thickness_37_Liquid_Mean_Mean", "Cloud_Effective_Radius_37_Liquid_Mean_Mean"),
        "re16": ("Cloud_Optical_Thickness_16_Liquid_Mean_Mean", "Cloud_Effective_Radius_16_Liquid_Mean_Mean")}
SOURCES = {"cldprop_aqua": "CLDPROP Aqua MODIS", "cldprop_snpp": "CLDPROP SNPP VIIRS", "cldprop_n20": "CLDPROP NOAA-20 VIIRS",
           "myd08_m3": "MYD08 C6.1 (Aqua, operational)", "mod08_m3": "MOD08 C6.1 (Terra, operational)"}


def series(src, retr, mask):
    files = sorted((ROOT / "data" / "extract" / src).glob(f"{src}_*.nc"))
    if not files:
        return None
    ds = xr.open_mfdataset(files, combine="by_coords")
    tau, re = RETR[retr]
    if tau not in ds or re not in ds:
        return None
    ds = ds.assign_coords(time=ds.time.dt.floor("D") - (ds.time.dt.day - 1).astype("timedelta64[D]"))   # month start
    s = np.log(area_mean(droplet_number(ds[tau], ds[re]), mask)).compute()
    return deseasonalize(s).drop_vars("month", errors="ignore")


def trend(s):
    tr = linear_trend(s.values)
    return {"pct_per_decade": 100 * tr["slope"], "ci95_halfwidth": 100 * tr["ci95"], "n_months": int(np.isfinite(s.values).sum())}


def main():
    lf = land_fraction_1deg()
    mask = (lf < 0.5) & (abs(lf.lat) <= 60)
    res = {"period": f"{T0}..{T1}", "ocean": "land fraction < 0.5, 60S-60N"}
    ser = {}
    for src, label in SOURCES.items():
        for retr in RETR:
            s = series(src, retr, mask)
            if s is None:
                continue
            ser[(src, retr)] = s
            win = s.sel(time=slice(T0, T1))
            if np.isfinite(win.values).sum() >= 24:
                res[f"{src}_{retr}"] = {"label": label, **trend(win)}
                r = res[f"{src}_{retr}"]
                print(f"{src:13s} {retr:8s} {r['pct_per_decade']:+.2f} +- {r['ci95_halfwidth']:.2f} %/dec ({r['n_months']} months)", flush=True)
    for a, b, t0, t1 in [("cldprop_aqua", "cldprop_snpp", T0, T1), ("cldprop_n20", "cldprop_snpp", "2018-05", T1),
                         ("myd08_m3", "mod08_m3", T0, T1), ("myd08_m3", "cldprop_aqua", T0, T1)]:
        for retr in RETR:
            if (a, retr) in ser and (b, retr) in ser:
                d = (ser[(a, retr)] - ser[(b, retr)]).sel(time=slice(t0, t1))      # aligned on common months
                if np.isfinite(d.values).sum() >= 24:
                    k = f"diff_{a}-{b}_{retr}"; res[k] = {"period": f"{t0}..{t1}", **trend(d)}
                    print(f"{k:40s} {res[k]['pct_per_decade']:+.2f} +- {res[k]['ci95_halfwidth']:.2f} %/dec", flush=True)
    s, s37 = res.get("diff_cldprop_aqua-cldprop_snpp_standard"), res.get("diff_cldprop_aqua-cldprop_snpp_re37")
    if s and s37:
        sig = s["pct_per_decade"] + s["ci95_halfwidth"] < 0
        res["decision"] = ("Aqua 2.1-um drift" if sig and abs(s["pct_per_decade"]) > abs(s37["pct_per_decade"]) else
                           "physical or Terra artefact" if abs(s["pct_per_decade"]) <= s["ci95_halfwidth"] else "inconclusive")
        print("decision:", res["decision"])
    out = OUT / "p1g"; out.mkdir(parents=True, exist_ok=True)
    (out / "nd_continuity.json").write_text(json.dumps(res, indent=1))
    runlog.write(out / "log", {k: f"data/extract/{k}" for k in SOURCES})


def g47():
    """POST-HOC (2026-11-24, G47 interval rule): the P1-G trends and paired differences with the residual lag-1 floored at 0 and the
    half-width x1.5, as in G81/G87. The registered outputs/p1g/nd_continuity.json is not changed."""
    import sys
    sys.path[:0] = [str(_d) for _d in sorted((ROOT / "scripts").iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
    from g87_nd_regimes import tr_floor
    lf = land_fraction_1deg(); mask = (lf < 0.5) & (abs(lf.lat) <= 60)
    res = {"period": f"{T0}..{T1}", "rule": "AR(1) n_eff with lag-1 floored at 0, half-width x1.5 (g87_nd_regimes.tr_floor)"}
    ser = {}
    for src in ("cldprop_aqua", "cldprop_snpp", "myd08_m3"):
        for retr in ("standard", "re37"):
            s = series(src, retr, mask)
            if s is not None:
                ser[(src, retr)] = s
                t = tr_floor(s.sel(time=slice(T0, T1)).values); res[f"{src}_{retr}"] = {"pct_per_decade": 100 * t["slope"], "ci95_halfwidth": 100 * t["ci95"], "r1": t["r1"]}
    for retr in ("standard", "re37"):
        d = (ser[("cldprop_aqua", retr)] - ser[("cldprop_snpp", retr)]).sel(time=slice(T0, T1))
        t = tr_floor(d.values); res[f"diff_cldprop_aqua-cldprop_snpp_{retr}"] = {"pct_per_decade": 100 * t["slope"], "ci95_halfwidth": 100 * t["ci95"], "r1": t["r1"]}
    out = OUT / "p1g"; (out / "nd_continuity_g47.json").write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        if isinstance(v, dict):
            print(f"{k:40s} {v['pct_per_decade']:+.2f} +- {v['ci95_halfwidth']:.2f}  (r1 {v['r1']:.2f})")


if __name__ == "__main__":
    import sys as _sys
    g47() if "--g47" in _sys.argv else main()
