"""P1-C: full SW budget of the 2003-2022 darkening by process (pre-registered in docs/analysis_plan.md).

All-sky reflected SW per cell: R_all = (1 - F) R_clr + sum_b f_b R_b, F = sum_b f_b (42 FBCT cloud types).
Exact anomaly split (overbar = calendar-month climatology):
  dR_all = (1 - F_clim) dR_clr                    clear-sky term
         + sum_b df_b (R_b,clim - R_clr,clim)     amount term (per cloud-top group)
         + sum_b f_b,clim dR_b                    brightness term (per group), split into in-bin tau part + remainder
         + residual                               cross terms / gaps
Terms are converted to albedo (divided by the FBCT insolation of that cell-month) and then to W m-2 with the
EBAF mean insolation of the domain, as in P1-A T2, so the budget is comparable with the EBAF trend.
Signs: positive = more absorbed SW (darkening). Groups by cloud-top pressure: low > 680 hPa, mid 680-440, high < 440.
Period Jul 2003 - Apr 2022, 60S-60N, global-scaled. Output: outputs/p1c/sw_budget.json
"""
import json, sys
import numpy as np
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(__import__("pathlib").Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
from stage0c_diag_decomposition import clim, anom, at, dR_dtau
from darkening.config import ROOT, RAW, OUT
from darkening.stats import area_mean, deseasonalize, linear_trend, zone_weights
from darkening import runlog

T0, T1 = "2003-07", "2022-04"
GROUPS = {"low": [0, 1], "mid": [2, 3], "high": [4, 5, 6]}


def budget(ds):
    f = (ds.amount / 100).fillna(0)
    R0 = ds.sw
    R = xr.where(R0.isnull() & (f > 0), at(clim(R0), ds), R0)        # same fill rule as decompose()
    clr = ds.clr_sw
    F = f.sum(("od_bin", "press_layer"))
    Rall = (1 - F) * clr + (f * R.fillna(0)).sum(("od_bin", "press_layer"))
    fc, Rc, clrc, Fc, tc = at(clim(f), ds), at(clim(R), ds), at(clim(clr), ds), at(clim(F), ds), at(clim(ds.od), ds)
    slope = at(dR_dtau(clim(R), clim(ds.od)), ds)
    terms = {"total": -anom(Rall), "clear_sky": -(1 - Fc) * anom(clr)}
    for g, idx in GROUPS.items():
        sel = dict(press_layer=ds.press_layer[idx])
        terms[f"amount_{g}"] = -(anom(f).sel(**sel) * (Rc - clrc).sel(**sel).fillna(0)).sum(("od_bin", "press_layer"))
        terms[f"brightness_{g}"] = -(fc.sel(**sel) * (R - Rc).sel(**sel).fillna(0)).sum(("od_bin", "press_layer"))
        terms[f"brightness_tau_{g}"] = -(fc.sel(**sel) * (slope * (ds.od - tc)).sel(**sel).fillna(0)).sum(("od_bin", "press_layer"))
    parts = ["clear_sky"] + [f"{k}_{g}" for g in GROUPS for k in ("amount", "brightness")]
    terms["residual"] = terms["total"] - sum(terms[p] for p in parts)
    valid = clr.notnull() & ds.insol.notnull() & (ds.insol > 0)
    return {k: (v / ds.insol).where(valid) for k, v in terms.items()}


def main(dataset="fbct42_ta_4a", t0=T0, t1=T1, tag="ta_2003-07_2022-04"):
    fb = xr.open_mfdataset(sorted((ROOT / "data" / "extract" / dataset).glob("*.nc")), combine="by_coords").sel(time=slice(t0, t1))
    w = zone_weights(fb.lat); frac = float(w.where(abs(fb.lat) <= 60).sum() / w.sum())
    fb = fb.sel(lat=slice(-60, 60))                                      # memory: only the analysis domain
    eb = xr.open_dataset(RAW / "ceres_ebaf_ed4.2.1" / "CERES_EBAF_Edition4.2.1_200003-202605.nc").sel(time=slice(t0, t1))
    lat60 = (abs(fb.lat) <= 60).broadcast_like(fb.clr_sw.isel(time=0, drop=True))
    S = float(area_mean(eb.solar_mon.where(abs(eb.lat) <= 60)).mean())
    terms = budget(fb)
    res = {"ebaf_mean_insolation_60S60N": S, "area_fraction": frac}
    for k, v in terms.items():
        s = (area_mean(v.where(lat60), lat60) * S * frac).compute()
        tr = linear_trend(deseasonalize(s).values)
        res[k] = {"slope": tr["slope"], "ci95": tr["ci95"]}
        print(f"{k:22s} {tr['slope']:+.3f} +- {tr['ci95']:.3f} W m-2/dec", flush=True)
    a_eb = (eb.toa_sw_all_mon / eb.solar_mon)
    s = (-area_mean(a_eb.where(abs(eb.lat) <= 60)) * S * frac).compute()
    tr = linear_trend(deseasonalize(s).values)
    res["ebaf_absorbed_sw_check"] = {"slope": tr["slope"], "ci95": tr["ci95"]}
    print(f"EBAF absorbed-SW trend (same units)  {tr['slope']:+.3f} +- {tr['ci95']:.3f}")
    out = OUT / "p1c"; out.mkdir(parents=True, exist_ok=True)
    name = "sw_budget.json" if tag == "ta_2003-07_2022-04" else f"sw_budget_{tag}.json"
    (out / name).write_text(json.dumps(res, indent=1, default=float))
    runlog.write(out / f"log_{tag}", {"fbct": f"data/extract/{dataset}", "ebaf": "data/raw/ceres_ebaf_ed4.2.1", "period": [t0, t1]})


if __name__ == "__main__":
    # robustness runs (post-hoc, labelled): independent NOAA-20 system and the common window
    if "--n20" in sys.argv:
        main("fbct42_n20_1b", "2018-05", "2024-07", "n20_2018-05_2024-07")
        main("fbct42_ta_4a", "2018-05", "2022-04", "ta_2018-05_2022-04")
        main("fbct42_n20_1b", "2018-05", "2022-04", "n20_2018-05_2022-04")
    else:
        main()
