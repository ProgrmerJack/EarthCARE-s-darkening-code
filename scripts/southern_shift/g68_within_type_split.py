"""G68 (docs/analysis_plan.md, pre-registered 2026-11-18T20:02:10Z): split of the 40-60 S within-cloud-type low-cloud darkening into
cloud reflectance, clear-sky change seen through cloud, sea-ice cells and water vapour above cloud.

.venv/bin/python scripts/southern_shift/g68_within_type_split.py -> outputs/g68/result.json (verification inside).
Inputs: outputs/g62/maps.nc (R, T, Tstar), data/extract/fbct42_ta_4a (low amount, insolation), data/raw/oisst_icec, data/extract/m2tmnxslv
(TQV), outputs/p1d/rt_sensitivities.json, outputs/g59/result.json (v1 reference).
"""
import glob, json, sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g35_independent_step as g35  # noqa: E402
import g59_zelinka_target as g59  # noqa: E402
from darkening.config import ROOT, OUT, RAW  # noqa: E402
from darkening.stats import zone_weights, linear_trend  # noqa: E402
from darkening import runlog  # noqa: E402

OD = OUT / "g68"
END = "2022-03"


def main():
    OD.mkdir(parents=True, exist_ok=True)
    mp = xr.open_dataset(OUT / "g62" / "maps.nc")
    sel = mp.time <= np.datetime64(f"{END}-01"); times = pd.DatetimeIndex(mp.time.sel(time=sel).values)
    oc = g59.ocean1()
    band = ((g59.LAT1 >= -60) & (g59.LAT1 <= -40))[:, None] & np.ones((1, 360), bool)
    # sea ice: OISST max monthly concentration 2003-2022 > 15 % on the 1-degree grid
    ice = xr.open_dataset(RAW / "oisst_icec" / "icec.mon.mean.nc").icec.sel(time=slice("2003-01", "2022-12"), lat=slice(-60, 60))
    imax = ice.max("time").coarsen(lat=4, lon=4, boundary="trim").max().fillna(0)
    imax = imax.assign_coords(lat=np.round(imax.lat.values, 1), lon=np.round(imax.lon.values, 1))
    icefree = (imax.interp(lat=g59.LAT1, lon=g59.LON1, method="nearest").values <= 0.15)   # OISST icec is a 0-1 fraction (as g24.ice_ever5)
    masks = {"all_ocean": oc & band, "ice_free": oc & band & icefree}
    w = zone_weights(xr.DataArray(g59.LAT1, dims="lat")).values[:, None] * np.ones((1, 360))
    def bm(x, m):
        ww = np.where(m, w, 0)[None]; ok = np.isfinite(x)
        return np.where(ok, x * ww, 0).sum((1, 2)) / np.where(ok, ww, 0).sum((1, 2))
    X = {k: mp[k].sel(time=sel).values.astype(np.float64) for k in ("R", "T", "Tstar")}
    res = {"masks_cells": {k: int(m.sum()) for k, m in masks.items()}, "series": {}}
    def stats(s):
        a = g59.anom(s, times)
        tr = linear_trend(a); b = np.array([(t >= pd.Timestamp("2011-01-01")) & (t <= pd.Timestamp("2014-12-01")) for t in times])
        af = np.array([(t >= pd.Timestamp("2017-01-01")) & (t <= pd.Timestamp("2019-12-01")) for t in times]); st = g35.step(a[b], a[af])
        return {"trend": float(tr["slope"]), "trend_ci95": float(tr["ci95"]), "step": st["step"], "step_ci95": st["ci95"]}, a
    for mk, m in masks.items():
        R, T, Ts = (bm(X[k], m) for k in ("R", "T", "Tstar"))
        out = {}
        for name, s in (("V", T - R), ("Vstar", Ts - R), ("Vclr", T - Ts)):
            out[name], _ = stats(s)
        res["series"][mk] = out
        res.setdefault("v2_split_exact_max", 0.0)
        res["v2_split_exact_max"] = max(res["v2_split_exact_max"], float(np.nanmax(np.abs((T - R) - ((Ts - R) + (T - Ts))))))
    # low-cloud amount x insolation (2003-2014 mean) on the ice-free cells
    LS = []
    for t in times[times.year <= 2014]:
        f, sw, clr, al, ins = g59.read_month(t)
        low = f[:, g59.LOW].sum((0, 1))
        LS.append(float(bm((low * ins)[None], masks["ice_free"])[0]))
    ls = float(np.mean(LS))
    # MERRA-2 TQV on the ice-free cells
    q = []
    for t in times:
        p = ROOT / "data" / "extract" / "m2tmnxslv" / f"m2tmnxslv_{t.year}{t.month:02d}.nc"
        with xr.open_dataset(p) as d:
            v = d.TQV.isel(time=0) if "time" in d.TQV.dims else d.TQV
            vi = v.interp(lat=g59.LAT1, lon=g59.LON1).values   # m2tmnxslv longitudes run 0-359.375 (review fix 2026-11-18)
        q.append(float(bm(vi[None], masks["ice_free"])[0]))
    q = np.array(q)
    qs, _ = stats(np.log(q))                          # trend/step of ln TQV (per decade / per window)
    rt = json.loads((OUT / "p1d" / "rt_sensitivities.json").read_text())["grid"]
    dR = {tau: float(np.mean([g["dR_dWV7pct_frac"] for g in rt if g["profile"] == "manabe" and g["tau"] == tau])) for tau in (5, 10)}
    vap = {tau: {"trend": -dR[tau] * ls * qs["trend"] / 0.0677, "step": -dR[tau] * ls * qs["step"] / 0.0677} for tau in (5, 10)}
    vs = res["series"]["ice_free"]["Vstar"]
    rem = {"trend_low": vs["trend"] - vap[10]["trend"], "trend_high": vs["trend"] - vap[5]["trend"], "trend_ci95": vs["trend_ci95"],
           "step_low": vs["step"] - vap[10]["step"], "step_high": vs["step"] - vap[5]["step"], "step_ci95": vs["step_ci95"]}
    lo = rem["trend_low"] - rem["trend_ci95"]; hi = rem["trend_low"] + rem["trend_ci95"]
    res.update(low_amount_x_insolation_W_m2=ls, tqv_mean_2003_2014=float(np.mean(q[times.year <= 2014])), dlnTQV=qs, dR_frac=dR, vapour_term=vap,
               cloud_remainder=rem,
               decision=("a decrease of cloud reflectance at 40-60 S is present" if lo > 0 else "absent" if hi < 0 else "not demonstrated"))
    g59r = json.loads((OUT / "g59" / "result.json").read_text())["part_A"]["primary_no_normalisation"]["40-60S"]["trends"]["V_low"]["slope"]
    res["v1_V_low_all_ocean_vs_g59"] = {"here": res["series"]["all_ocean"]["V"]["trend"], "g59": g59r,
                                        "pass": bool(abs(res["series"]["all_ocean"]["V"]["trend"] - g59r) <= 0.05)}
    res["v3_tqv_pass"] = bool(8 <= res["tqv_mean_2003_2014"] <= 20)
    (OD / "result.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: v for k, v in res.items() if k != "series"}, indent=1, default=float))
    for mk, o in res["series"].items():
        print(mk, {k: (round(v["trend"], 3), round(v["trend_ci95"], 3), round(v["step"], 3), round(v["step_ci95"], 3)) for k, v in o.items()})
    runlog.write(OD, {"inputs": ["outputs/g62/maps.nc", "data/extract/fbct42_ta_4a", "data/raw/oisst_icec", "data/extract/m2tmnxslv"]}, {"stage": "run"})


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    main()
