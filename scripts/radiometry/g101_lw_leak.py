"""G101 (docs/analysis_plan.md, pre-registered 2026-11-27T12:31:57Z; sha256 in docs/prereg_hashes.txt): is the CERES longwave trend that
carries the observational exclusion of low climate sensitivity (G97) contaminated by the shortwave channel?
L = trend[(CERES day - night OLR) - (AIRS ascending - descending OLR)] at Aqua's local times, on common 1-degree cells.
Inputs: data/extract/syn1deg_mhour_lw (SYN1deg-MHour Ed4B observed LW/SW by GMT hour), data/extract/airs_olr (AIRS3STM v7 OLR_A/D),
EBAF Ed4.2.1 (v1), ERA5 land-sea mask.
.venv/bin/python scripts/radiometry/g101_lw_leak.py -> outputs/g101/result.json (+ run_log.json)
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats

from darkening.config import OUT, ROOT, RAW
from darkening import runlog

OD = OUT / "g101"
LSTAR = 0.08                       # W m-2 dec-1, daytime leak that admits the closest ECS < 2.5 K member (registration)
G_BAND = 0.0965                    # % dec-1, G97
WIN = ("2003-01", "2021-12"); WIN_S = ("2003-01", "2023-12")


def load_syn():
    fs = sorted((ROOT / "data" / "extract" / "syn1deg_mhour_lw").glob("syn1deg_mhour_lw_*.nc"))
    d = xr.open_mfdataset(fs, combine="by_coords")
    return d.assign_coords(time=pd.DatetimeIndex(d.time.values).to_period("M").to_timestamp())


def load_airs():
    fs = sorted((ROOT / "data" / "extract" / "airs_olr").glob("airs_olr_*.nc"))
    d = xr.open_mfdataset(fs, combine="by_coords")
    d = d.assign_coords(lon=d.lon % 360).sortby("lon").sel(lat=slice(-60, 60))
    return d.assign_coords(time=pd.DatetimeIndex(d.time.values).to_period("M").to_timestamp())


def bins(syn):
    lt = (syn.hour + 0.5 + syn.lon / 15.0) % 24
    day = (lt >= 13) & (lt < 15); night = (lt >= 1) & (lt < 3)
    lw = syn.obs_all_toa_lw
    return (lw.where(day).mean("hour"), lw.where(night).mean("hour"), syn.obs_all_toa_sw.where(day).mean("hour"))


def lsm_on(grid):
    m = xr.open_dataset(RAW / "era5_invariant" / "era5_lsm.nc").lsm.squeeze(drop=True)
    m = m.rename({"latitude": "lat", "longitude": "lon"}).sortby("lat")
    return m.sel(lat=grid.lat, lon=grid.lon, method="nearest").assign_coords(lat=grid.lat, lon=grid.lon)


def wmean(x, mask):
    w = np.cos(np.deg2rad(x.lat)) * xr.ones_like(mask, dtype=float)
    return x.where(mask).weighted(w.where(mask, 0)).mean(("lat", "lon"))


def trend_ci(y, idx, win):
    s = pd.Series(np.asarray(y, float), index=idx).loc[win[0]:win[1]]
    s = s - s.groupby(s.index.month).transform("mean")
    t = np.arange(len(s)) / 120.0; ok = np.isfinite(s.values); t, v = t[ok], s.values[ok]
    b = np.polyfit(t, v, 1); r = v - np.polyval(b, t)
    r1 = float(np.corrcoef(r[:-1], r[1:])[0, 1]); n = len(v); neff = max(n * (1 - r1) / (1 + r1), 3.0)
    se = np.sqrt(np.sum(r ** 2) / (n - 2) / np.sum((t - t.mean()) ** 2)) * np.sqrt((n - 2) / (neff - 2))
    h = float(stats.t.ppf(0.975, neff - 2) * se)
    return {"trend": float(b[0]), "ci95": [float(b[0] - h), float(b[0] + h)], "n": int(n), "lag1": r1, "n_eff": float(neff)}


def main():
    OD.mkdir(parents=True, exist_ok=True)
    syn, airs = load_syn(), load_airs()
    times = syn.time.to_index().intersection(airs.time.to_index())
    syn, airs = syn.sel(time=times), airs.sel(time=times)
    cd, cn, swd = (x.load() for x in bins(syn))              # load once: every regional mean below reuses these arrays
    assert np.allclose(airs.lat, cd.lat) and np.allclose(airs.lon, cd.lon), "AIRS and SYN grids differ"
    aA = airs.OLR_A.load().assign_coords(lat=cd.lat, lon=cd.lon); aD = airs.OLR_D.load().assign_coords(lat=cd.lat, lon=cd.lon)
    lsm = lsm_on(cd)
    common = cd.notnull() & cn.notnull() & aA.notnull() & aD.notnull()
    regions = {"ocean_60": (lsm < 0.5), "ocean_trop": (lsm < 0.5) & (abs(cd.lat) < 30),
               "ocean_extrop": (lsm < 0.5) & (abs(cd.lat) >= 30), "land_60": (lsm >= 0.5), "all_60": lsm.notnull()}
    ver = {}
    # v1: SYN observed LW over all hours and cells vs EBAF 60S-60N in 2017
    eb = xr.open_dataset(RAW / "ceres_ebaf_ed4.2.1" / "CERES_EBAF_Edition4.2.1_200003-202605.nc").toa_lw_all_mon.sel(time=slice("2017-01", "2017-12"))
    eb = eb.sel(lat=slice(-60, 60)); ebm = eb.weighted(np.cos(np.deg2rad(eb.lat))).mean(("lat", "lon")).values
    s17 = syn.obs_all_toa_lw.sel(time=slice("2017-01", "2017-12")).mean("hour").load()
    sm = s17.weighted(np.cos(np.deg2rad(s17.lat))).mean(("lat", "lon")).compute().values
    ver["v1_max_abs_diff_Wm2"] = float(np.nanmax(np.abs(sm - ebm))); ver["v1_pass"] = ver["v1_max_abs_diff_Wm2"] <= 3
    # v2
    m60 = lsm.notnull()
    sel17 = lambda x: wmean(x.sel(time=slice("2017-01", "2017-12")), m60 & common.sel(time=slice("2017-01", "2017-12"))).compute().values
    ver["v2_day_diff"] = float(np.nanmax(np.abs(sel17(aA) - sel17(cd)))); ver["v2_night_diff"] = float(np.nanmax(np.abs(sel17(aD) - sel17(cn))))
    ver["v2_pass"] = ver["v2_day_diff"] <= 10 and ver["v2_night_diff"] <= 10
    # v3: bin coverage on ocean cells
    oc = (lsm < 0.5).sum().item()
    fd = (cd.notnull() & (lsm < 0.5)).sum(("lat", "lon")).compute().values / oc
    fn = (cn.notnull() & (lsm < 0.5)).sum(("lat", "lon")).compute().values / oc
    ver["v3_frac_months_ge70pct"] = {"day": float(np.mean(fd >= 0.7)), "night": float(np.mean(fn >= 0.7))}
    ver["v3_pass"] = min(ver["v3_frac_months_ge70pct"].values()) >= 0.95
    idx = times
    ser = {}
    for r, m in regions.items():
        mm = m & common
        ser[r] = {k: wmean(x, mm).compute().values for k, x in (("cd", cd), ("cn", cn), ("aA", aA), ("aD", aD), ("swd", swd))}
    # v4: injected +0.1 W m-2 dec-1 into CERES day
    tt = np.arange(len(idx)) / 120.0
    s0 = ser["ocean_60"]; Lraw = (s0["cd"] - s0["cn"]) - (s0["aA"] - s0["aD"])
    v4 = trend_ci(Lraw + 0.1 * tt, idx, WIN)["trend"] - trend_ci(Lraw, idx, WIN)["trend"]
    ver["v4_recovered"] = v4; ver["v4_pass"] = abs(v4 - 0.1) <= 0.01
    res = {"registration": "G101", "verification": ver, "n_months": int(len(idx)), "first": str(idx[0])[:7], "last": str(idx[-1])[:7]}
    if not all(v for k, v in ver.items() if k.endswith("_pass")):
        res["stopped"] = "verification failed"; (OD / "result.json").write_text(json.dumps(res, indent=1, default=float))
        print(json.dumps(res, indent=1, default=float)); return
    out = {}
    for win_name, win in (("primary_2003_2021", WIN), ("sens_2003_2023", WIN_S)):
        o = {}
        for r, s in ser.items():
            dC, dA = s["cd"] - s["cn"], s["aA"] - s["aD"]
            L = trend_ci(dC - dA, idx, win)
            rday = float(pd.Series(s["swd"], index=idx).loc[win[0]:win[1]].mean())
            o[r] = {"L": L, "dCERES": trend_ci(dC, idx, win), "dAIRS": trend_ci(dA, idx, win),
                    "ceres_24h_minus_olr": trend_ci(-(s["cd"] + s["cn"]) / 2, idx, win),
                    "airs_24h_minus_olr": trend_ci(-(s["aA"] + s["aD"]) / 2, idx, win),
                    "ceres_minus_airs_24h_minus_olr": trend_ci(-(s["cd"] + s["cn"]) / 2 + (s["aA"] + s["aD"]) / 2, idx, win),
                    "Rbar_day_reflected_sw": rday,
                    "g_L_pct_per_dec": {"value": 100 * L["trend"] / rday, "ci95": [100 * x / rday for x in L["ci95"]]}}
        out[win_name] = o
    p = out["primary_2003_2021"]["ocean_60"]
    lo, hi = p["L"]["ci95"]
    dec = ("LW half robust to SW-channel leakage" if hi < LSTAR else
           "Leak large enough to admit ECS < 2.5 K" if lo > LSTAR else "not resolved")
    gl = p["g_L_pct_per_dec"]["ci95"]
    res.update({"results": out, "decision": dec, "Lstar": LSTAR,
                "g_band_inside_g_L_interval": bool(gl[0] <= G_BAND <= gl[1]),
                "g_band_excluded_by_g_L_upper": bool(gl[1] < G_BAND)})
    (OD / "result.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({"verification": ver, "decision": dec, "primary": p, "g_band_inside": res["g_band_inside_g_L_interval"]}, indent=1, default=float))
    runlog.write(OD, {"inputs": ["SYN1deg-MHour Ed4B obs LW/SW", "AIRS3STM v7 OLR_A/D", "EBAF Ed4.2.1", "ERA5 LSM"]}, {})


if __name__ == "__main__":
    main()
