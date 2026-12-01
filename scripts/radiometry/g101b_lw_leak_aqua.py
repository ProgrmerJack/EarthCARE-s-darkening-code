"""G101b (docs/analysis_plan.md, pre-registered 2026-11-27T16:15:37Z, v1 corrected the same day before analysis; sha256 in
docs/prereg_hashes.txt): is the CERES Aqua longwave trend contaminated by the shortwave channel, using CERES measurements only?
L = trend[(CERES Aqua sunlit-pass LW - night-pass LW) - (AIRS OLR_A - OLR_D)] on matched cells and days (1, 8, 15, 22 of each month).
Inputs: data/extract/ssf1deg_hour_aqua_lw (SSF1deg-Hour Aqua Ed4A, reduced per cell-day by darkening.ssf1deg_hour.extract_lw),
data/extract/airs_olr_daily (AIRS3STD v7), ERA5 land-sea mask.
.venv/bin/python scripts/radiometry/g101b_lw_leak_aqua.py -> outputs/g101b/result.json (+ run_log.json)
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
from g101_lw_leak import lsm_on, wmean, LSTAR, G_BAND  # noqa: E402
from darkening.config import OUT, ROOT  # noqa: E402
from darkening import runlog  # noqa: E402

OD = OUT / "g101b"
WIN = ("2003-01", "2021-12")


def load():
    fs = sorted((ROOT / "data" / "extract" / "ssf1deg_hour_aqua_lw").rglob("*.nc"))
    c = xr.open_mfdataset(fs, combine="by_coords").load()
    a = xr.open_mfdataset(sorted((ROOT / "data" / "extract" / "airs_olr_daily").glob("*.nc")), combine="by_coords")
    a = a.assign_coords(lon=a.lon % 360).sortby("lon").sel(lat=slice(-60, 60))[["OLR_A", "OLR_D"]].load()
    days = c.time.to_index().intersection(a.time.to_index())
    c, a = c.sel(time=days), a.sel(time=days)
    assert np.allclose(a.lat, c.lat) and np.allclose(a.lon, c.lon)
    a = a.assign_coords(lat=c.lat, lon=c.lon)
    return c, a, days


def trend_ci(y, idx, win):
    """OLS on real time (decimal years -> per decade) of deseasonalised monthly anomalies; AR(1)-adjusted 95 % interval."""
    s = pd.Series(np.asarray(y, float), index=idx).loc[win[0]:win[1]].dropna()
    s = s - s.groupby(s.index.month).transform("mean")
    t = (s.index.year + (s.index.month - 0.5) / 12).values / 10.0; v = s.values
    b = np.polyfit(t, v, 1); r = v - np.polyval(b, t)
    r1 = float(np.corrcoef(r[:-1], r[1:])[0, 1]); n = len(v); neff = max(n * (1 - r1) / (1 + r1), 3.0)
    se = np.sqrt(np.sum(r ** 2) / (n - 2) / np.sum((t - t.mean()) ** 2)) * np.sqrt((n - 2) / (neff - 2))
    h = float(stats.t.ppf(0.975, neff - 2) * se)
    return {"trend": float(b[0]), "ci95": [float(b[0] - h), float(b[0] + h)], "n": int(n), "lag1": r1, "n_eff": float(neff)}


def step_scan(y, idx, win):
    s = pd.Series(np.asarray(y, float), index=idx).loc[win[0]:win[1]].dropna()
    s = s - s.groupby(s.index.month).transform("mean")
    t = np.arange(len(s)); best = None
    for k in range(24, len(s) - 24):
        X = np.column_stack([np.ones(len(s)), t, (t >= k).astype(float)]); b, *_ = np.linalg.lstsq(X, s.values, rcond=None)
        rss = float(np.sum((s.values - X @ b) ** 2))
        if best is None or rss < best[0]:
            best = (rss, str(s.index[k])[:7], float(b[2]))
    return {"best_month": best[1], "step": best[2]}


def main():
    OD.mkdir(parents=True, exist_ok=True)
    c, a, days = load()
    lsm = lsm_on(c.lw_day.isel(time=0))
    common = c.lw_day.notnull() & c.lw_night.notnull() & a.OLR_A.notnull() & a.OLR_D.notnull()
    regions = {"ocean_60": lsm < 0.5, "ocean_trop": (lsm < 0.5) & (abs(c.lat) < 30), "ocean_extrop": (lsm < 0.5) & (abs(c.lat) >= 30),
               "land_60": lsm >= 0.5, "all_60": lsm.notnull()}
    ver = {"v1": "enforced at extraction (darkening.ssf1deg_hour.extract_lw raises on LW without SZA or outside 50-450 W m-2, as corrected twice before analysis)"}
    oc = int((lsm < 0.5).sum())
    frac = ((common & (lsm < 0.5)).sum(("lat", "lon")) / oc).values
    ver["v2_frac_days_ge50pct"] = float(np.mean(frac >= 0.5)); ver["v2_pass"] = ver["v2_frac_days_ge50pct"] >= 0.95
    y17 = slice("2017-01-01", "2017-12-31"); m17 = common.sel(time=y17) & lsm.notnull()
    dd = lambda x: float(wmean(x.sel(time=y17), m17).mean())
    ver["v3_day_diff"] = abs(dd(c.lw_day) - dd(a.OLR_A)); ver["v3_night_diff"] = abs(dd(c.lw_night) - dd(a.OLR_D))
    ver["v3_pass"] = ver["v3_day_diff"] <= 10 and ver["v3_night_diff"] <= 10
    # daily regional means -> monthly means over the sampled days
    months = pd.DatetimeIndex(days).to_period("M").to_timestamp()
    ser = {}
    for r, m in regions.items():
        mm = m & common
        d = {k: pd.Series(wmean(x, mm).values, index=months).groupby(level=0).mean() for k, x in
             (("cd", c.lw_day), ("cn", c.lw_night), ("aA", a.OLR_A), ("aD", a.OLR_D), ("swd", c.sw_day))}
        ser[r] = pd.DataFrame(d)
    idx = ser["ocean_60"].index
    s0 = ser["ocean_60"]; L0 = (s0.cd - s0.cn) - (s0.aA - s0.aD)
    tdec = (idx.year + (idx.month - 0.5) / 12).values / 10.0
    v4 = trend_ci(L0 + 0.1 * (tdec - tdec[0]), idx, WIN)["trend"] - trend_ci(L0, idx, WIN)["trend"]
    ver["v4_recovered"] = v4; ver["v4_pass"] = abs(v4 - 0.1) <= 0.01
    res = {"registration": "G101b", "verification": ver, "n_days": int(len(days)), "n_months": int(len(idx)),
           "first": str(idx[0])[:7], "last": str(idx[-1])[:7]}
    if not all(v for k, v in ver.items() if k.endswith("_pass")):
        res["stopped"] = "verification failed"; (OD / "result.json").write_text(json.dumps(res, indent=1, default=float))
        print(json.dumps(res, indent=1, default=float)); return
    out = {}
    for r, s in ser.items():
        dC, dA = s.cd - s.cn, s.aA - s.aD
        L = trend_ci(dC - dA, idx, WIN); rday = float(s.swd.loc[WIN[0]:WIN[1]].mean())
        out[r] = {"L": L, "dCERES": trend_ci(dC, idx, WIN), "dAIRS": trend_ci(dA, idx, WIN),
                  "ceres_minus_airs_daynight_mean_minus_olr": trend_ci(-(s.cd + s.cn) / 2 + (s.aA + s.aD) / 2, idx, WIN),
                  "Rbar_day_reflected_sw": rday, "g_L_pct_per_dec": {"value": 100 * L["trend"] / rday, "ci95": [100 * x / rday for x in L["ci95"]]},
                  "L_step_scan_descriptive": step_scan(dC - dA, idx, WIN)}
    p = out["ocean_60"]; lo, hi = p["L"]["ci95"]
    dec = ("LW half robust to SW-channel leakage" if hi < LSTAR else "Leak large enough to admit ECS < 2.5 K" if lo > LSTAR else "not resolved")
    gl = p["g_L_pct_per_dec"]["ci95"]
    res.update({"results": out, "decision": dec, "Lstar": LSTAR, "g_band_inside_g_L_interval": bool(gl[0] <= G_BAND <= gl[1])})
    (OD / "result.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({"verification": ver, "decision": dec, "n_days": len(days)}, indent=1, default=float))
    for r, v in out.items():
        f = lambda k: f"{v[k]['trend']:+.3f} [{v[k]['ci95'][0]:+.3f},{v[k]['ci95'][1]:+.3f}]"
        print(f"{r:13s} L {f('L')} dC {f('dCERES')} dA {f('dAIRS')} C-A {f('ceres_minus_airs_daynight_mean_minus_olr')} step {v['L_step_scan_descriptive']}")
    runlog.write(OD, {"inputs": ["SSF1deg-Hour Aqua Ed4A LW day/night", "AIRS3STD v7 OLR_A/D", "ERA5 LSM"]}, {"days": "1,8,15,22"})


if __name__ == "__main__":
    main()
