"""G101c (docs/analysis_plan.md, pre-registered 2026-11-27T17:30:19Z; sha256 in docs/prereg_hashes.txt): is G101b's CERES-AIRS
day-night LW discrepancy in CERES or in AIRS, judged against CERES's own window channel (no TOT - SW, no AIRS)?
R = dLW - b * dWN with d = sunlit - night (CERES Aqua SSF1deg-Hour), b = night-time LW-on-WN slope per region (2003-2007); L_WN = trend(R).
.venv/bin/python scripts/radiometry/g101c_lw_wn.py -> outputs/g101c/result.json (+ run_log.json)
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
from g101_lw_leak import lsm_on, wmean  # noqa: E402
from g101b_lw_leak_aqua import trend_ci, WIN  # noqa: E402
from darkening.config import OUT, ROOT  # noqa: E402
from darkening import runlog  # noqa: E402

OD = OUT / "g101c"
CUT = 0.18            # half of G101b's extratropical L (registration)
BASE = ("2003-01-01", "2007-12-31")


def slope(lw, wn, mask, t0, t1):
    """Least-squares slope (and R^2) of LW on WN across cell-days in mask, t0..t1."""
    x = wn.sel(time=slice(t0, t1)).where(mask).values.ravel(); y = lw.sel(time=slice(t0, t1)).where(mask).values.ravel()
    ok = np.isfinite(x) & np.isfinite(y); x, y = x[ok].astype(np.float64), y[ok].astype(np.float64)   # float32 biased polyfit (review)
    b, a = np.polyfit(x, y, 1); r2 = float(np.corrcoef(x, y)[0, 1] ** 2)
    return float(b), r2


def main():
    OD.mkdir(parents=True, exist_ok=True)
    # the 4-day sample (days 1, 8, 15, 22), moved aside when the G101e every-day set was restored into ssf1deg_hour_aqua_lwwn
    fs = sorted((ROOT / "data" / "extract" / "ssf1deg_hour_aqua_lwwn_4day").rglob("*.nc"))
    c = xr.open_mfdataset(fs, combine="by_coords").load()
    days = c.time.to_index(); months = pd.DatetimeIndex(days).to_period("M").to_timestamp()
    lsm = lsm_on(c.lw_day.isel(time=0))
    regions = {"ocean_60": lsm < 0.5, "ocean_trop": (lsm < 0.5) & (abs(c.lat) < 30), "ocean_extrop": (lsm < 0.5) & (abs(c.lat) >= 30),
               "land_60": lsm >= 0.5, "all_60": lsm.notnull()}
    common = c.lw_day.notnull() & c.lw_night.notnull() & c.wnr_day.notnull() & c.wnr_night.notnull()
    ver = {"v1": "enforced at extraction (darkening.ssf1deg_hour.extract_lw_wn: both-present rule, LW 50-450, WN > 0, SZA present)"}
    oc = int((lsm < 0.5).sum())
    frac = ((common & (lsm < 0.5)).sum(("lat", "lon")) / oc).values
    ver["v2_frac_days_ge50pct"] = float(np.mean(frac >= 0.5)); ver["v2_pass"] = ver["v2_frac_days_ge50pct"] >= 0.95
    out, bs = {}, {}
    for wn_name in ("wnr", "wnf"):
        for r, m in regions.items():
            mm = m & common
            b_n, r2_n = slope(c.lw_night, c[f"{wn_name}_night"], mm, *BASE)
            b_d, r2_d = slope(c.lw_day, c[f"{wn_name}_day"], mm, *BASE)
            b_late, _ = slope(c.lw_night, c[f"{wn_name}_night"], mm, "2017-01-01", "2021-12-31")
            bs[(wn_name, r)] = {"b_night": b_n, "r2_night": r2_n, "b_day": b_d, "r2_day": r2_d, "b_night_2017_2021": b_late,
                                "day_night_b_rel_diff": abs(b_d - b_n) / abs(b_n)}
            ser = {k: pd.Series(wmean(x, mm).values, index=months).groupby(level=0).mean()
                   for k, x in (("ld", c.lw_day), ("ln", c.lw_night), ("wd", c[f"{wn_name}_day"]), ("wn", c[f"{wn_name}_night"]))}
            dLW, dWN = ser["ld"] - ser["ln"], ser["wd"] - ser["wn"]
            idx = dLW.index
            o = {"b": bs[(wn_name, r)], "dLW": trend_ci(dLW, idx, WIN), "dWN": trend_ci(dWN, idx, WIN)}
            for lab, b in (("night_b", b_n), ("day_b", b_d), ("late_b", b_late)):
                o[f"L_WN_{lab}"] = trend_ci(dLW - b * dWN, idx, WIN)
            if wn_name == "wnr" and r == "ocean_60":
                tdec = (idx.year + (idx.month - 0.5) / 12).values / 10.0
                inj = trend_ci(dLW + 0.1 * (tdec - tdec[0]) - b_n * dWN, idx, WIN)["trend"] - o["L_WN_night_b"]["trend"]
                ver["v4_recovered"] = inj; ver["v4_pass"] = abs(inj - 0.1) <= 0.01
            out[f"{wn_name}:{r}"] = o
    ver["v3_b_positive_r2_ge_0p8"] = {f"{k[0]}:{k[1]}": (v["b_night"] > 0 and v["r2_night"] >= 0.8) for k, v in bs.items()}
    ver["v3_pass"] = all(v for k, v in ver["v3_b_positive_r2_ge_0p8"].items() if k.startswith("wnr"))
    res = {"registration": "G101c", "verification": ver, "n_days": int(len(days))}
    if not all(v for k, v in ver.items() if k.endswith("_pass")):
        res["stopped"] = "verification failed"; res["results"] = out
        (OD / "result.json").write_text(json.dumps(res, indent=1, default=float)); print(json.dumps(res, indent=1, default=float)); return
    p = out["wnr:ocean_extrop"]; lo, hi = p["L_WN_night_b"]["ci95"]
    dec = ("CERES-side" if lo > 0 and lo >= CUT else "AIRS-side" if lo <= 0 <= hi and hi < CUT else "not resolved")
    trop = out["wnr:ocean_trop"]["L_WN_night_b"]
    falsifiers = {"tropical_L_WN_far_from_0": bool(abs(trop["trend"]) > 0.1 and (trop["ci95"][0] > 0 or trop["ci95"][1] < 0)),
                  "b_day_night_differ_gt_30pct_extrop": bool(p["b"]["day_night_b_rel_diff"] > 0.3)}
    if any(falsifiers.values()):
        dec = f"reported, not decided ({', '.join(k for k, v in falsifiers.items() if v)}); rule would give: {dec}"
    # registered: ocean 60S-60N against G101b's L* rule, with the review's SW-proportional scaling (24-h/13:30 reflected SW)
    g101b = json.loads((OUT / "g101b" / "result.json").read_text())
    rday = g101b["results"]["ocean_60"]["Rbar_day_reflected_sw"]; o60 = out["wnr:ocean_60"]["L_WN_night_b"]
    s24 = 92.8 / rday                                        # EBAF 24-h ocean 60S-60N reflected SW over G101b's 13:30 mean (G101b review)
    lstar = {"L": o60["trend"], "ci95": o60["ci95"], "rule_Lstar_0p08": ("leak large enough" if o60["ci95"][0] > 0.08 else
             "robust" if o60["ci95"][1] < 0.08 else "not resolved"),
             "sw_proportional_24h": {"scale": s24, "ci95": [x * s24 for x in o60["ci95"]], "requirement": 0.041,
                                     "label": ("leak large enough" if o60["ci95"][0] * s24 > 0.041 else "robust" if o60["ci95"][1] * s24 < 0.041
                                               else "not resolved")},
             "implied_g_pct_per_dec": {"value": 100 * o60["trend"] / rday, "ci95": [100 * x / rday for x in o60["ci95"]]}}
    res.update({"results": out, "decision": dec, "falsifiers": falsifiers, "cut": CUT, "ocean_60_vs_Lstar": lstar})
    (OD / "result.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({"verification": ver, "decision": dec, "falsifiers": falsifiers}, indent=1, default=float))
    for k, v in out.items():
        f = lambda q: f"{v[q]['trend']:+.3f} [{v[q]['ci95'][0]:+.3f},{v[q]['ci95'][1]:+.3f}]"
        print(f"{k:18s} b {v['b']['b_night']:.3f} (R2 {v['b']['r2_night']:.2f}, day {v['b']['b_day']:.3f}) dLW {f('dLW')} dWN {f('dWN')} "
              f"L_WN {f('L_WN_night_b')} dayb {f('L_WN_day_b')} lateb {f('L_WN_late_b')}")
    runlog.write(OD, {"inputs": ["SSF1deg-Hour Aqua Ed4A LW + WN day/night", "ERA5 LSM"]}, {"days": "1,8,15,22", "base": BASE})


if __name__ == "__main__":
    main()
