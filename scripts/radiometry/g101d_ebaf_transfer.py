"""G101d (docs/analysis_plan.md, pre-registered 2026-11-27T18:54:26Z; sha256 in docs/prereg_hashes.txt): does G101c's daytime-LW
artefact appear in Terra, and does it reach EBAF Ed4.2.1's 24-h OLR?
Part A: G101c's L_WN on Terra (2003-2019) and on Aqua over the same window.
Part B: D = trend(EBAF OLR) - trend(N + w*K), N = Aqua/Terra night-pass LW, K = b*dWN (WN-predicted day-night LW), w = 0.5.
.venv/bin/python scripts/radiometry/g101d_ebaf_transfer.py [--all-days] -> outputs/g101d/ (or outputs/g101e/ with --all-days: G101e, pre-registered
2026-11-28T07:44:52Z, the same design on every day of the record; v4 tolerance 0.05; Part A adds 2015-2019; W2 also decided)
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
from g101_lw_leak import lsm_on, wmean  # noqa: E402
from g101b_lw_leak_aqua import trend_ci  # noqa: E402
from g101c_lw_wn import slope, BASE  # noqa: E402
from darkening.config import OUT, ROOT, RAW  # noqa: E402
from darkening import runlog  # noqa: E402

ALL = "--all-days" in sys.argv
OD = OUT / ("g101e" if ALL else "g101d")
W3 = ("2015-01", "2019-12")
W1, W2, WA = ("2003-01", "2014-12"), ("2003-01", "2019-12"), ("2003-01", "2021-12")
W = 0.5


def load(name):
    if not ALL:
        name = name + "_4day"                                  # G101d's 4-day sample (moved aside when G101e's every-day set was restored)
    fs = sorted((ROOT / "data" / "extract" / name).rglob("*.nc"))
    keep = ["lw_day", "lw_night", "wnr_day", "wnr_night"]            # the fields G101d uses (memory: every-day run)
    return xr.open_mfdataset(fs, combine="by_coords", data_vars="minimal")[keep].load()


def regions_of(lsm, lat):
    return {"ocean_60": lsm < 0.5, "ocean_trop": (lsm < 0.5) & (abs(lat) < 30), "ocean_extrop": (lsm < 0.5) & (abs(lat) >= 30),
            "land_60": lsm >= 0.5, "all_60": lsm.notnull()}


def series(c, regions):
    """Per region: monthly series of day/night LW and WN (matched cells), the night b (2003-2007) and K = b*dWN."""
    months = pd.DatetimeIndex(c.time.to_index()).to_period("M").to_timestamp()
    common = c.lw_day.notnull() & c.lw_night.notnull() & c.wnr_day.notnull() & c.wnr_night.notnull()
    out = {}
    for r, m in regions.items():
        mm = m & common
        b, r2 = slope(c.lw_night, c.wnr_night, mm, *BASE)
        s = {k: pd.Series(wmean(x, mm).values, index=months).groupby(level=0).mean()
             for k, x in (("ld", c.lw_day), ("ln", c.lw_night), ("wd", c.wnr_day), ("wn", c.wnr_night))}
        df = pd.DataFrame(s); df["dLW"] = df.ld - df.ln; df["K"] = b * (df.wd - df.wn); df["R"] = df.dLW - df.K
        out[r] = {"df": df, "b": b, "r2": r2}
    return out


def series_stream(name, mask_fn):
    """Memory-light equivalent of series(load(name), regions) for the every-day folders (post-hoc use): one year in memory at a time.
    Daily cos-lat-weighted regional means over cells where all four fields are present, monthly means of the daily means, and the
    night-time LW-on-WN least-squares slope over BASE from float64 sums (same estimator as slope()). Returns (S, grid, regions)."""
    root = ROOT / "data" / "extract" / name
    years = sorted(p.name for p in root.iterdir() if p.is_dir())
    keep = ["lw_day", "lw_night", "wnr_day", "wnr_night"]
    S = None; daily = {}; sums = {}; grid = regions = None
    for y in years:
        c = xr.open_mfdataset(sorted((root / y).glob("*.nc")), combine="by_coords", data_vars="minimal")[keep].load()
        if regions is None:
            grid = c.lw_day.isel(time=0, drop=True); regions = mask_fn(grid)
            w = np.cos(np.deg2rad(grid.lat.values))[:, None] * np.ones((1, grid.sizes["lon"]))
            R = {r: m.values.astype(bool) for r, m in regions.items()}
            daily = {r: {k: [] for k in ("t", "ld", "ln", "wd", "wn")} for r in R}
            sums = {r: np.zeros(6) for r in R}                    # n, Sx, Sy, Sxx, Sxy, Syy
        A = {k: c[k].values.astype(np.float64) for k in keep}; t = c.time.values
        common = np.isfinite(A["lw_day"]) & np.isfinite(A["lw_night"]) & np.isfinite(A["wnr_day"]) & np.isfinite(A["wnr_night"])
        inb = (t >= np.datetime64(BASE[0])) & (t <= np.datetime64(BASE[1] + "T23:59:59"))
        for r, m in R.items():
            mm = common & m[None]; W = np.where(mm, w[None], 0.0); den = W.sum((1, 2))
            daily[r]["t"].append(t)
            for k, f in (("ld", "lw_day"), ("ln", "lw_night"), ("wd", "wnr_day"), ("wn", "wnr_night")):
                with np.errstate(invalid="ignore", divide="ignore"):
                    daily[r][k].append(np.where(den > 0, np.nansum(np.where(mm, A[f], 0.0) * W, (1, 2)) / den, np.nan))
            if inb.any():
                x = A["wnr_night"][inb][mm[inb]]; yv = A["lw_night"][inb][mm[inb]]
                sums[r] += [x.size, x.sum(), yv.sum(), (x * x).sum(), (x * yv).sum(), (yv * yv).sum()]
        del c, A
    out = {}
    for r in daily:
        n, sx, sy, sxx, sxy, syy = sums[r]
        b = (n * sxy - sx * sy) / (n * sxx - sx * sx); r2 = (n * sxy - sx * sy) ** 2 / ((n * sxx - sx * sx) * (n * syy - sy * sy))
        t = np.concatenate(daily[r]["t"]); months = pd.DatetimeIndex(t).to_period("M").to_timestamp()
        ser = {k: pd.Series(np.concatenate(daily[r][k]), index=months).groupby(level=0).mean() for k in ("ld", "ln", "wd", "wn")}
        df = pd.DataFrame(ser); df["dLW"] = df.ld - df.ln; df["K"] = b * (df.wd - df.wn); df["R"] = df.dLW - df.K
        out[r] = {"df": df, "b": float(b), "r2": float(r2)}
    return out, grid, regions


def main():
    OD.mkdir(parents=True, exist_ok=True)
    aq = load("ssf1deg_hour_aqua_lwwn")
    lsm = lsm_on(aq.lw_day.isel(time=0)); reg = regions_of(lsm, aq.lat)
    SA = series(aq, reg); n_aq = int(aq.sizes["time"]); grid = aq.lw_day.isel(time=0, drop=True); del aq
    te = load("ssf1deg_hour_terra_lwwn"); ST = series(te, reg); n_te = int(te.sizes["time"]); del te
    ver = {"v1": "Terra enforced at extraction as G101c (extract_lw_wn)"}
    ver["v4_aqua_extrop_2003_2021"] = trend_ci(SA["ocean_extrop"]["df"].R, SA["ocean_extrop"]["df"].index, WA)["trend"]
    ver["v4_pass"] = abs(ver["v4_aqua_extrop_2003_2021"] - 0.301) <= (0.05 if ALL else 0.005)
    # EBAF regional monthly means (all cells of the region)
    eb = xr.open_dataset(RAW / "ceres_ebaf_ed4.2.1" / "CERES_EBAF_Edition4.2.1_200003-202605.nc").toa_lw_all_mon.sel(time=slice("2003-01", "2021-12"))
    eb = eb.sel(lat=grid.lat, lon=grid.lon)
    eidx = pd.DatetimeIndex(eb.time.values).to_period("M").to_timestamp()
    E = {r: pd.Series(wmean(eb, m).values, index=eidx) for r, m in reg.items()}
    y10 = slice("2010-01", "2010-12")
    cer10 = np.nanmean([(S["all_60"]["df"].ld + S["all_60"]["df"].ln).loc[y10].mean() / 2 for S in (SA, ST)])
    ver["v2_ebaf_minus_ceres_2010"] = float(E["all_60"].loc[y10].mean() - cer10); ver["v2_pass"] = abs(ver["v2_ebaf_minus_ceres_2010"]) <= 10
    res = {"registration": "G101e" if ALL else "G101d", "verification": ver, "partA": {}, "partB": {}}
    # Part A
    for r in reg:
        res["partA"][r] = {"terra_2003_2019": trend_ci(ST[r]["df"].R, ST[r]["df"].index, W2), "aqua_2003_2019": trend_ci(SA[r]["df"].R, SA[r]["df"].index, W2),
                           "terra_2003_2014": trend_ci(ST[r]["df"].R, ST[r]["df"].index, W1), "aqua_2003_2014": trend_ci(SA[r]["df"].R, SA[r]["df"].index, W1),
                           "terra_2015_2019": trend_ci(ST[r]["df"].R, ST[r]["df"].index, W3), "aqua_2015_2019": trend_ci(SA[r]["df"].R, SA[r]["df"].index, W3),
                           "b_terra": ST[r]["b"], "b_aqua": SA[r]["b"], "r2_terra": ST[r]["r2"]}
    tA = res["partA"]["ocean_extrop"]["terra_2003_2019"]
    res["partA_decision"] = "Terra shows it" if tA["ci95"][0] > 0 else "Terra does not show it"
    # Part B
    for r in reg:
        a, t = SA[r]["df"], ST[r]["df"]
        idx = a.index.intersection(t.index).intersection(E[r].index)
        N = (a.ln.reindex(idx) + t.ln.reindex(idx)) / 2; K = (a.K.reindex(idx) + t.K.reindex(idx)) / 2
        o = {}
        for wn_, win in (("W1", W1), ("W2", W2)):
            Lw = np.mean([trend_ci(a.R, a.index, win)["trend"], trend_ci(t.R, t.index, win)["trend"]])
            for w in (0.4, 0.5, 0.6):
                C = N + w * K
                D = trend_ci(E[r].reindex(idx) - C, idx, win)
                o[f"{wn_}_w{w}"] = {"D": D, "P": w * Lw, "trend_E": trend_ci(E[r].reindex(idx), idx, win)["trend"],
                                   "trend_C": trend_ci(C, idx, win)["trend"], "trend_N": trend_ci(N, idx, win)["trend"]}
        if r == "ocean_extrop":
            tdec = (idx.year + (idx.month - 0.5) / 12).values / 10.0
            inj = trend_ci(E[r].reindex(idx) + 0.1 * (tdec - tdec[0]) - (N + W * K), idx, W1)["trend"] - o["W1_w0.5"]["D"]["trend"]
            ver["v3_recovered"] = inj; ver["v3_pass"] = abs(inj - 0.1) <= 0.01
        res["partB"][r] = o
    if not all(v for k, v in ver.items() if k.endswith("_pass")):
        res["stopped"] = "verification failed"
        (OD / "result.json").write_text(json.dumps(res, indent=1, default=float)); print(json.dumps(ver, indent=1, default=float)); return
    p = res["partB"]["ocean_extrop"]["W1_w0.5"]; lo, hi = p["D"]["ci95"]; P = p["P"]
    dec = ("Transfers to EBAF" if lo > 0.5 * P else "Not in EBAF" if lo <= 0 <= hi and hi < 0.5 * P else "not resolved")
    tr = res["partB"]["ocean_trop"]["W1_w0.5"]["D"]
    fals = bool(abs(tr["trend"]) > 0.1 and (tr["ci95"][0] > 0 or tr["ci95"][1] < 0))
    if fals:
        dec = f"reported, not decided (tropical D far from 0); rule would give: {dec}"
    p2 = res["partB"]["ocean_extrop"]["W2_w0.5"]; lo2, hi2 = p2["D"]["ci95"]; P2 = p2["P"]
    res["decision_W2"] = ("Transfers to EBAF" if lo2 > 0.5 * P2 else "Not in EBAF" if lo2 <= 0 <= hi2 and hi2 < 0.5 * P2 else "not resolved")
    res["n_days"] = {"aqua": n_aq, "terra": n_te}
    g = res["partB"]["all_60"]["W2_w0.5"]["D"]
    res.update({"decision": dec, "tropical_falsifier": fals,
                "implied_60S60N_OLR_excess_W2": {"D_OLR": g, "D_minus_OLR": {"trend": -g["trend"], "ci95": [-g["ci95"][1], -g["ci95"][0]]},
                                                 "direction": "D_OLR > 0 means EBAF's -OLR trend is more negative than SW-free (understated toward low ECS)",
                                                 "vs_G97_shift_0p041": "stated, not decided (60S-60N is not the global mean)"}})
    (OD / "result.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({"verification": ver, "n_days": res["n_days"], "partA_decision": res["partA_decision"], "decision": dec,
                      "decision_W2": res["decision_W2"], "tropical_falsifier": fals}, indent=1, default=float))
    for r in reg:
        A = res["partA"][r]; B = res["partB"][r]
        f = lambda x: f"{x['trend']:+.3f} [{x['ci95'][0]:+.3f},{x['ci95'][1]:+.3f}]"
        print(f"{r:13s} Terra03-19 {f(A['terra_2003_2019'])} Aqua03-19 {f(A['aqua_2003_2019'])} Terra03-14 {f(A['terra_2003_2014'])} | "
              f"W1 D {f(B['W1_w0.5']['D'])} P {B['W1_w0.5']['P']:+.3f} E {B['W1_w0.5']['trend_E']:+.3f} C {B['W1_w0.5']['trend_C']:+.3f} | W2 D {f(B['W2_w0.5']['D'])} P {B['W2_w0.5']['P']:+.3f}")
    runlog.write(OD, {"inputs": ["SSF1deg-Hour Aqua/Terra Ed4A LW+WN day/night", "EBAF Ed4.2.1 toa_lw_all_mon", "ERA5 LSM"]}, {"w": W})


def posthoc_contrast():
    """POST HOC (G101e review diagnostic, 2026-11-28; not registered): extratropical-minus-tropical ocean contrast of D and of the
    predicted transfer P, and D - P per region; trend of the paired monthly difference, AR(1) interval as trend_ci.
    .venv/bin/python scripts/radiometry/g101d_ebaf_transfer.py --all-days --posthoc-contrast -> outputs/g101e/posthoc_contrast.json"""
    if not ALL:
        raise SystemExit("--posthoc-contrast reads the every-day folders: run it with --all-days (output outputs/g101e/)")
    mask_fn = lambda g: regions_of(lsm_on(g), g.lat)
    SA, grid, reg = series_stream("ssf1deg_hour_aqua_lwwn", mask_fn)
    ST, _, _ = series_stream("ssf1deg_hour_terra_lwwn", mask_fn)
    eb = xr.open_dataset(RAW / "ceres_ebaf_ed4.2.1" / "CERES_EBAF_Edition4.2.1_200003-202605.nc").toa_lw_all_mon.sel(time=slice("2003-01", "2021-12"))
    eb = eb.sel(lat=grid.lat, lon=grid.lon)
    eidx = pd.DatetimeIndex(eb.time.values).to_period("M").to_timestamp()
    E = {r: pd.Series(wmean(eb, m).values, index=eidx) for r, m in reg.items()}
    Dser, Lw = {}, {}
    for r in reg:
        a, t = SA[r]["df"], ST[r]["df"]
        idx = a.index.intersection(t.index).intersection(E[r].index)
        N = (a.ln.reindex(idx) + t.ln.reindex(idx)) / 2; K = (a.K.reindex(idx) + t.K.reindex(idx)) / 2
        Dser[r] = E[r].reindex(idx) - (N + W * K)
        Lw[r] = {wn_: float(np.mean([trend_ci(a.R, a.index, win)["trend"], trend_ci(t.R, t.index, win)["trend"]])) for wn_, win in (("W1", W1), ("W2", W2))}
    out = {"label": "POST HOC (G101e review diagnostic; not registered)", "w": W, "contrast_extrop_minus_trop": {}, "D_minus_P": {}}
    reg_res = json.loads((OUT / "g101e" / "result.json").read_text())
    chk = {}
    for r in reg:
        for wn_, win in (("W1", W1), ("W2", W2)):
            Dt = trend_ci(Dser[r], Dser[r].index, win)["trend"]
            chk[f"{r}_{wn_}"] = {"D": Dt - reg_res["partB"][r][f"{wn_}_w0.5"]["D"]["trend"], "P": W * Lw[r][wn_] - reg_res["partB"][r][f"{wn_}_w0.5"]["P"]}
    out["verification_vs_registered"] = {"max_abs_diff_D": max(abs(v["D"]) for v in chk.values()), "max_abs_diff_P": max(abs(v["P"]) for v in chk.values())}
    if max(out["verification_vs_registered"].values()) > 1e-6:
        raise SystemExit(f"stream computation does not reproduce the registered G101e D/P: {out['verification_vs_registered']}")
    for wn_, win in (("W1", W1), ("W2", W2)):
        idx = Dser["ocean_extrop"].index.intersection(Dser["ocean_trop"].index)
        dc = trend_ci(Dser["ocean_extrop"].reindex(idx) - Dser["ocean_trop"].reindex(idx), idx, win)
        pc = W * (Lw["ocean_extrop"][wn_] - Lw["ocean_trop"][wn_])
        out["contrast_extrop_minus_trop"][wn_] = {"D": dc, "P": pc, "D_minus_P": {"value": dc["trend"] - pc, "ci95": [dc["ci95"][0] - pc, dc["ci95"][1] - pc]}}
        out["D_minus_P"][wn_] = {r: trend_ci(Dser[r], Dser[r].index, win)["trend"] - W * Lw[r][wn_] for r in reg}
    # monthly series for the figure (raw monthly means, not deseasonalised): residual R per instrument, and D
    out["series"] = {"months": [str(m)[:7] for m in SA["ocean_extrop"]["df"].index],
                     **{f"R_{sat}_{r}": [None if not np.isfinite(v) else float(v) for v in S[r]["df"].R.reindex(SA["ocean_extrop"]["df"].index).values]
                        for sat, S in (("aqua", SA), ("terra", ST)) for r in ("ocean_trop", "ocean_extrop")},
                     **{f"D_{r}": [None if not np.isfinite(v) else float(v) for v in Dser[r].reindex(SA["ocean_extrop"]["df"].index).values]
                        for r in ("ocean_trop", "ocean_extrop")}}
    (OD / "posthoc_contrast.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: v for k, v in out.items() if k != "series"}, indent=1, default=float))


if __name__ == "__main__":
    posthoc_contrast() if "--posthoc-contrast" in sys.argv else main()
