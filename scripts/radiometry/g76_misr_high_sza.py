"""G76 (docs/analysis_plan.md, pre-registered 2026-11-24T11:24:13Z; sha256 in docs/prereg_hashes.txt): does CERES Terra darken against MISR
faster at sun angles >= 60 deg than below 60 deg over 40-60 S (Mar 2003-Dec 2019)?

G54's footprint join and cell model (scripts/low_cloud_dimming/g1b_misr_test.py, scripts/southern_shift/g54_paired_step.py, imported unchanged) with two slopes, t*H and t*(1-H),
H = 1 for cells with SZA >= 60. q_R = ln(L/mu0) - ln BRF672, q_A = ln(F/I) - ln BRF672. Delta = slope(H=1) - slope(H=0), % per decade.
.venv/bin/python scripts/radiometry/g76_misr_high_sza.py -> outputs/g76/result.json (+ run_log.json)
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g1b_misr_test as g1b  # noqa: E402
import g54_paired_step as g54  # noqa: E402
from darkening.febootstrap import FEMulti  # noqa: E402
from darkening.config import OUT  # noqa: E402
from darkening import runlog  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
OD = OUT / "g76"
SEED, NB = 20261124, 1000
NEED, GATE = 2.2, 1.1
BANDS = {"S": (-60.0, -40.0), "N": (40.0, 60.0)}


def cells(d):
    g = g1b.prepare(d)
    g["qR"] = g.ln_ceres_refl - g.ln_misr672
    g["qA"] = g.ln_A - g.ln_misr672
    g["cov"] = g.ln_tau
    g["mi"] = (g.day.dt.year - 2003) * 12 + g.day.dt.month - 1
    g["H"] = (((g["bin"] // 10**7) % 100) >= 6).astype(float)          # SZA // 10 >= 6
    g["t_hi"] = g.year * g.H; g["t_lo"] = g.year * (1 - g.H)
    g["yr"] = g.mi.astype(int)
    return g


def fit(g, ys=("qR", "qA"), X=("t_hi", "t_lo", "cov"), nb=NB, seed=SEED):
    rng = np.random.default_rng(seed)
    m, n_axis = g54.month_draws(g, rng, nb)
    F = FEMulti(g, list(ys) + list(X), years=np.arange(n_axis))
    def one(mm):
        C = F.cov(mm); out = {}
        ix = [F.cols.index(x) for x in X]
        for y in ys:
            beta = np.linalg.solve(C[np.ix_(ix, ix)], C[ix, F.cols.index(y)])
            out[y] = 1000 * beta                                       # per decade, in % (ln x 100)
        return out
    pt = one(None); bs = [one(mm) for mm in m]
    return pt, bs


def summary(pt, bs, y):
    d_pt = pt[y][0] - pt[y][1]; d_b = np.array([b[y][0] - b[y][1] for b in bs])
    hi = np.array([b[y][0] for b in bs]); lo = np.array([b[y][1] for b in bs])
    return {"Delta": float(d_pt), "Delta_ci": [float(np.percentile(d_b, 2.5)), float(np.percentile(d_b, 97.5))],
            "Delta_halfwidth": float(0.5 * (np.percentile(d_b, 97.5) - np.percentile(d_b, 2.5))),
            "slope_hi": float(pt[y][0]), "slope_hi_ci": [float(np.percentile(hi, 2.5)), float(np.percentile(hi, 97.5))],
            "slope_lo": float(pt[y][1]), "slope_lo_ci": [float(np.percentile(lo, 2.5)), float(np.percentile(lo, 97.5))]}


def sel(df, lat, t0, t1):
    return df[(df.lat >= lat[0]) & (df.lat < lat[1]) & (df.time >= g54.jd(t0)) & (df.time < g54.jd(t1))]


def main():
    OD.mkdir(parents=True, exist_ok=True)
    res = {"verification": {}}
    df, counts = g1b.load_joined()
    ref = g54.read(OUT / "g54" / "verify.json")
    res["join_counts"] = counts
    low_months = int(pd.to_datetime(g54.subset(df, 1, g54.LAT_SOUTH).time - 2440587.5, unit="D").dt.to_period("M").nunique())
    stored = ref["checks"]["join_counts_equal_G1b"]["stored"]          # v1 as corrected 2026-11-24 (G54's 202 includes 4 empty months)
    same = all(counts[k] == stored[k] for k in ("misr_rows", "misr_rows_after_filters", "joined", "joined_valid")) and \
        {str(k): v for k, v in counts["by_class"].items()} == {str(k): v for k, v in stored["by_class"].items()}
    res["verification"]["v1_join_counts_and_months"] = {"low_months_with_footprints": low_months, "expected": 198, "join_counts_equal_g54": bool(same),
                                                        "pass": bool(low_months == 198 and same)}
    gS = cells(sel(df, BANDS["S"], g54.T0_DATA, g54.END_PRIMARY))
    # v2: one-slope fit of qR equals G54's fit_cells trend of q on the same cells (all classes here)
    g2 = gS.assign(c=gS.qR, q=gS.qR, year=gS.year)
    pt54, _ = g54.fit_cells(g2, nb=2, step=False)
    pt1, _ = fit(gS, ys=("qR",), X=("year", "cov"), nb=2)
    res["verification"]["v2_one_slope_equals_g54"] = {"here": float(pt1["qR"][0]), "g54": float(pt54["q"]["b"]),
                                                      "pass": bool(abs(pt1["qR"][0] - pt54["q"]["b"]) < 1e-8)}
    # v3: injected -2.2 %/dec in qA at SZA >= 60
    gi = gS.copy(); gi["qA"] = gi.qA - 0.0022 * (gi.year - 2011.0) * gi.H
    p0, _ = fit(gS, ys=("qA",), nb=2); p1, _ = fit(gi, ys=("qA",), nb=2)
    rec = (p1["qA"][0] - p1["qA"][1]) - (p0["qA"][0] - p0["qA"][1])
    res["verification"]["v3_injection"] = {"recovered_shift": float(rec), "pass": bool(abs(rec + NEED) < 0.01)}
    hi_months = gS[gS.H == 1].groupby("mi").n.sum()
    res["approach_check"] = {"months_with_ge100_high_sun_footprints_S": int((hi_months >= 100).sum()), "pass": bool((hi_months >= 100).sum() >= 60)}
    ok = all(v["pass"] for v in res["verification"].values()) and res["approach_check"]["pass"]
    print(json.dumps({k: res[k] for k in ("verification", "approach_check")}, indent=1, default=float), flush=True)
    if not ok:
        (OD / "result.json").write_text(json.dumps(res, indent=1, default=float)); print("verification or approach check failed; stopping"); return
    # power gate: pre-2016 only
    gp = cells(sel(df, BANDS["S"], g54.T0_DATA, "2016-01-01"))
    ptp, bsp = fit(gp)
    sp = summary(ptp, bsp, "qA")
    span_pre = gp.year.max() - gp.year.min(); span_full = gS.year.max() - gS.year.min()
    proj = sp["Delta_halfwidth"] * (span_pre / span_full) ** 1.5
    res["power"] = {"pre2016_halfwidth_DeltaA": sp["Delta_halfwidth"], "span_pre": float(span_pre), "span_full": float(span_full),
                    "projected_halfwidth": float(proj), "gate": GATE, "pass": bool(proj <= GATE)}
    print("power", json.dumps(res["power"], default=float), flush=True)
    if not res["power"]["pass"]:
        (OD / "result.json").write_text(json.dumps(res, indent=1, default=float)); print("power gate failed; not run"); return
    out = {}
    for b, lat in BANDS.items():
        g = gS if b == "S" else cells(sel(df, lat, g54.T0_DATA, g54.END_PRIMARY))
        pt, bs = fit(g)
        out[b] = {"n_footprints": int(g.n.sum()), "n_footprints_high_sun": int(g[g.H == 1].n.sum()), "n_months": int(g.mi.nunique()),
                  "qR": summary(pt, bs, "qR"), "qA": summary(pt, bs, "qA")}
    res["bands"] = out
    A = out["S"]["qA"]
    res["decision"] = ("a high-sun CERES error large enough to carry the southern residual is excluded" if A["Delta_ci"][0] > -NEED else
                       "a high-sun CERES darkening of the needed size is present" if (A["Delta_ci"][1] < 0 and A["Delta"] <= -NEED) else "undetermined")
    (OD / "result.json").write_text(json.dumps(res, indent=1, default=float))
    for b, o in out.items():
        for y in ("qR", "qA"):
            s = o[y]
            print(f"{b} {y}: Delta {s['Delta']:+.2f} [{s['Delta_ci'][0]:+.2f},{s['Delta_ci'][1]:+.2f}]  hi {s['slope_hi']:+.2f} {s['slope_hi_ci']}  lo {s['slope_lo']:+.2f} {s['slope_lo_ci']}")
        print(b, "footprints", o["n_footprints"], "high-sun", o["n_footprints_high_sun"], "months", o["n_months"])
    print("decision:", res["decision"])
    runlog.write(OD, {"inputs": ["data/extract/misr_tc", "data/extract/ssf_terra", "data/extract/ssf_terra_clr", "outputs/g54/verify.json"]},
                 {"seed": SEED, "nb": NB})


# ------------------------------------------------------------------------------------------------ G76b: monthly all-day records
def _decl(doy):
    g = 2 * np.pi * (doy - 1) / 365.0
    return (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g) + 0.000907 * np.sin(2 * g)
            - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))


def _sza(lat, doy, hour=10.5):
    d = _decl(doy); phi = np.deg2rad(lat); h = np.deg2rad((hour - 12.0) * 15.0)
    return np.rad2deg(np.arccos(np.clip(np.sin(phi) * np.sin(d) + np.cos(phi) * np.cos(d) * np.cos(h), -1, 1)))


def _slope_t(x, y):
    from scipy import stats
    n = len(x); x = np.asarray(x, float); y = np.asarray(y, float)
    b, c = np.polyfit(x, y, 1); r = y - (b * x + c)
    se = np.sqrt(np.sum(r ** 2) / (n - 2) / np.sum((x - x.mean()) ** 2))
    return float(b * 1000), float(stats.t.ppf(0.975, n - 2) * se * 1000), n


def monthly():
    import xarray as xr
    import g27_outside_checks as g27
    from darkening.grids import land_fraction_1deg
    OD.mkdir(parents=True, exist_ok=True)
    ds = g27.c_stack("terra").sel(time=slice("2003-03", "2019-12"))
    times = pd.DatetimeIndex(ds.time.values); lat, lon = ds.lat.values, ds.lon.values
    AC = (ds.all_toa_sw_reg / ds.toa_sw_insol_reg.where(ds.toa_sw_insol_reg > 0)).values.astype(np.float64)
    AM = np.full_like(AC, np.nan)
    for i, t in enumerate(times):
        f = ROOT_MAL / f"misr_mal_spec_{t.year}{t.month:02d}.nc"
        if f.exists():
            with xr.open_dataset(f) as d:
                AM[i] = d.albedo.sel(band="broadband").isel(time=0).sel(lat=slice(lat[0], lat[-1])).values
    lf = land_fraction_1deg().reindex(lat=lat, lon=lon, method="nearest", tolerance=1e-6).values
    w = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, lon.size))
    lab = np.array([f"{t.year}-{t.month:02d}" for t in times])
    res = {"registration": "G76b", "months": [lab[0], lab[-1]], "verification": {}, "bands": {}}
    eb = xr.open_dataset(OUT.parent / "data" / "raw" / "ceres_ebaf_ed4.2.1" / "CERES_EBAF_Edition4.2.1_200003-202605.nc")
    et = pd.DatetimeIndex(eb.time.values)
    out = {}
    for b, (lo, hi) in BANDS.items():
        band = ((lat > lo) & (lat < hi))[:, None] & (lf < 0.1)
        ok = band[None] & np.isfinite(AC) & (AC > 0) & np.isfinite(AM) & (AM > 0)
        ww = np.where(ok, w[None], 0.0)
        sC = (np.where(ok, AC, 0) * ww).sum((1, 2)); sM = (np.where(ok, AM, 0) * ww).sum((1, 2))
        r = np.where(sM > 0, np.log(sC / np.where(sM > 0, sM, 1)), np.nan)
        rows = lat[(lat > lo) & (lat < hi)]
        th = {m: float(np.average([_sza(l, pd.Timestamp(2015, m, 15).day_of_year) for l in rows], weights=np.cos(np.deg2rad(rows)))) for m in range(1, 13)}
        high = [m for m in range(1, 13) if th[m] >= 60]; low = [m for m in range(1, 13) if th[m] < 60]
        s = pd.Series(r, index=times)
        s = s - s.groupby(s.index.month).transform("mean")
        def annual_diff(x, y1=2019):
            rows_ = []
            for y in range(times.year.min(), y1 + 1):
                xs = x[x.index.year == y]
                h_ = xs[xs.index.month.isin(high)].dropna(); l_ = xs[xs.index.month.isin(low)].dropna()
                if len(h_) == len(high) and len(l_) == len(low):
                    rows_.append((y, h_.mean() - l_.mean(), h_.mean(), l_.mean()))
            return np.array(rows_)
        A = annual_diff(s)
        P = annual_diff(s, 2015)
        D = _slope_t(A[:, 0], A[:, 1]); Hs = _slope_t(A[:, 0], A[:, 2]); Ls = _slope_t(A[:, 0], A[:, 3])
        Dp = _slope_t(P[:, 0], P[:, 1])
        span_pre, span_full = P[-1, 0] - P[0, 0], A[-1, 0] - A[0, 0]
        si = s.copy(); si[si.index.month.isin(high)] = si[si.index.month.isin(high)] - 0.0022 * (si.index.year[si.index.month.isin(high)] - 2011)
        Di = _slope_t(*annual_diff(si)[:, :2].T)
        # v1: A_C against EBAF all-sky albedo on the same cells, 2011-2019
        idx = [int(np.where((et.year == t.year) & (et.month == t.month))[0][0]) for t in times]
        E = (eb.toa_sw_all_mon / eb.solar_mon.where(eb.solar_mon > 0)).isel(time=idx).sel(lat=slice(lat[0], lat[-1])).values
        sel11 = times.year >= 2011
        ebm = np.nansum(np.where(ok, E, 0) * ww, (1, 2))[sel11].sum() / ww[sel11].sum()
        acm = sC[sel11].sum() / ww[sel11].sum()
        out[b] = {"theta_by_month": th, "high_months": high, "low_months": low, "n_years": int(D[2]), "years": [int(y) for y in A[:, 0]],
                  "Delta": D[0], "Delta_ci95": D[1], "trend_high": Hs[0], "trend_high_ci95": Hs[1], "trend_low": Ls[0], "trend_low_ci95": Ls[1],
                  "power": {"pre_halfwidth": Dp[1], "span_pre": float(span_pre), "span_full": float(span_full),
                            "projected": float(Dp[1] * (span_pre / span_full) ** 1.5)},
                  "v1_AC_over_EBAF_minus_1": float(acm / ebm - 1), "v3_injected_shift": float(Di[0] - D[0]),
                  "common_cells_mean": float(ok.sum((1, 2)).mean())}
    res["bands"] = {k: {kk: vv for kk, vv in v.items() if kk not in ("Delta", "Delta_ci95", "trend_high", "trend_high_ci95", "trend_low", "trend_low_ci95")}
                    for k, v in out.items()}
    S_, N_ = out["S"], out["N"]
    res["verification"] = {"v1": {"S": S_["v1_AC_over_EBAF_minus_1"], "N": N_["v1_AC_over_EBAF_minus_1"],
                                  "pass": bool(abs(S_["v1_AC_over_EBAF_minus_1"]) <= 0.05 and abs(N_["v1_AC_over_EBAF_minus_1"]) <= 0.05)},
                           "v2": {"S_high": S_["high_months"], "N_high": N_["high_months"],
                                  "pass": bool({6, 7} <= set(S_["high_months"]) and {12, 1} <= set(S_["low_months"]) and {12, 1} <= set(N_["high_months"]) and {6, 7} <= set(N_["low_months"]))},
                           "v3": {"S": S_["v3_injected_shift"], "pass": bool(abs(S_["v3_injected_shift"] + NEED) < 1e-6)}}
    res["power"] = dict(S_["power"], gate=GATE, passed=bool(S_["power"]["projected"] <= GATE))
    ok_all = all(v["pass"] for v in res["verification"].values())
    print(json.dumps({"verification": res["verification"], "power": res["power"]}, indent=1, default=float), flush=True)
    if ok_all and res["power"]["passed"]:
        res["bands"] = out
        res["decision"] = ("a high-sun CERES error large enough to carry the southern residual is excluded" if S_["Delta"] - S_["Delta_ci95"] > -NEED else
                           "a high-sun CERES darkening of the needed size is present" if (S_["Delta"] + S_["Delta_ci95"] < 0 and S_["Delta"] <= -NEED) else "undetermined")
        for b, o in out.items():
            print(f"{b}: high {o['high_months']} Delta {o['Delta']:+.2f} ± {o['Delta_ci95']:.2f}  high {o['trend_high']:+.2f} ± {o['trend_high_ci95']:.2f}"
                  f"  low {o['trend_low']:+.2f} ± {o['trend_low_ci95']:.2f}  years {o['n_years']}")
        print("decision:", res["decision"])
    else:
        print("verification or power gate failed: no Delta reported")
    (OD / "result_g76b.json").write_text(json.dumps(res, indent=1, default=float))
    runlog.write(OD / "g76b_log", {"inputs": ["data/extract/ssf1deg_terra", "data/extract/misr_mal_spec", "data/raw/ceres_ebaf_ed4.2.1"]}, {})


ROOT_MAL = OUT.parent / "data" / "extract" / "misr_mal_spec"

if __name__ == "__main__":
    monthly() if "--monthly" in sys.argv else main()
