"""G52: is the 2016 southern shift in an independently calibrated instrument once its drift is fitted over the whole record?
(pre-registered in docs/analysis_plan.md, "G52", 2026-11-17T09:28:46Z)

Model, per monthly ln-albedo series y (calendar-month means over the fit period removed): y = a + b t + c H(t >= step date) + e, OLS;
var(c) from the residual variance, inflated by n/n_eff = (1 + r1)/(1 - r1), r1 = lag-1 residual autocorrelation on consecutive months, floored at 0.
Series: CERES EBAF ocean (c_C), MISR near-infrared ocean (c_M), MISR near-infrared desert ensemble (c_D).
Primary f = (c_M - c_D) / (s c_C), s = G29 slope of the band on CERES (1.058); ci(f) = 1.96 sqrt[(se_M^2 + se_D^2)/(s c_C)^2 + f^2 se_C^2/c_C^2]
(delta method, independent series). Paired version: the difference series y_M - y_D fitted directly.
Verdict: f - ci > 0.5 "the shift is in the independent instrument (real)"; f + ci < 0.5 "the shift is not in MISR (CERES artefact)"; else "undetermined";
no verdict unless c_C + 1.96 se_C < 0.

Stages (`python scripts/southern_shift/g52_step_misr.py verify | power | run`):
  verify  G35 window steps reproduced to 0.01; G30 desert drift vs the G52 linear fit on Jul 2011-Dec 2019; recovery of an injected step and drift.
  power   2000 AR(1) simulations built from Mar 2003-Dec 2015 residuals only; median ci(f); verdict frequencies. Estimates no step on the real series.
  run     refuses unless verify passed and power.json has median ci(f) <= 0.5.
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, sys, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g16_misr_pattern as g16
import g29_misr_bands as g29
import g30_misr_desert_ensemble as g30
import g35_independent_step as g35
from darkening.config import OUT
from darkening.grids import land_fraction_1deg
from darkening import runlog

warnings.filterwarnings("ignore", category=RuntimeWarning)
OD = OUT / "g52"
VERIFY, POWER, RESULT = OD / "verify.json", OD / "power.json", OD / "step_misr.json"
SEED = 20261117
START, END_PRIMARY, END_2022 = "2003-03", "2019-12", "2022-09"
STEP_DATE = "2016-01"
S_REGISTERED = 1.058
N_SIM = 2000
REGIONS = g35.REGIONS
PRIMARY_REGION, PRIMARY_BAND = g35.PRIMARY_REGION, g35.PRIMARY_BAND
GATE_CI = 0.5
G30_DRIFT = (-0.75, 0.60)                      # % per decade, Jul 2011-Dec 2019 (registered)
G30_WINDOW = g30.H2


def jdump(o):
    return json.loads(json.dumps(o, default=float))


def read(p):
    return json.loads(p.read_text()) if p.exists() else {}


def write(p, d):
    OD.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(jdump(d), indent=1))


# ------------------------------------------------------------------------------------------------ the model
def grid(a, b):
    return pd.date_range(f"{a}-01", f"{b}-01", freq="MS")


def on_grid(s, a, b):
    """xarray monthly series -> numpy array on the full monthly index a..b (NaN where absent)."""
    return s.reindex(time=grid(a, b)).values.astype(float)


def dse_np(y, months):
    out = y.copy()
    for m in range(1, 13):
        k = months == m
        v = y[k]
        if np.isfinite(v).any():
            out[k] = v - np.nanmean(v)
    return out


def fit(y, months, step_i, drift=True):
    """y: monthly ln series on a full grid (NaN missing); step_i: index of the first month with H = 1 (None: no step).
    Returns step c, se, drift b (per decade), se_b, r1, n, n_eff. All in ln units."""
    y = dse_np(np.asarray(y, float), months)
    n_all = y.size
    ok = np.isfinite(y)
    t = np.arange(n_all) / 120.0                                # decades
    cols = [np.ones(n_all)]
    if drift:
        cols.append(t)
    if step_i is not None:
        cols.append((np.arange(n_all) >= step_i).astype(float))
    X = np.column_stack(cols)
    Xo, yo = X[ok], y[ok]
    n, p = yo.size, X.shape[1]
    beta, *_ = np.linalg.lstsq(Xo, yo, rcond=None)
    res_all = np.full(n_all, np.nan)
    res_all[ok] = yo - Xo @ beta
    pair = ok[:-1] & ok[1:]
    a_, b_ = res_all[:-1][pair], res_all[1:][pair]
    r1 = float(np.corrcoef(a_, b_)[0, 1]) if a_.size > 2 and a_.std() > 0 and b_.std() > 0 else 0.0
    r1 = max(r1, 0.0)
    infl = (1 + r1) / (1 - r1)
    s2 = float(res_all[ok] @ res_all[ok]) / (n - p)
    cov = s2 * infl * np.linalg.inv(Xo.T @ Xo)
    out = {"n": int(n), "r1": r1, "n_eff": float(n / infl), "drift_pct_per_dec": float("nan"), "se_drift_pct_per_dec": float("nan"),
           "c": float("nan"), "se_c": float("nan")}
    j = 1
    if drift:
        out["drift_pct_per_dec"], out["se_drift_pct_per_dec"] = float(100 * beta[j]), float(100 * np.sqrt(cov[j, j]))
        j += 1
    if step_i is not None:
        out["c"], out["se_c"] = float(beta[j]), float(np.sqrt(cov[j, j]))
    return out


def f_and_ci(cC, seC, cM, seM, cD, seD, s):
    den = s * cC
    f = (cM - cD) / den
    ci = 1.96 * np.sqrt((seM ** 2 + seD ** 2) / den ** 2 + f ** 2 * seC ** 2 / cC ** 2)
    return float(f), float(ci)


def verdict(f, ci, cC, seC):
    if not (cC + 1.96 * seC < 0):
        return "no verdict (CERES step is not negative with its interval)"
    if f - ci > 0.5:
        return "the shift is in the independent instrument (real)"
    if f + ci < 0.5:
        return "the shift is not in MISR (CERES artefact)"
    return "undetermined"


# ------------------------------------------------------------------------------------------------ data
_CACHE = {}


def base():
    if "d" not in _CACHE:
        d = g29.load_spec(True)
        lf = land_fraction_1deg().sel(lat=slice(-60, 60))
        cells = g35.select_cells(d, lf)
        desert = {b: g35.ens_series_ext(np.log(d[b][0]), cells) for b in ("infrared_865", "broadband")}
        _CACHE.update(d=d, lf=lf, cells=cells, desert=desert, reg={})
    return _CACHE


def region(rname):
    B = base()
    if rname not in B["reg"]:
        la0, la1 = REGIONS[rname]
        B["reg"][rname] = g29.region_series(B["d"], B["lf"], la0, la1, "ocean")
    return B["reg"][rname]


def slope_s(rname, band):
    oc = region(rname)
    return float(g29.anomaly_slope(oc["ceres"], oc[band], *g30.WHOLE)["slope"])


def series_set(rname, band, a, b):
    """The three monthly series on the grid a..b (raw ln; the fit removes the calendar-month means) and the month numbers."""
    oc = region(rname)
    g = grid(a, b)
    return {"C": on_grid(oc["ceres"], a, b), "M": on_grid(oc[band], a, b), "D": on_grid(base()["desert"][band], a, b), "months": g.month.values}


def step_index(a, b, step_date):
    return int(grid(a, b).get_indexer([pd.Timestamp(f"{step_date}-01")])[0])


def analyse(S, step_i, s, drift=True):
    """The registered primary and paired f for one configuration of series S."""
    fC, fM, fD = (fit(S[k], S["months"], step_i, drift) for k in "CMD")
    pair = fit(S["M"] - S["D"], S["months"], step_i, drift)
    f, ci = f_and_ci(fC["c"], fC["se_c"], fM["c"], fM["se_c"], fD["c"], fD["se_c"], s)
    fp, cip = f_and_ci(fC["c"], fC["se_c"], pair["c"], pair["se_c"], 0.0, 0.0, s)
    return {"s": s, "C": fC, "M": fM, "D": fD, "paired_M_minus_D": pair,
            "f": f, "ci95": ci, "verdict": verdict(f, ci, fC["c"], fC["se_c"]),
            "f_paired": fp, "ci95_paired": cip, "verdict_paired": verdict(fp, cip, fC["c"], fC["se_c"])}


def pctfmt(r):
    return {k: ({kk: (100 * vv if kk in ("c", "se_c") else vv) for kk, vv in v.items()} if isinstance(v, dict) else v) for k, v in r.items()}


# ------------------------------------------------------------------------------------------------ verify
def synthetic_recovery():
    """Known step and drift (plus a seasonal cycle) injected into noiseless and AR(1)-noisy series on the primary grid with the real gap pattern
    of the primary MISR series; the fit must return them (noiseless: to 2 % of the injected value, the size of the bias that removing calendar-month
    means before fitting a trend gives on an unbalanced calendar; noisy: mean of 400 seeds within 3 standard errors of the mean se)."""
    g = grid(START, END_PRIMARY)
    months = g.month.values
    n = g.size
    si = step_index(START, END_PRIMARY, STEP_DATE)
    t = np.arange(n) / 120.0
    c0, b0 = -0.0102, -0.0075                                   # -1.02 %, -0.75 % per decade
    seas = 0.02 * np.sin(2 * np.pi * (months - 1) / 12) + 0.005 * np.cos(4 * np.pi * (months - 1) / 12)
    truth = 0.3 + b0 * t + c0 * (np.arange(n) >= si) + seas
    f0 = fit(truth, months, si, True)
    out = {"injected_c_pct": 100 * c0, "injected_b_pct_per_dec": 100 * b0,
           "noiseless": {"c_pct": 100 * f0["c"], "b_pct_per_dec": f0["drift_pct_per_dec"]}}
    ok = abs(f0["c"] - c0) < 0.02 * abs(c0) and abs(f0["drift_pct_per_dec"] - 100 * b0) < 0.02 * abs(100 * b0)
    out["noiseless"]["pass"] = bool(ok)
    mask = np.isfinite(on_grid(base()["desert"]["infrared_865"], START, END_PRIMARY))
    out["n_missing_months_in_mask"] = int((~mask).sum())
    f1 = fit(np.where(mask, truth, np.nan), months, si, True)
    out["noiseless_with_gaps"] = {"c_pct": 100 * f1["c"], "b_pct_per_dec": f1["drift_pct_per_dec"]}
    cs, bs, ses, cov = [], [], [], 0
    for k in range(400):
        rng = np.random.default_rng(SEED + k)
        e = np.zeros(n)
        for i in range(1, n):
            e[i] = 0.4 * e[i - 1] + rng.normal(0, 0.004)
        r = fit(np.where(mask, truth + e, np.nan), months, si, True)
        cs.append(r["c"]); bs.append(r["drift_pct_per_dec"]); ses.append(r["se_c"])
        cov += int(abs(r["c"] - c0) <= 1.96 * r["se_c"])
    out["noisy_400_AR1_0.4"] = {"mean_c_pct": 100 * float(np.mean(cs)), "sd_c_pct": 100 * float(np.std(cs, ddof=1)), "mean_se_c_pct": 100 * float(np.mean(ses)),
                                "mean_b_pct_per_dec": float(np.mean(bs)), "coverage_of_c_by_1.96se": cov / 400.0}
    noisy_ok = abs(np.mean(cs) - c0) < 3 * np.std(cs, ddof=1) / np.sqrt(400) and abs(np.mean(bs) - 100 * b0) < 3 * np.std(bs, ddof=1) / np.sqrt(400)
    out["noisy_400_AR1_0.4"]["mean_unbiased_pass"] = bool(noisy_ok)
    out["passed"] = bool(ok and noisy_ok)
    return out


def verify():
    out = {}
    d = base()
    rn = PRIMARY_REGION
    oc = region(rn)
    cells = d["cells"]
    ref = json.loads((OUT / "g35" / "independent_step.json").read_text())
    # 1. G35 window steps, from the same series with G35's own functions
    lnC = g35.dse(oc["ceres"])
    lnN = g35.dse(oc[PRIMARY_BAND])
    dsr = d["desert"][PRIMARY_BAND]
    sl = lambda s: (g35.monthly(s, *g35.BEFORE_A), g35.monthly(s, *g35.AFTER_A))
    stC, stN, stD = g35.step(*sl(lnC)), g35.step(*sl(lnN)), g35.step(*sl(dsr))
    reg = {"CERES": -1.02, "MISR_NIR_band": -1.01, "desert": -0.39}
    here = {"CERES": 100 * stC["step"], "MISR_NIR_band": 100 * stN["step"], "desert": 100 * stD["step"]}
    R = ref["A"]["regions"][rn]["bands"][PRIMARY_BAND]
    stored = {"CERES": ref["A"]["regions"][rn]["delta_C_pct"]["step"], "MISR_NIR_band": R["delta_band_pct"]["step"], "desert": R["delta_d_b_pct"]["step"]}
    w, ok = {}, True
    for k in reg:
        p = bool(abs(here[k] - reg[k]) <= g35.TOL and abs(here[k] - stored[k]) < 1e-6)
        w[k] = {"here_pct": here[k], "registered_pct": reg[k], "G35_json_pct": stored[k], "pass": p}
        print(f"verify window step {k:14s} here {here[k]:+.4f}  registered {reg[k]:+.2f}  G35 json {stored[k]:+.4f}  pass {p}", flush=True)
        ok &= p
    out["g35_window_steps"] = w
    out["n_desert_cells"] = int(cells.size)
    # s
    s = slope_s(rn, PRIMARY_BAND)
    out["s_primary"] = {"here": s, "registered": S_REGISTERED, "pass": bool(round(s, 3) == S_REGISTERED)}
    print(f"verify s (MISR NIR on CERES, whole record): {s:.5f}  registered {S_REGISTERED}  pass {out['s_primary']['pass']}", flush=True)
    ok &= out["s_primary"]["pass"]
    # 2. G30 desert drift, Jul 2011-Dec 2019, G52 fit without a step
    a, b = G30_WINDOW
    y = on_grid(dsr, a, b)
    r = fit(y, grid(a, b).month.values, None, True)
    g30t = g30.pct(g16.trend(dsr, a, b))
    ci_here = 1.96 * r["se_drift_pct_per_dec"]
    diff = r["drift_pct_per_dec"] - G30_DRIFT[0]
    out["g30_desert_drift"] = {"window": [a, b], "G52_fit_pct_per_dec": r["drift_pct_per_dec"], "G52_ci95": ci_here, "G30_recomputed": g30t,
                               "registered": list(G30_DRIFT), "diff_G52_minus_registered": diff,
                               "within_G52_interval": bool(abs(diff) <= ci_here), "within_quadrature_interval": bool(abs(diff) <= np.hypot(ci_here, G30_DRIFT[1])),
                               "slope_equals_G30_recomputed_to_1e-6": bool(abs(r["drift_pct_per_dec"] - g30t["slope"]) < 1e-6)}
    print(f"verify G30 desert drift Jul 2011-Dec 2019: G52 fit {r['drift_pct_per_dec']:+.4f} +- {ci_here:.4f} (1.96 se, r1 {r['r1']:.3f}); G30 recomputed {g30t['slope']:+.4f} +- {g30t['ci95']:.4f}; "
          f"registered {G30_DRIFT[0]:+.2f} +- {G30_DRIFT[1]:.2f}; slope equal to G30: {out['g30_desert_drift']['slope_equals_G30_recomputed_to_1e-6']}", flush=True)
    ok &= out["g30_desert_drift"]["slope_equals_G30_recomputed_to_1e-6"] and abs(diff) <= g35.TOL
    # 3. recovery of a known step and drift
    out["synthetic_recovery"] = synthetic_recovery()
    sr = out["synthetic_recovery"]
    print(f"verify recovery: noiseless c {sr['noiseless']['c_pct']:+.4f} (injected {sr['injected_c_pct']:+.2f}) b {sr['noiseless']['b_pct_per_dec']:+.4f} "
          f"(injected {sr['injected_b_pct_per_dec']:+.2f}); with gaps c {sr['noiseless_with_gaps']['c_pct']:+.4f} b {sr['noiseless_with_gaps']['b_pct_per_dec']:+.4f}; "
          f"noisy mean c {sr['noisy_400_AR1_0.4']['mean_c_pct']:+.4f} sd {sr['noisy_400_AR1_0.4']['sd_c_pct']:.4f} mean se {sr['noisy_400_AR1_0.4']['mean_se_c_pct']:.4f} "
          f"coverage {sr['noisy_400_AR1_0.4']['coverage_of_c_by_1.96se']:.3f}  pass {sr['passed']}", flush=True)
    ok &= sr["passed"]
    out["passed"] = bool(ok)
    return out


def require_verify():
    if not read(VERIFY).get("passed"):
        raise SystemExit("stored verification has not passed: run `verify` first")


# ------------------------------------------------------------------------------------------------ power
def resid_params(y, months):
    """Variance and lag-1 autocorrelation of the residuals after removing calendar-month means and a linear trend (no step)."""
    r = fit(y, months, None, True)
    yy = dse_np(np.asarray(y, float), months)
    ok = np.isfinite(yy)
    t = np.arange(yy.size) / 120.0
    X = np.column_stack([np.ones(yy.size), t])[ok]
    beta, *_ = np.linalg.lstsq(X, yy[ok], rcond=None)
    res = np.full(yy.size, np.nan)
    res[ok] = yy[ok] - X @ beta
    pair = ok[:-1] & ok[1:]
    r1 = float(np.corrcoef(res[:-1][pair], res[1:][pair])[0, 1])
    return {"var": float(res[ok] @ res[ok] / (ok.sum() - 2)), "sd": float(np.sqrt(res[ok] @ res[ok] / (ok.sum() - 2))), "r1_raw": r1,
            "r1_used": float(min(max(r1, 0.0), 0.99)), "n": int(ok.sum()), "res": res}


def simulate(par, masks, months, si, steps, rng, corr=None):
    """AR(1) series (one per key) over the full grid with the real gap mask; steps: {key: true step}; corr: innovation correlation matrix over keys or None."""
    keys = list(par)
    n = months.size
    K = len(keys)
    L = np.eye(K) if corr is None else np.linalg.cholesky(corr)
    z = rng.standard_normal((n, K)) @ L.T
    x = np.zeros((n, K))
    for j, k in enumerate(keys):
        r, sd = par[k]["r1_used"], par[k]["sd"]
        x[0, j] = sd * z[0, j]
        for i in range(1, n):
            x[i, j] = r * x[i - 1, j] + sd * np.sqrt(1 - r * r) * z[i, j]
    H = (np.arange(n) >= si).astype(float)
    return {k: np.where(masks[k], x[:, j] + steps[k] * H, np.nan) for j, k in enumerate(keys)}


def power():
    require_verify()
    t0 = time.time()
    rn, band = PRIMARY_REGION, PRIMARY_BAND
    pre_end = "2015-12"
    Spre = series_set(rn, band, START, pre_end)             # residual characterisation: Mar 2003-Dec 2015 only
    Sful = series_set(rn, band, START, END_PRIMARY)         # only its gap pattern is used
    par = {k: resid_params(Spre[k], Spre["months"]) for k in "CMD"}
    masks = {k: np.isfinite(Sful[k]) for k in "CMD"}
    months = Sful["months"]
    si = step_index(START, END_PRIMARY, STEP_DATE)
    step_C = -0.0102                                         # G35's CERES step, -1.02 % of ln albedo
    steps = {"C": step_C, "M": S_REGISTERED * step_C, "D": 0.0}
    both = np.isfinite(par["C"]["res"]) & np.isfinite(par["M"]["res"]) & np.isfinite(par["D"]["res"])
    cm = np.corrcoef(np.vstack([par[k]["res"][both] for k in "CMD"]))
    out = {"design": {"model": "calendar-month means removed, then a + b t + c H(t >= 2016-01); series C, M, D simulated as independent AR(1) (registered), "
                               "plus a sensitivity with innovations correlated as the pre-2016 residuals are",
                      "residual_period": [START, pre_end], "simulated_period": [START, END_PRIMARY], "n_sim": N_SIM, "seed": SEED,
                      "true_steps_pct": {k: 100 * v for k, v in steps.items()}, "s": S_REGISTERED, "gate_median_ci_f_max": GATE_CI,
                      "gap_pattern": {k: int((~masks[k]).sum()) for k in "CMD"}, "n_months": int(months.size)},
           "residual_parameters_pre2016": {k: {kk: vv for kk, vv in v.items() if kk != "res"} for k, v in par.items()},
           "pre2016_residual_correlation_CMD": cm.tolist()}
    print("residual parameters (Mar 2003-Dec 2015):", {k: (round(par[k]['sd'] * 100, 3), round(par[k]['r1_raw'], 3), par[k]['n']) for k in par}, "(sd %, r1 raw, n)", flush=True)
    print("pre-2016 residual correlation C,M,D:", np.round(cm, 3).tolist(), flush=True)
    for label, corr in (("independent_registered", None), ("correlated_sensitivity", cm)):
        rng = np.random.default_rng(SEED)
        ci, cip, fs, vs, vps, cC_neg = [], [], [], [], [], []
        for _ in range(N_SIM):
            X = simulate(par, masks, months, si, steps, rng, corr)
            fC, fM, fD = (fit(X[k], months, si, True) for k in "CMD")
            pr = fit(X["M"] - X["D"], months, si, True)
            f, c = f_and_ci(fC["c"], fC["se_c"], fM["c"], fM["se_c"], fD["c"], fD["se_c"], S_REGISTERED)
            fp, cp = f_and_ci(fC["c"], fC["se_c"], pr["c"], pr["se_c"], 0.0, 0.0, S_REGISTERED)
            fs.append(f); ci.append(c); cip.append(cp)
            vs.append(verdict(f, c, fC["c"], fC["se_c"])); vps.append(verdict(fp, cp, fC["c"], fC["se_c"]))
        ci, cip, fs = np.array(ci), np.array(cip), np.array(fs)
        freq = lambda v: {k: v.count(k) / N_SIM for k in sorted(set(v))}
        out[label] = {"median_ci_f": float(np.median(ci)), "ci_f_5_95": [float(np.percentile(ci, 5)), float(np.percentile(ci, 95))],
                      "median_f": float(np.median(fs)), "f_5_95": [float(np.percentile(fs, 5)), float(np.percentile(fs, 95))],
                      "verdict_frequency": freq(vs), "paired": {"median_ci_f": float(np.median(cip)), "ci_f_5_95": [float(np.percentile(cip, 5)), float(np.percentile(cip, 95))],
                                                                "verdict_frequency": freq(vps)}}
        print(f"power [{label}]: median ci(f) {np.median(ci):.3f} (5-95 % {np.percentile(ci, 5):.3f}-{np.percentile(ci, 95):.3f}); median f {np.median(fs):+.3f}; verdicts {freq(vs)}; "
              f"paired median ci {np.median(cip):.3f}, verdicts {freq(vps)}", flush=True)
    out["median_ci_f"] = out["independent_registered"]["median_ci_f"]
    out["run_allowed"] = bool(out["median_ci_f"] <= GATE_CI)
    out["decision"] = ("run allowed: median ci(f) <= 0.5" if out["run_allowed"] else
                       "run NOT made: median ci(f) > 0.5; the test is reported as unable to decide")
    out["wall_seconds"] = time.time() - t0
    print("POWER GATE:", out["decision"], flush=True)
    return out


def require_power():
    p = read(POWER)
    if not p or not (p.get("median_ci_f", 9e9) <= GATE_CI):
        raise SystemExit("power.json is absent or its median ci(f) exceeds 0.5: the run is not made (G52 power gate)")


# ------------------------------------------------------------------------------------------------ run
CONFIGS = {  # name: (region, band, period end, step date, drift)
    "primary": (PRIMARY_REGION, PRIMARY_BAND, END_PRIMARY, STEP_DATE, True),
    "broadband": (PRIMARY_REGION, "broadband", END_PRIMARY, STEP_DATE, True),
    "step_2015-07": (PRIMARY_REGION, PRIMARY_BAND, END_PRIMARY, "2015-07", True),
    "step_2016-07": (PRIMARY_REGION, PRIMARY_BAND, END_PRIMARY, "2016-07", True),
    "period_to_2022-09": (PRIMARY_REGION, PRIMARY_BAND, END_2022, STEP_DATE, True),
    "ocean_40-60N": ("ocean_40-60N", PRIMARY_BAND, END_PRIMARY, STEP_DATE, True),
    "ocean_20S-20N": ("ocean_20S-20N", PRIMARY_BAND, END_PRIMARY, STEP_DATE, True),
    "no_drift_term": (PRIMARY_REGION, PRIMARY_BAND, END_PRIMARY, STEP_DATE, False),
}


def run():
    require_verify()
    require_power()
    t0 = time.time()
    res = {"configs": {}, "model": "y = a + b t + c H(t >= step date) + e; calendar-month means over the fit period removed; ln-albedo; step and se in % of ln albedo, drift in % per decade"}
    for name, (rn, band, end, sd, drift) in CONFIGS.items():
        S = series_set(rn, band, START, end)
        s = slope_s(rn, band)
        r = analyse(S, step_index(START, end, sd), s, drift)
        r["config"] = {"region": rn, "band": band, "period": [START, end], "step_date": sd, "drift_term": drift}
        res["configs"][name] = pctfmt(r)
        print(f"[{name}] c_C {100*r['C']['c']:+.3f}+-{196*r['C']['se_c']:.3f}  c_M {100*r['M']['c']:+.3f}+-{196*r['M']['se_c']:.3f}  c_D {100*r['D']['c']:+.3f}+-{196*r['D']['se_c']:.3f}  "
              f"s {s:.3f}  f {r['f']:+.2f}+-{r['ci95']:.2f} {r['verdict']} | paired f {r['f_paired']:+.2f}+-{r['ci95_paired']:.2f} {r['verdict_paired']}", flush=True)
    P = res["configs"]["primary"]
    cC, cM, cD = P["C"], P["M"], P["D"]
    ci_D = 1.96 * cD["se_c"]
    exceeds = bool(abs(cD["c"]) - ci_D > 0 and abs(cD["c"]) > 0.5 * abs(cM["c"]))
    ver = read(VERIFY)["g30_desert_drift"]
    bD, ciD = cD["drift_pct_per_dec"], 1.96 * cD["se_drift_pct_per_dec"]
    res["falsifiers"] = {
        "desert_step_interval_excludes_0_and_exceeds_half_of_c_M": {"c_D_pct": cD["c"], "ci95_pct": ci_D, "c_M_pct": cM["c"], "tripped": exceeds},
        "desert_drift_over_whole_period_vs_G30": {"b_D_whole_record_fit_pct_per_dec": bD, "ci95": ciD, "G30_registered": list(G30_DRIFT),
                                                    "differs_by_more_than_its_interval": bool(abs(bD - G30_DRIFT[0]) > ciD),
                                                    "note": "registered check is on the same window; that fit (verify) gave " + json.dumps(ver, default=float)},
        "c_C_not_negative_with_interval": bool(not (cC["c"] + 1.96 * cC["se_c"] < 0)),
    }
    res["primary"] = {"region": PRIMARY_REGION, "band": PRIMARY_BAND, "f": P["f"], "ci95": P["ci95"], "verdict": P["verdict"],
                      "f_paired": P["f_paired"], "ci95_paired": P["ci95_paired"], "verdict_paired": P["verdict_paired"]}
    res["meta"] = {"wall_seconds": time.time() - t0}
    print("PRIMARY", json.dumps(res["primary"], default=float), "FALSIFIERS", json.dumps(res["falsifiers"], default=float), flush=True)
    write(RESULT, res)
    runlog.write(OD, {"inputs": ["data/extract/misr_mal_spec", "data/raw/ceres_ebaf_ed4.2.1", "outputs/g52/verify.json", "outputs/g52/power.json"]}, {"stage": "run"})


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    if stage == "verify":
        v = verify()
        write(VERIFY, v)
        print(f"VERIFY: {'PASS' if v['passed'] else 'FAIL'}", flush=True)
        runlog.write(OD / "verify_log", {"inputs": ["data/extract/misr_mal_spec", "data/raw/ceres_ebaf_ed4.2.1", "outputs/g35/independent_step.json"]}, {"stage": "verify"})
        raise SystemExit(0 if v["passed"] else 1)
    if stage == "power":
        p = power()
        write(POWER, p)
        runlog.write(OD / "power_log", {"inputs": ["data/extract/misr_mal_spec", "data/raw/ceres_ebaf_ed4.2.1", "outputs/g52/verify.json"]}, {"stage": "power"})
        return
    if stage == "run":
        run()
        return
    raise SystemExit("usage: g52_step_misr.py verify | power | run")


if __name__ == "__main__":
    main()
