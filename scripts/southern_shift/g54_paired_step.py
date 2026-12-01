"""G54 (pre-registered in docs/analysis_plan.md, 2026-11-17T10:03:06Z): does the 2016 southern step survive in CERES/MISR footprint pairs?

Footprints: misr_tc (An 672 nm BRF, >= 25/49 valid pixels, An VZA < 30 deg) joined to ssf_terra, as G1b (scripts/low_cloud_dimming/g1b_misr_test.py,
imported unchanged: load_joined, prepare, run_period). Ocean 40-60 S (as stored), Mar 2003-Dec 2019 (primary), to Dec 2022 (sensitivity).
Per footprint: c = ln(L_CERES / mu0) (G1b's ln_ceres_refl) and q = c - ln BRF672 = ln((L_CERES/mu0) / BRF_MISR).
Model, each of c and q, on the G1b bin-day cells (geometry x tau bin x 15 deg latitude x class, ln tau covariate, weights = footprint counts):
    value = bin FE + b t + s H(t >= 2016-01) + gamma ln tau + e
Standard errors: by-month block bootstrap (1000 draws, seed 20261117; one footprint day per month, so a month is a day block), draws shared by c and q.
f = 1 - s_q / s_c; ci = half the 2.5-97.5 % range of the bootstrap f. Decision (low class, primary): "real" if f - ci > 0.5; "CERES artefact" if
f + ci < 0.5; else "undetermined"; no verdict unless s_c is negative with its 95 % interval.

Stages (`.venv/bin/python scripts/southern_shift/g54_paired_step.py verify | power | run`):
  verify  (i) G1b/G1j join counts and low-class / low-DCC CERES-over-MISR reflectance trends reproduced from the same join (Terra, 2003-2019, 60S-60N);
          (ii) the month-block FEMulti estimator reproduces the same trends and recovers an exact synthetic step/trend; (iii) footprint counts per month at 40-60 S.
  power   registered power check from Mar 2003-Dec 2015 footprints only; writes outputs/g54/power.json with run_allowed. Estimates no step on real data.
  run     refuses unless verify passed and run_allowed.
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, sys, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_d) for _d in sorted((ROOT / "scripts").iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g1b_misr_test as g1b
from p1e_ssf_test import TAU_EDGES
from darkening.febootstrap import FEMulti
from darkening.config import OUT
from darkening import runlog

warnings.filterwarnings("ignore", category=RuntimeWarning)
OD = OUT / "g54"
VERIFY, POWER, RESULT = OD / "verify.json", OD / "power.json", OD / "step_paired.json"
SEED, NB, N_SIM = 20261117, 1000, 1000
GATE_CI = 0.5
S_C_TRUE = -0.0102                       # registered step in ln reflectance (-1.02 %)
T0_DATA = "2003-03-01"
END_PRIMARY, END_2022 = "2020-01-01", "2023-01-01"      # exclusive
STEP_MI = (2016 - 2003) * 12             # month index (0 = Jan 2003) of the first month with H = 1
LAT_SOUTH = (-60.0, -40.0)
LAT_TROP = (-20.0, 20.0)


def jdump(o):
    return json.loads(json.dumps(o, default=float))


def read(p):
    return json.loads(p.read_text()) if p.exists() else {}


def write(p, d):
    OD.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(jdump(d), indent=1))


# ---------------------------------------------------------------------------------------------- data
def jd(date):
    return (pd.Timestamp(date) - pd.Timestamp("1970-01-01")).days + 2440587.5


def subset(df, cls, lat, t0=T0_DATA, t1=END_PRIMARY):
    return df[(df.cls == cls) & (df.lat >= lat[0]) & (df.lat < lat[1]) & (df.time >= jd(t0)) & (df.time < jd(t1))]


def cells(d):
    """G1b bin-day cells (g1b.prepare, unchanged) plus q, month index and the step regressor."""
    g = g1b.prepare(d)
    g["c"] = g.ln_ceres_refl
    g["q"] = g.ln_ceres_refl - g.ln_misr672
    g["cov"] = g.ln_tau
    g["mi"] = (g.day.dt.year - 2003) * 12 + g.day.dt.month - 1
    g["H"] = (g.mi >= STEP_MI).astype(float)
    g["yr"] = g.mi.astype(int)                     # block label for FEMulti = month index
    return g


def month_draws(g, rng, nb=NB):
    """Month-block multiplicities on the month axis 0..max(mi) (months without footprints stay 0)."""
    n_axis = int(g.mi.max()) + 1
    pm = np.sort(g.mi.unique())
    cnt = rng.multinomial(len(pm), np.full(len(pm), 1.0 / len(pm)), size=nb)
    m = np.zeros((nb, n_axis)); m[:, pm] = cnt
    return m, n_axis


def fit_cells(g, nb=NB, seed=SEED, step=True):
    """Point estimates and month-block bootstrap of (b, s) for c and q. b per decade and s in ln units x 100 (%)."""
    rng = np.random.default_rng(seed)
    m, n_axis = month_draws(g, rng, nb)
    X = ["year", "H", "cov"] if step else ["year", "cov"]
    F = FEMulti(g, ["c", "q"] + X, years=np.arange(n_axis))
    def one(mm):
        C = F.cov(mm)
        out = {}
        for y in ("c", "q"):
            iy, ix = F.cols.index(y), [F.cols.index(x) for x in X]
            beta = np.linalg.solve(C[np.ix_(ix, ix)], C[ix, iy])
            out[y] = {"b": 1000 * beta[0]} | ({"s": 100 * beta[1]} if step else {})
        return out
    pt = one(None)
    bs = [one(mm) for mm in m]
    return pt, bs


def pct(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def decide(s_c, s_c_ci, f, ci):
    if not (s_c_ci[1] < 0):
        return "no verdict (s_c not negative with its interval)"
    if f - ci > GATE_CI:
        return "the step is in MISR (real)"
    if f + ci < GATE_CI:
        return "CERES artefact"
    return "undetermined"


def analyse(g):
    pt, bs = fit_cells(g)
    sc, sq = np.array([b["c"]["s"] for b in bs]), np.array([b["q"]["s"] for b in bs])
    f_pt = 1 - pt["q"]["s"] / pt["c"]["s"]
    with np.errstate(all="ignore"):
        fb = 1 - sq / sc
    ci = float(0.5 * (np.nanpercentile(fb, 97.5) - np.nanpercentile(fb, 2.5)))
    r = {"n_footprints": int(g.n.sum()), "n_months": int(g.mi.nunique()),
         "s_c_pct": {"est": pt["c"]["s"], "ci95": pct(sc)}, "s_q_pct": {"est": pt["q"]["s"], "ci95": pct(sq)},
         "b_c_pct_per_dec": {"est": pt["c"]["b"], "ci95": pct([b["c"]["b"] for b in bs])},
         "b_q_pct_per_dec": {"est": pt["q"]["b"], "ci95": pct([b["q"]["b"] for b in bs])},
         "f": float(f_pt), "ci_f": ci, "f_percentiles_2.5_97.5": [float(np.nanpercentile(fb, 2.5)), float(np.nanpercentile(fb, 97.5))],
         "s_m_pct_implied": {"est": pt["c"]["s"] - pt["q"]["s"], "ci95": pct(sc - sq)}}
    r["verdict"] = decide(pt["c"]["s"], r["s_c_pct"]["ci95"], f_pt, ci)
    return r


# ---------------------------------------------------------------------------------------------- verify
def verify():
    t0 = time.time()
    df, counts = g1b.load_joined()
    v = {"passed": False, "checks": {}}
    ref = json.loads((OUT / "g1b" / "misr_test.json").read_text())
    ref_j = json.loads((OUT / "g1j" / "misr_scene.json").read_text())
    c1 = jdump(counts) == ref["counts"]
    v["checks"]["join_counts_equal_G1b"] = {"now": counts, "stored": ref["counts"], "ok": bool(c1)}
    # (i) G1b/G1j reproduction via the unchanged G1b code path (period 2003-2019, 60S-60N)
    r = g1b.run_period(df, 2003, 2019)
    st, sj = ref["periods"]["2003-2019"], ref_j["periods"]["2003-2019"]["units_corrected"]
    pairs = {
        "low_M2r_pct_per_dec (G1b stored)": (r["low"]["M2r"]["pct_per_decade"], st["low"]["M2r"]["pct_per_decade"]),
        "low_CRr_pct_per_dec (G1b stored)": (r["low"]["C_Rr"]["pct_per_decade"], st["low"]["C_Rr"]["pct_per_decade"]),
        "low_minus_dcc_M2r (G1b stored)": (r["low_minus_dcc"]["M2r"]["pct_per_decade"], st["low_minus_dcc"]["M2r"]["pct_per_decade"]),
        "low_minus_dcc_M2r (G1j units_corrected M2r_at_modis_tau)": (r["low_minus_dcc"]["M2r"]["pct_per_decade"], sj["M2r_at_modis_tau"]["pct_per_decade"]),
    }
    v["checks"]["g1b_reproduction"] = {k: {"now": a, "stored": b, "abs_diff": abs(a - b), "ok": bool(abs(a - b) < 1e-3)} for k, (a, b) in pairs.items()}
    v["checks"]["g1b_reproduction"]["low_M2r_ci95_now_vs_stored"] = {"now": r["low"]["M2r"]["ci95"], "stored": st["low"]["M2r"]["ci95"]}
    ci_ok = bool(np.allclose(r["low"]["M2r"]["ci95"], st["low"]["M2r"]["ci95"], atol=1e-3))
    v["checks"]["g1b_reproduction"]["ci_ok"] = ci_ok
    # (ii) the month-block FEMulti estimator reproduces the trend of the same cells (point estimates only, no step)
    d = df[(df.cls == 1) & (df.time >= jd("2003-01-01")) & (df.time < jd("2020-01-01"))]
    g = cells(d)
    F = FEMulti(g, ["q", "c", "year", "cov"], years=np.arange(int(g.mi.max()) + 1))
    C = F.cov()
    ix = [F.cols.index("year"), F.cols.index("cov")]
    est = {y: 1000 * np.linalg.solve(C[np.ix_(ix, ix)], C[ix, F.cols.index(y)])[0] for y in ("q", "c")}
    v["checks"]["femulti_point_equals_G1b"] = {"q_now": est["q"], "q_stored": st["low"]["M2r"]["pct_per_decade"],
                                              "c_now": est["c"], "c_stored": st["low"]["C_Rr"]["pct_per_decade"],
                                              "ok": bool(abs(est["q"] - st["low"]["M2r"]["pct_per_decade"]) < 1e-3 and abs(est["c"] - st["low"]["C_Rr"]["pct_per_decade"]) < 1e-3)}
    # exact synthetic recovery on the real 40-60S cell structure (synthetic y; no real step estimated)
    gs = cells(subset(df, 1, LAT_SOUTH))
    rng = np.random.default_rng(1)
    bin_eff = pd.Series(rng.normal(size=gs.bin.nunique()), index=gs.bin.unique())
    gs["c"] = bin_eff.reindex(gs.bin).values + 0.002 * (gs.year - 2012.0) + (-0.0102) * gs.H + 0.3 * gs["cov"]
    gs["q"] = bin_eff.reindex(gs.bin).values + 0.001 * (gs.year - 2012.0) + 0.0 * gs.H - 0.2 * gs["cov"]
    Fs = FEMulti(gs, ["c", "q", "year", "H", "cov"], years=np.arange(int(gs.mi.max()) + 1))
    Cs = Fs.cov(); ix = [Fs.cols.index(x) for x in ("year", "H", "cov")]
    bc = np.linalg.solve(Cs[np.ix_(ix, ix)], Cs[ix, Fs.cols.index("c")]); bq = np.linalg.solve(Cs[np.ix_(ix, ix)], Cs[ix, Fs.cols.index("q")])
    v["checks"]["synthetic_recovery_exact"] = {"c": bc.tolist(), "c_true": [0.002, -0.0102, 0.3], "q": bq.tolist(), "q_true": [0.001, 0.0, -0.2],
                                               "ok": bool(np.allclose(bc, [0.002, -0.0102, 0.3], atol=1e-8) and np.allclose(bq, [0.001, 0.0, -0.2], atol=1e-8))}
    # (iii) footprint counts per month, 40-60 S ocean, Mar 2003-Dec 2019 (all 203 months of the window; absent months count as 0)
    allm = pd.period_range("2003-03", "2019-12", freq="M")
    out = {}
    for name, sel in (("low_primary", subset(df, 1, LAT_SOUTH)), ("dcc", subset(df, 2, LAT_SOUTH)),
                      ("all_cloudy_and_clear", df[(df.lat >= LAT_SOUTH[0]) & (df.lat < LAT_SOUTH[1]) & (df.time >= jd(T0_DATA)) & (df.time < jd(END_PRIMARY))])):
        mo = pd.to_datetime(sel.time - 2440587.5, unit="D").dt.to_period("M").value_counts().reindex(allm, fill_value=0)
        out[name] = {"n_months": int(len(allm)), "n_months_below_30": int((mo < 30).sum()), "frac_below_30": float((mo < 30).mean()),
                     "n_months_zero": int((mo == 0).sum()), "zero_months": [str(p) for p in mo.index[mo == 0]],
                     "median": float(mo.median()), "min": int(mo.min()), "max": int(mo.max()), "total": int(mo.sum()),
                     "exceeds_registered_20pct_rule": bool((mo < 30).mean() > 0.20)}
    v["checks"]["footprints_per_month_40_60S"] = out
    v["passed"] = bool(c1 and all(x["ok"] for k, x in v["checks"]["g1b_reproduction"].items() if isinstance(x, dict) and "ok" in x) and ci_ok
                       and v["checks"]["femulti_point_equals_G1b"]["ok"] and v["checks"]["synthetic_recovery_exact"]["ok"])
    v["wall_seconds"] = time.time() - t0
    return v


# ---------------------------------------------------------------------------------------------- power
def footprint_residuals(d):
    """Footprint-level bin-FE regression of c and q on (t, ln tau); returns month key, n, residuals."""
    x = d.copy()
    dt = pd.to_datetime(x.time - 2440587.5, unit="D")
    x["mi"] = (dt.dt.year - 2003) * 12 + dt.dt.month - 1
    mu = np.log(np.cos(np.deg2rad(x.sza)))
    x["c"] = np.log(x.sw_rad) - mu
    x["q"] = x.c - np.log(x.brf672)
    x["t"] = (dt.dt.year + (dt.dt.day_of_year - 0.5) / 365.25 - 2012.0) / 10.0     # decades
    x["lt"] = np.log(x.tau)
    tbin = np.digitize(x.tau, TAU_EDGES)
    x["bin"] = (x.sza // 10).astype(int) * 10**7 + (x.vza // 10).astype(int) * 10**5 + (x.raa // 30).astype(int) * 10**3 + tbin * 10**2 + ((x.lat + 90) // 15).astype(int)
    for a in ("c", "q", "t", "lt"):
        x[a + "d"] = x[a] - x.groupby("bin")[a].transform("mean")
    Z = np.column_stack([x.td.values, x.ltd.values])
    res, betas = {}, {}
    for a in ("c", "q"):
        betas[a], *_ = np.linalg.lstsq(Z, x[a + "d"].values, rcond=None)
        res[a] = x[a + "d"].values - Z @ betas[a]
    return x, res, betas


def batched_wls(y, w, X, m):
    """y (T, K) responses, w (T) weights, X (T, p), m (B, T) block multiplicities -> coefficients (B, p, K)."""
    W = m * w[None, :]
    p = X.shape[1]
    XX = np.einsum("ti,tj->tij", X, X).reshape(len(w), p * p)
    A = (W @ XX).reshape(-1, p, p)
    Xy = np.einsum("ti,tk->tik", X, y).reshape(len(w), p * y.shape[1])
    B = (W @ Xy).reshape(-1, p, y.shape[1])
    return np.linalg.solve(A, B)


def power():
    t0 = time.time()
    df, _ = g1b.load_joined()
    # real observed design: month counts of low-class 40-60S footprints over the full primary window (counts only)
    full = subset(df, 1, LAT_SOUTH)
    mi_full = (pd.to_datetime(full.time - 2440587.5, unit="D").dt.year - 2003) * 12 + pd.to_datetime(full.time - 2440587.5, unit="D").dt.month - 1
    n_by_mi = mi_full.value_counts().sort_index()
    # residual parameters: Mar 2003-Dec 2015 only
    pre = subset(df, 1, LAT_SOUTH, T0_DATA, "2016-01-01")
    x, res, betas = footprint_residuals(pre); beta_c = betas['c']
    E = np.column_stack([res["c"], res["q"]])
    mi = x.mi.values
    months = np.unique(mi)
    idx = np.searchsorted(months, mi)
    n_t = np.bincount(idx).astype(float)
    sums = np.vstack([np.bincount(idx, weights=E[:, k]) for k in range(2)]).T
    mean_t = sums / n_t[:, None]
    N, nm = len(E), len(months)
    dev = E - mean_t[idx]
    Sw = dev.T @ dev / (N - nm)                                    # within-month footprint covariance (2x2)
    outer = np.einsum("ti,tj->tij", mean_t, mean_t)
    Sb = (outer - Sw[None] / n_t[:, None, None]).mean(0)           # between-month covariance, method of moments
    neg = bool(Sb[0, 0] <= 0 or Sb[1, 1] <= 0)
    d_ = np.maximum(np.diag(Sb), 1e-14)
    Sb_use = Sb.copy(); Sb_use[0, 0], Sb_use[1, 1] = d_[0], d_[1]
    rho = float(np.clip(Sb_use[0, 1] / np.sqrt(d_[0] * d_[1]), -0.99, 0.99)); Sb_use[0, 1] = Sb_use[1, 0] = rho * np.sqrt(d_[0] * d_[1])
    # lag-1 autocovariance of month means on consecutive months (white sampling noise drops out)
    mset = {int(m): i for i, m in enumerate(months)}
    r1 = []
    for k in range(2):
        a = [(mean_t[mset[m], k], mean_t[mset[m + 1], k]) for m in months if m + 1 in mset]
        a = np.array(a)
        r1.append(float(np.clip(np.mean(a[:, 0] * a[:, 1]) / d_[k], 0.0, 0.95)))
    r_use = float(np.mean(r1))
    params = {"residual_period": ["2003-03", "2015-12"], "n_footprints": int(N), "n_months": int(nm), "median_n_per_month": float(np.median(n_t)),
              "within_month_cov_footprint": Sw.tolist(), "between_month_cov_raw": Sb.tolist(), "between_month_cov_used": Sb_use.tolist(),
              "between_month_var_negative_floored": neg, "between_month_corr_c_q": rho, "lag1_autocorr_between_c_q": r1, "lag1_used": r_use,
              "sd_between_c_pct": float(100 * np.sqrt(d_[0])), "sd_between_q_pct": float(100 * np.sqrt(d_[1])),
              "sd_within_footprint_c_pct": float(100 * np.sqrt(Sw[0, 0])), "sd_within_footprint_q_pct": float(100 * np.sqrt(Sw[1, 1]))}
    # check of the month-level approximation: trend se of c from the full FE month-block bootstrap vs a month-mean regression (pre-2016 data, trend only)
    gc = cells(pre)
    pt, bs = fit_cells(gc, step=False)
    se_full = float(np.std([b["c"]["b"] for b in bs], ddof=1))
    yadj = x.cd.values - x.ltd.values * beta_c[1]               # ln tau effect from the joint (t, ln tau) fit, trend kept
    ym = np.bincount(idx, weights=yadj) / n_t
    tm = np.bincount(idx, weights=x.t.values) / n_t
    Xm = np.column_stack([np.ones(nm), tm])
    rng = np.random.default_rng(SEED)
    mm = rng.multinomial(nm, np.full(nm, 1.0 / nm), size=NB).astype(float)
    cb = batched_wls(ym[:, None], n_t, Xm, mm)[:, 1, 0]
    se_approx = float(np.std(100 * cb, ddof=1))
    approx_check = {"se_trend_c_pct_per_dec_full_FE_bootstrap": se_full, "se_trend_c_pct_per_dec_month_mean_approximation": se_approx,
                    "ratio_approx_over_full": se_approx / se_full}
    # simulation of the full design
    mi_all = np.arange(2 * 0 + 2, (2019 - 2003) * 12 + 12)          # Mar 2003 .. Dec 2019 month indices
    have = np.isin(mi_all, n_by_mi.index.values)
    mi_sim = mi_all[have]
    n_sim = n_by_mi.reindex(mi_sim).values.astype(float)
    T = len(mi_sim)
    tt = (mi_sim - 120.0) / 120.0                                  # decades about 2013
    Hs = (mi_sim >= STEP_MI).astype(float)
    X = np.column_stack([np.ones(T), tt, Hs])
    Lq = np.linalg.cholesky((1 - r_use ** 2) * Sb_use)
    Lb = np.linalg.cholesky(Sb_use); Lw = np.linalg.cholesky(Sw)
    gap = np.diff(mi_sim)                                          # AR(1) over calendar gaps: u carried over the gap with r^gap
    rng = np.random.default_rng(SEED)
    out = {}
    for label, f_true in (("f=1", 1.0), ("f=0", 0.0)):
        sc_l, f_l, ci_l, ver, scs = [], [], [], [], []
        for _ in range(N_SIM):
            u = np.zeros((T, 2)); u[0] = Lb @ rng.standard_normal(2)
            for i in range(1, T):
                rg = r_use ** gap[i - 1]
                u[i] = rg * u[i - 1] + np.sqrt(1 - rg ** 2) * (Lb @ rng.standard_normal(2))
            eps = (rng.standard_normal((T, 2)) @ Lw.T) / np.sqrt(n_sim)[:, None]
            yc = S_C_TRUE * Hs + u[:, 0] + eps[:, 0]
            yq = (1 - f_true) * S_C_TRUE * Hs + u[:, 1] + eps[:, 1]
            y = np.column_stack([yc, yq])
            m = rng.multinomial(T, np.full(T, 1.0 / T), size=NB).astype(float)
            beta = batched_wls(y, n_sim, X, m)                     # (B, 3, 2)
            b0 = batched_wls(y, n_sim, X, np.ones((1, T)))[0]
            sc_b, sq_b = 100 * beta[:, 2, 0], 100 * beta[:, 2, 1]
            s_c, s_q = 100 * b0[2, 0], 100 * b0[2, 1]
            fb = 1 - sq_b / sc_b
            ci = 0.5 * (np.nanpercentile(fb, 97.5) - np.nanpercentile(fb, 2.5))
            f = 1 - s_q / s_c
            ver.append(decide(s_c, pct(sc_b), f, ci)); sc_l.append(s_c); f_l.append(f); ci_l.append(ci)
        vc = pd.Series(ver).value_counts()
        out[label] = {"median_ci_f": float(np.median(ci_l)), "mean_s_c_pct": float(np.mean(sc_l)), "true_s_c_pct": 100 * S_C_TRUE,
                      "median_f": float(np.median(f_l)), "true_f": f_true, "verdict_frequency": {k: float(vc.get(k, 0) / N_SIM) for k in
                      ("the step is in MISR (real)", "CERES artefact", "undetermined", "no verdict (s_c not negative with its interval)")},
                      "ci_f_quartiles": [float(np.percentile(ci_l, 25)), float(np.percentile(ci_l, 75))]}
        print(label, json.dumps(out[label]), flush=True)
    med = float(np.median([out["f=1"]["median_ci_f"], out["f=0"]["median_ci_f"]]))
    res_ = {"design": {"model": "month-level approximation of the footprint FE model: monthly bin-adjusted means with within-month noise "
                       "Sw/n_t and a between-month AR(1) component (Sb, lag-1 r over calendar gaps) for c and q jointly; WLS on [1, t, H] with weights n_t; "
                       "month-block bootstrap 1000 draws per simulation; month counts n_t from the real low-class 40-60S design Mar 2003-Dec 2019",
                       "n_sim": N_SIM, "n_boot_per_sim": NB, "seed": SEED, "s_c_true_pct": 100 * S_C_TRUE, "n_months_simulated": int(T),
                       "ci_definition": "half of the 2.5-97.5 % range of the bootstrap f"},
            "residual_parameters_pre2016": params, "approximation_check_trend_se": approx_check, "scenarios": out,
            "median_ci_f_f1": out["f=1"]["median_ci_f"], "median_ci_f_f0": out["f=0"]["median_ci_f"],
            "gate_median_ci_f_max": GATE_CI,
            "run_allowed": bool(out["f=1"]["median_ci_f"] <= GATE_CI and out["f=0"]["median_ci_f"] <= GATE_CI),
            "note": "registered rule: run only if the median ci of f is <= 0.5; applied to both scenarios (f=1 and f=0)",
            "wall_seconds": time.time() - t0}
    return res_


# ---------------------------------------------------------------------------------------------- run
def require():
    v, p = read(VERIFY), read(POWER)
    if not v.get("passed"):
        raise SystemExit("G54 run refused: outputs/g54/verify.json missing or not passed")
    if not p.get("run_allowed"):
        raise SystemExit(f"G54 run refused: power gate not met (run_allowed={p.get('run_allowed')}, median ci(f) {p.get('median_ci_f_f1')}, {p.get('median_ci_f_f0')})")


def run():
    require()
    t0 = time.time()
    df, counts = g1b.load_joined()
    res = {"counts": counts, "configs": {}}
    configs = {
        "primary_low_40_60S_2003-03_2019-12": (1, LAT_SOUTH, END_PRIMARY),
        "sens_2022_low_40_60S": (1, LAT_SOUTH, END_2022),
        "dcc_40_60S_2019": (2, LAT_SOUTH, END_PRIMARY),
        "placebo_low_20S_20N_2019": (1, LAT_TROP, END_PRIMARY),
    }
    for name, (cls, lat, end) in configs.items():
        sub = subset(df, cls, lat, T0_DATA, end)
        if len(sub) == 0:
            res["configs"][name] = {"error": "no footprints of this class in this region", "n_footprints": 0}
            print(name, "no footprints", flush=True)
            continue
        g = cells(sub)
        try:
            r = analyse(g)
        except np.linalg.LinAlgError as e:
            r = {"error": f"singular fit: {e}", "n_footprints": int(g.n.sum())}
        res["configs"][name] = r
        print(name, json.dumps({k: r.get(k) for k in ("n_footprints", "s_c_pct", "s_q_pct", "f", "ci_f", "verdict", "error")}, default=float), flush=True)
    pl = res["configs"]["placebo_low_20S_20N_2019"]
    if "s_q_pct" in pl:
        lo, hi = pl["s_q_pct"]["ci95"]
        res["placebo_20S_20N_q_step"] = {"est": pl["s_q_pct"]["est"], "ci95": [lo, hi], "ci_excludes_0": bool(lo > 0 or hi < 0),
                                         "note": "registered falsifier 'excludes 0 by more than its interval' is ambiguous; both the 95 % interval exclusion and the estimate are reported"}
    res["primary"] = res["configs"]["primary_low_40_60S_2003-03_2019-12"]
    res["wall_seconds"] = time.time() - t0
    write(RESULT, res)
    runlog.write(OD, {"inputs": ["data/extract/misr_tc", "data/extract/ssf_terra", "outputs/g54/verify.json", "outputs/g54/power.json"]}, {"stage": "run", "seed": SEED, "n_boot": NB})


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    if stage == "verify":
        v = verify()
        write(VERIFY, v)
        print(f"VERIFY: {'PASS' if v['passed'] else 'FAIL'}", flush=True)
        runlog.write(OD / "verify_log", {"inputs": ["data/extract/misr_tc", "data/extract/ssf_terra", "outputs/g1b/misr_test.json", "outputs/g1j/misr_scene.json"]}, {"stage": "verify"})
        raise SystemExit(0 if v["passed"] else 1)
    if stage == "power":
        p = power()
        write(POWER, p)
        runlog.write(OD / "power_log", {"inputs": ["data/extract/misr_tc", "data/extract/ssf_terra"]}, {"stage": "power", "seed": SEED})
        print("run_allowed", p["run_allowed"], flush=True)
        return
    if stage == "run":
        run()
        return
    raise SystemExit("usage: g54_paired_step.py verify | power | run")


if __name__ == "__main__":
    main()
