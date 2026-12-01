"""G47: are the trend intervals of the paper calibrated? Coverage audit of darkening.stats.linear_trend and three alternatives.
Pre-registered in docs/analysis_plan.md (G47, 2026-11-14T15:20:18Z; sha256 in docs/prereg_hashes.txt).

Stages: verify | partA | partB   (partA refuses unless a verification result is stored and records whether it passed; partB refuses unless verify
stored as passed and outputs/g47/series_list.json and coverage.json exist).
  verify  registered verification items 1 and 2 (+ kernel checks); writes outputs/g47/verification.json.
  partA   coverage simulation (no data except the six F17 - AMSR2 residual series used only to FIT noise (ii)); writes outputs/g47/coverage.json.
  partB   interval recomputation for the series of outputs/g47/series_list.json (registered) and, labelled POST-HOC, for further series (docs/analysis_plan.md,
          'G47 correction before Part B'); writes outputs/g47/headline_intervals.json.
Run as its own systemd unit, one BLAS thread (numba kernels are single-threaded).

Methods (coverage of the true slope, 95 % intervals, slope per decade, monthly series starting in January):
  m1 darkening.stats.linear_trend as is (imported, not copied);
  m2 Prais-Winsten GLS, lag-1 by Yule-Walker on the OLS residuals, one iteration, t interval with n - 2 df;
  m3 moving-block bootstrap of the OLS residuals (block 12, 2000 resamples, percentile interval);
  m4 annual-mean regression (g46 annual_trend's rule: calendar years with >= 6 months, OLS on the year, t with n_years - 2 df).
Noise, unit marginal variance: (i) AR(1) phi 0.2/0.4/0.6/0.8; (ii) ARMA(1,1) matched to lag 1 and 2 of each of the six G46 F17 - AMSR2 residual series;
(iii) AR(1) with variance share 0.8 plus white noise of share 0.2, phi 0.2/0.4/0.6/0.8 for the AR part. n in 72/106/126/204; true slope 0 and 2 sd per decade;
5000 trials per cell; seed 20261116.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import hashlib, json, sys, time
from pathlib import Path

import numpy as np
from numba import njit
from scipy import stats as sps

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
from darkening.config import OUT, ROOT
from darkening.stats import linear_trend
from darkening import runlog

OD = OUT / "g47"
SEED = 20261116
NTRIAL = 5000
NBOOT = 2000
BLOCK = 12
NS = (72, 106, 126, 204)
SLOPES = (0.0, 2.0)                  # true slope, residual sd per decade
PHIS = (0.2, 0.4, 0.6, 0.8)
WHITE_SHARE = 0.2
BURN = 500
CAL = (0.93, 0.97)
METHODS = ("m1", "m2", "m3", "m4")
ELIGIBLE = ("m1", "m2", "m4")        # m3 is biased (correction of 2026-11-14T15:31:39Z) and not eligible as best-calibrated
MIN_MONTHS_PER_YEAR = 6              # as g46.MIN_MONTHS_PER_YEAR
REGIONS = ("40-60S", "20-40S", "20S-20N", "20-40N", "40-60N", "60S-60N")
PLAN = ROOT / "docs" / "analysis_plan.md"

IMPLEMENTATION_CHOICES = [
    "(iii): the registration gives the white share (0.2) but no phi: the same four phi values as (i) are used for the AR part (observed lag-1 = 0.8 phi).",
    "Every series has unit marginal variance; true slope 2 means 2 per decade = 2/120 per month. Slope-0 and slope-2 cells use independent noise (own seed per cell).",
    "Series start in January (annual method: years 0..; a last partial year enters with >= 6 months, as g46.annual_trend). The annual method regresses on the integer year, as g46 does.",
    "Block bootstrap: overlapping blocks of 12 (n - 11 start positions), ceil(n/12) blocks concatenated and truncated to n; y* = OLS fit + resampled OLS residuals; percentile interval 2.5/97.5 of the refitted slope.",
    "m2: rho = sum(e_t e_{t-1}) / sum(e_t^2) of the OLS residuals e (Yule-Walker lag 1); Prais-Winsten transform (first observation scaled by sqrt(1 - rho^2)) of y, the intercept column and the time column; GLS slope; s2 = RSS / (n - 2); t(0.975, n - 2).",
    "(ii) fit: residuals of the F17 - AMSR2 relative anomalies (g45.band_water, Jul 2012-Dec 2022, base 2013-2022, finite months in sequence as g46.p6_noise) about their OLS line; lag-k autocorrelation = corrcoef of the k-shifted residuals; phi = r2/r1; theta = the invertible root of the lag-1 moment equation.",
    "linear_trend raising ValueError (n_eff <= 2) is counted as a miss and the count stored.",
    "Verdict on linear_trend uses the slope-0 cells; the slope-2 cells are evaluated and stored beside it.",
    "Method with most calibrated cells (for Part B): counted over all cells and over slope-0 cells, both stored; ties broken by the smaller mean half-width relative to m1.",
]


def jd(o):
    return json.dumps(o, indent=1, default=float)


# ------------------------------------------------------------------------------------------------ kernels (numba, single thread)
@njit(cache=False)
def _arma_unit(z, phi, theta, n, burn, out):
    """x_t = phi x_{t-1} + z_t + theta z_{t-1}, burn-in `burn`, scaled to unit marginal variance. z: (trials, burn + n + 1)."""
    sd = np.sqrt((1.0 + 2.0 * phi * theta + theta * theta) / (1.0 - phi * phi))
    for i in range(z.shape[0]):
        x = 0.0
        zp = z[i, 0]
        for t in range(1, burn + n + 1):
            x = phi * x + z[i, t] + theta * zp
            zp = z[i, t]
            if t > burn:
                out[i, t - burn - 1] = x / sd


@njit(cache=False)
def _ols(y, n):
    tm = 0.5 * (n - 1)
    ym = 0.0
    for i in range(n):
        ym += y[i]
    ym /= n
    stt = 0.0
    sty = 0.0
    for i in range(n):
        d = i - tm
        stt += d * d
        sty += d * (y[i] - ym)
    b = sty / stt
    return ym, b, stt


@njit(cache=False)
def _m2(y, n, tcrit):
    """Prais-Winsten GLS slope per month and 95 % half-width (one iteration, Yule-Walker lag 1 of the OLS residuals)."""
    ym, b, stt = _ols(y, n)
    tm = 0.5 * (n - 1)
    num = 0.0
    den = 0.0
    e_prev = y[0] - ym - b * (0 - tm)
    den += e_prev * e_prev
    for i in range(1, n):
        e = y[i] - ym - b * (i - tm)
        num += e * e_prev
        den += e * e
        e_prev = e
    rho = num / den
    c0 = np.sqrt(1.0 - rho * rho)
    suu = 0.0; sux = 0.0; sxx = 0.0; suy = 0.0; sxy = 0.0
    for i in range(n):
        if i == 0:
            u = c0; x = c0 * (0 - tm); w = c0 * y[0]
        else:
            u = 1.0 - rho; x = (i - tm) - rho * (i - 1 - tm); w = y[i] - rho * y[i - 1]
        suu += u * u; sux += u * x; sxx += x * x; suy += u * w; sxy += x * w
    det = suu * sxx - sux * sux
    a = (sxx * suy - sux * sxy) / det
    g = (suu * sxy - sux * suy) / det
    rss = 0.0
    for i in range(n):
        if i == 0:
            u = c0; x = c0 * (0 - tm); w = c0 * y[0]
        else:
            u = 1.0 - rho; x = (i - tm) - rho * (i - 1 - tm); w = y[i] - rho * y[i - 1]
        r = w - a * u - g * x
        rss += r * r
    se = np.sqrt(rss / (n - 2) * suu / det)
    return g, tcrit * se


@njit(cache=False)
def _m3(y, n, nboot, block, out2):
    """Moving-block bootstrap of the OLS residuals; out2[0], out2[1] = 2.5 and 97.5 percentiles of the refitted slope (per month)."""
    ym, b, stt = _ols(y, n)
    tm = 0.5 * (n - 1)
    e = np.empty(n)
    tc = np.empty(n)
    for i in range(n):
        tc[i] = i - tm
        e[i] = y[i] - ym - b * tc[i]
    nb = (n + block - 1) // block
    nst = n - block + 1
    sl = np.empty(nboot)
    for k in range(nboot):
        acc = 0.0
        for j in range(nb):
            s = np.random.randint(0, nst)
            p = j * block
            m = min(block, n - p)
            for q in range(m):
                acc += tc[p + q] * e[s + q]
        sl[k] = b + acc / stt
    sl.sort()
    # np.percentile (linear interpolation)
    for w, q in ((0, 0.025), (1, 0.975)):
        pos = q * (nboot - 1)
        lo = int(np.floor(pos))
        hi = min(lo + 1, nboot - 1)
        out2[w] = sl[lo] + (pos - lo) * (sl[hi] - sl[lo])


@njit(cache=False)
def _m4(y, n, tcrit_by_ny, minm):
    """Annual-mean regression: slope per year, half-width (t from the table by number of years); (nan, nan) if fewer than 3 years."""
    nfull = n // 12
    rem = n - 12 * nfull
    ny = nfull + (1 if rem >= minm else 0)
    if ny < 3:
        return np.nan, np.nan
    ym = np.empty(ny)
    for k in range(ny):
        a = 12 * k
        z = min(12, n - a)
        s = 0.0
        for q in range(z):
            s += y[a + q]
        ym[k] = s / z
    xm = 0.5 * (ny - 1)
    mu = 0.0
    for k in range(ny):
        mu += ym[k]
    mu /= ny
    sxx = 0.0; sxy = 0.0
    for k in range(ny):
        sxx += (k - xm) ** 2; sxy += (k - xm) * (ym[k] - mu)
    b = sxy / sxx
    rss = 0.0
    for k in range(ny):
        r = ym[k] - mu - b * (k - xm)
        rss += r * r
    se = np.sqrt(rss / (ny - 2) / sxx)
    return b, tcrit_by_ny[ny] * se


@njit(cache=False)
def _seed(s):
    np.random.seed(s)


@njit(cache=False)
def _cell(Y, n, true_pm, tcrit_n2, tcrit_ny, nboot, block, minm, h2, h3, h4, c2, c3, c4):
    """Coverage flags and half-widths (per month; m3: interval ends) of m2, m3, m4 for every trial row of Y."""
    o = np.empty(2)
    for i in range(Y.shape[0]):
        y = Y[i]
        g, h = _m2(y, n, tcrit_n2)
        h2[i] = h
        c2[i] = abs(g - true_pm) <= h
        _m3(y, n, nboot, block, o)
        h3[i] = 0.5 * (o[1] - o[0])
        c3[i] = (o[0] <= true_pm) and (true_pm <= o[1])
        b, h = _m4(y, n, tcrit_ny, minm)
        h4[i] = h
        c4[i] = abs(b - true_pm * 12.0) <= h        # slope per year versus true per month x 12


# ------------------------------------------------------------------------------------------------ noise
def arma_theta(r1, phi):
    """Invertible MA coefficient of an ARMA(1,1) with AR coefficient phi and lag-1 autocorrelation r1 (moment equation, quadratic in theta)."""
    a = r1 - phi
    b = 2 * phi * r1 - 1 - phi * phi
    if abs(a) < 1e-12:
        return 0.0
    disc = b * b - 4 * a * a
    if disc < 0:
        raise ValueError(f"no real ARMA(1,1) with phi={phi:.3f}, r1={r1:.3f}")
    roots = [(-b + s * np.sqrt(disc)) / (2 * a) for s in (1, -1)]
    inv = [r for r in roots if abs(r) < 1]
    if len(inv) != 1:
        raise ValueError(f"no invertible root {roots}")
    return float(inv[0])


def arma_acf(phi, theta, k):
    """Theoretical autocorrelation of ARMA(1,1) at lags 1..k."""
    r1 = (1 + phi * theta) * (phi + theta) / (1 + 2 * phi * theta + theta ** 2)
    return [r1 * phi ** (j - 1) for j in range(1, k + 1)]


def f17_amsr2_acf():
    """Lag-1..3 autocorrelation of the six F17 - AMSR2 residual series (fit only; not a result). Same series as g46.p6_noise (all six bands)."""
    import g42_lidar_closure_global as g42
    import g45_joint_budget as g45
    Wd, lat = g45.water()
    out = {}
    for k in REGIONS:
        lo, hi = g42.BANDS6[k]
        a, _, _ = g45.band_water(Wd, lat, lo, hi, "2012-07-01", "2022-12-01", "f17", (2013, 2022))
        b, _, _ = g45.band_water(Wd, lat, lo, hi, "2012-07-01", "2022-12-01", "amsr2", (2013, 2022))
        d = (a - b).values
        d = d[np.isfinite(d)]
        t = np.arange(d.size)
        r = d - np.polyval(np.polyfit(t, d, 1), t)
        out[k] = {"n": int(d.size), "r": [float(np.corrcoef(r[:-j], r[j:])[0, 1]) for j in (1, 2, 3)]}
    return out


def noise_models():
    """Ordered list of (family, label, params). (ii) parameters are fitted here from the six real series."""
    models = [("i", f"AR1 phi={p}", {"phi": p, "theta": 0.0, "white": 0.0}) for p in PHIS]
    acf = f17_amsr2_acf()
    fit = {}
    for k in REGIONS:
        r1, r2, r3 = acf[k]["r"]
        phi = r2 / r1
        if not (-1 < phi < 1):
            raise ValueError(f"{k}: phi = r2/r1 = {phi:.3f} outside (-1, 1); registered fit undefined")
        th = arma_theta(r1, phi)
        fit[k] = {"n": acf[k]["n"], "sample_acf_1_2_3": acf[k]["r"], "phi": phi, "theta": th, "fitted_acf_1_2_3": arma_acf(phi, th, 3)}
        models.append(("ii", f"ARMA11 {k}", {"phi": phi, "theta": th, "white": 0.0}))
    models += [("iii", f"AR1 phi={p} + white {WHITE_SHARE}", {"phi": p, "theta": 0.0, "white": WHITE_SHARE}) for p in PHIS]
    return models, fit


def simulate(rng, par, n, slope_sd_per_dec, ntrial):
    z = rng.standard_normal((ntrial, BURN + n + 1))
    Y = np.empty((ntrial, n))
    _arma_unit(z, par["phi"], par["theta"], n, BURN, Y)
    if par["white"] > 0:
        Y = np.sqrt(1 - par["white"]) * Y + np.sqrt(par["white"]) * rng.standard_normal((ntrial, n))
    return Y + slope_sd_per_dec / 120.0 * np.arange(n)[None, :]


def tables(n):
    ny = n // 12 + (1 if n % 12 >= MIN_MONTHS_PER_YEAR else 0)
    t4 = np.zeros(max(ny, 3) + 1)
    for k in range(3, ny + 1):
        t4[k] = sps.t.ppf(0.975, k - 2)
    return float(sps.t.ppf(0.975, n - 2)), t4


def run_cell(rng, seed_nb, par, n, slope, ntrial=NTRIAL, nboot=NBOOT):
    """Coverage of every method in one cell. Returns {method: {coverage, mean_halfwidth, n_failed}} (half-widths per decade, unit-sd noise)."""
    Y = simulate(rng, par, n, slope, ntrial)
    true_pm = slope / 120.0
    h1 = np.full(ntrial, np.nan); c1 = np.zeros(ntrial, bool); failed = 0
    for i in range(ntrial):
        try:
            r = linear_trend(Y[i])
            h1[i] = r["ci95"]; c1[i] = abs(r["slope"] - slope) <= r["ci95"]
        except ValueError:
            failed += 1
    t2, t4 = tables(n)
    h2, h3, h4 = (np.empty(ntrial) for _ in range(3))
    c2, c3, c4 = (np.empty(ntrial, np.bool_) for _ in range(3))
    _seed(seed_nb)
    _cell(Y, n, true_pm, t2, t4, nboot, BLOCK, MIN_MONTHS_PER_YEAR, h2, h3, h4, c2, c3, c4)
    out = {"m1": (c1, h1 * 1.0), "m2": (c2, h2 * 120.0), "m3": (c3, h3 * 120.0), "m4": (c4, h4 * 10.0)}
    res = {}
    for m, (c, h) in out.items():
        res[m] = {"coverage": float(np.mean(c)), "mean_halfwidth": float(np.nanmean(h)), "n_failed": int(np.sum(~np.isfinite(h)))}
    res["m1"]["n_failed"] = failed
    return res


# ------------------------------------------------------------------------------------------------ verification
def gate_verified():
    vf = OD / "verification.json"
    return vf.exists() and bool(json.loads(vf.read_text()).get("passed"))


def verify():
    t0 = time.time()
    import darkening.stats as dstats
    v = {}
    # item 1a: the function used is the repository's (imported object, not a copy)
    v["item1a_same_function"] = {"module": linear_trend.__module__, "file": sys.modules[linear_trend.__module__].__file__, "identical_object": linear_trend is dstats.linear_trend,
                                 "passed": bool(linear_trend is dstats.linear_trend and linear_trend.__module__ == "darkening.stats")}
    # item 1b: reproduces the stored slope and ci95 of a committed JSON exactly (G16 trend -> linear_trend; outputs/g16/misr_pattern.json), tolerance 1e-9
    import g16_misr_pattern as g16
    import g27_outside_checks as g27
    d = g16.load()
    ref = json.loads(g27.G16_JSON.read_text())
    rows, mx = {}, 0.0
    for pname, (a, b) in g16.PERIODS.items():
        r = g27.contrasts_g16(d, a, b)
        for src in ("misr", "ceres"):
            for c in ("SH_minus_trop", "NH_minus_trop"):
                for k in ("slope", "ci95"):
                    df = abs(r[src][c][k] - ref[pname][src][c][k]); mx = max(mx, df)
                    rows[f"{pname}/{src}/{c}/{k}"] = df
    v["item1b_stored_json_reproduced"] = {"file": "outputs/g16/misr_pattern.json", "n_values": len(rows), "max_abs_diff": mx, "tolerance": 1e-9, "passed": bool(mx <= 1e-9)}
    # kernel checks against straightforward numpy / repository implementations on random series
    rng = np.random.default_rng(SEED)
    Y = simulate(rng, {"phi": 0.5, "theta": 0.2, "white": 0.0}, 126, 1.0, 50)
    t2, t4 = tables(126)
    mx2 = mx4 = 0.0
    import pandas as pd
    import g46_water_arbitration as g46
    idx = pd.date_range("2000-01-01", periods=126, freq="MS")
    for y in Y:
        g, h = _m2(y, 126, t2)
        gr, hr = pw_reference(y, t2)
        mx2 = max(mx2, abs(g * 120 - gr * 120), abs(h * 120 - hr * 120))
        b, h4 = _m4(y, 126, t4, MIN_MONTHS_PER_YEAR)
        a = g46.annual_trend(pd.Series(y, index=idx), 2000, int(idx[-1].year))
        mx4 = max(mx4, abs(10 * b - a["slope_per_decade"]), abs(10 * h4 - a["ci95"]))
    v["kernel_m2_equals_numpy_reference"] = {"max_abs_diff": mx2, "tolerance": 1e-9, "passed": bool(mx2 <= 1e-9)}
    v["kernel_m4_equals_g46_annual_trend"] = {"max_abs_diff": mx4, "tolerance": 1e-9, "passed": bool(mx4 <= 1e-9)}
    # kernel m3 against a pure numpy bootstrap (different random stream: same interval to Monte Carlo error)
    y = Y[0]; o = np.empty(2); _seed(1); _m3(y, 126, 20000, BLOCK, o)
    lo, hi = numpy_mbb(y, 20000, np.random.default_rng(2))
    mc = 0.1 * (hi - lo)
    v["kernel_m3_equals_numpy_bootstrap"] = {"numba": [float(o[0]), float(o[1])], "numpy": [float(lo), float(hi)], "tolerance_10pct_width": float(mc), "passed": bool(abs(o[0] - lo) < mc and abs(o[1] - hi) < mc)}
    # item 2: coverage of m3 and m4 (and for information m1, m2) on white noise, one cell, 5000 trials, n = 126
    r = run_cell(np.random.default_rng([SEED, 999]), SEED + 999, {"phi": 0.0, "theta": 0.0, "white": 0.0}, 126, 0.0)
    v["item2_white_noise"] = {"n": 126, "trials": NTRIAL, "coverage": {m: r[m]["coverage"] for m in METHODS}, "range": list(CAL),
                              "passed": bool(all(CAL[0] <= r[m]["coverage"] <= CAL[1] for m in ELIGIBLE)), "gated_methods": list(ELIGIBLE),
                              "note": "correction 2026-11-14T15:31:39Z: methods 1, 2, 4 gated; m3 (block-12 bootstrap) is biased on white noise (downward variance bias of the moving-block bootstrap), reported, not eligible"}
    # the registration file is the frozen one
    txt = PLAN.read_text().splitlines(keepends=True)
    i0 = next(i for i, l in enumerate(txt) if l.startswith("# G47 (pre-registered"))
    h = hashlib.sha256("".join(txt[i0:]).encode()).hexdigest()
    reg = next(l.split()[-1] for l in (ROOT / "docs" / "prereg_hashes.txt").read_text().splitlines() if "G47 pre-registration text" in l)
    v["registration_hash"] = {"computed_heading_to_end": h, "registered": reg, "equal": bool(h == reg), "note": "information only: how the registered hash was formed is not documented; not gated"}
    v["series_list_exists"] = (OD / "series_list.json").exists()
    v["item3_review"] = {"passed": None, "status": "pending (separate review, not part of this script)"}
    gate = ("item1a_same_function", "item1b_stored_json_reproduced", "kernel_m2_equals_numpy_reference", "kernel_m4_equals_g46_annual_trend", "kernel_m3_equals_numpy_bootstrap", "item2_white_noise")
    v["passed"] = bool(all(v[g]["passed"] for g in gate))
    v["wall_seconds"] = time.time() - t0
    return v


def pw_reference(y, tcrit):
    """Plain numpy Prais-Winsten for verification of the kernel (same definitions)."""
    n = y.size
    t = np.arange(n, dtype=float); t -= t.mean()
    X = np.column_stack([np.ones(n), t])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ beta
    rho = (e[1:] @ e[:-1]) / (e @ e)
    Xs = np.vstack([np.sqrt(1 - rho ** 2) * X[:1], X[1:] - rho * X[:-1]])
    ys = np.concatenate([[np.sqrt(1 - rho ** 2) * y[0]], y[1:] - rho * y[:-1]])
    b = np.linalg.lstsq(Xs, ys, rcond=None)[0]
    r = ys - Xs @ b
    cov = (r @ r) / (n - 2) * np.linalg.inv(Xs.T @ Xs)
    return b[1], tcrit * np.sqrt(cov[1, 1])


def numpy_mbb(y, nboot, rng):
    n = y.size
    t = np.arange(n, dtype=float); t -= t.mean()
    X = np.column_stack([np.ones(n), t])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    fit = X @ beta; e = y - fit
    nb = -(-n // BLOCK)
    sl = np.empty(nboot)
    for k in range(nboot):
        st = rng.integers(0, n - BLOCK + 1, nb)
        es = np.concatenate([e[s:s + BLOCK] for s in st])[:n]
        sl[k] = np.linalg.lstsq(X, fit + es, rcond=None)[0][1]
    return tuple(np.percentile(sl, [2.5, 97.5]))


def show_verify(v):
    P = lambda b: "PASS" if b else ("FAIL" if b is False else "n/a ")
    print(f"item 1a      {P(v['item1a_same_function']['passed'])}  linear_trend is {v['item1a_same_function']['module']} ({v['item1a_same_function']['file']}), identical object {v['item1a_same_function']['identical_object']}")
    i = v["item1b_stored_json_reproduced"]
    print(f"item 1b      {P(i['passed'])}  {i['n_values']} stored slope/ci95 values of {i['file']} (G16 trend -> linear_trend) reproduced, max |diff| {i['max_abs_diff']:.2e} (tol {i['tolerance']})")
    for k, l in (("kernel_m2_equals_numpy_reference", "m2 numba = plain numpy Prais-Winsten"), ("kernel_m4_equals_g46_annual_trend", "m4 numba = g46.annual_trend")):
        print(f"kernel       {P(v[k]['passed'])}  {l}, max |diff| {v[k]['max_abs_diff']:.2e}")
    k = v["kernel_m3_equals_numpy_bootstrap"]
    print(f"kernel       {P(k['passed'])}  m3 numba interval {k['numba']} vs numpy {k['numpy']} (20000 resamples; tol {k['tolerance_10pct_width']:.2e})")
    w = v["item2_white_noise"]
    print(f"item 2       {P(w['passed'])}  white noise n={w['n']}, {w['trials']} trials, coverage " + ", ".join(f"{m} {c:.3f}" for m, c in w["coverage"].items()) + f" (m1, m2, m4 gated to {w['range']}; m3 biased, ineligible)")
    h = v["registration_hash"]
    print(f"reg. hash    n/a   heading-to-end sha256 equals the registered one: {h['equal']} (information only)")
    print(f"series list  {P(v['series_list_exists'])}  outputs/g47/series_list.json exists")
    print(f"item 3       {P(v['item3_review']['passed'])}  {v['item3_review']['status']}")


# ------------------------------------------------------------------------------------------------ Part A
def part_a():
    t0 = time.time()
    models, fit = noise_models()
    print("noise (ii) fit (sample ACF lag 1,2,3 -> phi, theta, fitted ACF):", flush=True)
    for k, f in fit.items():
        print(f"  {k:8s} n {f['n']}  sample " + "/".join(f"{x:.2f}" for x in f["sample_acf_1_2_3"]) + f"  phi {f['phi']:.3f} theta {f['theta']:+.3f}  fitted " + "/".join(f"{x:.2f}" for x in f["fitted_acf_1_2_3"]), flush=True)
    cells = {}
    ci = 0
    for fam, label, par in models:
        for n in NS:
            for slope in SLOPES:
                ci += 1
                rng = np.random.default_rng([SEED, ci])
                r = run_cell(rng, SEED + ci, par, n, slope)
                cells[f"{fam}|{label}|n{n}|slope{slope:g}"] = {"family": fam, "label": label, "n": n, "slope_sd_per_decade": slope, "params": par, "methods": r}
                print(f"[{ci:3d}/{len(models) * len(NS) * len(SLOPES)}] {label:28s} n {n:3d} slope {slope:g}: " + "  ".join(f"{m} {r[m]['coverage']:.3f}" for m in METHODS) + f"   ({time.time() - t0:.0f} s)", flush=True)
    out = {"definitions": {"seed": SEED, "trials": NTRIAL, "bootstrap_resamples": NBOOT, "block": BLOCK, "n": list(NS), "slopes_sd_per_decade": list(SLOPES), "calibrated_range": list(CAL),
                           "implementation_choices": IMPLEMENTATION_CHOICES},
           "noise_ii_fit": fit, "cells": cells}
    out["calibrated_counts"] = calibrated_counts(cells)
    out["verdict_linear_trend"] = verdict(cells)
    out["defect_check_ar1_phi_0.2_m1"] = {f"n{n}": cells[f"i|AR1 phi=0.2|n{n}|slope0"]["methods"]["m1"]["coverage"] for n in NS}
    out["wall_seconds"] = time.time() - t0
    return out


def calibrated_counts(cells):
    res = {}
    for name, sel in (("all_cells", lambda c: True), ("slope0_cells", lambda c: c["slope_sd_per_decade"] == 0)):
        sub = [c for c in cells.values() if sel(c)]
        cnt = {m: int(sum(CAL[0] <= c["methods"][m]["coverage"] <= CAL[1] for c in sub)) for m in METHODS}
        rel = {m: float(np.mean([c["methods"][m]["mean_halfwidth"] / c["methods"]["m1"]["mean_halfwidth"] for c in sub])) for m in METHODS}
        best = sorted(ELIGIBLE, key=lambda m: (-cnt[m], rel[m]))[0]
        res[name] = {"n_cells": len(sub), "calibrated_cells": cnt, "mean_halfwidth_relative_to_m1": rel, "chosen_for_part_B": best}
    return res


def verdict(cells):
    def inrange(c):
        return CAL[0] <= c["methods"]["m1"]["coverage"] <= CAL[1]
    out = {}
    for s in SLOPES:
        i_cells = [c for c in cells.values() if c["family"] == "i" and c["slope_sd_per_decade"] == s and c["params"]["phi"] <= 0.6 and c["n"] >= 106]
        ii = [c for c in cells.values() if c["family"] == "ii" and c["slope_sd_per_decade"] == s and c["n"] == 126]
        bad_i = [c["label"] + f" n{c['n']}" for c in i_cells if not inrange(c)]
        n_ii = sum(inrange(c) for c in ii)
        ok = (not bad_i) and n_ii >= 4
        out[f"slope{s:g}"] = {"i_cells_checked": len(i_cells), "i_cells_outside": bad_i, "ii_cells_calibrated_of_six": int(n_ii),
                              "ii_cells_outside": [c["label"] for c in ii if not inrange(c)], "verdict": "calibrated" if ok else "under-covers"}
    out["registered_verdict_slope0"] = out["slope0"]["verdict"]
    out["slope2_agrees"] = bool(out["slope2"]["verdict"] == out["slope0"]["verdict"])
    return out


def show_part_a(o):
    cells = o["cells"]
    print("\nCoverage of the true slope at slope 0 (m1 linear_trend / m2 PW-GLS / m3 block bootstrap / m4 annual); calibrated = 0.93-0.97")
    print(f"{'noise':30s}" + "".join(f"{'n=' + str(n):>26s}" for n in NS))
    seen = []
    for c in cells.values():
        if c["slope_sd_per_decade"] == 0 and c["label"] not in seen:
            seen.append(c["label"])
    for lab in seen:
        row = []
        for n in NS:
            r = next(c for c in cells.values() if c["label"] == lab and c["n"] == n and c["slope_sd_per_decade"] == 0)["methods"]
            row.append("/".join(f"{100 * r[m]['coverage']:.0f}" for m in METHODS))
        print(f"{lab:30s}" + "".join(f"{x:>26s}" for x in row))
    print("counts:", json.dumps(o["calibrated_counts"]))
    print("verdict:", json.dumps(o["verdict_linear_trend"]))
    print("defect check (m1, AR1 phi 0.2, slope 0; registered coverage 0.93-0.97):", o["defect_check_ar1_phi_0.2_m1"])


# ------------------------------------------------------------------------------------------------ Part B
LAGS = (1, 2, 3, 6, 12)
REPRO_TOL = 1e-6                      # per decade, in the units of the series (registered: stored slope reproduced to 1e-6 per decade)


def resid_acf(y):
    """Autocorrelation at LAGS of the OLS residuals of y on time (finite points; lag pairs both finite)."""
    y = np.asarray(y, float)
    ok = np.isfinite(y)
    t = np.arange(y.size, dtype=float)
    X = np.column_stack([np.ones(ok.sum()), t[ok]])
    res = np.full(y.size, np.nan)
    res[ok] = y[ok] - X @ np.linalg.lstsq(X, y[ok], rcond=None)[0]
    out = {}
    for k in LAGS:
        a, b = res[:-k], res[k:]
        m = np.isfinite(a) & np.isfinite(b)
        out[str(k)] = float(np.corrcoef(a[m], b[m])[0, 1]) if m.sum() > 3 else None
    return out


def recorded(module, name, fn, *args):
    """Call fn(*args) with module.<name> wrapped so that the first array passed to it is kept; returns (result, [arrays])."""
    got = []
    orig = getattr(module, name)

    def rec(y, *a, **k):
        got.append(np.array(y, float))
        return orig(y, *a, **k)
    setattr(module, name, rec)
    try:
        r = fn(*args)
    finally:
        setattr(module, name, orig)
    return r, got


def excl0(sl, ci):
    return bool(abs(sl) > ci)


def series_record(sid, group, label, y, start, scale, produced, stored, estimator, chosen):
    """Intervals of linear_trend (m1) and the annual-mean regression (m4) on the series y (monthly from `start`), against the producing code's
    own result `produced` ({slope, ci95} per decade, unscaled) and the stored JSON value `stored` ({file, path, slope, ci95}, already in units)."""
    import pandas as pd
    import g46_water_arbitration as g46
    y = np.asarray(y, float)
    produced = {"slope": produced["slope"] if "slope" in produced else produced["slope_per_decade"], "ci95": produced["ci95"]}
    diff = max(abs(scale * produced["slope"] - stored["slope"]), abs(scale * produced["ci95"] - stored["ci95"]))
    rec = {"id": sid, "group": group, "label": label, "estimator_of_stored_value": estimator, "stored_json": stored, "reproduced_max_abs_diff": float(diff),
           "reproduced": bool(diff <= REPRO_TOL), "n_months_finite": int(np.isfinite(y).sum()), "start": str(start)[:7]}
    if not rec["reproduced"]:
        rec["note"] = "stored value not reproduced to 1e-6 per decade: series not used"
        return rec
    lt = linear_trend(y)
    s = pd.Series(y, index=pd.date_range(start, periods=y.size, freq="MS"))
    a = g46.annual_trend(s, s.index[0].year, s.index[-1].year)
    m = {"m1": {"slope": scale * lt["slope"], "ci95": scale * lt["ci95"], "r1": lt["r1"], "n_eff": lt["n_eff"]},
         "m4": {"slope": scale * a["slope_per_decade"], "ci95": scale * a["ci95"], "n_years": a["n_years"]},
         "stored_estimator": {"slope": scale * produced["slope"], "ci95": scale * produced["ci95"]}}
    if chosen == "m2":
        raise SystemExit("Part A chose m2: not implemented in Part B for series with gaps")
    m["chosen"] = {"method": chosen, "slope": m[chosen]["slope"], "ci95": m[chosen]["ci95"]}
    rec["residual_acf"] = resid_acf(y)
    rec["intervals"] = m
    rec["halfwidth_ratio"] = {"m4_over_m1": m["m4"]["ci95"] / m["m1"]["ci95"], "m1_over_stored_estimator": m["m1"]["ci95"] / m["stored_estimator"]["ci95"],
                              "chosen_over_m1": m["chosen"]["ci95"] / m["m1"]["ci95"]}
    ez = {k: excl0(m[k]["slope"], m[k]["ci95"]) for k in ("stored_estimator", "m1", "m4", "chosen")}
    rec["excludes_zero"] = ez
    rec["verdict_flips_vs_m1"] = {"m4": bool(ez["m4"] != ez["m1"]), "chosen": bool(ez["chosen"] != ez["m1"]), "stored_estimator": bool(ez["stored_estimator"] != ez["m1"])}
    rec["reference_values"] = "zero only (no other reference value is stated for this series in the findings)"
    return rec


def part_b_s15(chosen):
    import numpy as _np
    import g27_outside_checks as g27
    stored_all = json.loads((OUT / "g27" / "outside_checks.json").read_text())["C"]
    ds = {i: g27.c_stack(i) for i in ("terra", "aqua")}
    t_common = _np.intersect1d(ds["terra"].sel(time=slice(*g27.C_WIN)).time.values, ds["aqua"].sel(time=slice(*g27.C_WIN)).time.values)
    cm = g27.c_finite(ds["terra"].sel(time=t_common)) & g27.c_finite(ds["aqua"].sel(time=t_common))
    out = []
    for band, bb, lab in (("40-60S", (-60.0, -40.0), "south"), ("40-60N", (40.0, 60.0), "north")):
        sc = {i: g27.c_series(ds[i].sel(time=t_common), bb, g27.C_WIN, common=cm) for i in ds}
        y = g27.dsn(sc["aqua"]["allsky_reflected"] - sc["terra"]["allsky_reflected"], g27.C_WIN)
        t, got = recorded(g27, "linear_trend", g27.tr, y)
        assert len(got) == 1 and np.array_equal(got[0], np.asarray(y, float), equal_nan=True)
        ref = stored_all[band]["common_cells_review_fix"]["aqua_minus_terra"]["allsky_reflected"]
        out.append(series_record(f"S15_{lab}_aqua_minus_terra_allsky", "registered", f"Aqua minus Terra all-sky reflected SW, {band}, W m-2 per decade (section 15, first bold statement)", y,
                                 g27.C_WIN[0] + "-01", 1.0, t, {"file": "outputs/g27/outside_checks.json", "path": f"C.{band}.common_cells_review_fix.aqua_minus_terra.allsky_reflected",
                                                                 "slope": ref["slope"], "ci95": ref["ci95"]}, "darkening.stats.linear_trend (g27.tr)", chosen))
    return out


def part_b_water(chosen):
    import pandas as pd
    import g42_lidar_closure_global as g42
    import g45_joint_budget as g45
    import g46_water_arbitration as g46
    Wd, lat = g46.load_Wd(True)
    cap, orig = [], g42.trend

    def rec(s, y0, y1):
        cap.append((s, y0, y1))
        return orig(s, y0, y1)
    g42.trend = rec
    try:
        wat = g45.water_terms(Wd, lat)
    finally:
        g42.trend = orig
    assert len(cap) == len(g45.REGIONS), len(cap)
    j45 = json.loads((OUT / "g45" / "joint_budget.json").read_text())["regions"]
    j46 = json.loads((OUT / "g46" / "posthoc_pairs.json").read_text())["bands"]
    out = []
    for k in ("40-60S", "60S-60N"):
        s, y0, y1 = cap[g45.REGIONS.index(k)]
        v = g42.win(s, y0, y1)
        t = orig(s, y0, y1)
        st = j45[k]["water"]
        out.append(series_record(f"P6_{k}", "post-hoc", f"G45 P6, F17 minus AMSR2 relative water anomaly, {k}, Jul 2012-Dec 2022, % of band mean per decade", v.values, v.index[0], 100.0, t,
                                 {"file": "outputs/g45/joint_budget.json", "path": f"regions.{k}.water.f17_minus_amsr2_pct_per_decade / _ci95", "slope": st["f17_minus_amsr2_pct_per_decade"],
                                  "ci95": st["f17_minus_amsr2_ci95"]}, "scripts/g42_lidar_closure_global.trend (lag-1 floored at 0, z = 1.96), not linear_trend", chosen))
    # G46 P1: F17 minus GMI, annual method as quoted in section 21; the lag-1 g42.trend value of the same series stored as well
    dcap, dorig = [], g46.diff_trend

    def drec(sa, sb, y0, y1, method="lag1"):
        r = dorig(sa, sb, y0, y1, method)
        dcap.append((r[1], y0, y1, method))
        return r
    g46.diff_trend = drec
    try:
        for k in ("40-60S", "60S-60N"):
            lo, hi = g42.BANDS6[k]
            n0 = len(dcap)
            p = {m: g46.pair_trend(Wd, lat, lo, hi, "f17", "gmi", g46.GMI_START, "2022-12-01", (), wat[k]["n_boxes"], g46.MIN_MONTHS["default"], g46.MIN_MONTHS["half"], m) for m in g46.METHODS}
            d, y0, y1, _ = dcap[n0]
            v = g42.win(d, y0, y1)
            ta = g46.annual_trend(d, y0, y1)
            tl = orig(d, y0, y1)
            for method, est, produced in (("annual", "g46.annual_trend (annual-mean regression), the interval quoted in section 21", {"slope": ta["slope_per_decade"], "ci95": ta["ci95"]}),
                                          ("lag1", "scripts/g42_lidar_closure_global.trend (lag-1 floored at 0, z = 1.96)", tl)):
                st = j46[k][method]["P1"]
                out.append(series_record(f"P1_{k}_{method}", "post-hoc", f"G46 P1, F17 minus GMI relative water anomaly, {k}, Mar 2014-Dec 2022, % of band mean per decade; stored interval = {method}",
                                         v.values, v.index[0], 100.0, produced, {"file": "outputs/g46/posthoc_pairs.json", "path": f"bands.{k}.{method}.P1.pct / ci95", "slope": st["pct"], "ci95": st["ci95"]}, est, chosen))
    finally:
        g46.diff_trend = dorig
    return out


def part_b_g30(chosen):
    import g16_misr_pattern as g16
    import g29_misr_bands as g29
    import g30_misr_desert_ensemble as g30
    import g35_independent_step as g35
    from darkening.grids import land_fraction_1deg
    stored = json.loads((OUT / "g30" / "misr_desert_ensemble.json").read_text())
    d = g29.load_spec(True)
    lf = land_fraction_1deg().sel(lat=slice(-60, 60))
    oc = g29.region_series(d, lf, -60, 60, "ocean")
    cells = g35.select_cells(d, lf)
    A0 = d["infrared_865"][0]
    K, _ = g30.ebaf_aux(A0.time)
    des_n = g30.ens_series(np.log(A0), cells)
    des_k = g30.ens_series(np.log(K.where(A0.notnull())), cells)
    s_nir = g29.anomaly_slope(oc["ceres"], oc["infrared_865"], *g30.WHOLE)["slope"]
    pi_series = oc["infrared_865"] - s_nir * oc["ceres"]
    info = {"n_cells": int(cells.size), "n_cells_stored": stored["ensemble"]["n_cells"], "s_nir": s_nir}
    out, fblocks = [], {}
    series = {"T_C": (oc["ceres"], "CERES all-sky albedo, ocean 60S-60N (ln A)"), "T_nir": (oc["infrared_865"], "MISR near-infrared albedo, ocean 60S-60N (ln A)"),
              "d_nir": (des_n, f"MISR near-infrared, {cells.size}-cell desert ensemble (ln A)"), "dK": (des_k, "CERES clear-sky albedo at the desert ensemble (ln A)"),
              "pi_nir": (pi_series, "MISR NIR minus s x CERES, ocean (ln A)")}
    keys = {"T_C": lambda r: r["T_C"], "T_nir": lambda r: r["bands"]["infrared_865"]["T_b"], "d_nir": lambda r: r["bands"]["infrared_865"]["d_b"],
            "dK": lambda r: r["ceres_clear_sky_ensemble_trend"], "pi_nir": lambda r: r["bands"]["infrared_865"]["pi_b"]}
    for pname, (a, b) in g30.PERIODS.items():
        recs = {}
        for key, (ser, lab) in series.items():
            t, got = recorded(g16, "linear_trend", g16.trend, ser, a, b)
            ref = keys[key](stored["results"][pname])
            recs[key] = series_record(f"G30_{key}_{pname}", "post-hoc", f"{lab}; {pname}; % per decade (section 15, G29/G30 g16.trend)", got[0], a + "-01", 100.0, t,
                                      {"file": "outputs/g30/misr_desert_ensemble.json", "path": f"results.{pname}.<{key}>", "slope": ref["slope"], "ci95": ref["ci95"]},
                                      "darkening.stats.linear_trend (g16.trend)", chosen)
            out.append(recs[key])
        # registered G30 verdict quantity f (reference value 0.5): m1 intervals, then m4 intervals in place of the lag-1 ones
        if all(recs[k]["reproduced"] for k in ("T_C", "d_nir", "pi_nir")):
            def interval(r, m):
                return {"slope": r["intervals"]["m1"]["slope"], "ci95": r["intervals"][m]["ci95"]}
            TC = interval(recs["T_C"], "m1")
            f = {m: g30.frac(interval(recs["pi_nir"], m), interval(recs["d_nir"], m), s_nir, TC) for m in ("m1", "m4")}
            fs = stored["results"][pname]["bands"]["infrared_865"]["f"]
            fblocks[pname] = {"stored_f": fs, "f_m1": f["m1"], "f_m1_reproduces_stored": bool(abs(f["m1"]["slope"] - fs["slope"]) <= REPRO_TOL and abs(f["m1"]["ci95"] - fs["ci95"]) <= REPRO_TOL),
                              "f_m4_intervals": f["m4"], "verdict_m1": g30.verdict(f["m1"]), "verdict_m4": g30.verdict(f["m4"]),
                              "verdict_flips": bool(g30.verdict(f["m1"]) != g30.verdict(f["m4"])), "note": "m4 half-widths of pi and d (monthly slopes kept); reference value 0.5 of the registered G30 verdict"}
    return out, fblocks, info


def part_b():
    t0 = time.time()
    cov = json.loads((OD / "coverage.json").read_text())
    chosen = cov["calibrated_counts"]["all_cells"]["chosen_for_part_B"]
    sl = json.loads((OD / "series_list.json").read_text())
    print(f"Part A chose {chosen} by the registered rule (slope-0-only counting: {cov['calibrated_counts']['slope0_cells']['chosen_for_part_B']}); m4 reported for every series", flush=True)
    res = {"definitions": {"chosen_method_from_part_A": chosen, "counts": cov["calibrated_counts"], "lags": list(LAGS), "reproduction_tolerance_per_decade": REPRO_TOL,
                           "m1": "darkening.stats.linear_trend", "m4": "annual-mean regression, g46.annual_trend (calendar years with >= 6 finite months, t with n_years - 2 df)",
                           "series_list": "outputs/g47/series_list.json (registered list: the two S15 series; everything with group 'post-hoc' is outside the registered list and labelled POST-HOC per the correction of 2026-11-14T15:31:39Z)",
                           "registered_ids": [x["id"] for x in sl["series"]]}}
    series = part_b_s15(chosen)
    series += part_b_water(chosen)
    g30s, fblocks, info = part_b_g30(chosen)
    series += g30s
    res["series"] = series
    res["g30_f_verdicts"] = fblocks
    res["g30_ensemble"] = info
    res["not_reproduced"] = [x["id"] for x in series if not x["reproduced"]]
    res["summary"] = {"n_series": len(series), "n_used": int(sum(x["reproduced"] for x in series)),
                      "n_flip_m4_vs_m1": int(sum(x.get("verdict_flips_vs_m1", {}).get("m4", False) for x in series)),
                      "n_flip_chosen_vs_m1": int(sum(x.get("verdict_flips_vs_m1", {}).get("chosen", False) for x in series))}
    res["wall_seconds"] = time.time() - t0
    return res


def show_part_b(res):
    print(f"\n{'series':36s} {'slope':>7s} {'m1 hw':>6s} {'m4 hw':>6s} {'m4/m1':>6s} {'m1/est':>6s}  r1/r2/r3/r6/r12            flips(m4)")
    for x in res["series"]:
        if not x["reproduced"]:
            print(f"{x['id']:36s} NOT REPRODUCED (max diff {x['reproduced_max_abs_diff']:.2e})")
            continue
        a = x["residual_acf"]; m = x["intervals"]
        print(f"{x['id']:36s} {m['m1']['slope']:+7.2f} {m['m1']['ci95']:6.2f} {m['m4']['ci95']:6.2f} {x['halfwidth_ratio']['m4_over_m1']:6.2f} {x['halfwidth_ratio']['m1_over_stored_estimator']:6.2f}  "
              + "/".join("  - " if a[k] is None else f"{a[k]:+.2f}" for k in ("1", "2", "3", "6", "12")) + f"   {x['verdict_flips_vs_m1']['m4']}  [{x['group']}]")
    for p, f in res["g30_f_verdicts"].items():
        print(f"G30 f {p}: stored {f['stored_f']['slope']:+.2f}+-{f['stored_f']['ci95']:.2f} ({f['verdict_m1']}); with m4 intervals {f['f_m4_intervals']['slope']:+.2f}+-{f['f_m4_intervals']['ci95']:.2f} ({f['verdict_m4']}); flips {f['verdict_flips']}")
    print("summary:", res["summary"], "not reproduced:", res["not_reproduced"])


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    OD.mkdir(parents=True, exist_ok=True)
    if stage == "verify":
        v = verify()
        (OD / "verification.json").write_text(jd(v))
        show_verify(v)
        print("VERIFY PASSED" if v["passed"] else "VERIFY FAILED", flush=True)
    elif stage == "partA":
        if not (OD / "verification.json").exists():
            raise SystemExit("no stored verification result: run the verify stage first")
        o = part_a()
        o["verification_passed_at_run"] = gate_verified()
        (OD / "coverage.json").write_text(jd(o))
        runlog.write(OD, {"inputs": ["outputs/g26/box5.nc (fit of noise (ii) only)"], "seed": SEED, "trials": NTRIAL, "numba": __import__("numba").__version__})
        show_part_a(o)
        print("wrote", OD / "coverage.json", flush=True)
    elif stage == "partB":
        if not gate_verified():
            raise SystemExit("verification not stored as passed: run the verify stage first")
        if not (OD / "series_list.json").exists():
            raise SystemExit("outputs/g47/series_list.json is missing: the list is fixed before Part B")
        if not (OD / "coverage.json").exists():
            raise SystemExit("outputs/g47/coverage.json is missing: run partA first (it chooses the method)")
        res = part_b()
        (OD / "headline_intervals.json").write_text(jd(res))
        runlog.write(OD, {"inputs": ["outputs/g47/coverage.json", "outputs/g47/series_list.json", "outputs/g27/outside_checks.json", "outputs/g45/joint_budget.json", "outputs/g46/posthoc_pairs.json",
                                     "outputs/g30/misr_desert_ensemble.json", "data/extract/ssf1deg_terra", "data/extract/ssf1deg_aqua", "data/extract/misr_mal_spec", "outputs/g26/box5.nc"], "seed": SEED})
        show_part_b(res)
        print("wrote", OD / "headline_intervals.json", flush=True)
    else:
        raise SystemExit("usage: g47_interval_audit.py verify|partA|partB")


if __name__ == "__main__":
    main()
