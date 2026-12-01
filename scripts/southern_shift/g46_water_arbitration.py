"""G46: which microwave sensor drifts, F17 or AMSR2, and does the water systematic that decided G45 survive? Arbitration with GMI and
WindSat; budget re-run with the arbitrated systematic. Pre-registered in docs/analysis_plan.md (G46, 2026-11-14T15:00:21Z; sha256 in
docs/prereg_hashes.txt).

Reuses (imports, no copies): g26 (read_month, to_boxes, file_for, ROWS, MASTER), g42 (trend, win, BANDS6), g45 (water, water_terms,
valid_boxes, band_water with its optional `boxes` argument, budget, checks_ok, committed, ebaf_levels, constants).
New cache (gitignored): outputs/g46/box5_extra.nc = GMI and WindSat 5-degree box means, built with g26's own reading and to_boxes on the
same grid as outputs/g26/box5.nc (which is not touched).
Stages: verify | run  (run refuses unless verify stored as passed). Run as its own systemd unit (MemoryMax=10G), one BLAS thread.
verify computes no GMI or WindSat band series (registration: none is seen before the run): it builds the cache and prints PASS/FAIL.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import itertools, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g26_microwave_lwp as g26
import g42_lidar_closure_global as g42
import g45_joint_budget as g45
from darkening.config import OUT
from darkening import runlog

OD = OUT / "g46"
SEED = 20261115                        # synthetic trials (the budget re-runs use g45.SEED, as G45's own run)
REGIONS = g45.REGIONS
SEP = g45.SEP
EXTRA = ("gmi", "windsat")
GMI_START = "2014-03-01"
MIN_MONTHS = {"default": 80, "P5": 60, "half": 60}   # registered 80, corrected 2026-11-14T15:14:42Z: 60 for P5 and for P3's two halves
METHODS = ("lag1", "annual")           # decision interval candidates, in the order of the correction: G42 lag-1 interval, then annual-mean regression (Student t, n-2 df)
COVER_NEEDED, NODRIFT_ALLOWED, LOW_POWER = 0.93, 0.12, 0.5
MIN_MONTHS_PER_YEAR = 6                # annual-mean method: a calendar year enters with at least this many finite months (implementation choice)
MIN_BOX_FRACTION = 0.5                 # registered: a pair's box set below half of G45's -> no result for that pair
PAIRS = {  # name: (sensor a, sensor b, first month, last month, sub-periods (calendar years) whose trends are also stored)
    "P1": ("f17", "gmi", GMI_START, "2022-12-01", ()),
    "P2": ("amsr2", "gmi", GMI_START, "2022-12-01", ()),
    "P3": ("f17", "windsat", "2007-01-01", "2019-12-01", ((2007, 2012), (2013, 2019))),
    "P4": ("amsr2", "windsat", "2013-01-01", "2019-12-01", ()),
    "P5": ("gmi", "windsat", GMI_START, "2019-12-01", ()),
}


IMPLEMENTATION_CHOICES = [
    "Months rule per pair: 80 (P1, P2, P3, P4), 60 (P5); for P3's two halves 60 (correction of 2026-11-14T15:14:42Z). Applied to the pair as a whole, not to its halves, except the halves' own minimum; a pair's box set below half of G45's n_boxes for that band (F17, 2007-2022) gives no result.",
    "Anomaly base = all full calendar years inside the pair's period: 2015-2022 for P1 and P2 (period starts Mar 2014), 2015-2019 for P5, 2007-2019 for P3, 2013-2019 for P4. P2 and P5 start in Mar 2014 like P1.",
    "P3's halves are sliced from the one P3 difference series (full-period base and normalisation), not recomputed per half.",
    "Linearity: each half's own 95 % interval must contain P1's trend (|half - P1| <= half ci95); the alternative reading (P1's interval) is stored as linear_alt_reading_p1_interval and not used. Halves with fewer than 60 months leave linearity undetermined (no (B)).",
    "(B) interval widening is a linear sum: dlnL_ci95 + 0.9 x P1 ci95 / 100 (not quadrature).",
    "(B) keeps G45's systematic sd (only the water step changes); the variant with the systematic set to 0 is written as B_systematic_zero_UNREGISTERED_sensitivity.",
    "(B) runs only where the arbitrated class is 'F17 drifts' (references agree) and the drift is linear; (A) is not run where P1 has no result.",
    "Budget re-run: one random stream per variant seeded with g45.SEED in G45's region order, so the unchanged baseline reproduces G45 exactly; the G45 table beside is read from outputs/g45/joint_budget.json.",
    "P6 is g45.water_terms' F17 - AMSR2 on G45's definition with G45's G42 lag-1 interval; only |P6| enters the references rule.",
    "Annual-mean interval (if chosen): calendar years with >= 6 finite months, OLS on the year, Student t with n_years - 2 df.",
]


def jd(o):
    return json.dumps(o, indent=1, default=float)


# ------------------------------------------------------------------------------------------------ data
def box_month(sensor, t):
    """5-degree box means (24, 72) of one month, g26's own reading and to_boxes; None if the file is absent."""
    if not g26.file_for(sensor, t.year, t.month).exists():
        return None
    c, _, _ = g26.read_month(sensor, t.year, t.month)
    return g26.to_boxes(c[g26.ROWS])[0]


def build_extra_cache():
    """outputs/g46/box5_extra.nc: W (sensor, time, 24, 72) g m-2 on g26.MASTER, present (sensor, time)."""
    p = OD / "box5_extra.nc"
    if p.exists():
        return xr.open_dataset(p).load()
    W = np.full((len(EXTRA), g26.NT, 24, 72), np.nan, np.float32)
    pres = np.zeros((len(EXTRA), g26.NT), np.int8)
    for si, s in enumerate(EXTRA):
        for ti, t in enumerate(g26.MASTER):
            b = box_month(s, t)
            if b is not None:
                W[si, ti] = b; pres[si, ti] = 1
        print(f"cache {s}: {int(pres[si].sum())} months", flush=True)
    OD.mkdir(parents=True, exist_ok=True)
    d = xr.Dataset({"W": (("sensor", "time", "lat", "lon"), W), "present": (("sensor", "time"), pres)},
                   coords={"sensor": list(EXTRA), "time": g26.MASTER, "lat": g26.LAT5, "lon": g26.LON5})
    d.to_netcdf(p)
    return d


def entry(d, s):
    """g45's Wd entry (time, W with NaN where the sensor does not fly, present) of one sensor of a box5-style dataset."""
    t = pd.to_datetime(d.time.values)
    W = d["W"].sel(sensor=s).values.astype(float)
    pres = d["present"].sel(sensor=s).values.astype(bool)
    W[~pres] = np.nan
    return t, W, pres


def load_Wd(extra=True):
    Wd, lat = g45.water()
    if extra:
        de = build_extra_cache()
        assert np.allclose(de.lat.values, lat)
        for s in EXTRA:
            Wd[s] = entry(de, s)
    return Wd, lat


# ------------------------------------------------------------------------------------------------ pairs and decision rules
def full_years(t0, t1):
    t0, t1 = pd.Timestamp(t0), pd.Timestamp(t1)
    ys = [y for y in range(t0.year, t1.year + 1) if pd.Timestamp(y, 1, 1) >= t0 and pd.Timestamp(y, 12, 1) <= t1]
    return ys[0], ys[-1]


def annual_trend(s, y0, y1):
    """Regression of annual means (calendar years y0..y1 with >= MIN_MONTHS_PER_YEAR finite months) on the year; interval = t(0.975, n_years - 2) x se.
    Per decade, in the units of s."""
    from scipy import stats
    v = g42.win(s, y0, y1)
    v = v[np.isfinite(v.values)]
    g = v.groupby(v.index.year)
    ym = g.mean()[g.size() >= MIN_MONTHS_PER_YEAR]
    n = len(ym)
    if n < 3:
        return {"slope_per_decade": float("nan"), "ci95": float("nan"), "n": int(v.size), "n_years": int(n)}
    x = ym.index.values.astype(float)
    xc = x - x.mean()
    b = float((xc * (ym.values - ym.values.mean())).sum() / (xc ** 2).sum())
    res = ym.values - ym.values.mean() - b * xc
    se = float(np.sqrt((res ** 2).sum() / (n - 2) / (xc ** 2).sum()))
    return {"slope_per_decade": 10 * b, "ci95": 10 * float(stats.t.ppf(0.975, n - 2)) * se, "n": int(v.size), "n_years": int(n)}


def diff_trend(sa, sb, y0, y1, method="lag1"):
    """Trend per decade of the difference of two relative-anomaly series, in % per decade, with the decision interval of `method`."""
    d = pd.Series((sa - sb).values, index=sa.index)
    tr = g42.trend(d, y0, y1) if method == "lag1" else annual_trend(d, y0, y1)
    return {"pct": 100 * tr["slope_per_decade"], "ci95": 100 * tr["ci95"], "n_months": tr["n"]}, d


def pair_trend(Wd, lat, lo, hi, a, b, t0, t1, subs=(), g45_boxes=None, min_months=80, min_half=60, method="lag1"):
    """Difference of the relative anomalies of sensors a and b over the box set valid in both (each by band_water's own 90 % rule inside the
    pair's period); anomaly base = all full years of the period. Returns a dict with result True/False."""
    rows = (lat > lo) & (lat < hi)
    box = g45.valid_boxes(Wd, a, t0, t1) & g45.valid_boxes(Wd, b, t0, t1)
    nb = int((box & rows[:, None]).sum())
    out = {"sensors": [a, b], "first": str(t0)[:7], "last": str(t1)[:7], "n_boxes": nb, "g45_n_boxes": g45_boxes}
    if nb == 0:
        return out | {"result": False, "reason": "no common box"}
    base = full_years(t0, t1)
    sa, _, _ = g45.band_water(Wd, lat, lo, hi, t0, t1, a, base, boxes=box)
    sb, _, _ = g45.band_water(Wd, lat, lo, hi, t0, t1, b, base, boxes=box)
    y0, y1 = pd.Timestamp(t0).year, pd.Timestamp(t1).year
    t, d = diff_trend(sa, sb, y0, y1, method)
    out |= {"anomaly_base_years": list(base)} | t
    if t["n_months"] < min_months:
        return out | {"result": False, "reason": f"{t['n_months']} common months < {min_months}"}
    if g45_boxes is not None and nb < MIN_BOX_FRACTION * g45_boxes:
        return out | {"result": False, "reason": f"{nb} boxes < half of G45's {g45_boxes}"}
    out["result"] = True
    out["subperiods"] = {f"{u}-{v}": diff_trend(sa, sb, u, v, method)[0] for u, v in subs}
    out["halves_enough_months"] = bool(all(x["n_months"] >= min_half for x in out["subperiods"].values())) if subs else None
    return out


def excludes_zero(p):
    return bool(abs(p["pct"]) > p["ci95"])


def classify(p1, p2):
    """F17 drifts / AMSR2 drifts / both consistent / both differ, from the P1 and P2 intervals."""
    e1, e2 = excludes_zero(p1), excludes_zero(p2)
    return "F17 drifts" if e1 and not e2 else "AMSR2 drifts" if e2 and not e1 else "both consistent" if not (e1 or e2) else "both differ"


def references_agree(p5, p6):
    """P5's interval contains zero or |P5| < half of |P6|; None when P5 has no result."""
    if not p5.get("result"):
        return None
    return bool(not excludes_zero(p5) or abs(p5["pct"]) < 0.5 * abs(p6["pct"]))


def linear_drift(p1, p3):
    """F17's drift is linear if P3's two halves each lie within their 95 % interval of P1's trend. Reading used: the half's own interval
    contains P1's trend (|half - P1| <= half's ci95); the other reading (P1's interval contains the half) is stored beside it."""
    if not (p1.get("result") and p3.get("result") and p3.get("halves_enough_months")):
        return None
    h = list(p3["subperiods"].values())
    own = bool(all(abs(x["pct"] - p1["pct"]) <= x["ci95"] for x in h))
    alt = bool(all(abs(x["pct"] - p1["pct"]) <= p1["ci95"] for x in h))
    return {"linear": own, "linear_alt_reading_p1_interval": alt, "halves_pct": [x["pct"] for x in h], "halves_ci95": [x["ci95"] for x in h]}


def arbitrate(Wd, lat, wat, method, mins=MIN_MONTHS):
    """wat = g45.water_terms(...) (P6 and G45's box counts per band); method: the interval chosen by verify."""
    res = {}
    for k in REGIONS:
        lo, hi = g42.BANDS6[k]
        n45 = wat[k]["n_boxes"]
        P = {n: pair_trend(Wd, lat, lo, hi, a, b, t0, t1, subs, n45, mins.get(n, mins["default"]), mins["half"], method) for n, (a, b, t0, t1, subs) in PAIRS.items()}
        P["P6"] = {"result": True, "pct": wat[k]["f17_minus_amsr2_pct_per_decade"], "ci95": wat[k]["f17_minus_amsr2_ci95"], "definition": "G45: Jul 2012-Dec 2022, own valid-box sets, G42 lag-1 interval (as G45; used only for the magnitude |P6|)"}
        R = {"pairs": P, "references_agree": references_agree(P["P5"], P["P6"])}
        R["drift_class_if_references_agree"] = classify(P["P1"], P["P2"]) if P["P1"]["result"] and P["P2"]["result"] else "no result (P1 or P2)"
        R["arbitrated_class"] = R["drift_class_if_references_agree"] if R["references_agree"] else ("references disagree: no arbitration" if R["references_agree"] is False
                                                                                                    else "no arbitration: P5 has no result")
        R["f17_drift_linearity"] = linear_drift(P["P1"], P["P3"]) if R["arbitrated_class"] == "F17 drifts" else None
        R["run_B"] = bool(R["arbitrated_class"] == "F17 drifts" and R["f17_drift_linearity"] and R["f17_drift_linearity"]["linear"])
        res[k] = R
    out = {"interval_method": method, "min_months": mins, "regions": res, "implementation_choices": IMPLEMENTATION_CHOICES}
    out["arbitration_fails"] = bool(all(res[k]["references_agree"] is not True for k in ("40-60S", "60S-60N")))
    out["priors"] = {"40-60S_F17_drifts_and_linear": bool(res["40-60S"]["arbitrated_class"] == "F17 drifts" and res["40-60S"]["run_B"]),
                     "60S-60N_P1_and_P2_include_zero": bool(all(res["60S-60N"]["pairs"][p].get("result") and not excludes_zero(res["60S-60N"]["pairs"][p]) for p in ("P1", "P2")))}
    return out


# ------------------------------------------------------------------------------------------------ budget re-run
def wat_A(wat, arb):
    """(A) systematic sd = 0.9 x |P1 trend| in place of 0.9 x |P6 trend|; None where P1 has no result."""
    out = {}
    for k in REGIONS:
        p1 = arb["regions"][k]["pairs"]["P1"]
        out[k] = dict(wat[k], systematic_sd=abs(p1["pct"]) / 100 * SEP, systematic_from="P1") if p1["result"] else None
    return out


def wat_B(wat, arb, keep_systematic=True):
    """(B) dlnL - 0.9 x P1/100, interval widened by (added to) 0.9 x P1's interval/100; only where F17 drifts and the drift is linear. The G45
    systematic is kept (registered reading: only the water step changes); keep_systematic=False is the unregistered sensitivity."""
    out = {}
    for k in REGIONS:
        R = arb["regions"][k]
        p1 = R["pairs"]["P1"]
        if not R["run_B"]:
            out[k] = None
            continue
        out[k] = dict(wat[k], dlnL=wat[k]["dlnL"] - SEP * p1["pct"] / 100, dlnL_ci95=wat[k]["dlnL_ci95"] + SEP * p1["ci95"] / 100)
        if not keep_systematic:
            out[k]["systematic_sd"] = 0.0
    return out


def budget_tables(lev, inp, cal, wat, rng):
    """G45's per-region loop (primary + 27 combinations) with the given water dicts; wat[k] None -> region not run."""
    res = {}
    for k in REGIONS:
        if wat.get(k) is None:
            res[k] = {"primary": {"verdict": "not run"}}
            continue
        ok, alc, s = g45.checks_ok(lev[k], inp[k])
        R = {"alpha_c": alc, "analytic_droplet_slope": s, "budget_allowed": ok, "water": wat[k]}
        if ok:
            R["primary"] = g45.budget(lev[k], inp[k], wat[k], cal, "ebaf_cldarea", "aqua", "desert", rng)
            R["combinations"] = {f"{c}|{d}|{q}": g45.budget(lev[k], inp[k], wat[k], cal, c, d, q, rng) for c, d, q in itertools.product(g45.COVER, g45.DROP, g45.CAL)}
            R["differing_combinations"] = [n for n, b in R["combinations"].items() if b["verdict"] != R["primary"]["verdict"]]
            R["robust"] = not R["differing_combinations"]
            R["verdict_by_calibration_primary_otherwise"] = {q: R["combinations"][f"ebaf_cldarea|aqua|{q}"]["verdict"] for q in g45.CAL}
        else:
            R["primary"] = {"verdict": "no budget verdict (alpha_c or analytic droplet slope outside the registered range)"}
        res[k] = R
    return res


def paper_reading(tab):
    vc = lambda R: R.get("verdict_by_calibration_primary_otherwise", {})
    return bool(all(vc(tab[k]).get("desert") == "closed" and vc(tab[k]).get("plateau") == "a dimming remains" and vc(tab[k]).get("none") == "a dimming remains"
                    for k in ("40-60S", "60S-60N")))


def summary(tab):
    return {k: ({"verdict": R["primary"]["verdict"], "residual_1e3": [1e3 * x for x in R["primary"]["residual"]] if "residual" in R["primary"] else None,
                 "by_calibration": R.get("verdict_by_calibration_primary_otherwise"), "robust": R.get("robust"), "systematic_sd": R.get("water", {}).get("systematic_sd")})
            for k, R in tab.items()} | {"paper_level_reading_applies": paper_reading(tab) if all("verdict_by_calibration_primary_otherwise" in tab[k] for k in ("40-60S", "60S-60N")) else None}


# ------------------------------------------------------------------------------------------------ verification
def p6_noise(Wd, lat, k):
    """Noise of a real sensor-difference series, for the synthetic: residual sd (fraction of the band mean) and lag-1 autocorrelation of the
    F17 - AMSR2 relative anomalies about their linear trend (G45 definition, Jul 2012 - Dec 2022). F17 and AMSR2 only: no GMI or WindSat value."""
    lo, hi = g42.BANDS6[k]
    a, _, _ = g45.band_water(Wd, lat, lo, hi, "2012-07-01", "2022-12-01", "f17", (2013, 2022))
    b, _, _ = g45.band_water(Wd, lat, lo, hi, "2012-07-01", "2022-12-01", "amsr2", (2013, 2022))
    d = (a - b).values
    d = d[np.isfinite(d)]
    t = np.arange(d.size)
    r = d - np.polyval(np.polyfit(t, d, 1), t)
    return {"sd_diff": float(r.std(ddof=2)), "r1": float(np.corrcoef(r[:-1], r[1:])[0, 1]), "n": int(d.size)}


SYN_WHITE_FRAC = 0.2           # share of each sensor's noise variance that is white (not registered; the rest is AR(1))


def synth_series(rng, n, noise, drift_pct_per_decade=0.0, scale=1.0):
    """One sensor: white + AR(1) noise (fractions of the band mean) on n consecutive months, plus a linear drift. The difference of two independent
    sensors has residual sd scale * noise['sd_diff'] and lag-1 autocorrelation noise['r1'] ((1 - SYN_WHITE_FRAC) x phi = r1, phi capped at 0.95)."""
    sd = scale * noise["sd_diff"] / np.sqrt(2)
    phi = float(np.clip(noise["r1"] / (1 - SYN_WHITE_FRAC), 0.0, 0.95))
    sw = sd * np.sqrt(SYN_WHITE_FRAC); sa = sd * np.sqrt(1 - SYN_WHITE_FRAC)
    e = rng.normal(0, sa * np.sqrt(1 - phi ** 2), n)
    ar = np.zeros(n); ar[0] = rng.normal(0, sa)
    for i in range(1, n):
        ar[i] = phi * ar[i - 1] + e[i]
    return ar + rng.normal(0, sw, n) + drift_pct_per_decade / 100 * np.arange(n) / 120.0


def trial_series(rng, idx, noise, drift_in):
    return {k: pd.Series(synth_series(rng, len(idx), noise, -2.0 if k == drift_in else 0.0), index=idx) for k in ("f17", "amsr2", "gmi")}


def choose_interval(rng, noises, ntrial=500):
    """Coverage of zero by each candidate interval on a no-drift difference series (two independent sensors, noise sized as the F17 - AMSR2 difference
    of each deciding band, 106 months as in P1), same trials for both methods; chosen = first method covering in >= COVER_NEEDED in every band."""
    idx = pd.date_range(GMI_START, "2022-12-01", freq="MS")
    y0, y1 = idx[0].year, idx[-1].year
    cov = {m: {} for m in METHODS}
    for k, noise in noises.items():
        hit = {m: 0 for m in METHODS}
        for _ in range(ntrial):
            s = trial_series(rng, idx, noise, None)
            for m in METHODS:
                t = diff_trend(s["f17"], s["gmi"], y0, y1, m)[0]
                hit[m] += not excludes_zero(t)
        for m in METHODS:
            cov[m][k] = hit[m] / ntrial
    chosen = next((m for m in METHODS if all(v >= COVER_NEEDED for v in cov[m].values())), None)
    return {"coverage_of_zero": cov, "needed": COVER_NEEDED, "n_trials": ntrial, "chosen": chosen, "passed": bool(chosen is not None)}


def synthetic_one(rng, noise, method, ntrial=500):
    """Three sensors (F17-like, AMSR2-like, GMI-like reference), independent noise, one with a -2 % per decade drift, over P1's months; the rules
    (classify on P1 = F17 - GMI and P2 = AMSR2 - GMI with the chosen interval). Gated: with no drift a sensor is named in <= NODRIFT_ALLOWED.
    Reported, not gated: the shares at which a -2 % per decade drift in F17 or AMSR2 is named; low-power flag below LOW_POWER. Covers the naming rule only."""
    idx = pd.date_range(GMI_START, "2022-12-01", freq="MS")
    y0, y1 = idx[0].year, idx[-1].year

    def trial(drift_in):
        s = trial_series(rng, idx, noise, drift_in)
        return classify(diff_trend(s["f17"], s["gmi"], y0, y1, method)[0], diff_trend(s["amsr2"], s["gmi"], y0, y1, method)[0])
    res = {"n_trials": ntrial, "months": len(idx), "noise": noise, "method": method}
    for drift_in, want in (("f17", "F17 drifts"), ("amsr2", "AMSR2 drifts")):
        res[f"detection_drift_in_{drift_in}_named_reported_not_gated"] = float(np.mean([trial(drift_in) == want for _ in range(ntrial)]))
    labs = [trial(None) for _ in range(ntrial)]
    share = float(np.mean([x in ("F17 drifts", "AMSR2 drifts") for x in labs]))
    res["no_drift_names_a_sensor"] = {"share": share, "allowed": NODRIFT_ALLOWED, "passed": bool(share <= NODRIFT_ALLOWED)}
    res["drift_in_reference_gmi_both_differ_share_informational"] = float(np.mean([trial("gmi") == "both differ" for _ in range(ntrial)]))
    res["passed"] = res["no_drift_names_a_sensor"]["passed"]
    return res


def synthetic(rng, Wd, lat, bands=("40-60S", "60S-60N")):
    """Item 3 as corrected: choose the interval method by coverage (gate a), then test the rules with it (gate b), report detection (c)."""
    noises = {k: p6_noise(Wd, lat, k) for k in bands}
    res = {"interval_choice": choose_interval(rng, noises)}
    if res["interval_choice"]["chosen"] is None:
        return res | {"passed": False, "note": "neither interval covers: the arbitration is not run"}
    m = res["interval_choice"]["chosen"]
    res["interval_method"] = m
    for k in bands:
        res[k] = synthetic_one(rng, noises[k], m)
    res["low_power_at_40-60S"] = bool(min(res["40-60S"]["detection_drift_in_f17_named_reported_not_gated"], res["40-60S"]["detection_drift_in_amsr2_named_reported_not_gated"]) < LOW_POWER)
    res["passed"] = bool(all(res[k]["passed"] for k in bands))
    return res


def smoke(method):
    """The arbitration code path end to end on stand-in sensors (gmi <- F16, windsat <- jittered AMSR2; neither is a GMI or WindSat series), with the
    month minimum lowered so that every branch (including P5 and linearity) is exercised. Structure and finiteness only."""
    d = xr.open_dataset(g45.OUT / "g26" / "box5.nc").load()
    Wd, lat = g45.water()
    rng = np.random.default_rng(SEED)
    t, W, pres = entry(d, "amsr2")
    jit = (t, W * (1 + 0.03 * rng.standard_normal((len(t), 1, 1))), pres)       # AMSR2 with a monthly scale jitter, so that no difference series is identically zero
    Wd = dict(Wd, gmi=entry(d, "f16"), windsat=jit)
    wat = g45.water_terms(Wd, lat)
    arb = arbitrate(Wd, lat, wat, method, {"default": 40, "P5": 40, "half": 40})
    ok = True
    for k in REGIONS:
        R = arb["regions"][k]
        for n in PAIRS:
            p = R["pairs"][n]
            ok &= bool(p["result"] and np.isfinite(p["pct"]) and np.isfinite(p["ci95"]))
        ok &= R["references_agree"] is not None and R["arbitrated_class"] in ("F17 drifts", "AMSR2 drifts", "both consistent", "both differ", "references disagree: no arbitration")
        ok &= len(R["pairs"]["P3"]["subperiods"]) == 2
    wA, wB = wat_A(wat, arb), wat_B(wat, arb)
    ok &= all(v is not None for v in wA.values())
    return {"passed": bool(ok), "classes": {k: arb["regions"][k]["arbitrated_class"] for k in REGIONS}} | {"n_B_regions": int(sum(v is not None for v in wB.values()))}


def verify():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    v = {}
    OD.mkdir(parents=True, exist_ok=True)
    Wd, lat = load_Wd()
    de = build_extra_cache()
    # cache: months present equal the files on disk (inside g26's window); the box means of F17 rebuilt here equal g26's own cache
    pres_files = {s: [bool(g26.file_for(s, t.year, t.month).exists()) for t in g26.MASTER] for s in EXTRA}
    ok_pres = all(list(de["present"].sel(sensor=s).values.astype(bool)) == pres_files[s] for s in EXTRA)
    ti = int(np.nonzero(g26.MASTER == pd.Timestamp("2015-07-01"))[0][0])
    mine = box_month("f17", g26.MASTER[ti])
    ref = xr.open_dataset(g45.OUT / "g26" / "box5.nc")["W"].sel(sensor="f17").isel(time=ti).values
    same = bool(np.array_equal(np.isnan(mine), np.isnan(ref)) and np.allclose(mine[np.isfinite(mine)], ref[np.isfinite(ref)], atol=1e-3))
    v["cache"] = {"months_present": {s: int(sum(pres_files[s])) for s in EXTRA}, "present_equals_files": bool(ok_pres), "f17_2015_07_box_means_equal_g26_cache": same,
                  "passed": bool(ok_pres and same and all(sum(pres_files[s]) > 0 for s in EXTRA))}
    # item 1: P6 (G45 definition) reproduces G45; g45's default behaviour is unchanged by the refactor (compared with its stored output)
    wat = g45.water_terms(*g45.water())
    g45j = json.loads((OUT / "g45" / "joint_budget.json").read_text())["regions"]
    p6 = {k: wat[k]["f17_minus_amsr2_pct_per_decade"] for k in ("40-60S", "60S-60N")}
    stored = {k: g45j[k]["water"]["f17_minus_amsr2_pct_per_decade"] for k in p6}
    same_stored = all(abs(wat[k][f] - g45j[k]["water"][f]) < 1e-9 for k in REGIONS for f in ("dlnL", "dlnL_ci95", "systematic_sd", "n_boxes", "f17_minus_amsr2_ci95"))
    v["item1_P6_vs_G45"] = {"here_pct_per_decade": p6, "registered": {"40-60S": -2.77, "60S-60N": -1.79}, "stored_g45_json": stored, "tolerance": 0.15,
                            "passed": bool(abs(p6["40-60S"] + 2.77) <= 0.15 and abs(p6["60S-60N"] + 1.79) <= 0.15 and same_stored), "all_water_terms_equal_g45_json": bool(same_stored)}
    # g45's budget code with the unchanged water terms and G45's stream reproduces its stored verdicts and residual medians
    inp, cal = g45.committed()
    lev = g45.ebaf_levels()
    tab = budget_tables(lev, inp, cal, wat, np.random.default_rng(g45.SEED))
    eq = all(tab[k]["primary"]["verdict"] == g45j[k]["primary"]["verdict"] and (tab[k]["primary"].get("residual") == g45j[k]["primary"].get("residual")) and
             tab[k].get("verdict_by_calibration_primary_otherwise") == g45j[k].get("verdict_by_calibration_primary_otherwise") for k in REGIONS)
    v["item1b_budget_tables_reproduce_g45"] = {"passed": bool(eq)}
    v["item2_documented_verify_blocks"] = {"passed": None, "status": "NOT RE-RUN here: registered as done in the data step; the RSS reference blocks are not stored in the repository"}
    v["item3_synthetic"] = synthetic(rng, *g45.water())
    v["item_smoke_arbitration_path_on_stand_in_sensors"] = smoke(v["item3_synthetic"].get("interval_method", "lag1"))
    v["item4_review"] = {"passed": None, "status": "pending (separate review, not part of this script)"}
    gate = ("cache", "item1_P6_vs_G45", "item1b_budget_tables_reproduce_g45", "item3_synthetic", "item_smoke_arbitration_path_on_stand_in_sensors")
    v["passed"] = bool(all(v[g]["passed"] for g in gate))
    v["wall_seconds"] = time.time() - t0
    return v


def show(v):
    P = lambda b: "PASS" if b else ("FAIL" if b is False else "n/a ")
    c = v["cache"]
    print(f"cache        {P(c['passed'])}  months present {c['months_present']}, equal to files on disk {c['present_equals_files']}, F17 2015-07 box means equal g26's {c['f17_2015_07_box_means_equal_g26_cache']}")
    i = v["item1_P6_vs_G45"]
    print(f"item 1       {P(i['passed'])}  P6 40-60S {i['here_pct_per_decade']['40-60S']:+.3f} (G45 -2.77), 60S-60N {i['here_pct_per_decade']['60S-60N']:+.3f} (G45 -1.79), tol 0.15; "
          f"all G45 water terms equal stored json: {i['all_water_terms_equal_g45_json']}")
    print(f"item 1b      {P(v['item1b_budget_tables_reproduce_g45']['passed'])}  budget tables (g45.budget, G45 seed and order) reproduce stored G45 verdicts and residuals")
    print(f"item 2       {P(v['item2_documented_verify_blocks']['passed'])}  {v['item2_documented_verify_blocks']['status']}")
    s = v["item3_synthetic"]; ic = s["interval_choice"]
    print(f"item 3a      {P(ic['passed'])}  interval coverage of zero, no-drift difference, {ic['n_trials']} trials, needed {ic['needed']}: " + "; ".join(f"{m} " + ", ".join(f"{k} {x:.3f}" for k, x in c.items()) for m, c in ic["coverage_of_zero"].items()) + f"  -> chosen: {ic['chosen']}")
    for k, r in s.items():
        if isinstance(r, dict) and "no_drift_names_a_sensor" in r:
            d = [r[f"detection_drift_in_{x}_named_reported_not_gated"] for x in ("f17", "amsr2")]
            print(f"item 3b/c    {P(r['passed'])}  {k:7s} sd {r['noise']['sd_diff']:.4f} r1 {r['noise']['r1']:.2f}, {r['method']}: no drift names a sensor {r['no_drift_names_a_sensor']['share']:.3f} (<= {NODRIFT_ALLOWED}); "
                  f"detection of -2 %/dec (not gated) F17 {d[0]:.3f} AMSR2 {d[1]:.3f}; drift in reference -> both differ {r['drift_in_reference_gmi_both_differ_share_informational']:.3f}")
    if "low_power_at_40-60S" in s:
        print(f"             low-power flag at 40-60S (detection < {LOW_POWER}): {s['low_power_at_40-60S']}")
    m = v["item_smoke_arbitration_path_on_stand_in_sensors"]
    print(f"smoke path   {P(m['passed'])}  arbitrate/wat_A/wat_B on stand-in sensors (gmi<-F16, windsat<-jittered AMSR2), month minimum 40 (halves too), chosen interval; regions with B: {m['n_B_regions']}")
    print(f"item 4       {P(v['item4_review']['passed'])}  {v['item4_review']['status']}")


def run():
    vf = json.loads((OD / "verification.json").read_text())
    method = vf["item3_synthetic"]["interval_method"]
    rng_seed = g45.SEED
    inp, cal = g45.committed()
    lev = g45.ebaf_levels()
    Wd, lat = load_Wd()
    wat = g45.water_terms(Wd, lat)
    arb = arbitrate(Wd, lat, wat, method)
    arb["definitions"] = {"pairs": {n: list(p[:4]) for n, p in PAIRS.items()}, "min_months": MIN_MONTHS, "interval_method": method, "min_box_fraction_of_g45": MIN_BOX_FRACTION,
                          "anomaly_base": "all full calendar years inside the pair's period", "units": "% of the band mean per decade (G42 trend interval)"}
    for k in REGIONS:
        R = arb["regions"][k]
        print(f"[{k:8s}] " + "  ".join(f"{n} " + (f"{p['pct']:+.2f}+-{p['ci95']:.2f}" if p.get("result") else "none") for n, p in R["pairs"].items()) + f"  refs {R['references_agree']}  -> {R['arbitrated_class']}"
              + (f"  linear {R['f17_drift_linearity']['linear']}" if R["f17_drift_linearity"] else ""), flush=True)
    (OD / "arbitration.json").write_text(jd(arb))
    g45full = json.loads((OUT / "g45" / "joint_budget.json").read_text())
    g45j = g45full["regions"]
    stored = {k: {"verdict": g45j[k]["primary"]["verdict"], "residual_1e3": [1e3 * x for x in g45j[k]["primary"]["residual"]] if "residual" in g45j[k]["primary"] else None,
                  "by_calibration": g45j[k].get("verdict_by_calibration_primary_otherwise"), "robust": g45j[k].get("robust"), "systematic_sd": g45j[k]["water"]["systematic_sd"]} for k in REGIONS}
    variants = {"A": wat_A(wat, arb), "B": wat_B(wat, arb), "B_systematic_zero_UNREGISTERED_sensitivity": wat_B(wat, arb, keep_systematic=False)}
    out = {"definitions": {"A": "systematic sd = 0.9 x |P1 trend| in place of 0.9 x |P6 trend|", "B": "dlnL - 0.9 x P1/100, interval + 0.9 x P1 interval/100, G45 systematic kept; only where F17 drifts and is linear",
                           "B_systematic_zero_UNREGISTERED_sensitivity": "as B with the systematic sd set to 0 (registration silent on the systematic in B)",
                           "draws": g45.NDRAW, "seed": rng_seed, "interval_method_for_P1_to_P5": method, "stream": "one stream per variant, G45's order (regions in order, primary then 27 combinations)"},
           "g45_stored": stored | {"paper_level_reading_applies": g45full["paper_level_reading_applies"]}, "variants": {}}
    for name, w in variants.items():
        tab = budget_tables(lev, inp, cal, w, np.random.default_rng(rng_seed))
        out["variants"][name] = {"summary": summary(tab), "regions": tab}
        for k in REGIONS:
            s = out["variants"][name]["summary"][k]
            print(f"  {name:6s} {k:8s} {s['verdict']}" + (f"  rho {s['residual_1e3'][1]:+.2f} [{s['residual_1e3'][0]:+.2f}, {s['residual_1e3'][2]:+.2f}]  by cal {s['by_calibration']} robust {s['robust']}" if s["residual_1e3"] else ""), flush=True)
        print(f"  {name:6s} paper-level reading applies: {out['variants'][name]['summary']['paper_level_reading_applies']}", flush=True)
    (OD / "budget_rerun.json").write_text(jd(out))
    return arb


def posthoc():
    """POST-HOC (labelled, not registered; the registered consequence of the failed interval gate is that the arbitration is not run):
    pair trends P1-P5 in every band with both candidate intervals, no decision rules, no budget."""
    Wd, lat = load_Wd(True)
    wat = g45.water_terms(Wd, lat)
    out = {"label": "POST-HOC, not registered; interval gate failed in verify (see docs/analysis_plan.md G46 result)", "bands": {}}
    for k in REGIONS:
        lo, hi = g42.BANDS6[k]
        out["bands"][k] = {m: {n: pair_trend(Wd, lat, lo, hi, a, b, t0, t1, subs, wat[k]["n_boxes"], MIN_MONTHS.get(n, MIN_MONTHS["default"]), MIN_MONTHS["half"], m)
                               for n, (a, b, t0, t1, subs) in PAIRS.items()} for m in METHODS}
        out["bands"][k]["P6"] = {"pct": wat[k]["f17_minus_amsr2_pct_per_decade"], "ci95": wat[k]["f17_minus_amsr2_ci95"]}
    (OD / "posthoc_pairs.json").write_text(jd(out))
    for k in REGIONS:
        row = "  ".join(f"{n} {out['bands'][k]['annual'][n]['pct']:+.2f}±{out['bands'][k]['annual'][n]['ci95']:.2f}" if out['bands'][k]['annual'][n].get("pct") is not None else f"{n} -" for n in PAIRS)
        print(f"{k:8s} annual: {row}  P6 {out['bands'][k]['P6']['pct']:+.2f}±{out['bands'][k]['P6']['ci95']:.2f}", flush=True)


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    OD.mkdir(parents=True, exist_ok=True)
    if stage == "verify":
        v = verify()
        (OD / "verification.json").write_text(jd(v))
        show(v)
        print("VERIFY PASSED" if v["passed"] else "VERIFY FAILED", flush=True)
    elif stage == "run":
        vf = OD / "verification.json"
        if not (vf.exists() and json.loads(vf.read_text()).get("passed")):
            raise SystemExit("verification not stored as passed: run the verify stage first")
        run()
        runlog.write(OD, {"inputs": ["outputs/g26/box5.nc", "outputs/g46/box5_extra.nc", "data/raw/rss_mw/gmi", "data/raw/rss_mw/windsat", "outputs/g45/joint_budget.json",
                                     "outputs/g42/lidar_closure_global.json", "outputs/g43/invariant_targets.json", "outputs/g44/cover_imager_vs_lidar.json", "data/raw/ceres_ebaf_ed4.2.1"]})
        print("wrote", OD / "arbitration.json", OD / "budget_rerun.json", flush=True)
    elif stage == "posthoc":
        posthoc()
    else:
        raise SystemExit("usage: g46_water_arbitration.py verify|run|posthoc")


if __name__ == "__main__":
    main()
