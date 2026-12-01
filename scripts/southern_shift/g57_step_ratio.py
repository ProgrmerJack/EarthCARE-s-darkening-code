"""G57 (docs/analysis_plan.md, pre-registered 2026-11-18T11:21:17Z; tracker task A): is the 2015-16 southern step in MODIS
radiances viewing the same CERES footprints at the same instant?

Stages (.venv/bin/python scripts/southern_shift/g57_step_ratio.py verify | power | run [--workers N]):
  verify  applies the frozen G55 models (sha256 checked) to every day file 2007-2019, per month and band the mean of
          q = ln L_CERES - ln L_hat_MODIS and of y = ln L_CERES (outputs/g57/monthly_{sat}.json); passes only if the monthly
          mean q reproduces outputs/g55/monthly_q_{sat}.json (full model, three bands) to 1e-9 % in every month.
  power   2007-2014 only: residual sd and lag-1 of deseasonalised Aqua q_S and Terra (q_S - q_T); 2 000 AR(1) simulations on
          the 84-month window design (seed 20261118); run_allowed if both median 95 % step half-widths <= 0.5 %.
  run     refuses unless verify passed and power.run_allowed; steps 2017-19 minus 2011-14 of q, of y and of latitude
          differences; registered decisions, controls -> outputs/g57/result.json.

Uses the footprint reader and statistics helpers of scripts/southern_shift/g55_modis_broadband.py unchanged (same footprints, same models).
"""
import json, os, sys, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import stats as sps

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g55_modis_broadband as g55  # noqa: E402
from darkening.config import ROOT  # noqa: E402
from darkening import runlog  # noqa: E402

OD = ROOT / "outputs" / "g57"
SATS = g55.SATS
BN = g55.BNAMES                      # S4060, T2020, N4060
YEARS = range(2007, 2020)
BEFORE = ("2011-01", "2014-12")
AFTER = ("2017-01", "2019-12")
SEED, NSIM, HW_LIM, CTRL_BIG = 20261118, 2000, 0.5, 0.5
TOL = 1e-9


# ---------------------------------------------------------------------------------------------- aggregation
def agg_day(args):
    """Per band: n, sum q, sum y (q from the frozen full model) for one day file."""
    path, mpath = args
    out = np.zeros((3, 3))
    r = g55.read_day(path)
    if r is None:
        return out
    B = np.load(mpath)["B"]
    X, y, cls, band, _ = r
    q = y - (B[cls, 0] + (X * B[cls, 1:]).sum(1))
    out[:, 0] = np.bincount(band, minlength=3)
    out[:, 1] = np.bincount(band, weights=q, minlength=3)
    out[:, 2] = np.bincount(band, weights=y, minlength=3)
    return out


def monthly(sat, workers):
    fs = g55.day_files(sat, YEARS)
    mp = g55.OD / f"model_{sat}.npz"
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(agg_day, [(f, str(mp)) for f in fs], chunksize=4))
    mo = {}
    for f, a in zip(fs, res):
        d = f.name.split("_")[-1]
        ym = d[:4] + "-" + d[4:6]
        mo.setdefault(ym, np.zeros((3, 3)))
        mo[ym] += a
    return {ym: {"n": {b: int(a[i, 0]) for i, b in enumerate(BN)},
                 "q_mean_pct": {b: (100 * a[i, 1] / a[i, 0]) if a[i, 0] else None for i, b in enumerate(BN)},
                 "y_mean_pct": {b: (100 * a[i, 2] / a[i, 0]) if a[i, 0] else None for i, b in enumerate(BN)}}
            for ym, a in sorted(mo.items())}


def verify(workers):
    tr = g55.jload(g55.OD / "train.json")
    res = {"tolerance_pct": TOL, "satellites": {}}
    for sat in SATS:
        if g55.sha(g55.OD / f"model_{sat}.npz") != tr["satellites"][sat]["model_sha256"]:
            raise SystemExit(f"G57 verify refused: model_{sat}.npz changed since G55 training")
        mo = monthly(sat, workers)
        (OD / f"monthly_{sat}.json").write_text(g55.jdump(mo))
        ref = g55.jload(g55.OD / f"monthly_q_{sat}.json")
        worst, nmo, mism = 0.0, 0, []
        for ym, a in mo.items():
            for b in BN:
                r = ref.get(ym, {}).get("q_mean_pct", {}).get(b, [None])[0]
                v = a["q_mean_pct"][b]
                if (r is None) != (v is None):
                    mism.append(f"{ym} {b} presence")
                    continue
                if r is None:
                    continue
                d = abs(r - v); worst = max(worst, d); nmo += 1
                if ref[ym]["n"][b] != a["n"][b]:
                    mism.append(f"{ym} {b} n {ref[ym]['n'][b]} vs {a['n'][b]}")
        missing_ref = [ym for ym in ref if YEARS.start <= int(ym[:4]) < YEARS.stop and ym not in mo]
        res["satellites"][sat] = {"months": len(mo), "values_compared": nmo, "max_abs_diff_pct": worst, "mismatches": mism[:20],
                                  "n_mismatches": len(mism), "months_in_g55_not_recomputed": missing_ref,
                                  "pass": bool(worst <= TOL and not mism and not missing_ref and nmo > 0)}
    res["pass"] = all(res["satellites"][s]["pass"] for s in SATS)
    (OD / "verify.json").write_text(g55.jdump(res)); print(g55.jdump(res))
    runlog.write(OD / "verify_log", {"inputs": ["data/extract/ssf_allfp_terra", "data/extract/ssf_allfp_aqua", "outputs/g55/model_terra.npz",
                                                "outputs/g55/model_aqua.npz", "outputs/g55/monthly_q_terra.json", "outputs/g55/monthly_q_aqua.json"]}, {"stage": "verify"})


# ---------------------------------------------------------------------------------------------- statistics
def series(mo, months, key, b):
    return np.array([mo[m][key][b] if m in mo and mo[m][key][b] is not None else np.nan for m in months])


def window_months():
    return g55.months_between(*BEFORE) + g55.months_between(*AFTER)


def step_fit(months, v):
    """OLS of v on [1, after] over the window months; lag-1 between consecutive present months floored at 0; t on n_eff - 2."""
    v = np.asarray(v, float); ok = np.isfinite(v)
    t = np.array([g55.mi(m) for m in months]); aft = (t >= g55.mi(AFTER[0])).astype(float)
    X = np.column_stack([np.ones(len(t)), aft])[ok]; yv = v[ok]; tt = t[ok]
    beta = np.linalg.lstsq(X, yv, rcond=None)[0]; res = yv - X @ beta
    adj = np.diff(tt) == 1
    r1 = max(float(np.corrcoef(res[:-1][adj], res[1:][adj])[0, 1]), 0.0) if adj.sum() > 5 and res.std() > 0 else 0.0
    n = int(ok.sum()); neff = n * (1 - r1) / (1 + r1)
    if neff <= 3:
        return {"n": n, "r1": r1, "n_eff": neff, "error": "n_eff too small"}
    s2 = (res @ res) / (neff - 2); cov = s2 * np.linalg.inv(X.T @ X); tc = sps.t.ppf(0.975, neff - 2)
    st, hw = float(beta[1]), float(tc * np.sqrt(cov[1, 1]))
    return {"n": n, "n_before": int((ok & (aft == 0)).sum()), "n_after": int((ok & (aft == 1)).sum()), "r1": r1, "n_eff": float(neff),
            "step_pct": st, "ci95_pct": hw, "lo": st - hw, "hi": st + hw}


def power():
    ms = g55.months_between("2007-01", "2014-12")
    mo = {s: g55.jload(OD / f"monthly_{s}.json") for s in SATS}
    v = {"aqua_qS": series(mo["aqua"], ms, "q_mean_pct", "S4060"),
         "terra_qS_minus_qT": series(mo["terra"], ms, "q_mean_pct", "S4060") - series(mo["terra"], ms, "q_mean_pct", "T2020")}
    wm = window_months(); t = np.array([g55.mi(m) for m in wm])
    rng = np.random.default_rng(SEED)
    out = {"seed": SEED, "nsim": NSIM, "halfwidth_limit_pct": HW_LIM, "design_months": len(wm), "series": {}}
    for name, x in v.items():
        d = g55.deseason(ms, x); ok = np.isfinite(d)
        sd = float(np.nanstd(d[ok]) * np.sqrt(ok.sum() / max(ok.sum() - 12, 1)))
        adj = ok[:-1] & ok[1:]
        r1 = float(max(np.corrcoef(d[:-1][adj], d[1:][adj])[0, 1], 0.0))
        hws = []
        for _ in range(NSIM):
            # AR(1) noise run continuously through the calendar (including the 2015-16 gap), sampled at the window months
            e = rng.standard_normal(t.max() - t.min() + 1)
            y = np.empty_like(e); y[0] = e[0]
            for i in range(1, len(e)):
                y[i] = r1 * y[i - 1] + np.sqrt(1 - r1 ** 2) * e[i]
            f = step_fit(wm, sd * y[t - t.min()])
            hws.append(f.get("ci95_pct", np.inf))
        out["series"][name] = {"n_months_2007_2014": int(ok.sum()), "resid_sd_pct": sd, "lag1_floored": r1,
                               "median_halfwidth_step_pct": float(np.median(hws))}
    out["run_allowed"] = all(s["median_halfwidth_step_pct"] <= HW_LIM for s in out["series"].values())
    (OD / "power.json").write_text(g55.jdump(out)); print(g55.jdump(out))
    runlog.write(OD / "power_log", {"inputs": ["outputs/g57/monthly_terra.json", "outputs/g57/monthly_aqua.json"]}, {"stage": "power", "seed": SEED})


def decide(Q, C):
    """Registered rule: C's interval includes 0 -> no step to test; Q interval wholly on the zero side of C/2 -> confirms;
    wholly beyond C/2 on C's side -> CERES-only; else undetermined."""
    if "error" in Q or "error" in C:
        return "error"
    if C["lo"] <= 0 <= C["hi"]:
        return "no southern CERES step to test"
    h = C["step_pct"] / 2
    if C["step_pct"] < 0:
        if Q["lo"] > h: return "MODIS confirms the step (at least half)"
        if Q["hi"] < h: return "CERES-only (MODIS confirms less than half)"
    else:
        if Q["hi"] < h: return "MODIS confirms the step (at least half)"
        if Q["lo"] > h: return "CERES-only (MODIS confirms less than half)"
    return "undetermined"


def big(f):
    return bool("error" not in f and (f["lo"] > 0 or f["hi"] < 0) and abs(f["step_pct"]) > CTRL_BIG)


def run():
    for p, key in ((OD / "verify.json", "pass"), (OD / "power.json", "run_allowed")):
        if not p.exists() or not g55.jload(p).get(key):
            raise SystemExit(f"G57 run refused: {p.name} missing or {key} not true")
    wm = window_months()
    mo = {s: g55.jload(OD / f"monthly_{s}.json") for s in SATS}
    ds = lambda x: g55.deseason(wm, x)
    q = {s: {b: series(mo[s], wm, "q_mean_pct", b) for b in BN} for s in SATS}
    y = {s: {b: series(mo[s], wm, "y_mean_pct", b) for b in BN} for s in SATS}
    out = {"windows": {"before": BEFORE, "after": AFTER}, "per_satellite": {}}
    for s in SATS:
        r = {}
        for b in BN:
            r[f"Q_{b}"] = step_fit(wm, ds(q[s][b])); r[f"C_{b}"] = step_fit(wm, ds(y[s][b]))
            r[f"M_{b}"] = step_fit(wm, ds(y[s][b] - q[s][b]))
        for x in ("T2020",):
            r["D_ST"] = step_fit(wm, ds(q[s]["S4060"] - q[s][x])); r["C_ST"] = step_fit(wm, ds(y[s]["S4060"] - y[s][x]))
            r["M_ST"] = step_fit(wm, ds((y[s]["S4060"] - q[s]["S4060"]) - (y[s][x] - q[s][x])))
        r["D_NT"] = step_fit(wm, ds(q[s]["N4060"] - q[s]["T2020"]))
        out["per_satellite"][s] = r
    A, T = out["per_satellite"]["aqua"], out["per_satellite"]["terra"]
    frac = lambda C, Q: (C["step_pct"] - Q["step_pct"]) / C["step_pct"] if "error" not in C and C["step_pct"] != 0 else None
    p1 = {"Q": A["Q_S4060"], "C": A["C_S4060"], "M": A["M_S4060"], "F": frac(A["C_S4060"], A["Q_S4060"]), "decision": decide(A["Q_S4060"], A["C_S4060"])}
    # correction before the run (analysis_plan, 2026-11-18T11:23:53Z): P2 is decided against Terra's own southern step C_S;
    # the registered-literal comparison with C_ST is reported alongside.
    p2 = {"Q": T["D_ST"], "C": T["C_S4060"], "M_S_minus_DST_point": T["C_S4060"]["step_pct"] - T["D_ST"]["step_pct"], "F": frac(T["C_S4060"], T["D_ST"]), "decision": decide(T["D_ST"], T["C_S4060"]),
          "registered_literal": {"C_ST": T["C_ST"], "M_ST": T["M_ST"], "F": frac(T["C_ST"], T["D_ST"]), "decision": decide(T["D_ST"], T["C_ST"])}}
    p1c = {"Q": A["D_ST"], "C": A["C_ST"], "F": frac(A["C_ST"], A["D_ST"]), "decision": decide(A["D_ST"], A["C_ST"])}
    dd = step_fit(wm, ds((q["terra"]["S4060"] - q["terra"]["T2020"]) - (q["aqua"]["S4060"] - q["aqua"]["T2020"])))
    ctrl = {"i_aqua_D_NT": A["D_NT"], "i_terra_D_NT": T["D_NT"], "i_not_clean": big(A["D_NT"]) or big(T["D_NT"]),
            "ii_terra_minus_aqua_D_ST": dd, "ii_satellites_disagree": big(dd), "iii_aqua_D_ST_consistency": p1c}
    conf = "MODIS confirms the step (at least half)"
    out.update(primary={"P1_aqua_Q_S": p1, "P2_terra_D_ST": p2}, controls=ctrl,
               paper_level=bool(p1["decision"] == conf and p2["decision"] == conf and not ctrl["i_not_clean"] and not ctrl["ii_satellites_disagree"]))
    (OD / "result.json").write_text(g55.jdump(out)); print(g55.jdump({k: out[k] for k in ("primary", "controls", "paper_level")}))
    runlog.write(OD, {"inputs": ["outputs/g57/monthly_terra.json", "outputs/g57/monthly_aqua.json", "outputs/g57/verify.json", "outputs/g57/power.json"]}, {"stage": "run"})


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    st = sys.argv[1] if len(sys.argv) > 1 else ""
    w = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 8
    OD.mkdir(parents=True, exist_ok=True)
    if st == "verify":
        verify(w)
    elif st == "power":
        power()
    elif st == "run":
        run()
    else:
        raise SystemExit("usage: g57_step_ratio.py verify | power | run [--workers N]")
