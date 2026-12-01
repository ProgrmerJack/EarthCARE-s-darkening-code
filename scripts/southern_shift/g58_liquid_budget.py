"""G58 (docs/analysis_plan.md, pre-registered 2026-11-18T11:26:37Z; tracker task C): does a thinning of liquid cloud (less water,
larger droplets) account for the 2015-16 southern step?

Predicted ln-tau change x = w - r (w = ln(1 + MW/100), microwave liquid water; r = ln r_e anomaly, CLDPROP), predicted relative
reflected-SW change p_K = (K / Sbar) x, observed c = ln(SW / SOL) (EBAF, G56 series), residual e_K = c - p_K; window steps
2017-01..2019-12 minus 2012-07..2015-12 with the G35 step interval.

Stages (.venv/bin/python scripts/southern_shift/g58_liquid_budget.py verify | run):
  verify  (1) AMSR2 40-60 S window step with G56's windows from outputs/g56/series.csv = G56 value (1e-9);
          (2) VIIRS ln r_e 40-60 S step with G35's windows and code path = G35 value (1e-9);
          (3) synthetic: an imposed x step propagates to p_K exactly. Computes no G58 combination.
  run     refuses unless verify passed; all quantities, labels, controls, sensitivities -> outputs/g58/result.json.
"""
import json, os, sys, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g24_property_budget as g24  # noqa: E402
import g35_independent_step as g35  # noqa: E402
from darkening.config import OUT  # noqa: E402
from darkening import runlog  # noqa: E402

OD = OUT / "g58"
BEFORE, AFTER = ("2012-07", "2015-12"), ("2017-01", "2019-12")
BANDS = {"S": "40-60S", "T": "20S-20N", "N": "40-60N"}
# tropics: 5-degree rows centred -17.5..17.5 (G24 defines only the two mid-latitude bands; added here, not in g24)
g24.BAND2D["20S-20N"] = np.isin(np.arange(24), list(range(8, 16)))[:, None] & np.ones((24, 72), bool)
KJ = json.loads((OUT / "g24" / "property_budget.json").read_text())["verification_item4_K_and_SK_over_3"]
TOL = 1e-9


def jdump(o):
    def d(x):
        if isinstance(x, np.floating): return float(x)
        if isinstance(x, np.integer): return int(x)
        if isinstance(x, np.bool_): return bool(x)
        if isinstance(x, np.ndarray): return x.tolist()
        raise TypeError(type(x))
    return json.dumps(o, indent=1, default=d)


def g56_series():
    return pd.read_csv(OUT / "g56" / "series.csv", index_col=0, parse_dates=True)


def months(a, b):
    return pd.date_range(f"{a}-01", f"{b}-01", freq="MS")


def win_index():
    return months(*BEFORE).append(months(*AFTER))


def dse_win(s):
    """Deseasonalise a monthly Series with its calendar-month means over the two windows together (window months only)."""
    s = s.reindex(win_index())
    return s - s.groupby(s.index.month).transform("mean")


def wstep(s):
    """G35 step of a Series indexed by the window months."""
    return g35.step(s.reindex(months(*BEFORE)).values, s.reindex(months(*AFTER)).values)


def K_of(region):
    k = KJ["40-60N" if region == "N" else "40-60S"]
    return {"measured": 3 * k["S_K_over_3_measured_W_m2_per_unit_lnNd"], "analytic": 3 * k["S_K_over_3_analytic_W_m2_per_unit_lnNd"]}


def re_series(src, pair, band, before, after, ext=None, field="xr"):
    """G35 Part B code path: ln r_e (or ln tau) anomaly band series on MASTER (g24), boxes valid over the windows."""
    F = g24.get_feat(src, pair)
    bef, aft = g24.tmask(*before), g24.tmask(*after)
    win = bef | aft
    ext = g24.tmask(before[0], after[1]) if ext is None else ext
    cand = g24.cand_boxes(g24.LAND_OCEAN) & g24.BAND2D[band]
    boxes = g24.box_set(F["valid5"], win, cand)
    an = g24.anomaly(F[field], ext, boxes, clim_mask=win)
    return pd.Series(g24.bseries(an, boxes, band), index=g24.MASTER), boxes


def re_diff_series(pair, band, before, after):
    """VIIRS minus Aqua ln r_e on the common boxes (G35 difference path)."""
    Fv, Fa = g24.get_feat("snpp", pair), g24.get_feat("aqua", pair)
    bef, aft = g24.tmask(*before), g24.tmask(*after); win = bef | aft; ext = g24.tmask(before[0], after[1])
    cand = g24.cand_boxes(g24.LAND_OCEAN) & g24.BAND2D[band]
    inter = g24.box_set(Fv["valid5"], win, cand) & g24.box_set(Fa["valid5"], win, cand)
    xa = g24.anomaly(Fa["xr"], ext, inter, clim_mask=win); xv = g24.anomaly(Fv["xr"], ext, inter, clim_mask=win)
    both = np.isfinite(xa) & np.isfinite(xv)
    return pd.Series(g24.bseries(np.where(both, xv - xa, np.nan), inter, band), index=g24.MASTER)


# ---------------------------------------------------------------------------------------------- verify
def verify():
    df = g56_series(); res = {}
    s = df["MWLWP_amsr2@S"]
    g56 = json.loads((OUT / "g56" / "steps.json").read_text())["testable_run"]["MWLWP_amsr2@S"]["window"]["step"]
    # G56 windows and deseasonalisation (calendar-month means of the record 2012-07..2022-12 for AMSR2), g36-style step
    import g56_step_mechanisms as g56m
    rec = s.loc["2012-07-01":"2022-12-01"]
    d = pd.Series(g56m.dse_np(rec.values, rec.index.month.values), index=rec.index)
    st = g35.step(d.loc["2011-01-01":"2015-12-01"].values, d.loc["2017-01-01":"2019-12-01"].values)["step"]
    res["1_amsr2_g56_window_step"] = {"here": st, "g56": g56, "pass": bool(abs(st - g56) < TOL)}
    ref = json.loads((OUT / "g35" / "independent_step.json").read_text())["B"]["samples"]["all_months"]["40-60S"]["instruments"]["viirs"]["x_r"]["step"]
    r, _ = re_series("snpp", "std", "40-60S", g35.BEFORE_B, g35.AFTER_B, ext=g24.tmask("2012-03", "2021-12"))
    st2 = g35.step(r[g24.tmask(*g35.BEFORE_B)].values, r[g24.tmask(*g35.AFTER_B)].values)["step"]
    res["2_viirs_re_g35_step"] = {"here": st2, "g35": ref, "pass": bool(abs(st2 - ref) < TOL)}
    idx = win_index(); x = pd.Series(np.where(idx >= "2017-01-01", -0.02, 0.0), index=idx); K, Sb = 57.6, 108.0
    p = (K / Sb) * x
    res["3_synthetic_propagation"] = {"step_p": wstep(p)["step"], "expected": -0.02 * K / Sb, "pass": bool(abs(wstep(p)["step"] + 0.02 * K / Sb) < 1e-12)}
    res["pass"] = all(v["pass"] for v in res.values() if isinstance(v, dict))
    OD.mkdir(parents=True, exist_ok=True)
    (OD / "verify.json").write_text(jdump(res)); print(jdump(res))
    runlog.write(OD / "verify_log", {"inputs": ["outputs/g56/series.csv", "outputs/g56/steps.json", "outputs/g35/independent_step.json", "data/extract/cldprop_snpp"]}, {"stage": "verify"})


# ---------------------------------------------------------------------------------------------- run
def pc(d):
    return {k: (100 * v if k in ("step", "se", "ci95", "mean_before", "mean_after") else v) for k, v in d.items()}


def excl0(d):
    return d["step"] - d["ci95"] > 0 or d["step"] + d["ci95"] < 0


def label(P, O, E):
    if not excl0(P):
        return "liquid route not supported"
    if any(not excl0(E[k]) for k in E):
        return "liquid thinning accounts for the step"
    sO = np.sign(O["step"])
    if all(np.sign(E[k]["step"]) == sO for k in E):
        return "accounts for part"
    if all(np.sign(E[k]["step"]) == -sO for k in E):
        return "over-predicts"
    return "mixed (E excludes 0 on different sides)"


def budget(df, reg, wcol, r_src, r_pair, field="xr", x_direct=False):
    band = BANDS[reg]
    sw, sol = df[f"SW@{reg}"], df[f"SOL@{reg}"]
    c = dse_win(np.log(sw / sol))
    Sbar = float(sw.loc[f"{BEFORE[0]}-01":f"{BEFORE[1]}-01"].mean())
    if x_direct:
        r, boxes = re_series(r_src, r_pair, band, BEFORE, AFTER, field="xtau")
        x = dse_win(r.reindex(win_index()))
        w = None
    else:
        w = dse_win(np.log1p(df[wcol] / 100.0))
        r, boxes = re_series(r_src, r_pair, band, BEFORE, AFTER, field=field)
        r = dse_win(r)
        x = w - r
    Ks = K_of(reg)
    out = {"Sbar_W_m2": Sbar, "K": Ks, "n_boxes_re": int(boxes.sum()), "O_obs_lnalbedo": pc(wstep(c)), "x_pred_lntau": pc(wstep(x))}
    if w is not None:
        out["w_lnLWP"] = pc(wstep(w)); out["r_lnre"] = pc(wstep(r))
    P = {k: wstep((K / Sbar) * x) for k, K in Ks.items()}
    E = {k: wstep(c - (K / Sbar) * x) for k, K in Ks.items()}
    out["P_pred_pct"] = {k: pc(v) for k, v in P.items()}; out["E_resid_pct"] = {k: pc(v) for k, v in E.items()}
    out["share_explained_point"] = {k: P[k]["step"] / out["O_obs_lnalbedo"]["step"] * 100 for k in Ks}
    out["label"] = label(P["analytic"], wstep(c), E)
    return out


def run():
    v = OD / "verify.json"
    if not v.exists() or not json.loads(v.read_text()).get("pass"):
        raise SystemExit("G58 run refused: verify missing or not passed")
    df = g56_series(); res = {"windows": {"before": BEFORE, "after": AFTER}, "primary": {}, "controls": {}, "sensitivities": {}}
    res["primary"]["S"] = budget(df, "S", "MWLWP_amsr2@S", "snpp", "std")
    for reg in ("T", "N"):
        res["controls"][reg] = budget(df, reg, f"MWLWP_amsr2@{reg}", "snpp", "std")
    rd = dse_win(re_diff_series("std", "40-60S", BEFORE, AFTER))
    st = pc(wstep(rd))
    res["re_falsifier_viirs_minus_aqua_S"] = {"step_pct": st, "fires": bool(excl0(st) and abs(st["step"]) > 1.0)}
    for reg in ("S", "T", "N"):
        sens = {}
        for s in ("gmi", "pair", "f17"):
            sens[f"w_{s}"] = budget(df, reg, f"MWLWP_{s}@{reg}", "snpp", "std")
        sens["r_aqua_2.1"] = budget(df, reg, f"MWLWP_amsr2@{reg}", "aqua", "std")
        sens["r_viirs_3.7"] = budget(df, reg, f"MWLWP_amsr2@{reg}", "snpp", "re37")
        sens["modis_tau_route_viirs"] = budget(df, reg, None, "snpp", "std", x_direct=True)
        res["sensitivities"][reg] = sens
    (OD / "result.json").write_text(jdump(res))
    p = res["primary"]["S"]
    print("S", p["label"], "O", p["O_obs_lnalbedo"]["step"], "P", {k: (v["step"], v["ci95"]) for k, v in p["P_pred_pct"].items()},
          "E", {k: (v["step"], v["ci95"]) for k, v in p["E_resid_pct"].items()})
    for reg in ("T", "N"):
        q = res["controls"][reg]; print(reg, q["label"], "O", q["O_obs_lnalbedo"]["step"], "P", q["P_pred_pct"]["analytic"]["step"])
    print("re falsifier", res["re_falsifier_viirs_minus_aqua_S"])
    runlog.write(OD, {"inputs": ["outputs/g56/series.csv", "outputs/g24/property_budget.json", "data/extract/cldprop_snpp", "data/extract/cldprop_aqua"]}, {"stage": "run"})


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    st = sys.argv[1] if len(sys.argv) > 1 else ""
    OD.mkdir(parents=True, exist_ok=True)
    {"verify": verify, "run": run}.get(st, lambda: (_ for _ in ()).throw(SystemExit("usage: g58_liquid_budget.py verify | run")))()
