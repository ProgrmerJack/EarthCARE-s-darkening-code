"""G82 (docs/analysis_plan.md, pre-registered 2026-11-24T12:18:48Z; sha256 in docs/prereg_hashes.txt): across CMIP6 models, does G23's
40-60 S residual E_m track the SW cloud feedback beyond the model's own trend T_m? Partial correlation, t test on n - 3 df.
.venv/bin/python scripts/cloud_attribution/g82_feedback_link.py -> outputs/g82/result.json (+ run_log.json)
"""
import json, sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
from darkening.config import OUT, RAW  # noqa: E402
from darkening import runlog  # noqa: E402

OD = OUT / "g82"


def partial(x, y, Z):
    Z = np.column_stack([np.ones(len(x))] + [np.asarray(z, float) for z in Z])
    rx = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]; ry = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    r = float(np.corrcoef(rx, ry)[0, 1]); df = len(x) - Z.shape[1] - 1 + 1 - 1   # n - 2 - k
    df = len(x) - 2 - (Z.shape[1] - 1)
    t = r * np.sqrt(df / (1 - r ** 2)); p = float(2 * stats.t.sf(abs(t), df))
    return {"r": r, "p": p, "df": int(df), "n": len(x)}


def main():
    OD.mkdir(parents=True, exist_ok=True)
    g23 = json.loads((OUT / "g23" / "perfect_model.json").read_text())
    pm = g23["per_model_primary_six"]; ex = g23["exploratory_correlations"]
    var = ex["zelinka_variant_used"]; gm = ex["global_mean_ts_trend_K_per_decade"]
    z = json.loads((RAW / "zelinka_ecs" / "cmip56_forcing_feedback_ecs.json").read_text())["CMIP6"]
    models = sorted(m for m in pm if m in var and m in z)
    F = {k: np.array([z[m][var[m]][k] for m in models]) for k in ("SWCLD", "LWCLD", "ECS")}
    get = lambda band, q: np.array([pm[m][band][q] for m in models])
    res = {"models": models, "n": len(models), "verification": {}}
    E, T = get("40-60S", "E"), get("40-60S", "T")
    r_simple = float(stats.pearsonr(E, F["SWCLD"])[0])
    res["verification"]["v1_simple_r"] = {"here": r_simple, "g23": 0.619, "pass": bool(abs(r_simple - 0.619) <= 0.005)}
    emr = max(abs(pm[m][b]["E"] - (pm[m][b]["T"] - pm[m][b]["R"])) for m in models for b in ("40-60S", "40-60N", "60S-60N"))
    res["verification"]["v2_E_eq_T_minus_R"] = {"max": emr, "pass": bool(emr <= 1e-9)}
    ok = all(v["pass"] for v in res["verification"].values())
    print(json.dumps(res["verification"], indent=1, default=float), flush=True)
    if not ok:
        (OD / "result.json").write_text(json.dumps(res, indent=1, default=float)); print("verification failed; stopping"); return
    G = np.array([gm[m] for m in models])
    P = partial(E, F["SWCLD"], [T])
    res["primary"] = P
    res["decision"] = ("E_m tracks SW cloud feedback beyond the model's own trend" if (P["r"] > 0 and P["p"] < 0.05) else
                       "E_m tracks SW cloud feedback negatively beyond the model's own trend" if (P["r"] < 0 and P["p"] < 0.05) else
                       "the link is carried by the model's own trend")
    d = {}
    for band in ("40-60S", "40-60N", "60S-60N"):
        Eb, Tb, Rb = get(band, "E"), get(band, "T"), get(band, "R")
        d[band] = {"simple_E_SWCLD": float(stats.pearsonr(Eb, F["SWCLD"])[0]), "simple_T_SWCLD": float(stats.pearsonr(Tb, F["SWCLD"])[0]),
                   "simple_R_SWCLD": float(stats.pearsonr(Rb, F["SWCLD"])[0]), "simple_E_T": float(stats.pearsonr(Eb, Tb)[0]),
                   "partial_E_SWCLD_given_T": partial(Eb, F["SWCLD"], [Tb]), "partial_E_SWCLD_given_gm": partial(Eb, F["SWCLD"], [G]),
                   "partial_E_SWCLD_given_T_gm": partial(Eb, F["SWCLD"], [Tb, G]),
                   "simple_E_LWCLD": float(stats.pearsonr(Eb, F["LWCLD"])[0]), "simple_E_ECS": float(stats.pearsonr(Eb, F["ECS"])[0]),
                   "partial_E_ECS_given_T": partial(Eb, F["ECS"], [Tb])}
    loo = [partial(np.delete(E, i), np.delete(F["SWCLD"], i), [np.delete(T, i)])["r"] for i in range(len(models))]
    d["primary_leave_one_out_r"] = [float(min(loo)), float(max(loo))]
    res["descriptive"] = d
    (OD / "result.json").write_text(json.dumps(res, indent=1, default=float))
    print("primary", P, "->", res["decision"])
    for b in ("40-60S", "40-60N", "60S-60N"):
        x = d[b]
        print(b, {k: (round(v, 3) if isinstance(v, float) else (round(v["r"], 3), round(v["p"], 3))) for k, v in x.items()})
    print("LOO", d["primary_leave_one_out_r"])
    runlog.write(OD, {"inputs": ["outputs/g23/perfect_model.json", "data/raw/zelinka_ecs/cmip56_forcing_feedback_ecs.json"]}, {})


if __name__ == "__main__":
    main()
