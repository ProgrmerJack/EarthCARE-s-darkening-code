"""G103 (docs/analysis_plan.md, pre-registered 2026-11-28T10:13:15Z; sha256 in docs/prereg_hashes.txt): are the CERES daytime-LW
artefact and Terra's tropical residual locked to the CERES production-configuration changes?
Series: monthly residual R (G101c construction, every day) from outputs/g101e/posthoc_contrast.json; boundaries from the granule
configuration codes (registration). Segmented model (intercept + slope per segment) against one trend; null = the same number of
boundaries at random admissible months (every segment >= 12 months), 2000 draws.
.venv/bin/python scripts/radiometry/g103_config_lock.py -> outputs/g103/result.json (+ run_log.json)
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
from g95_sounder_bias import fit_step  # noqa: E402
from g101b_lw_leak_aqua import trend_ci  # noqa: E402
from darkening.config import OUT  # noqa: E402
from darkening import runlog  # noqa: E402

OD = OUT / "g103"; NDRAW, SEED, SEED_T = 2000, 103, 1031
CHANGES = {"aqua": ["2015-01", "2016-03", "2018-02", "2019-12", "2020-06", "2021-08"], "terra": ["2015-01", "2016-03", "2018-02", "2019-12"]}
WIN = {"aqua": ("2003-01", "2021-12"), "terra": ("2003-01", "2019-12")}
MINSEG = 12


def boundaries(changes, months):
    """Registered rule: scan in time order; drop a boundary that would leave a segment shorter than 12 months before or after it."""
    idx = [months.index(c) for c in changes if c in months]
    kept = []
    for i, b in enumerate(idx):
        prev = kept[-1] if kept else 0
        nxt = next((x for x in idx[i + 1:]), len(months))
        if b - prev >= MINSEG and len(months) - b >= MINSEG and (nxt - b >= MINSEG or nxt == len(months)):
            kept.append(b)
    # the segment after the last kept boundary must also be >= 12 months
    return [b for b in kept if len(months) - b >= MINSEG]


def deseason(s):
    return s - s.groupby(s.index.month).transform("mean")


def seg_F(y, bounds):
    n = len(y); t = np.arange(n) / 120.0
    X0 = np.column_stack([np.ones(n), t])
    edges = [0] + list(bounds) + [n]; cols = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = np.zeros(n); m[a:b] = 1.0; cols += [m, m * t]
    X1 = np.column_stack(cols)
    r0 = y - X0 @ np.linalg.lstsq(X0, y, rcond=None)[0]; b1 = np.linalg.lstsq(X1, y, rcond=None)[0]; r1 = y - X1 @ b1
    rss0, rss1 = r0 @ r0, r1 @ r1; df0, df1 = n - 2, n - X1.shape[1]
    return float(((rss0 - rss1) / (df0 - df1)) / (rss1 / df1)), b1


def random_bounds(n, k, rng):
    while True:
        b = np.sort(rng.choice(np.arange(MINSEG, n - MINSEG + 1), size=k, replace=False))
        if np.all(np.diff(np.concatenate([[0], b, [n]])) >= MINSEG):
            return list(b)


def p_rand(y, bounds, rng, ndraw=NDRAW):
    F, _ = seg_F(y, bounds)
    Fr = np.array([seg_F(y, random_bounds(len(y), len(bounds), rng))[0] for _ in range(ndraw)])
    return F, float(np.mean(Fr >= F))


def ar1(n, r1, sd, rng):
    e = np.empty(n); e[0] = rng.standard_normal()
    for i in range(1, n):
        e[i] = r1 * e[i - 1] + np.sqrt(1 - r1 ** 2) * rng.standard_normal()
    return e * sd


def surrogate_step_p(y, k, rng, n=2000):
    t = np.arange(len(y)) / 120.0
    r = y - np.polyval(np.polyfit(t, y, 1), t); r1 = float(np.corrcoef(r[:-1], r[1:])[0, 1]); sd = float(r.std())
    s, tt = fit_step(y, k)
    cnt = sum(abs(fit_step(ar1(len(y), r1, sd, rng), k)[1]) >= abs(tt) for _ in range(n))
    return {"step": s, "t": tt, "p_surrogate": cnt / n, "lag1": r1}


def main():
    OD.mkdir(parents=True, exist_ok=True)
    P = json.loads((OUT / "g101e" / "posthoc_contrast.json").read_text())["series"]
    idx = pd.DatetimeIndex(pd.to_datetime([m + "-01" for m in P["months"]]))
    S = {(sat, r): pd.Series([np.nan if v is None else v for v in P[f"R_{sat}_{r}"]], index=idx, dtype=float)
         for sat in ("aqua", "terra") for r in ("ocean_extrop", "ocean_trop")}
    ver = {}
    ver["v1_aqua_extrop_2003_2014"] = trend_ci(S[("aqua", "ocean_extrop")], idx, ("2003-01", "2014-12"))["trend"]
    ver["v1_terra_extrop_2003_2019"] = trend_ci(S[("terra", "ocean_extrop")], idx, ("2003-01", "2019-12"))["trend"]
    ver["v1_pass"] = abs(ver["v1_aqua_extrop_2003_2014"] - 0.418) <= 0.001 and abs(ver["v1_terra_extrop_2003_2019"] - 0.160) <= 0.001
    rng = np.random.default_rng(SEED)
    Y, B = {}, {}
    for (sat, r), s in S.items():
        w = s.loc[WIN[sat][0]:WIN[sat][1]]
        if w.isna().any():
            raise SystemExit(f"{sat} {r}: missing months in the window")
        months = list(w.index.strftime("%Y-%m")); Y[(sat, r)] = deseason(w).values; B[sat] = boundaries(CHANGES[sat], months)
        B[sat + "_months"] = [months[b] for b in B[sat]]
    ver["boundaries"] = {"aqua": B["aqua_months"], "terra": B["terra_months"]}
    ver["boundaries_as_registered"] = B["aqua_months"] == ["2015-01", "2016-03", "2018-02", "2020-06"] and B["terra_months"] == ["2015-01", "2016-03", "2018-02"]
    # v2 calibration and v3 power on AR(1) series like Aqua extratropical
    y = Y[("aqua", "ocean_extrop")]; t = np.arange(len(y)) / 120.0
    res = y - np.polyval(np.polyfit(t, y, 1), t); r1 = float(np.corrcoef(res[:-1], res[1:])[0, 1]); sd = float(res.std())
    rc = np.random.default_rng(SEED + 1); k16 = list(pd.date_range("2003-01", "2021-12", freq="MS").strftime("%Y-%m")).index("2016-03")
    cal = []; pw = []
    for i in range(1000):
        z = ar1(len(y), r1, sd, rc)
        cal.append(p_rand(z, B["aqua"], rc, 200)[1] < 0.05)
        zz = z.copy(); zz[k16:] += 0.15
        pw.append(p_rand(zz, B["aqua"], rc, 200)[1] < 0.05)
    ver["v2_false_positive_rate"] = float(np.mean(cal)); ver["v2_pass"] = 0.02 <= ver["v2_false_positive_rate"] <= 0.08
    ver["v3_power_level_shift_0p15_at_2016_03"] = float(np.mean(pw)); ver["v3_reported"] = ver["v3_power_level_shift_0p15_at_2016_03"] >= 0.5
    res_out = {"registration": "G103", "verification": ver}
    if not (ver["v1_pass"] and ver["v2_pass"] and ver["boundaries_as_registered"]):
        res_out["stopped"] = "verification failed"
        (OD / "result.json").write_text(json.dumps(res_out, indent=1, default=float)); print(json.dumps(ver, indent=1, default=float)); return
    out = {}
    for (sat, r), y in Y.items():
        F, p = p_rand(y, B[sat], rng)
        _, b1 = seg_F(y, B[sat])
        months = B[sat + "_months"]; segs = ["start"] + months
        out[f"{sat}_{r}"] = {"F": F, "p_rand": p, "boundaries": months,
                             "segment_slopes_per_decade": {seg: float(b1[2 * i + 1]) for i, seg in enumerate(segs)},
                             "segment_intercepts": {seg: float(b1[2 * i]) for i, seg in enumerate(segs)}}
    tt = S[("terra", "ocean_trop")].loc["2003-01":"2019-12"]; ty = deseason(tt).values
    k = list(tt.index.strftime("%Y-%m")).index("2016-03")
    terra_step = surrogate_step_p(ty, k, np.random.default_rng(SEED_T))
    c1 = out["aqua_ocean_extrop"]["p_rand"] < 0.05; c2 = out["terra_ocean_extrop"]["p_rand"] < 0.05; c3 = terra_step["p_surrogate"] < 0.05
    held = [n for n, c in (("Aqua extratropical", c1), ("Terra extratropical", c2), ("Terra tropical step at 2016-03", c3)) if c]
    dec = "Configuration-locked" if len(held) == 3 else ("Partly configuration-locked" if held else "Not configuration-locked")
    res_out.update({"segmented": out, "terra_tropical_step_2016_03": terra_step, "criteria_held": held, "decision": dec})
    (OD / "result.json").write_text(json.dumps(res_out, indent=1, default=float))
    print(json.dumps({"verification": ver, "decision": dec, "held": held,
                      "p_rand": {k: v["p_rand"] for k, v in out.items()}, "terra_trop_step": terra_step}, indent=1, default=float))
    runlog.write(OD, {"inputs": ["outputs/g101e/posthoc_contrast.json (series)", "SSF1deg-Hour granule configuration codes"]},
                 {"ndraw": NDRAW, "seed": SEED, "minseg": MINSEG})


if __name__ == "__main__":
    main()
