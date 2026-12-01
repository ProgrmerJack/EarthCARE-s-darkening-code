"""G70 (docs/analysis_plan.md, pre-registered 2026-11-19T05:02:22Z; sha256 in docs/prereg_hashes.txt): how much of the southern step
can a latitude-uniform measurement change carry, and do the southern and tropical breaks fall in a CERES production month?

Part A: window steps (G35 interval) of all-sky ln albedo a = 100 ln(sum w SWall / sum w solar) for 40-60 S, 20 S-20 N, 40-60 N ocean
and of the month-by-month differences S - N, S - T. Part B: break month by the G69 statistic and a parametric-bootstrap percentile
interval (2,000 series from the trend + shift + AR(1) fit) for a, k (clear-sky) and C. Part C: 30-degree sectors of 40-60 S (C steps).
.venv/bin/python scripts/southern_shift/g70_reference_dating.py -> outputs/g70/result.json (+ run_log.json)
"""
import json, sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g35_independent_step as g35  # noqa: E402
import g69_selection_null as g69  # noqa: E402
from darkening.config import OUT, RAW  # noqa: E402
from darkening.grids import land_fraction_1deg  # noqa: E402
from darkening.stats import zone_weights  # noqa: E402
from darkening import runlog  # noqa: E402

OD = OUT / "g70"
EBAF = g69.EBAF
P0, P1 = "2001-01", "2025-12"
BEFORE, AFTER = ("2011-01", "2014-12"), ("2017-01", "2019-12")
NAMED = {"2015-07": "Himawari-8 replaces MTSAT-2", "2016-03": "CERES MODIS input C5 -> C6.1; Terra anomaly Feb 2016",
         "2018-01": "GOES-16 becomes GOES-East"}
NBOOT = 2000
SEED = 20261119 + 70
G65_OBS = {"S": 1.0783962430693237, "T": 0.9915570172692396, "N": -0.024830194746366746}


def load():
    eb = xr.open_dataset(EBAF)
    t = pd.DatetimeIndex(eb.time.values); ym = t.to_period("M")
    sel = np.where((ym >= pd.Period(P0, "M")) & (ym <= pd.Period(P1, "M")))[0]
    lat = np.arange(-69.5, 70, 1.0); lon = np.arange(0.5, 360, 1.0)
    f = {k: eb[v].isel(time=sel).sel(lat=slice(-69.5, 69.5)).values.astype(np.float64)
         for k, v in (("all", "toa_sw_all_mon"), ("clr", "toa_sw_clr_t_mon"), ("sol", "solar_mon"))}
    lf = land_fraction_1deg().reindex(lat=lat, lon=lon, method="nearest", tolerance=1e-6).values
    oc = lf < 0.5
    b = lambda lo, hi: ((lat >= lo) & (lat <= hi))[:, None] & np.ones((1, 360), bool)
    masks = {"S": b(-60, -40) & oc, "T": b(-20, 20) & oc, "N": b(40, 60) & oc}
    w = zone_weights(xr.DataArray(lat, dims="lat")).values[:, None] * np.ones((1, 360))
    return f, masks, w, ym[sel], t.month.values[sel], lon


def bsum(x, m, w):
    ww = np.where(m, w, 0.0)[None]; ok = np.isfinite(x)
    return np.where(ok, x * ww, 0).sum((1, 2)), np.where(ok, ww, 0).sum((1, 2))


def series(f, m, w):
    sa, W = bsum(f["all"], m, w); sc, _ = bsum(f["clr"], m, w); ss, _ = bsum(f["sol"], m, w)
    return {"a": 100 * np.log(sa / ss), "k": 100 * np.log(sc / ss), "C": (sc - sa) / W}


def wstep(x, ym):
    lab = np.array([str(p) for p in ym])
    b = x[(lab >= BEFORE[0]) & (lab <= BEFORE[1])]; a = x[(lab >= AFTER[0]) & (lab <= AFTER[1])]
    return g35.step(b, a)


def h1_fit(y, tau):
    n = y.size; X0 = g69.design(n)
    X = np.column_stack([X0, (np.arange(n) >= tau).astype(float)])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]; e = y - X @ beta
    ph = float(g69.lag1(e)); phc = float(min(ph + (1 + 3 * ph) / n, 0.99))
    return {"beta": beta, "phi_c": phc, "sigma": float(np.std(e[1:] - phc * e[:-1], ddof=1)), "X": X}


def date_interval(y, rng, nboot=NBOOT, tau=None):
    """tau hat (G69 statistic) and the 2.5-97.5 percentile range of tau* from the H1 parametric bootstrap."""
    r = g69.sup_t(y[None])
    th = int(r["tau"][0]) if tau is None else tau
    fit = h1_fit(y, th); n = y.size
    sims = fit["X"] @ fit["beta"] + g69.ar1(rng.standard_normal((nboot, n)) * fit["sigma"], fit["phi_c"])
    ts = g69.sup_t(sims)["tau"]
    lo, hi = np.percentile(ts, [2.5, 97.5])
    return {"tau": th, "T": float(r["T"][0]), "delta": float(fit["beta"][-1]), "lo": int(np.floor(lo)), "hi": int(np.ceil(hi)),
            "fit": fit}


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    OD.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    f, masks, w, ym, month, lon = load()
    n = ym.size; lab = [str(p) for p in ym]
    raw = {b: series(f, m, w) for b, m in masks.items()}
    des = {b: {v: g69.deseason(s, month) for v, s in d.items()} for b, d in raw.items()}
    res = {"verification": {}}
    # v1: G65 steps of C
    v1 = {b: wstep(des[b]["C"], ym)["step"] for b in "STN"}
    res["verification"]["v1_g65_C_steps"] = {"here": v1, "g65": G65_OBS, "pass": bool(all(abs(v1[b] - G65_OBS[b]) <= 1e-3 for b in "STN"))}
    # v3: linearity of the difference step
    dSN = g69.deseason(raw["S"]["a"] - raw["N"]["a"], month)
    lin = abs(wstep(dSN, ym)["step"] - (wstep(des["S"]["a"], ym)["step"] - wstep(des["N"]["a"], ym)["step"]))
    res["verification"]["v3_difference_linearity"] = {"abs_diff": float(lin), "pass": bool(lin <= 1e-9)}
    parts_ac = "--parts" in sys.argv and sys.argv[sys.argv.index("--parts") + 1] == "AC"   # G70b: Parts A and C only
    # v2: coverage of the dating interval with a shift of the fitted size at 2016-03 (Part B only; dropped in G70b)
    yS = des["S"]["a"]; d0 = None if parts_ac else date_interval(yS, rng)
    i16 = lab.index("2016-03")
    fit = None if parts_ac else d0["fit"]; X0 = g69.design(n)
    cover = 0; NV = 0 if parts_ac else 200
    for _ in range(NV):
        y = X0 @ fit["beta"][:2] + d0["delta"] * (np.arange(n) >= i16) + g69.ar1(rng.standard_normal((1, n)) * fit["sigma"], fit["phi_c"])[0]
        di = date_interval(y, rng)
        cover += int(di["lo"] <= i16 <= di["hi"])
    if not parts_ac:
        cov = cover / NV
        res["verification"]["v2_dating_coverage"] = {"shift_size": d0["delta"], "coverage": cov, "pass": bool(0.88 <= cov <= 0.99)}
    print(json.dumps(res["verification"], indent=1, default=float), flush=True)
    if not all(v["pass"] for v in res["verification"].values()):
        (OD / "result.json").write_text(json.dumps(res, indent=1, default=float)); print("verification failed; stopping"); return
    # Part A
    dST = g69.deseason(raw["S"]["a"] - raw["T"]["a"], month)
    A = {b: wstep(des[b]["a"], ym) for b in "STN"}
    A["S-N"] = wstep(dSN, ym); A["S-T"] = wstep(dST, ym)
    sn = A["S-N"]
    decA = ("the southern darkening exceeds any latitude-uniform multiplicative change" if sn["step"] + sn["ci95"] < 0 else
            "the south darkens less than the north" if sn["step"] - sn["ci95"] > 0 else "a uniform change cannot be excluded as the whole")
    res["part_A"] = {"steps_pct": {k: {"step": v["step"], "ci95": v["ci95"]} for k, v in A.items()}, "decision": decA}
    # Part B (void in G70: v2 failed; not run under G70b)
    B = {}
    for b in ("" if parts_ac else "STN"):
        for v in "akC":
            di = date_interval(des[b][v], rng)
            B[f"{b}_{v}"] = {"tau": lab[di["tau"]], "T": di["T"], "delta": di["delta"], "lo": lab[di["lo"]], "hi": lab[min(di["hi"], n - 1)],
                             "named_in_interval": [m for m in NAMED if di["lo"] <= lab.index(m) <= di["hi"]]}
    if not parts_ac:
      nS, nT = set(B["S_a"]["named_in_interval"]), set(B["T_a"]["named_in_interval"])
      decB = ("consistent with one production month" if nS & nT else
              "the southern break is not at a production month" if not nS else "dating does not discriminate")
      res["part_B"] = {"breaks": B, "decision": decB, "named_months": NAMED}
    else:
      res["part_B"] = "void (G70 v2 failed); not run under G70b"
    # Part C
    C = {}
    for s0 in range(0, 360, 30):
        m = masks["S"] & ((lon >= s0) & (lon < s0 + 30))[None, :]
        sc, W = bsum(f["clr"], m, w); sa, _ = bsum(f["all"], m, w)
        C[f"{s0}-{s0 + 30}E"] = wstep(g69.deseason((sc - sa) / W, month), ym)
    him = masks["S"] & ((lon >= 80) & (lon < 200))[None, :]; rest = masks["S"] & ~((lon >= 80) & (lon < 200))[None, :]
    ser = []
    for m in (him, rest):
        sc, W = bsum(f["clr"], m, w); sa, _ = bsum(f["all"], m, w); ser.append((sc - sa) / W)
    res["part_C"] = {"sector_C_steps": {k: {"step": v["step"], "ci95": v["ci95"]} for k, v in C.items()},
                     "himawari_80E_160W": wstep(g69.deseason(ser[0], month), ym), "rest": wstep(g69.deseason(ser[1], month), ym),
                     "himawari_minus_rest": wstep(g69.deseason(ser[0] - ser[1], month), ym)}
    if parts_ac:
        res["registration"] = "G70b (Parts A and C; verification v1, v3)"
    (OD / "result.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: v for k, v in res.items() if k != "verification"}, indent=1, default=float))
    runlog.write(OD, {"inputs": [str(EBAF.relative_to(RAW.parent.parent)), "data/raw/era5_invariant/era5_lsm.nc"]}, {"seed": SEED, "nboot": NBOOT})


if __name__ == "__main__":
    main()
