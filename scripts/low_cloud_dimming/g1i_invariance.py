"""G1i (pre-registered in docs/analysis_plan.md, 2026-10-30 16:53 UTC, commit d24f3ad): is the amplitude c of the
radiance-dependent fixed-tau low-cloud dimming, delta = c (1 - L/L_DCC), the same in every latitude band and season
(as a radiance-only measurement error requires), or does it vary (a physical component)?

Per satellite: G1g low cells (FBCT tau bins 2-6 x SZA terciles) inside each element of (a) latitude bands
60-35S, 35-15S, 15S-15N, 15-35N, 35-60N and (b) seasons DJF/MAM/JJA/SON; cells with >= 5,000 footprints.
delta(e, cell) = beta_low(e, cell) - beta_DCC (pooled DCC; season-specific DCC as a sensitivity for (b)).
c_e by the weighted fit of g1g_shape_test posthoc; heterogeneity H = sum (c_e - cbar)^2 / var(c_e) with a centred
bootstrap null; model-free matched-cell variant on delta - cbar (1 - L/L_DCC). Metric A primary, Q sensitivity.
Usage: .venv/bin/python scripts/low_cloud_dimming/g1i_invariance.py [aqua terra]   Output: outputs/g1i/<sat>.json, decision.json
"""
import json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_d) for _d in sorted((ROOT / "scripts").iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
from p1e_ssf_test import load, TAU_EDGES, SEED, NB
from p1e_diag_components import prepare as prepare_cloud
from g1g_shape_test import SZA_T, TAU_BINS
from darkening.febootstrap import FEStats
from darkening.config import OUT
from darkening import runlog

OUTD = OUT / "g1i"
MIN_FP = 5000
LAT_BANDS = {"60S-35S": (-60, -35), "35S-15S": (-35, -15), "15S-15N": (-15, 15), "15N-35N": (15, 35), "35N-60N": (35, 60)}
SEASONS = {"DJF": (12, 1, 2), "MAM": (3, 4, 5), "JJA": (6, 7, 8), "SON": (9, 10, 11)}
METRICS = {"A": ("ln_A", None), "Q": ("ln_ceres_sw", "ln_modis_0645")}
VARS = ("ln_A", "ln_ceres_sw", "ln_modis_0645")


def slopes(g, years, M):
    """Point slope and bootstrap slopes (% per decade) per metric for one prepared sample."""
    st = {v: FEStats(g, v, "ln_tau", years=years) for v in VARS}
    est = {v: st[v].slope() for v in VARS}; boot = {v: np.array([st[v].slope(m) for m in M]) for v in VARS}
    out = {}
    for k, (a, b) in METRICS.items():
        out[k] = (1000 * (est[a] - (est[b] if b else 0.0)), 1000 * (boot[a] - (boot[b] if b else 0.0)))
    return out


def cell_masks(d):
    tb = np.digitize(d.tau, TAU_EDGES)
    for t in TAU_BINS:
        for i, (lo, hi) in enumerate(SZA_T):
            yield f"low_t{t}_s{i}", (tb == t) & (d.sza >= lo) & (d.sza < hi)


def fit_c(delta, D, p):
    """Weighted no-intercept fit delta = c p (weights 1/var), point and per draw (as g1g posthoc)."""
    w = 1 / D.var(0)
    f = lambda y: float((w * p * y).sum() / (w * p * p).sum())
    return f(delta), np.array([f(d) for d in D])


def heterogeneity(c, cb):
    """H and its centred-bootstrap p-value; c: {e: point}, cb: {e: draws}."""
    es = list(c); v = np.array([cb[e].var() for e in es]); x = np.array([c[e] for e in es]); X = np.stack([cb[e] for e in es], 1)
    wv = 1 / v; cbar = (wv * x).sum() / wv.sum(); cbar_b = (X * wv).sum(1) / wv.sum()
    H = float(((x - cbar) ** 2 / v).sum())
    Hb = (((X - x) - (cbar_b - cbar)[:, None]) ** 2 / v).sum(1)
    se_pairs = [float(np.std(X[:, i] - X[:, j])) for i in range(len(es)) for j in range(i + 1, len(es))]
    return {"H": H, "p": float((Hb >= H).mean()), "cbar": float(cbar), "cbar_draws": cbar_b, "dof": len(es) - 1,
            "mdd": 2.8 * float(np.median(se_pairs))}


def model_free(cells, cbar, cbar_b, L_dcc, metric):
    """Matched-cell heterogeneity of r = delta - cbar (1 - L/L_DCC) across elements, summed over cells."""
    by_cell = {}
    for (e, cell), r in cells.items():
        by_cell.setdefault(cell, []).append(r)
    H = 0.0; Hb = 0.0; ncell = 0
    for cell, rs in by_cell.items():
        if len(rs) < 2:
            continue
        p = np.array([1 - r["L"] / L_dcc for r in rs])
        x = np.array([r[metric][0] for r in rs]) - cbar * p
        X = np.stack([r[metric][1] for r in rs], 1) - cbar_b[:, None] * p
        v = X.var(0); w = 1 / v
        xb = (w * x).sum() / w.sum(); Xb = (X * w).sum(1) / w.sum()
        H += ((x - xb) ** 2 / v).sum()
        Hb = Hb + (((X - x) - (Xb - xb)[:, None]) ** 2 / v).sum(1)
        ncell += 1
    return {"H": float(H), "p": float((np.asarray(Hb) >= H).mean()), "n_cells": ncell}


def run(sat):
    cols = ["time", "sw_rad", "sw_flux", "insol", "img_0645", "tau", "cls", "sza", "vza", "raa", "lat"]
    d, _ = load(f"ssf_{sat}", cols)
    d = d[(d.sw_rad > 0) & (d.sw_flux > 0) & (d.insol > 0) & (d.img_0645 > 0) & (d.tau > 0)]
    month = d.dt.dt.month
    dcc_all = d[d.cls == 2]; low = d[d.cls == 1]; mlow = month[d.cls == 1]
    years = np.array(sorted(set(d.year.astype(int))))
    g_dcc = prepare_cloud(dcc_all)[0]
    M = FEStats(g_dcc, "ln_A", "ln_tau", years=years).multiplicities(np.random.default_rng(SEED), NB)
    dcc = {"pooled": slopes(g_dcc, years, M), "L": float(dcc_all.sw_rad.median())}
    for s, ms in SEASONS.items():                                      # season-specific references (sensitivity)
        dcc[s] = slopes(prepare_cloud(dcc_all[dcc_all.dt.dt.month.isin(ms)])[0], years, M)
    L_dcc = dcc["L"]
    parts = {"lat": {e: (low.lat >= lo) & (low.lat < hi) for e, (lo, hi) in LAT_BANDS.items()},
             "season": {e: mlow.isin(ms) for e, ms in SEASONS.items()}}
    res = {"L_dcc": L_dcc, "n_low": int(len(low)), "n_dcc": int(len(dcc_all)), "partitions": {}}
    for pname, elems in parts.items():
        refs = ["pooled"] + (["season"] if pname == "season" else [])
        cells = {}
        for e, me in elems.items():
            x = low[me]
            for cell, mc in cell_masks(x):
                y = x[mc]
                if len(y) < MIN_FP:
                    continue
                cells[(e, cell)] = {"n": int(len(y)), "L": float(y.sw_rad.median()), **slopes(prepare_cloud(y)[0], years, M)}
            print(sat, pname, e, sum(1 for k in cells if k[0] == e), "cells", flush=True)
        pr = {}
        for ref in refs:
            for metric in METRICS:
                c, cb, table = {}, {}, {}
                cells_d = {}
                for e in elems:
                    ks = [k for k in cells if k[0] == e]
                    if len(ks) < 2:
                        continue
                    rd = lambda k: dcc[k[0] if ref == "season" else "pooled"][metric]
                    delta = np.array([cells[k][metric][0] - rd(k)[0] for k in ks])
                    D = np.stack([cells[k][metric][1] - rd(k)[1] for k in ks], 1)
                    p = np.array([1 - cells[k]["L"] / L_dcc for k in ks])
                    c[e], cb[e] = fit_c(delta, D, p)
                    table[e] = {"c": c[e], "ci95": [float(np.percentile(cb[e], 2.5)), float(np.percentile(cb[e], 97.5))],
                                "n_cells": len(ks), "n_fp": int(sum(cells[k]["n"] for k in ks))}
                    for i, k in enumerate(ks):
                        cells_d[k] = {"L": cells[k]["L"], metric: (delta[i], D[:, i])}
                h = heterogeneity(c, cb)
                mf = model_free(cells_d, h["cbar"], h["cbar_draws"], L_dcc, metric)
                out = {"elements": table, "H": h["H"], "dof": h["dof"], "p": h["p"], "cbar": h["cbar"], "mdd": h["mdd"],
                       "informative": bool(h["mdd"] <= abs(h["cbar"])), "model_free": mf}
                if pname == "lat":
                    nh = [e for e in ("15N-35N", "35N-60N") if e in c]; sh = [e for e in ("35S-15S", "60S-35S") if e in c]
                    wm = lambda es: (sum(c[e] / cb[e].var() for e in es) / sum(1 / cb[e].var() for e in es),
                                     sum(cb[e] / cb[e].var() for e in es) / sum(1 / cb[e].var() for e in es))
                    (a, ab), (b, bb) = wm(nh), wm(sh)
                    out["nh_minus_sh"] = {"value": a - b, "ci95": [float(np.percentile(ab - bb, 2.5)), float(np.percentile(ab - bb, 97.5))]}
                pr[f"{ref}_{metric}"] = out
                print(sat, pname, ref, metric, {e: round(v["c"], 3) for e, v in table.items()},
                      f"H={h['H']:.1f} p={h['p']:.3f} mdd={h['mdd']:.2f} cbar={h['cbar']:.3f} model-free p={mf['p']:.3f}", flush=True)
        res["partitions"][pname] = pr
        res["partitions"][pname]["cells"] = {f"{e}|{cell}": {"n": v["n"], "L": v["L"], "delta_A_vs_pooled_dcc": v["A"][0] - dcc["pooled"]["A"][0]}
                                             for (e, cell), v in cells.items()}
    OUTD.mkdir(parents=True, exist_ok=True)
    (OUTD / f"{sat}.json").write_text(json.dumps(res, indent=1, default=float))
    runlog.write(OUTD / f"{sat}_log", {"ssf": f"data/extract/ssf_{sat}"}, {"seed": SEED, "n_boot": NB, "min_fp": MIN_FP})
    return res


def decide(results):
    dec = {}
    for pname in ("lat", "season"):
        ps = [results[s]["partitions"][pname]["pooled_A"]["p"] for s in results]
        inf = all(results[s]["partitions"][pname]["pooled_A"]["informative"] for s in results)
        verdict = ("heterogeneous" if all(p < 0.01 for p in ps) else "homogeneous" if all(p >= 0.05 for p in ps) else "mixed")
        dec[pname] = {"p_primary_A": dict(zip(results, ps)), "informative": inf, "decision": verdict if inf else "uninformative"}
    return dec


if __name__ == "__main__":
    sats = sys.argv[1:] or ["aqua", "terra"]
    results = {}
    for s in sats:
        results[s] = run(s)
    if set(sats) == {"aqua", "terra"}:
        dec = decide(results)
        (OUTD / "decision.json").write_text(json.dumps(dec, indent=1))
        print("decision:", dec, flush=True)
