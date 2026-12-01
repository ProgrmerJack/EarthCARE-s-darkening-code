"""G60 (docs/analysis_plan.md, pre-registered 2026-11-18T12:00:55Z): with the visible channels of Loeb et al., CERES STM Oct 2026 (0.469, 0.645, 0.858 um,
trained 2007-2011), does MODIS show the southern 2015-16 step measured by the full-sampling CERES record?

Stages (.venv/bin/python scripts/southern_shift/g60_visible_ratio.py train | power | run [--workers N]):
  train   three-channel model per satellite in the G55 classes (G55 pooling), 2007-2011; applies it to every day 2007-2019 ->
          monthly mean q_vis and footprint counts per band (outputs/g60/monthly_{sat}.json); verification v1 (R2, rms, 2012-2014
          out-of-training mean q_vis <= 1 %) and v2 (counts equal outputs/g57/monthly_*.json); v3 (EBAF step reproduces G58's O).
  power   2007-2014 Aqua q_vis 40-60 S: sd, lag-1, 2 000 AR(1) simulations on the 84-month design; run_allowed if median
          half-width <= 0.40 %.
  run     refuses unless train verification passed and power.run_allowed; Q, C, M, D, F, decision, controls -> result.json.
          CHOICE: standard errors are taken as the 95 % half-widths / 1.96 when combining Q and C.
"""
import json, os, sys, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g55_modis_broadband as g55  # noqa: E402
import g57_step_ratio as g57  # noqa: E402
import g35_independent_step as g35  # noqa: E402
from darkening.config import ROOT, OUT  # noqa: E402
from darkening import runlog  # noqa: E402

OD = OUT / "g60"
SATS = g55.SATS; BN = g55.BNAMES
VIS = [0, 2, 3]                     # indices in g55.CH: img_0469, img_0645, img_0858
NP = len(VIS) + 2                   # Gram size: 1, three ln radiances, y
TRAIN_Y, OOS_Y, YEARS = range(2007, 2012), (2012, 2013, 2014), range(2007, 2020)
SEED, NSIM, HW_LIM = 20261119, 2000, 0.40
BANDREG = {"S4060": "S", "T2020": "T", "N4060": "N"}


def gram(path):
    r = g55.read_day(path)
    G = np.zeros((g55.NCLS, NP, NP))
    if r is None:
        return G
    X, y, cls, _, _ = r
    Z = np.column_stack([np.ones(len(y)), X[:, VIS], y])
    for i in range(NP):
        for j in range(i, NP):
            G[:, i, j] = np.bincount(cls, weights=Z[:, i] * Z[:, j], minlength=g55.NCLS); G[:, j, i] = G[:, i, j]
    return G


def solve(G):
    lv = g55._pool_groups()
    B = np.zeros((g55.NCLS, NP - 1)); level = np.zeros(g55.NCLS, int)
    for c in range(g55.NCLS):
        for L, g in enumerate([[c]] + [l[c] for l in lv]):
            Gc = G[g].sum(0)
            if Gc[0, 0] >= g55.NMIN:
                break
        level[c] = L
        B[c] = np.linalg.lstsq(Gc[:NP - 1, :NP - 1], Gc[:NP - 1, NP - 1], rcond=1e-12)[0]
    return B, level


def agg(args):
    path, mpath = args
    out = np.zeros((3, 2))
    r = g55.read_day(path)
    if r is None:
        return out
    B = np.load(mpath)["B"]
    X, y, cls, band, _ = r
    q = y - (B[cls, 0] + (X[:, VIS] * B[cls, 1:]).sum(1))
    out[:, 0] = np.bincount(band, minlength=3); out[:, 1] = np.bincount(band, weights=q, minlength=3)
    return out


def train(workers):
    OD.mkdir(parents=True, exist_ok=True)
    res = {"channels": [g55.CH[i] for i in VIS], "train_years": list(TRAIN_Y), "satellites": {}}
    for sat in SATS:
        with ProcessPoolExecutor(workers) as ex:
            G = sum(ex.map(gram, g55.day_files(sat, TRAIN_Y), chunksize=4))
        B, level = solve(G)
        mp = OD / f"model_{sat}.npz"; np.savez(mp, B=B, level=level)
        n = G[:, 0, 0]; yy = G[:, -1, -1]; sy = G[:, 0, -1]
        ssr = yy - 2 * np.einsum("ci,ci->c", B, G[:, :-1, -1]) + np.einsum("ci,cij,cj->c", B, G[:, :-1, :-1], B)
        tss = yy - sy ** 2 / np.maximum(n, 1)
        fs = g55.day_files(sat, YEARS)
        with ProcessPoolExecutor(workers) as ex:
            out = list(ex.map(agg, [(f, str(mp)) for f in fs], chunksize=4))
        mo = {}
        for f, a in zip(fs, out):
            d = f.name.split("_")[-1]; ym = d[:4] + "-" + d[4:6]
            mo.setdefault(ym, np.zeros((3, 2))); mo[ym] += a
        mj = {ym: {"n": {b: int(a[i, 0]) for i, b in enumerate(BN)},
                   "q_mean_pct": {b: (100 * a[i, 1] / a[i, 0]) if a[i, 0] else None for i, b in enumerate(BN)}} for ym, a in sorted(mo.items())}
        (OD / f"monthly_{sat}.json").write_text(g55.jdump(mj))
        ref = g55.jload(OUT / "g57" / f"monthly_{sat}.json")
        cnt_mism = [f"{ym} {b}" for ym in mj for b in BN if ref.get(ym, {}).get("n", {}).get(b) != mj[ym]["n"][b]]
        oos = {b: float(np.mean([mj[ym]["q_mean_pct"][b] for ym in mj if int(ym[:4]) in OOS_Y and mj[ym]["q_mean_pct"][b] is not None])) for b in BN}
        res["satellites"][sat] = {"R2": float(1 - ssr[n > 0].sum() / tss[n > 0].sum()), "rms_pct": float(100 * np.sqrt(ssr[n > 0].sum() / n.sum())),
                                  "n_train": int(n.sum()), "classes_pooled": int(((level > 0) & (n > 0)).sum()),
                                  "oos_2012_2014_mean_q_pct": oos, "v2_count_mismatches": cnt_mism[:10], "v2_n_mismatch": len(cnt_mism)}
        print(sat, res["satellites"][sat]["R2"], oos, len(cnt_mism), flush=True)
    # v3: EBAF step with G58's windows reproduces G58's O
    df = pd.read_csv(OUT / "g56" / "series.csv", index_col=0, parse_dates=True)
    c = np.log(df["SW@S"] / df["SOL@S"])
    idx = pd.date_range("2012-07-01", "2015-12-01", freq="MS").append(pd.date_range("2017-01-01", "2019-12-01", freq="MS"))
    cw = c.reindex(idx); cw = cw - cw.groupby(cw.index.month).transform("mean")
    o = g35.step(cw.loc[:"2015-12-01"].values, cw.loc["2017-01-01":].values)["step"] * 100
    res["v3_ebaf_g58_O"] = {"here": o, "g58": -0.9546935254640789, "pass": bool(abs(o + 0.9546935254640789) < 1e-6)}
    worst = max(abs(v) for s in SATS for v in res["satellites"][s]["oos_2012_2014_mean_q_pct"].values())
    res["v1_oos_falsifier_gt_1pct"] = bool(worst > 1.0)
    res["pass"] = bool(not res["v1_oos_falsifier_gt_1pct"] and all(res["satellites"][s]["v2_n_mismatch"] == 0 for s in SATS) and res["v3_ebaf_g58_O"]["pass"])
    (OD / "train.json").write_text(g55.jdump(res)); print(g55.jdump({k: v for k, v in res.items() if k != "satellites"}))
    runlog.write(OD / "train_log", {"inputs": ["data/extract/ssf_allfp_terra", "data/extract/ssf_allfp_aqua", "outputs/g57", "outputs/g56/series.csv"]}, {"stage": "train"})


def power():
    mo = g55.jload(OD / "monthly_aqua.json")
    ms = g55.months_between("2007-01", "2014-12")
    v = g57.series(mo, ms, "q_mean_pct", "S4060")
    d = g55.deseason(ms, v); ok = np.isfinite(d)
    sd = float(np.nanstd(d[ok]) * np.sqrt(ok.sum() / max(ok.sum() - 12, 1)))
    adj = ok[:-1] & ok[1:]; r1 = float(max(np.corrcoef(d[:-1][adj], d[1:][adj])[0, 1], 0.0))
    wm = g57.window_months(); t = np.array([g55.mi(m) for m in wm]); rng = np.random.default_rng(SEED); hws = []
    for _ in range(NSIM):
        e = rng.standard_normal(t.max() - t.min() + 1); y = np.empty_like(e); y[0] = e[0]
        for i in range(1, len(e)):
            y[i] = r1 * y[i - 1] + np.sqrt(1 - r1 ** 2) * e[i]
        hws.append(g57.step_fit(wm, sd * y[t - t.min()]).get("ci95_pct", np.inf))
    out = {"seed": SEED, "nsim": NSIM, "resid_sd_pct": sd, "lag1": r1, "median_halfwidth_pct": float(np.median(hws)), "limit": HW_LIM}
    out["run_allowed"] = out["median_halfwidth_pct"] <= HW_LIM
    (OD / "power.json").write_text(g55.jdump(out)); print(g55.jdump(out))
    runlog.write(OD / "power_log", {"inputs": ["outputs/g60/monthly_aqua.json"]}, {"stage": "power", "seed": SEED})


def ebaf_step(reg):
    df = pd.read_csv(OUT / "g56" / "series.csv", index_col=0, parse_dates=True)
    c = 100 * np.log(df[f"SW@{reg}"] / df[f"SOL@{reg}"])
    wm = g57.window_months()
    v = np.array([c.get(pd.Timestamp(m + "-01"), np.nan) for m in wm])
    return g57.step_fit(wm, g55.deseason(wm, v))


def run():
    tr = g55.jload(OD / "train.json"); pw = g55.jload(OD / "power.json")
    if not tr.get("pass") or not pw.get("run_allowed"):
        raise SystemExit("G60 run refused: train verification or power gate not passed")
    wm = g57.window_months(); ds = lambda x: g55.deseason(wm, x)
    mo = {s: g55.jload(OD / f"monthly_{s}.json") for s in SATS}
    q = {s: {b: g57.series(mo[s], wm, "q_mean_pct", b) for b in BN} for s in SATS}
    C = {b: ebaf_step(BANDREG[b]) for b in BN}
    rng = np.random.default_rng(SEED + 1)
    res = {"C_ebaf_full_sampling": C, "per_satellite": {}}
    for s in SATS:
        r = {}
        for b in BN:
            Q = g57.step_fit(wm, ds(q[s][b])); c = C[b]
            sQ, sC = Q["ci95_pct"] / 1.96, c["ci95_pct"] / 1.96
            M = c["step_pct"] - Q["step_pct"]
            dC, dQ = rng.normal(c["step_pct"], sC, 200000), rng.normal(Q["step_pct"], sQ, 200000)
            Fs = (dC - dQ) / dC
            r[b] = {"Q": Q, "M_point": M, "M_ci95": 1.96 * np.hypot(sQ, sC), "F_point": M / c["step_pct"],
                    "F_ci95_sim": [float(np.percentile(Fs, 2.5)), float(np.percentile(Fs, 97.5))]}
        r["D_ST"] = g57.step_fit(wm, ds(q[s]["S4060"] - q[s]["T2020"])); r["D_NT"] = g57.step_fit(wm, ds(q[s]["N4060"] - q[s]["T2020"]))
        res["per_satellite"][s] = r
    A = res["per_satellite"]["aqua"]; Q, c = A["S4060"]["Q"], C["S4060"]
    sD = np.hypot(Q["ci95_pct"] / 1.96, c["ci95_pct"] / 1.96 / 2); D = Q["step_pct"] - c["step_pct"] / 2
    lo, hi = D - 1.96 * sD, D + 1.96 * sD
    if c["lo"] <= 0 <= c["hi"]:
        dec = "no step to test"
    elif c["step_pct"] < 0:
        dec = "visible MODIS confirms at least half of the southern step" if lo > 0 else "the step is mostly CERES-only" if hi < 0 else "undetermined"
    else:
        dec = "visible MODIS confirms at least half of the southern step" if hi < 0 else "the step is mostly CERES-only" if lo > 0 else "undetermined"
    big = lambda f: bool((f["lo"] > 0 or f["hi"] < 0) and abs(f["step_pct"]) > 0.5)
    dd = g57.step_fit(wm, ds((q["terra"]["S4060"] - q["terra"]["T2020"]) - (q["aqua"]["S4060"] - q["aqua"]["T2020"])))
    qt = A["T2020"]["Q"]
    res.update(primary={"D": D, "D_ci95": 1.96 * sD, "D_lo": lo, "D_hi": hi, "decision": dec},
               diagnostic_uniform_drop_is_NIR={"aqua_Q_T": qt, "within_0p25": bool(qt["lo"] >= -0.25 and qt["hi"] <= 0.25)},
               controls={"aqua_D_NT": A["D_NT"], "aqua_D_ST": A["D_ST"], "latitude_dependent": big(A["D_NT"]) or big(A["D_ST"]),
                         "terra_minus_aqua_DST": dd, "satellites_disagree": big(dd)})
    res["paper_level"] = bool(dec.startswith("visible MODIS confirms") and not res["controls"]["latitude_dependent"] and not res["controls"]["satellites_disagree"])
    (OD / "result.json").write_text(g55.jdump(res))
    f = lambda x: f"{x['step_pct']:+.3f}±{x['ci95_pct']:.3f}"
    for s in SATS:
        for b in BN:
            e = res["per_satellite"][s][b]
            print(s, b, "Q", f(e["Q"]), "C", f(C[b]), "M", f"{e['M_point']:+.3f}±{e['M_ci95']:.3f}", "F", round(e["F_point"], 2), [round(x, 2) for x in e["F_ci95_sim"]])
    print("primary", res["primary"]); print("diag", res["diagnostic_uniform_drop_is_NIR"]["within_0p25"]); print("controls", {k: (f(v) if isinstance(v, dict) else v) for k, v in res["controls"].items()})
    print("paper_level", res["paper_level"])
    runlog.write(OD, {"inputs": ["outputs/g60/monthly_terra.json", "outputs/g60/monthly_aqua.json", "outputs/g56/series.csv"]}, {"stage": "run"})


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    st = sys.argv[1] if len(sys.argv) > 1 else ""
    w = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 8
    {"train": lambda: train(w), "power": power, "run": run}.get(st, lambda: (_ for _ in ()).throw(SystemExit("usage: g60_visible_ratio.py train|power|run")))()
