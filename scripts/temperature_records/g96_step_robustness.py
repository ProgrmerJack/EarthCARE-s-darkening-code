"""G96 (docs/analysis_plan.md, pre-registered 2026-11-25T06:29:20Z; registration committed in a6db4a8 before this script): does G88's
sign flip, and G13's minority fraction, survive without MERRA-2's late-2017 700 hPa step?
Stages (run in order; each later stage refuses to start unless the earlier verification passed):
  v1       the refactored G88/G13 reruns reproduce the committed JSONs (git HEAD)            -> outputs/g96/v1.json
  A        product - sonde slopes, steps, window consistency; MERRA-2 - ERA5 ocean step        -> outputs/g96/part_a.json
  B2       step-adjusted ERA5/MERRA-2 EIS: G88 and G13 refits (16 members)                      -> outputs/g96/b2.json
  B3       window Jul 2003-Oct 2017: G88 and G13 refits (40 members)                            -> outputs/g96/b3.json
  summary  B1/C1 regrouping of committed members, decisions                                     -> outputs/g96/result.json
.venv/bin/python scripts/temperature_records/g96_step_robustness.py <stage> [--workers N]
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import itertools, json, subprocess, sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g5_ccf_ensemble as g5  # noqa: E402
import g6_sonde_t700 as g6  # noqa: E402
import g6b_cuon as g6b  # noqa: E402
import g88_forced_unforced as g88  # noqa: E402
import g13_global_allcloud as g13  # noqa: E402
import g95_sounder_bias as g95  # noqa: E402
from darkening.config import OUT, ROOT  # noqa: E402
from darkening.grids import land_fraction_1deg  # noqa: E402
from darkening.stats import zone_weights  # noqa: E402
from darkening import runlog  # noqa: E402

OD = OUT / "g96"
PRODS = ["era5", "merra2", "jra3q", "airs", "climcaps"]
STEP, WIN = "2017-11", ("2003-07", "2017-10")
K_OCEAN, K_LAND = 0.964, (1000.0 / 700.0) ** 0.286          # dEIS/dT700 (G93 v3); dLTS/dT700
SEED = 96
WORKERS = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 4


def load(name):
    return json.loads((OD / name).read_text())


def require(name, keys=("verification",)):
    f = OD / name
    if not f.exists():
        raise SystemExit(f"{name} missing: run the earlier stage first")
    d = json.loads(f.read_text())
    if not all(v["pass"] for v in d["verification"].values()):
        raise SystemExit(f"{name}: verification failed; stopping")
    return d


def git_json(path):
    return json.loads(subprocess.run(["git", "show", f"HEAD:{path}"], cwd=ROOT, capture_output=True, text=True, check=True).stdout)


# ---------------------------------------------------------------------------------------------------------------- v1
def stage_v1():
    OD.mkdir(parents=True, exist_ok=True)
    now88, old88 = json.loads((OUT / "g88" / "result.json").read_text()), git_json("outputs/g88/result.json")
    d88 = max(abs(now88["groups"][g][q][s] - old88["groups"][g][q][s]) for g in old88["groups"] for q in ("feedback", "aerosol", "unforced", "total")
              for s in ("mean", "min", "max"))
    now13, old13 = json.loads((OUT / "g13" / "allcloud.json").read_text()), git_json("outputs/g13/allcloud.json")
    d13 = abs(now13["primary_g6b"]["60S-60N"]["reconstructed_mean"] - old13["primary_g6b"]["60S-60N"]["reconstructed_mean"])
    res = {"verification": {"v1_g88": {"max_abs_diff": d88, "pass": bool(d88 <= 1e-6)},
                            "v1_g13": {"abs_diff": d13, "value": now13["primary_g6b"]["60S-60N"]["reconstructed_mean"], "pass": bool(d13 <= 1e-6)}}}
    (OD / "v1.json").write_text(json.dumps(res, indent=1, default=float)); print(json.dumps(res, indent=1, default=float))


# ---------------------------------------------------------------------------------------------------------------- A
def slope(y, sel):
    t = np.arange(len(y)) / 120.0; ok = np.isfinite(y) & sel
    return float(np.polyfit(t[ok], y[ok], 1)[0])


def stage_a():
    require("v1.json")
    st, boxes, wts, an, fields = g95.setup()
    cu = g6b.load_cuon(); m, _ = g6b.match(st, cu)
    A = pd.DataFrame(index=g6.MONTHS, columns=st.index, dtype=float)
    for sid, ids in m.items():
        if ids:
            A[sid] = cu[cu.sid.isin(ids)].groupby("month").adj.mean().reindex(g6.MONTHS)
    covA = A.notnull().mean()
    Ad = g6.deseason(A).where((covA >= 0.5).reindex(A.columns).values[None, :] & A.notnull().values)   # G6b rule: skip missing
    anh = an - Ad                                                                                   # NaN where no adjustment
    months = [x.strftime("%Y-%m") for x in g6.MONTHS]; k = months.index(STEP)
    pre = np.arange(len(months)) < k; post = ~pre; full = np.ones(len(months), bool)
    rng = np.random.default_rng(SEED)
    res = {"registration": "G96 part A", "verification": {}, "network": {}}
    pa = {p: g95.prod_anom(fields, p, st, an) for p in PRODS}
    series = {"months": months}                                  # saved for Extended Data Fig. 2 (no statistic added)
    for p in PRODS:
        r = {}
        for lab, ref in (("raw", an), ("hom", anh)):
            y = g95.network(pa[p].where(ref.notnull()) - ref, boxes, wts)
            series.setdefault(p, {})[lab] = [None if not np.isfinite(v) else float(v) for v in y]
            r[lab] = {"slope_full": slope(y, full), "slope_pre": slope(y, pre), "slope_post": slope(y, post), "step": g95.surrogate_p(y, k, rng)}
        res["network"][p] = r
    # v2: G95 raw steps and G6 full-record raw D (station level)
    per, diffs, _ = g6.station_diffs(st, an, fields, PRODS)
    g6j = json.loads((OUT / "g6" / "sonde_t700.json").read_text())["samples"]["all"]
    dD = {p: abs(g6.box_stats(diffs[p], boxes, wts, np.random.default_rng(g6.SEED))["mean"] - g6j[f"D_{p}"]["mean"]) for p in PRODS}
    se, sm = res["network"]["era5"]["raw"]["step"]["step_K"], res["network"]["merra2"]["raw"]["step"]["step_K"]
    res["verification"]["v2"] = {"era5_step": se, "merra2_step": sm, "max_abs_D_diff_vs_g6": max(dD.values()),
                                 "pass": bool(abs(se - 0.0725) <= 0.002 and abs(sm - 0.1974) <= 0.002 and max(dD.values()) <= 0.002)}
    # window consistency (G6b rule over the window)
    _, dw, _ = g6.station_diffs(st, an, fields, PRODS, window=WIN)
    trA, _, _ = g6b.adj_trends(cu, m, window=WIN)
    tA = pd.Series(trA).reindex(st.index).values; used = np.isfinite(tA)
    _, dfull, _ = g6.station_diffs(st, an, fields, PRODS)
    trAf, _, _ = g6b.adj_trends(cu, m); tAf = pd.Series(trAf).reindex(st.index).values; usedf = np.isfinite(tAf)
    res["window_consistency"] = {}
    for p in PRODS:
        bw = g6.box_stats((dw[p] + tA)[used], boxes[used], wts, np.random.default_rng(g6.SEED))
        bf = g6.box_stats((dfull[p] + tAf)[usedf], boxes[usedf], wts, np.random.default_rng(g6.SEED))
        res["window_consistency"][p] = {"window_hom": {**bw, "consistent": bool(bw["ci95"][0] <= 0 <= bw["ci95"][1])},
                                        "window_raw": g6.box_stats(dw[p], boxes, wts, np.random.default_rng(g6.SEED)),
                                        "full_hom_check": bf}
    res["window_consistent_sources"] = [p for p in PRODS if res["window_consistency"][p]["window_hom"]["consistent"]]
    # MERRA-2 - ERA5 over open ocean
    lf = land_fraction_1deg(); oc = (lf < 0.5) & (abs(lf.lat) <= 60)
    dd = (fields["merra2"] - fields["era5"]).reindex(lat=lf.lat, lon=lf.lon, method="nearest", tolerance=0.01).where(oc)
    dd = (dd.groupby("time.month") - dd.groupby("time.month").mean("time")).drop_vars("month")
    w = zone_weights(lf.lat).broadcast_like(lf).where(oc)
    ser = ((dd * w).sum(("lat", "lon")) / w.where(dd.notnull()).sum(("lat", "lon"))).compute().values
    res["merra2_minus_era5_ocean"] = {"slope_full": slope(ser, full), "slope_pre": slope(ser, pre), "slope_post": slope(ser, post),
                                      "step": g95.surrogate_p(ser, k, rng)}
    (OD / "part_a.json").write_text(json.dumps(res, indent=1, default=float))
    series["merra2_minus_era5_ocean"] = [None if not np.isfinite(v) else float(v) for v in ser]
    (OD / "series_a.json").write_text(json.dumps(series))
    print(json.dumps(res["verification"], indent=1, default=float))
    for p, r in res["network"].items():
        print(p, " | ".join(f"{lab}: full {v['slope_full']:+.3f} pre {v['slope_pre']:+.3f} post {v['slope_post']:+.3f} step {v['step']['step_K']:+.3f} (t {v['step']['t']:.1f}, p {v['step']['p_surrogate']:.3f})"
                             for lab, v in r.items()))
    for p, r in res["window_consistency"].items():
        w_ = r["window_hom"]; print(f"window hom D {p}: {w_['mean']:+.3f} [{w_['ci95'][0]:+.3f}, {w_['ci95'][1]:+.3f}] consistent {w_['consistent']} | full-hom check {r['full_hom_check']['mean']:+.3f}")
    mo = res["merra2_minus_era5_ocean"]; print(f"MERRA-2 - ERA5 ocean: full {mo['slope_full']:+.3f} pre {mo['slope_pre']:+.3f} post {mo['slope_post']:+.3f} step {mo['step']['step_K']:+.3f} (t {mo['step']['t']:.1f}, p {mo['step']['p_surrogate']:.3f})")
    print("window-consistent sources:", res["window_consistent_sources"])
    runlog.write(OD / "log_a", {"inputs": ["IGRA2", "CUON", "ERA5/MERRA-2/JRA-3Q/AIRS/CLIMCAPS T700", "outputs/g6/sonde_t700.json"]}, {"seed": SEED})


# ---------------------------------------------------------------------------------------------------------------- B
def members(srcs):
    return {f"{e}|{a}|{o}": [f"SST_{o}", f"EIS_{e}", f"RH700_{o}", f"omega700_{o}", f"SSTadv_{o}", f"WS_{o}", f"aer_{a}"]
            for e, a, o in itertools.product(srcs, g5.AER_SRC, g5.MET_SRC)}


def k_map(ccf):
    lf = land_fraction_1deg()
    fo = (lf < 0.5).astype(float).coarsen(lat=5, lon=5).mean().interp(lat=ccf.lat, lon=ccf.lon, method="nearest")
    return K_OCEAN * fo + K_LAND * (1 - fo)


def adjust(ccf, deltas):
    out = ccf.copy()
    post = (ccf.time >= np.datetime64(f"{STEP}-01")).astype(float)
    K = k_map(ccf)
    for p, d in deltas.items():
        out[f"EIS_{p}"] = (ccf[f"EIS_{p}"] - K * d * post).astype(ccf[f"EIS_{p}"].dtype).transpose(*ccf[f"EIS_{p}"].dims)
    return out, K


def allcloud_recon(tgt, ccf, mem):
    g13.WORKERS = WORKERS
    C, obs = g13.fit_boxes(tgt, ccf, mem)
    lat = tgt.lat; fr = g13.frac60(lat)
    return {"observed": g13.area(obs, lat) * fr, "members": {m: g13.area(g13.recon(C[m]), lat) * fr for m in mem}}


def allcloud_group(ac, srcs):
    ms = [m for m in ac["members"] if m.split("|")[0] in srcs]; rec = np.array([ac["members"][m] for m in ms]); o = ac["observed"]
    fe = float(rec.mean() / o)
    return {"observed": o, "reconstructed_mean": float(rec.mean()), "reconstructed_min": float(rec.min()), "reconstructed_max": float(rec.max()),
            "fraction_explained": fe, "fraction_min": float(np.min(rec / o)), "fraction_max": float(np.max(rec / o)), "n": len(ms),
            "minority": bool(o > 0 and fe < 0.5 and np.max(rec / o) < 0.5)}


def stage_b2():
    a = require("part_a.json")
    ccf = xr.open_dataset(g5.OD / "ccf5.nc"); t5 = xr.open_dataset(g5.OD / "target5.nc").swcre_low
    deltas = {p: a["network"][p]["hom"]["step"]["step_K"] for p in ("era5", "merra2")}
    res = {"registration": "G96 B2/C2", "deltas_hom_K": deltas, "verification": {}}
    z, _ = adjust(ccf, {p: 0.0 for p in deltas})
    same = all(bool((z[v].isnull() == ccf[v].isnull()).all()) and float(abs(z[v] - ccf[v]).max()) == 0.0 for v in ccf.data_vars)   # NaN-aware (fix: dtype-dependent sentinel)
    adj, K = adjust(ccf, deltas)
    w = zone_weights(ccf.lat).broadcast_like(ccf.EIS_era5.isel(time=0, drop=True))
    tr = lambda x: g5.box_trend(g5.anomalies(x)[1])
    dtr = tr(adj.EIS_era5) - tr(ccf.EIS_era5); ok = dtr.notnull()
    got = float((dtr * w).where(ok).sum() / w.where(ok).sum())
    months = pd.date_range(g5.TT0, g5.TT1, freq="MS"); tau = float(np.mean(months < pd.Timestamp(f"{STEP}-01"))); T = len(months) / 120.0
    kbar = float((K * w).where(ok).sum() / w.where(ok).sum())
    exp = -kbar * deltas["era5"] * 6 * tau * (1 - tau) / T
    res["verification"]["v3"] = {"zero_delta_identical": same, "era5_eis_trend_change": got, "expected": exp,
                                 "pass": bool(same and abs(got - exp) <= 0.1 * abs(exp))}
    print(json.dumps(res["verification"], indent=1, default=float), flush=True)
    if not res["verification"]["v3"]["pass"]:
        (OD / "b2.json").write_text(json.dumps(res, indent=1, default=float)); raise SystemExit("v3 failed; stopping")
    mem = members(["era5", "merra2"])
    d = g88.decompose(adj, t5, mem, WORKERS)
    res["verification"]["v4_sum"] = {**d["verification"]["v4_sum"], "pass": bool(d["verification"]["v4_sum"]["max_abs"] <= 1e-6)}
    g88t = json.loads((OUT / "g88" / "result.json").read_text())["target"]
    res["lowcloud"] = {"target": g88t, "target_recomputed": d["target"], "members": d["comp"],
                       "groups": {s: g88.group(d["comp"], g88t, (s,)) for s in ("era5", "merra2")} | {"era5+merra2": g88.group(d["comp"], g88t, ("era5", "merra2"))}}
    ac = allcloud_recon(g13.allcloud_target(t5), adj, mem)
    res["allcloud"] = {"raw": ac, "groups": {s: allcloud_group(ac, (s,)) for s in ("era5", "merra2")} | {"era5+merra2": allcloud_group(ac, ("era5", "merra2"))}}
    (OD / "b2.json").write_text(json.dumps(res, indent=1, default=float))
    for s, gr in res["lowcloud"]["groups"].items():
        print(f"B2 low {s:12s} unforced {gr['unforced']['mean']:+.3f} [{gr['unforced']['min']:+.3f}, {gr['unforced']['max']:+.3f}] total {gr['total']['mean']:+.3f}")
    for s, gr in res["allcloud"]["groups"].items():
        print(f"C2 all {s:12s} frac {gr['fraction_explained']:+.3f} [{gr['fraction_min']:+.3f}, {gr['fraction_max']:+.3f}] minority {gr['minority']}")
    runlog.write(OD / "log_b2", {"inputs": ["outputs/g5/ccf5.nc", "outputs/g5/target5.nc", "outputs/g23/ccf_*.nc", "outputs/g96/part_a.json"]}, {})


def stage_b3():
    a = require("part_a.json")
    g5.TR1 = WIN[1]; g5.TT1 = WIN[1]                       # training, deseasonalisation and trends restricted to the window
    ccf = xr.open_dataset(g5.OD / "ccf5.nc"); t5 = xr.open_dataset(g5.OD / "target5.nc").swcre_low
    mem = members(g5.EIS_SRC)
    d = g88.decompose(ccf, t5, mem, WORKERS)
    res = {"registration": "G96 B3/C3", "window": WIN, "verification": {"v4_sum": {**d["verification"]["v4_sum"], "pass": bool(d["verification"]["v4_sum"]["max_abs"] <= 1e-6)},
                                                                    "v3_forced_sst_positive_share": d["verification"]["v3_forced_sst_positive_share"]}}
    srcs = {s: (s,) for s in g5.EIS_SRC} | {"era5+merra2": ("era5", "merra2"), "window_consistent": tuple(a["window_consistent_sources"]) or ("era5",)}
    res["lowcloud"] = {"target": d["target"], "members": d["comp"], "groups": {k: g88.group(d["comp"], d["target"], v) for k, v in srcs.items()}}
    ac = allcloud_recon(g13.allcloud_target(t5), ccf, mem)
    res["allcloud"] = {"raw": ac, "groups": {k: allcloud_group(ac, v) for k, v in srcs.items()}}
    res["window_consistent_sources"] = list(srcs["window_consistent"]); res["window_consistent_fallback_era5"] = not a["window_consistent_sources"]
    (OD / "b3.json").write_text(json.dumps(res, indent=1, default=float))
    print("window low-cloud target", round(d["target"], 4), "| all-cloud observed", round(ac["observed"], 4))
    for s, gr in res["lowcloud"]["groups"].items():
        print(f"B3 low {s:18s} feedback {gr['feedback']['mean']:+.3f} unforced {gr['unforced']['mean']:+.3f} [{gr['unforced']['min']:+.3f}, {gr['unforced']['max']:+.3f}] total {gr['total']['mean']:+.3f}")
    for s, gr in res["allcloud"]["groups"].items():
        print(f"C3 all {s:18s} frac {gr['fraction_explained']:+.3f} [{gr['fraction_min']:+.3f}, {gr['fraction_max']:+.3f}] minority {gr['minority']}")
    runlog.write(OD / "log_b3", {"inputs": ["outputs/g5/ccf5.nc", "outputs/g5/target5.nc", "outputs/g23/ccf_*.nc", "outputs/g96/part_a.json"]}, {})


# ---------------------------------------------------------------------------------------------------------------- summary
def stage_summary():
    a = require("part_a.json"); b2 = require("b2.json"); b3 = require("b3.json")
    g88j = json.loads((OUT / "g88" / "result.json").read_text())
    b1 = {s: g88.group(g88j["members"], g88j["target"], (s,)) for s in g5.EIS_SRC}
    bx = xr.open_dataset(OUT / "g13" / "allcloud_boxes.nc"); lat = bx.lat; fr = g13.frac60(lat)
    ac = {"observed": g13.area(bx.obs_trend.values, lat) * fr,
          "members": {str(m): g13.area(bx.recon_trend.sel(member=m).values, lat) * fr for m in bx.member.values}}
    c1 = {s: allcloud_group(ac, (s,)) for s in g5.EIS_SRC}
    S1_low = g88.classify(b1["era5"]["unforced"]); S2_low = g88.classify(b3["lowcloud"]["groups"]["window_consistent"]["unforced"])
    rev = lambda c: c.startswith("radiosonde-consistent stability reverses")
    low = ("G88 sign flip survives independently of the late-2017 step" if rev(S1_low) and rev(S2_low) else
           "lost" if not rev(S1_low) and not rev(S2_low) else "partly")
    S1_all, S2_all = c1["era5"]["minority"], b3["allcloud"]["groups"]["window_consistent"]["minority"]
    allc = "minority fraction survives" if S1_all and S2_all else "lost" if not S1_all and not S2_all else "partly"
    res = {"registration": "G96", "B1_lowcloud_by_source": b1, "C1_allcloud_by_source": c1,
           "S1": {"lowcloud": S1_low, "allcloud_minority": S1_all}, "S2": {"sources": b3["window_consistent_sources"], "fallback_era5": b3["window_consistent_fallback_era5"],
                                                                          "lowcloud": S2_low, "allcloud_minority": S2_all},
           "decision_lowcloud": low, "decision_allcloud": allc,
           "inputs": ["part_a.json", "b2.json", "b3.json", "outputs/g88/result.json", "outputs/g13/allcloud_boxes.nc"]}
    (OD / "result.json").write_text(json.dumps(res, indent=1, default=float))
    for s, gr in b1.items():
        print(f"B1 low {s:9s} unforced {gr['unforced']['mean']:+.3f} [{gr['unforced']['min']:+.3f}, {gr['unforced']['max']:+.3f}] total {gr['total']['mean']:+.3f}")
    for s, gr in c1.items():
        print(f"C1 all {s:9s} frac {gr['fraction_explained']:+.3f} [{gr['fraction_min']:+.3f}, {gr['fraction_max']:+.3f}] minority {gr['minority']}")
    print("S1:", res["S1"], "| S2:", res["S2"]); print("DECISIONS:", low, "|", allc)
    runlog.write(OD, {"inputs": res["inputs"]}, {"seed": SEED})


# ---------------------------------------------------------------------------------------------------------------- post-hoc
def stage_posthoc():
    """Post-hoc (2026-11-25, after the G96 result; not registered): (1) is the observed low-cloud / all-cloud trend detected over the
    window and over the full record (area-mean series, AR(1)-inflated 95 % interval, darkening.stats.linear_trend; FAILURES rule
    2026-11-24); (2) the unforced term of each source against its homogenised product - sonde drift (descriptive)."""
    from darkening.stats import linear_trend
    from scipy import stats as sst
    t5 = xr.open_dataset(g5.OD / "target5.nc").swcre_low
    lat = t5.lat; fr = g13.frac60(lat); w = zone_weights(lat)
    out = {"label": "post-hoc, not registered", "detection": {}}
    for name, tg in (("lowcloud", t5), ("allcloud", g13.allcloud_target(t5))):
        _, a = g5.anomalies(tg)                              # full-record training climatology (G5)
        ok = a.notnull()
        ser = ((a * w).sum(("lat", "lon")) / (w.broadcast_like(a).where(ok)).sum(("lat", "lon")) * fr).to_series()
        for wn, (t0, t1) in (("window", WIN), ("full", (g5.TT0, g5.TT1))):
            r = linear_trend(ser.loc[t0:t1].values)
            out["detection"].setdefault(name, {})[wn] = {**r, "detected": bool(r["slope"] - r["ci95"] > 0)}
    a = load("part_a.json"); b1 = json.loads((OD / "result.json").read_text())["B1_lowcloud_by_source"]; b3 = load("b3.json")["lowcloud"]["groups"]
    g6b_ = json.loads((OUT / "g6b" / "cuon.json").read_text())["samples"]["all"]
    rows = {p: {"D_window_hom": a["window_consistency"][p]["window_hom"]["mean"], "U_window": b3[p]["unforced"]["mean"],
                "D_full_hom": a["window_consistency"][p]["full_hom_check"]["mean"], "U_full": b1[p]["unforced"]["mean"]} for p in PRODS}
    out["unforced_vs_drift"] = rows
    out["spearman_window"] = float(sst.spearmanr([r["D_window_hom"] for r in rows.values()], [r["U_window"] for r in rows.values()])[0])
    out["spearman_full"] = float(sst.spearmanr([r["D_full_hom"] for r in rows.values()], [r["U_full"] for r in rows.values()])[0])
    (OD / "posthoc.json").write_text(json.dumps(out, indent=1, default=float))
    for name, d in out["detection"].items():
        for wn, r in d.items():
            print(f"{name:8s} {wn:6s} trend {r['slope']:+.3f} +- {r['ci95']:.3f} (r1 {r['r1']:.2f}, n_eff {r['n_eff']:.0f}) detected {r['detected']}")
    for p, r in rows.items():
        print(f"{p:9s} window D {r['D_window_hom']:+.3f} U {r['U_window']:+.3f} | full D {r['D_full_hom']:+.3f} U {r['U_full']:+.3f}")
    print("Spearman D vs U: window", round(out["spearman_window"], 2), "full", round(out["spearman_full"], 2))


def stage_temporal():
    """Post-hoc (2026-11-28, external-audit response; not registered): temporal uncertainty of the network-mean product - sonde slopes
    (series_a.json, part A), which the registered station-box bootstrap holds fixed in time. Two intervals per series: AR(1)-inflated
    (darkening.stats.linear_trend, Santer n_eff) and a 24-month moving-block bootstrap of the trend residuals (2000 draws, seed 96).
    Full record and the Jul 2003-Oct 2017 window; raw and homogenised sondes; five products. Descriptive: no decision attached."""
    from darkening.stats import linear_trend
    ser = load("series_a.json"); months = ser["months"]; k = months.index(STEP)
    rng = np.random.default_rng(SEED); B, L = 2000, 24

    def block(y):
        ok = np.isfinite(y); t = np.arange(len(y))[ok] / 120.0; yy = y[ok]
        b = np.polyfit(t, yy, 1); fit = np.polyval(b, t); r = yy - fit; n = len(r)
        nb = int(np.ceil(n / L)); out = np.empty(B)
        for i in range(B):
            st_ = rng.integers(0, n - L + 1, nb)
            rr = np.concatenate([r[s_:s_ + L] for s_ in st_])[:n]
            out[i] = np.polyfit(t, fit + rr, 1)[0]
        return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]

    res = {"label": "post-hoc, not registered (external-audit response 2026-11-28)", "block_months": L, "draws": B, "products": {}}
    for p in PRODS:
        for lab in ("raw", "hom"):
            y = np.array([np.nan if v is None else v for v in ser[p][lab]], float)
            for wn, sel in (("full", slice(None)), ("window", slice(0, k))):
                yy = y[sel]; lt = linear_trend(yy)
                res["products"].setdefault(p, {}).setdefault(lab, {})[wn] = {
                    "slope": lt["slope"], "ar1_ci95_halfwidth": lt["ci95"], "r1": lt["r1"], "n_eff": lt["n_eff"], "block_ci95": block(yy)}
    (OD / "posthoc_temporal_ci.json").write_text(json.dumps(res, indent=1, default=float))
    for p, d in res["products"].items():
        for lab, e in d.items():
            print(p, lab, " | ".join(f"{wn} {v['slope']:+.3f} AR1 +-{v['ar1_ci95_halfwidth']:.3f} (r1 {v['r1']:.2f}) block [{v['block_ci95'][0]:+.3f}, {v['block_ci95'][1]:+.3f}]"
                                     for wn, v in e.items()))


if __name__ == "__main__":
    {"v1": stage_v1, "A": stage_a, "B2": stage_b2, "B3": stage_b3, "summary": stage_summary, "posthoc": stage_posthoc, "temporal": stage_temporal}[sys.argv[1]]()
