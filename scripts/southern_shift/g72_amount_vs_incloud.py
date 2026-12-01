"""G72 (docs/analysis_plan.md, pre-registered 2026-11-24T03:29:28Z; sha256 in docs/prereg_hashes.txt): split of the 40-60 S SW
cloud-effect window change into a cloud-cover term A, a per-unit-cover term B and a cross term X, in the G66 model members and EBAF.

C_t = fbar_m cbar_m + cbar_m f'_t + fbar_m c'_t + f'_t c'_t, c = C/f, climatologies over 2011-2019; window steps 2017-19 minus 2011-14.
.venv/bin/python scripts/southern_shift/g72_amount_vs_incloud.py -> outputs/g72/result.json (+ run_log.json)
"""
import json, sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g35_independent_step as g35  # noqa: E402
import g65_amip_step as g65  # noqa: E402
from darkening.config import OUT, RAW  # noqa: E402
from darkening.stats import zone_weights  # noqa: E402
from darkening import runlog  # noqa: E402

OD = OUT / "g72"
SER = OUT / "g66" / "series"
EBAF = RAW / "ceres_ebaf_ed4.2.1" / "CERES_EBAF_Edition4.2.1_200003-202605.nc"
BEFORE, AFTER = ("2011-01", "2014-12"), ("2017-01", "2019-12")
NBOOT = 10000
SEED = 20261124


def split(C, f, lab):
    lab = np.asarray(lab); month = np.array([int(x[5:7]) for x in lab])
    c = C / f
    fb = np.empty_like(f); cb = np.empty_like(c)
    for m in range(1, 13):
        s = month == m
        fb[s] = f[s].mean(); cb[s] = c[s].mean()
    fp, cp = f - fb, c - cb
    terms = {"C": C - fb * cb, "A": cb * fp, "B": fb * cp, "X": fp * cp}   # C minus its climatology: same step, interval without the seasonal cycle
    stp = lambda x: g35.step(x[(lab >= BEFORE[0]) & (lab <= BEFORE[1])], x[(lab >= AFTER[0]) & (lab <= AFTER[1])])
    out = {k: stp(v) for k, v in terms.items()}
    out["f_pp"] = stp(100 * f)
    out["closure"] = abs(out["A"]["step"] + out["B"]["step"] + out["X"]["step"] - out["C"]["step"])
    return out


def tint(x):
    from scipy import stats
    x = np.asarray(x, float); n = x.size
    return {"mean": float(x.mean()), "ci95": float(stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan"), "n": int(n)}


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    OD.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    res = {"verification": {}, "arms": {}, "members": {}}
    g66 = json.loads((OUT / "g66" / "result.json").read_text())
    failed = set(g66["verification"]["failed_runs"])   # G66 v2 exclusions (GOGA m08)
    arms = {}
    for p in sorted(SER.glob("*.csv")):
        fam, arm, mem = p.stem.split("__")
        if f"{fam}__{arm}__{mem}" in failed:
            continue
        df = pd.read_csv(p, index_col=0)
        f = df["clt_S"].values.astype(float)
        if np.nanmax(f) > 1.5:
            f = f / 100.0
        C = (df["rsutcs_S"] - df["rsut_S"]).values.astype(float)
        r = split(C, f, df.index.values)
        res["members"][p.stem] = {k: (v["step"] if isinstance(v, dict) else v) for k, v in r.items()}
        arms.setdefault(f"{fam}|{arm}", []).append(r)
    clos = [m["closure"] for m in res["members"].values()]
    for key, rs in arms.items():
        a = {k: tint([r[k]["step"] for r in rs]) for k in ("C", "A", "B", "X", "f_pp")}
        A = np.array([r["A"]["step"] for r in rs]); Cm = np.array([r["C"]["step"] for r in rs])
        s = A.mean() / Cm.mean()
        bs = []
        for _ in range(NBOOT):
            i = rng.integers(0, len(rs), len(rs)); bs.append(A[i].mean() / Cm[i].mean())
        lo, hi = np.percentile(bs, [2.5, 97.5])
        a["cover_share"] = {"s": float(s), "lo": float(lo), "hi": float(hi)}
        a["label"] = ("mostly in place" if hi < 0.5 else "mostly by losing cover" if lo > 0.5 else "undetermined")
        res["arms"][key] = a
    # observations
    eb = xr.open_dataset(EBAF)
    t = pd.DatetimeIndex(eb.time.values); sel = (t.year >= 2011) & (t.year <= 2019)
    lab = np.array([f"{x.year}-{x.month:02d}" for x in t[sel]])
    m = g65.masks(); w = zone_weights(xr.DataArray(g65.GRID_LAT, dims="lat")).values[:, None] * np.ones((1, 360))
    get = lambda v: eb[v].isel(time=np.where(sel)[0]).sel(lat=slice(-69.5, 69.5)).values.astype(np.float64)
    Cmap = get("toa_sw_clr_t_mon") - get("toa_sw_all_mon")
    Cobs = g65.bmean(Cmap, m["S"], w)
    obs = {}
    for nm, var in (("daynight", "cldarea_total_daynight_mon"),):   # no cldarea_total_day_mon in EBAF Ed4.2.1 (registered sensitivity dropped)
        fo = g65.bmean(get(var), m["S"], w) / 100.0
        obs[nm] = split(Cobs, fo, lab)
    o = obs["daynight"]; dC = o["C"]["step"]
    obs_label = ("the observed change is mostly in place" if abs(o["A"]["step"]) + o["A"]["ci95"] < 0.5 * dC else "undetermined")
    res["observed"] = {k: {kk: ({q: vv[q] for q in ("step", "ci95")} if isinstance(vv, dict) else vv) for kk, vv in v.items()} for k, v in obs.items()}
    res["observed"]["cover_share_daynight"] = float(o["A"]["step"] / dC)
    res["observed"]["label"] = obs_label
    # verification
    cv = res["arms"]["CESM2|varying"]
    res["verification"]["v1_closure_max"] = {"value": float(max(clos + [obs["daynight"]["closure"]])),
                                             "pass": bool(max(clos + [obs["daynight"]["closure"]]) < 1e-9)}
    g66c = g66["arms"]["CESM2|varying"]
    g66S = g66c["S"]["P"] if isinstance(g66c.get("S"), dict) and "P" in g66c["S"] else None
    g66f = g66c["clt_S"]["P"] if isinstance(g66c.get("clt_S"), dict) else None
    res["verification"]["v2_cesm2_dC_vs_g66"] = {"here": cv["C"]["mean"], "g66": g66S, "pass": bool(g66S is not None and abs(cv["C"]["mean"] - g66S) <= 0.01)}
    res["verification"]["v2_ebaf_dC"] = {"here": dC, "g65": 1.0783962430693237, "pass": bool(abs(dC - 1.0783962430693237) <= 0.001)}
    f_pp = cv["f_pp"]["mean"]
    g66f_pp = g66f * 100 if g66f is not None and abs(g66f) < 0.05 else g66f
    res["verification"]["v3_cesm2_cover_pp"] = {"here": f_pp, "g66_converted": g66f_pp, "pass": bool(g66f_pp is not None and abs(f_pp - g66f_pp) <= 0.01)}
    res["decision"] = {"CESM2_varying": "CESM2 darkens " + cv["label"] if cv["label"] != "undetermined" else "undetermined"}
    ok = all(v["pass"] for v in res["verification"].values())
    res["verification_pass"] = ok
    (OD / "result.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res["verification"], indent=1, default=float))
    if ok:
        for k, a in res["arms"].items():
            print(f"{k:22s} dC {a['C']['mean']:+.2f}±{a['C']['ci95']:.2f}  A {a['A']['mean']:+.2f}±{a['A']['ci95']:.2f}  B {a['B']['mean']:+.2f}±{a['B']['ci95']:.2f}"
                  f"  X {a['X']['mean']:+.3f}  f {a['f_pp']['mean']:+.2f}pp  share {a['cover_share']['s']:+.2f} [{a['cover_share']['lo']:+.2f},{a['cover_share']['hi']:+.2f}] {a['label']}")
        for k in ("daynight",):
            v = res["observed"][k]
            print(f"EBAF {k:9s} dC {v['C']['step']:+.2f}±{v['C']['ci95']:.2f}  A {v['A']['step']:+.2f}±{v['A']['ci95']:.2f}  B {v['B']['step']:+.2f}±{v['B']['ci95']:.2f}  f {v['f_pp']['step']:+.2f}±{v['f_pp']['ci95']:.2f}pp")
        print("observed:", obs_label, "| decision:", res["decision"])
    else:
        print("verification failed")
    runlog.write(OD, {"inputs": ["outputs/g66/series", str(EBAF.relative_to(RAW.parent.parent))]}, {"seed": SEED})


if __name__ == "__main__":
    main()
