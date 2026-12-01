"""G78 (docs/analysis_plan.md, pre-registered 2026-11-24T11:41:42Z; sha256 in docs/prereg_hashes.txt): did the ratio of rain rate to cloud
liquid water rise over 40-60 S more than over 40-60 N in one passive-microwave record (RSS AMSR2 v08.2, Jul 2012-Dec 2024)?
.venv/bin/python scripts/southern_shift/g78_rain_efficiency.py -> outputs/g78/result.json (+ run_log.json)
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g26_microwave_lwp as g26  # noqa: E402
from darkening.config import OUT  # noqa: E402
from darkening.stats import linear_trend  # noqa: E402
from darkening import runlog  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
OD = OUT / "g78"
INFL, GATE = 1.5, 10.0
BANDS = {"S": (-60, -40), "N": (40, 60), "T": (-20, 20)}
LAT = np.arange(-59.875, 60, 0.25)          # rows of g26.ocean_cells (480)


def ann_trend(s, months=None):
    s = s if months is None else s[s.index.month.isin(months)]
    if months is not None and (12 in months and 1 in months):
        lab = np.where(s.index.month >= 7, s.index.year, s.index.year - 1)
    else:
        lab = s.index.year
    g = s.groupby(lab).agg(["mean", "count"])
    need = 10 if months is None else len(months)
    a = g[g["count"] >= need]["mean"]
    x = a.index.values.astype(float); y = a.values; n = len(x)
    b, c = np.polyfit(x, y, 1); r = y - (b * x + c)
    se = np.sqrt(np.sum(r ** 2) / (n - 2) / np.sum((x - x.mean()) ** 2))
    return {"slope": float(b * 10), "ci95": float(INFL * stats.t.ppf(0.975, n - 2) * se * 10), "n_years": int(n)}


def deseason(s):
    return s - s.groupby(s.index.month).transform("mean")


def main():
    OD.mkdir(parents=True, exist_ok=True)
    times = pd.date_range("2012-07-01", "2024-12-01", freq="MS")
    oc = g26.ocean_cells()
    assert oc.shape == (480, 1440)
    W, R = [], []
    for t in times:
        c, r, _ = g26.read_month("amsr2", t.year, t.month)
        W.append(c[120:600]); R.append(r[120:600])          # rows -59.875 .. 59.875 of the 720-row grid
    W = np.array(W); R = np.array(R)
    res = {"verification": {}, "cells": {}}
    ser = {}
    for b, (lo, hi) in BANDS.items():
        band = ((LAT > lo) & (LAT < hi))[:, None] & oc
        fracW = np.isfinite(W).mean(0); fracR = np.isfinite(R).mean(0)
        cells = band & (fracW >= 0.9) & (fracR >= 0.9)
        res["cells"][b] = int(cells.sum())
        w = np.where(cells, np.cos(np.deg2rad(LAT))[:, None], 0.0)
        ok = np.isfinite(W) & np.isfinite(R) & cells[None]
        ww = np.where(ok, w[None], 0.0)
        Wm = (np.where(ok, W, 0) * ww).sum((1, 2)) / ww.sum((1, 2)); Rm = (np.where(ok, R, 0) * ww).sum((1, 2)) / ww.sum((1, 2))
        ser[b] = {"W": pd.Series(Wm, index=times), "R": pd.Series(Rm, index=times)}
    # verification
    sW = 100 * np.log(ser["S"]["W"]); win = (times >= "2012-07-01") & (times <= "2024-06-01")
    v1 = float(linear_trend(deseason(sW).values[win])["slope"])
    res["verification"]["v1_g26_amsr2_S_clw"] = {"here": v1, "g26": 1.46, "diff": v1 - 1.46, "pass": bool(abs(v1 - 1.46) <= 0.3)}
    res["verification"]["v2_rain_positive"] = {"min": float(min(ser[b]["R"].min() for b in ser)), "pass": bool(all((ser[b]["R"] > 0).all() for b in ser))}
    q = {b: {"lnW": 100 * np.log(ser[b]["W"]), "lnR": 100 * np.log(ser[b]["R"])} for b in ser}
    for b in q:
        q[b]["lnRW"] = q[b]["lnR"] - q[b]["lnW"]
    dSN = deseason(q["S"]["lnRW"] - q["N"]["lnRW"])
    lin = abs(ann_trend(dSN)["slope"] - (ann_trend(deseason(q["S"]["lnRW"]))["slope"] - ann_trend(deseason(q["N"]["lnRW"]))["slope"]))
    res["verification"]["v3_linearity"] = {"abs": lin, "pass": bool(lin <= 1e-9)}
    ok = all(v["pass"] for v in res["verification"].values())
    print(json.dumps(res["verification"], indent=1, default=float), flush=True)
    if not ok:
        (OD / "result.json").write_text(json.dumps(res, indent=1, default=float)); print("verification failed; stopping"); return
    pre = dSN[dSN.index.year <= 2018]
    hp = ann_trend(pre)["ci95"] * (5 / 11) ** 1.5
    res["power"] = {"pre_halfwidth": ann_trend(pre)["ci95"], "projected": hp, "gate": GATE, "pass": bool(hp <= GATE)}
    print("power", res["power"], flush=True)
    if not res["power"]["pass"]:
        (OD / "result.json").write_text(json.dumps(res, indent=1, default=float)); print("power gate failed; not run"); return
    out = {}
    for b in q:
        out[b] = {k: ann_trend(deseason(q[b][k])) for k in ("lnW", "lnR", "lnRW")}
        win_m, sum_m = ((4, 5, 6, 7, 8, 9), (10, 11, 12, 1, 2, 3)) if b != "N" else ((10, 11, 12, 1, 2, 3), (4, 5, 6, 7, 8, 9))
        out[b]["lnRW_local_winter"] = ann_trend(deseason(q[b]["lnRW"]), list(win_m))
        out[b]["lnRW_local_summer"] = ann_trend(deseason(q[b]["lnRW"]), list(sum_m))
        out[b]["mean_R_mm_h"] = float(ser[b]["R"].mean()); out[b]["mean_W_g_m2"] = float(ser[b]["W"].mean())
    out["S-N"] = {"lnRW": ann_trend(dSN), "lnW": ann_trend(deseason(q["S"]["lnW"] - q["N"]["lnW"])), "lnR": ann_trend(deseason(q["S"]["lnR"] - q["N"]["lnR"]))}
    res["trends"] = out
    s_, d_ = out["S"]["lnRW"], out["S-N"]["lnRW"]
    if s_["slope"] - s_["ci95"] > 0 and d_["slope"] - d_["ci95"] > 0:
        dec = "a southern rise of precipitation efficiency is present"
    elif (d_["slope"] - d_["ci95"] <= 0 <= d_["slope"] + d_["ci95"]) and (s_["slope"] - s_["ci95"] <= 0 <= s_["slope"] + s_["ci95"]):
        dec = "not present"
    else:
        dec = "undetermined"
    res["decision"] = dec
    (OD / "result.json").write_text(json.dumps(res, indent=1, default=float))
    for b, o in out.items():
        print(b, {k: (round(v["slope"], 2), round(v["ci95"], 2)) if isinstance(v, dict) else round(v, 4) for k, v in o.items()})
    print("cells", res["cells"]); print("decision:", dec)
    runlog.write(OD, {"inputs": ["data/raw/rss_mw/amsr2"]}, {"inflation": INFL})


if __name__ == "__main__":
    main()
