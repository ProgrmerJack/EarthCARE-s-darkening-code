"""G61 (docs/analysis_plan.md, pre-registered 2026-11-18T12:16:12Z): does meteorology predict the microwave liquid-water fall at the
2015-16 step in the tropics but not at 40-60 S?

Stages (.venv/bin/python scripts/southern_shift/g61_water_ccf_step.py check | run): check = verification v1-v3 and the power gate; run refuses
unless check passed. CHOICES: ocean boxes = 5-degree land fraction < 0.1 (G24's LAND_OCEAN); a box needs >= 75 % of the training
months and >= 90 % of the window months valid in its sensor; relative anomaly = W / (box mean of that sensor's record) - 1.
"""
import json, os, sys, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g59_zelinka_target as g59  # noqa: E402
import g35_independent_step as g35  # noqa: E402
from darkening.config import OUT  # noqa: E402
from darkening.grids import land_fraction_1deg  # noqa: E402
from darkening import runlog  # noqa: E402

OD = OUT / "g61"
SEG_E = ("2003-07", "2011-09"); SEG_2T = ("2012-07", "2015-12")
BEFORE, AFTER = ("2012-07", "2015-12"), ("2017-01", "2019-12")
CCF = g59.CCF
BANDS = {"40-60S": (-60, -40), "20S-20N": (-20, 20), "40-60N": (40, 60)}
SEED, NSIM = 20261121, 2000


def mrange(a, b):
    return pd.date_range(f"{a}-01", f"{b}-01", freq="MS")


def load():
    d = xr.open_dataset(OUT / "g26" / "box5.nc")
    t = pd.DatetimeIndex(d.time.values)
    W = {s: d.W.sel(sensor=s).values.astype(np.float64) for s in ("amsre", "amsr2")}
    for s in W:
        pres = d.present.sel(sensor=s).values.astype(bool)
        W[s][~pres] = np.nan
    lf = land_fraction_1deg().sel(lat=slice(-60, 60)).coarsen(lat=5, lon=5, boundary="trim").mean().values
    return t, W, lf < 0.1


def rel(Ws, t, rec):
    sel = (t >= rec[0]) & (t <= rec[-1])
    mu = np.nanmean(Ws[sel], 0)
    return Ws / mu[None] - 1.0


def cal_anom(x, t, sel):
    out = np.full_like(x, np.nan)
    for m in range(1, 13):
        sm = sel & (t.month == m)
        if sm.any():
            out[sm] = x[sm] - np.nanmean(x[sm], 0)
    return out


def detrend_seg(x, sel):
    out = np.full_like(x, np.nan); idx = np.where(sel)[0]
    out[idx] = g59.detrend(x[idx])
    return out


def ccfs(t):
    c = xr.open_dataset(OUT / "g5" / "ccf5.nc"); ct = pd.DatetimeIndex(c.time.values)
    idx = [ct.get_loc(x) for x in t]
    Xr = np.stack([c[v].transpose("time", "lat", "lon").values.astype(np.float64)[idx] for v in CCF])
    yrs = t.year.values; base = (yrs >= 2003) & (yrs <= 2014)
    Xa = np.full_like(Xr, np.nan)
    for i in range(Xr.shape[0]):
        for m in range(1, 13):
            sm = t.month == m
            Xa[i][sm] = Xr[i][sm] - np.nanmean(Xr[i][sm & base], 0)
    sd = np.nanstd(Xa[:, base], 1)
    return Xa / sd[:, None]


def prepare():
    t, W, ocean = load()
    segE = (t >= SEG_E[0]) & (t <= SEG_E[1]); seg2 = (t >= SEG_2T[0]) & (t <= SEG_2T[1])
    win = ((t >= BEFORE[0]) & (t <= BEFORE[1])) | ((t >= AFTER[0]) & (t <= AFTER[1]))
    rE = rel(W["amsre"], t, t[segE]); r2 = rel(W["amsr2"], t, t[(t >= "2012-07") & (t <= "2022-12")])
    # training target: per-segment calendar anomalies, detrended per segment
    yE = detrend_seg(cal_anom(rE, t, segE), segE); y2 = detrend_seg(cal_anom(r2, t, seg2), seg2)
    ytr = np.where(segE[:, None, None], yE, np.where(seg2[:, None, None], y2, np.nan))
    Xs = ccfs(t)
    trn = segE | seg2
    Xd = np.full_like(Xs, np.nan)
    for sel in (segE, seg2):
        for i in range(Xs.shape[0]):
            Xd[i][sel] = detrend_seg(Xs[i], sel)[sel]
    # observed window series: AMSR2 relative anomaly, calendar-month means over the two windows
    o = cal_anom(r2, t, win)
    okT = np.isfinite(ytr[trn]).mean(0) >= 0.75; okW = np.isfinite(r2[win]).mean(0) >= 0.90
    boxes = ocean & okT & okW
    return dict(t=t, ytr=ytr, Xd=Xd, Xs=Xs, trn=trn, win=win, o=o, boxes=boxes, segE=segE, seg2=seg2)


def fit(P):
    coef = g59.ols_boxes(P["ytr"], P["Xd"], P["trn"])
    return np.where(P["boxes"][None], coef, np.nan)


def band_series(x, la):
    m = g59.reg_mask5(la, (0, 360))
    return g59.series5(x, m)


def wstep(s, t):
    b = (t >= BEFORE[0]) & (t <= BEFORE[1]); a = (t >= AFTER[0]) & (t <= AFTER[1])
    return g35.step(s[b], s[a])


def check():
    OD.mkdir(parents=True, exist_ok=True)
    P = prepare(); t = P["t"]; res = {}
    s = band_series(np.where(P["boxes"][None], P["o"], np.nan), BANDS["40-60S"]) * 100
    st = wstep(s, t)["step"]
    res["v1_amsr2_S_step_vs_g58"] = {"here": st, "g58_w": -1.5300, "pass": bool(abs(st + 1.53) <= 0.3)}
    rng = np.random.default_rng(SEED)
    th = rng.normal(0, 0.01, len(CCF))
    ysyn = np.einsum("k,ktij->tij", th, np.nan_to_num(P["Xd"])) + rng.normal(0, 1e-4, P["Xd"].shape[1:])
    ysyn = np.where(np.isfinite(P["ytr"]), ysyn, np.nan)
    c = g59.ols_boxes(ysyn, P["Xd"], P["trn"])
    ok = P["boxes"] & np.isfinite(c[0])
    err = np.nanmax(np.abs(c[:, ok] - th[:, None]) / np.abs(th)[:, None])
    res["v2_synthetic_recovery_max_rel_err"] = {"value": float(err), "pass": bool(err < 0.01)}
    m3 = max(float(np.nanmax(np.abs(np.nanmean(P["ytr"][sel], 0)))) for sel in (P["segE"], P["seg2"]))
    res["v3_segment_means_zero_max"] = {"value": m3, "pass": bool(m3 < 1e-9)}
    pw = {}
    for b, la in BANDS.items():
        sb = band_series(np.where(P["boxes"][None], P["o"], np.nan), la) * 100
        pre = (t >= BEFORE[0]) & (t <= BEFORE[1]); v = sb[pre]; v = v - np.nanmean(v)
        r1 = max(float(np.corrcoef(v[:-1], v[1:])[0, 1]), 0.0); sd = float(np.nanstd(v, ddof=1))
        nb, na = int(pre.sum()), int(((t >= AFTER[0]) & (t <= AFTER[1])).sum()); hws = []
        for _ in range(NSIM):
            e = rng.standard_normal(nb + 12 + na); y = np.empty_like(e); y[0] = e[0]
            for i in range(1, e.size):
                y[i] = r1 * y[i - 1] + np.sqrt(1 - r1 ** 2) * e[i]
            y *= sd
            hws.append(g35.step(y[:nb], y[nb + 12:])["ci95"])
        pw[b] = {"sd": sd, "lag1": r1, "median_halfwidth": float(np.median(hws)), "testable": bool(np.median(hws) <= 1.0)}
    res["power"] = pw
    res["n_boxes"] = {b: int((P["boxes"] & g59.reg_mask5(la, (0, 360))).sum()) for b, la in BANDS.items()}
    res["pass"] = bool(all(res[k]["pass"] for k in ("v1_amsr2_S_step_vs_g58", "v2_synthetic_recovery_max_rel_err", "v3_segment_means_zero_max")))
    (OD / "check.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
    runlog.write(OD / "check_log", {"inputs": ["outputs/g26/box5.nc", "outputs/g5/ccf5.nc"]}, {"stage": "check", "seed": SEED})


def label(O, Pp, E):
    exc = lambda d: d["step"] - d["ci95"] > 0 or d["step"] + d["ci95"] < 0
    sO = np.sign(O["step"])
    if exc(Pp) and np.sign(Pp["step"]) == -sO:
        return "meteorology predicts the opposite"
    if not exc(E) and exc(Pp) and np.sign(Pp["step"]) == sO:
        return "meteorology predicts the water fall"
    if exc(E) and np.sign(E["step"]) == sO:
        return "meteorology does not predict it"
    return "undetermined"


def run():
    ck = json.loads((OD / "check.json").read_text())
    if not ck["pass"]:
        raise SystemExit("G61 run refused: check not passed")
    P = prepare(); t = P["t"]; coef = fit(P)
    pred = np.einsum("kij,ktij->tij", np.nan_to_num(coef), P["Xs"])
    pred = np.where(np.isfinite(coef[0])[None], pred, np.nan)
    out = {"windows": [BEFORE, AFTER], "bands": {}}
    for b, la in BANDS.items():
        msk = P["boxes"] & np.isfinite(coef[0])
        o = band_series(np.where(msk[None], P["o"], np.nan), la) * 100
        pr = band_series(np.where(msk[None], pred, np.nan), la) * 100
        win = P["win"]
        ps = pd.Series(pr, index=t)[win]; ps = ps - ps.groupby(ps.index.month).transform("mean")
        pr_w = np.full(t.size, np.nan); pr_w[win] = ps.values
        O, Pp, E = wstep(o, t), wstep(pr_w, t), wstep(o - pr_w, t)
        lab = label(O, Pp, E) if ck["power"][b]["testable"] else "cannot decide (power)"
        out["bands"][b] = {"O": O, "P": Pp, "E": E, "label": lab, "n_boxes": int((msk & g59.reg_mask5(la, (0, 360))).sum()),
                           "contrib_P_by_ccf": {CCF[k]: wstep(band_series(np.where(msk[None], coef[k][None] * P["Xs"][k], np.nan), la) * 100, t)["step"] for k in range(len(CCF))}}
    s, tr = out["bands"]["40-60S"]["label"], out["bands"]["20S-20N"]["label"]
    out["paper_level_southern_specific_cause"] = bool(s in ("meteorology does not predict it", "meteorology predicts the opposite") and tr == "meteorology predicts the water fall")
    (OD / "result.json").write_text(json.dumps(out, indent=1, default=float))
    for b, r in out["bands"].items():
        print(b, r["label"], "O %+.2f±%.2f P %+.2f±%.2f E %+.2f±%.2f" % (r["O"]["step"], r["O"]["ci95"], r["P"]["step"], r["P"]["ci95"], r["E"]["step"], r["E"]["ci95"]),
              {k: round(v, 2) for k, v in r["contrib_P_by_ccf"].items()})
    print("paper-level:", out["paper_level_southern_specific_cause"])
    runlog.write(OD, {"inputs": ["outputs/g26/box5.nc", "outputs/g5/ccf5.nc", "outputs/g61/check.json"]}, {"stage": "run"})


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    st = sys.argv[1] if len(sys.argv) > 1 else ""
    {"check": check, "run": run}.get(st, lambda: (_ for _ in ()).throw(SystemExit("usage: g61_water_ccf_step.py check | run")))()
