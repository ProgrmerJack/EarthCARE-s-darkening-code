"""G79 (docs/analysis_plan.md, pre-registered 2026-11-24T12:05:55Z) and G79a part (a) (12:13:21Z): trends of MODIS Aqua ice-cloud optical
depth, effective radius, ice water path and ice retrieval fraction over the ice-free 40-60 S ocean against 40-60 N (and 20 S-20 N),
2003-01..2022-12, on G24's 5-degree boxes and sunlit half-year sample.
Input: data/extract/myd08_m3i (fetch_extract.py MYD08_M3I or fetch_opendap_m3.py myd08_m3i; identical values, checked 2026-11-24).
G79a part (b) (CLDPROP Aqua / SNPP ice) is not run here: those extracts were stopped to keep the local download small (2026-11-24).
.venv/bin/python scripts/southern_shift/g79_ice_clouds.py [--verify-only] -> outputs/g79/result.json (+ run_log.json)
"""
import json, sys, warnings
from pathlib import Path

import numpy as np

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g24_property_budget as g24  # noqa: E402
from g21_structural import band_series  # noqa: E402
from darkening.config import OUT  # noqa: E402
from darkening import runlog  # noqa: E402

OD = OUT / "g79"
V = {"tau": "Cloud_Optical_Thickness_Ice_Mean_Mean", "re": "Cloud_Effective_Radius_Ice_Mean_Mean", "iwp": "Cloud_Water_Path_Ice_Mean_Mean",
     "fi": "Cloud_Retrieval_Fraction_Ice_FMean"}
T0, T1, PRE1 = "2003-01", "2022-12", "2015-12"
INFL, GATE, NEED, DADLNT, SBAR = 1.5, 1.8, 0.47, 0.24, 290.0
QTY = ("x_tau", "x_re", "x_iwp", "f_i")
ROWS_T = np.arange(8, 16)                                  # 5-degree rows -17.5 .. 17.5 (20 S-20 N)
BAND2D_T = np.isin(np.arange(24), ROWS_T)[:, None] & np.ones((24, 72), bool)


def load():
    st, have = g24.load_stack("myd08_m3i", list(V.values()))
    t, r, w, f = (np.asarray(st[V[k]], np.float64) for k in ("tau", "re", "iwp", "fi"))
    ret = np.isfinite(t) & np.isfinite(r) & np.isfinite(w) & (t > 0) & (r > 0) & (w > 0)      # an ice retrieval in the 1-degree cell
    lg = {k: np.where(ret, np.log(np.where(ret, a, 1.0)), np.nan) for k, a in (("x_tau", t), ("x_re", r), ("x_iwp", w))}
    cnt = np.rint(g24.to5np(ret.astype(np.float64)) * 25.0)
    v5 = cnt >= g24.NVALID_MIN
    F = {k: np.where(v5, 100.0 * g24.to5np(a), np.nan) for k, a in lg.items()}
    fin = np.isfinite(f)
    v5f = np.rint(g24.to5np(fin.astype(np.float64)) * 25.0) >= g24.NVALID_MIN
    F["f_i"] = np.where(v5 & v5f, 100.0 * g24.to5np(np.where(fin, f, np.nan)), np.nan)      # percentage points
    F["tau_raw"] = np.where(v5, g24.to5np(np.where(ret, t, np.nan)), np.nan)
    F["re_raw"] = np.where(v5, g24.to5np(np.where(ret, r, np.nan)), np.nan)
    F["fi_raw"] = np.where(v5 & v5f, g24.to5np(np.where(fin, f, np.nan)), np.nan)
    sm = g24.tmask(T0, T1)
    c = lg["x_tau"] + lg["x_re"] - lg["x_iwp"]
    c = c[sm][np.isfinite(c[sm])]
    return F, v5, have, {"n_cells": int(c.size), "min": float(c.min()), "max": float(c.max()), "sd": float(c.std())}


def band(F, v5, key, t0, t1):
    """Sample mask, used boxes and the band series of every quantity; key in 40-60S, 40-60N, T."""
    if key == "T":
        sm = g24.tmask(t0, t1); cand = g24.cand_boxes(g24.LAND_OCEAN) & BAND2D_T; mk2 = BAND2D_T
    else:
        sm = g24.tmask(t0, t1) & np.isin(g24.MON, g24.SUN[key]); cand = g24.cand_boxes(g24.LAND_OCEAN) & g24.BAND2D[key]
        mk2 = g24.BAND2D[key]
    boxes = g24.box_set(v5, sm, cand)
    ser = {q: band_series(g24.anomaly(F[q], sm, boxes), boxes & mk2, g24.wlat5) for q in QTY}
    raw = {q: band_series(np.where(sm[:, None, None], F[q], np.nan), boxes & mk2, g24.wlat5) for q in ("tau_raw", "re_raw", "fi_raw")}
    return {"sm": sm, "boxes": int(boxes.sum()), "ser": ser, "raw": raw}


def trd(s, sm):
    t = g24.tr(np.where(sm, s, np.nan))
    return {"slope": t["slope"], "ci95": INFL * t["ci95"], "n": t["n"]}


def diff(a, b):
    return {"slope": a["slope"] - b["slope"], "ci95": float(np.hypot(a["ci95"], b["ci95"]))}


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    OD.mkdir(parents=True, exist_ok=True)
    F, v5, have, v2 = load()
    need = g24.tmask(T0, T1)
    res = {"registration": "G79 + G79a(a)", "months_present": int(have[need].sum()), "months_needed": int(need.sum()), "verification": {}}
    if have[need].sum() != need.sum():
        res["missing"] = [str(m)[:7] for m, h, n in zip(g24.MASTER, have, need) if n and not h]
        print("extract incomplete:", res["missing"]); (OD / "result.json").write_text(json.dumps(res, indent=1)); return
    P = {k: band(F, v5, k, T0, T1) for k in ("40-60S", "40-60N", "T")}
    # v1: Jan 2010, 40-60 S, raw band means of the box values
    i = int(np.where((g24.YR == 2010) & (g24.MON == 1))[0][0])
    j = {q: float(P["40-60S"]["raw"][q][i]) for q in ("tau_raw", "re_raw", "fi_raw")}
    res["verification"]["v1_jan2010_S"] = {"values": j, "registered_cells": {"tau": 12.8, "re": 33, "fi": 0.19},
                                           "pass": bool(8 <= j["tau_raw"] <= 20 and 20 <= j["re_raw"] <= 45)}
    res["verification"]["v2_identity_spread"] = v2 | {"pass": True, "note": "reported, not a stop (monthly means of daily means)"}
    sS = trd(P["40-60S"]["ser"]["x_tau"], P["40-60S"]["sm"])
    yrs = g24.YR + (g24.MON - 0.5) / 12
    inj = P["40-60S"]["ser"]["x_tau"] - 0.36 * (yrs - yrs[P["40-60S"]["sm"]].mean())
    sI = trd(inj, P["40-60S"]["sm"]); rec = sI["slope"] - sS["slope"]
    res["verification"]["v3_injection"] = {"recovered": rec, "pass": bool(abs(rec + 3.6) <= sI["ci95"])}
    ok = all(v["pass"] for v in res["verification"].values())
    print(json.dumps(res["verification"], indent=1, default=float), flush=True)
    if "--verify-only" in sys.argv:
        print("verify-only: no trends reported"); return
    if not ok:
        (OD / "result.json").write_text(json.dumps(res, indent=1, default=float)); print("verification failed; stopping"); return
    pre = {k: band(F, v5, k, T0, PRE1) for k in ("40-60S", "40-60N")}
    hp = diff(trd(pre["40-60S"]["ser"]["x_tau"], pre["40-60S"]["sm"]), trd(pre["40-60N"]["ser"]["x_tau"], pre["40-60N"]["sm"]))["ci95"]
    proj = float(hp * (13 / 20) ** 1.5)
    res["power"] = {"pre_SminusN_halfwidth": hp, "projected": proj, "gate": GATE, "pass": bool(proj <= GATE)}
    print("power", res["power"], flush=True)
    if not res["power"]["pass"]:
        (OD / "result.json").write_text(json.dumps(res, indent=1, default=float)); print("power gate failed; not run"); return
    out = {}
    for k, lab in (("40-60S", "S"), ("40-60N", "N"), ("T", "T")):
        out[lab] = {q: trd(P[k]["ser"][q], P[k]["sm"]) for q in QTY} | {"boxes": P[k]["boxes"],
                                                                          "mean_fi": float(np.nanmean(P[k]["raw"]["fi_raw"][P[k]["sm"]]))}
    out["S-N"] = {q: diff(out["S"][q], out["N"][q]) for q in QTY}
    out["S-T"] = {q: diff(out["S"][q], out["T"][q]) for q in QTY}
    res["trends"] = out
    s, d = out["S"]["x_tau"], out["S-N"]["x_tau"]
    below = lambda x: x["slope"] + x["ci95"] < 0
    notbelow = lambda x: x["slope"] - x["ci95"] <= 0 <= x["slope"] + x["ci95"] or x["slope"] - x["ci95"] > 0
    res["decision"] = ("southern ice-cloud thinning is present" if below(s) and below(d) else
                       "not present" if notbelow(s) and notbelow(d) else "undetermined")
    if s["slope"] < 0:
        res["implied_sw"] = {"W_m2_dec": out["S"]["mean_fi"] * DADLNT * SBAR * (-s["slope"] / 100), "needed": NEED,
                             "toy": "f_i * 0.24 * 290 * (-dx_tau/100)"}
    (OD / "result.json").write_text(json.dumps(res, indent=1, default=float))
    for lab in ("S", "N", "T", "S-N", "S-T"):
        print(lab.ljust(4), "  ".join(f"{q} {out[lab][q]['slope']:+.2f}±{out[lab][q]['ci95']:.2f}" for q in QTY),
              f"boxes {out[lab]['boxes']} f_i {out[lab]['mean_fi']:.3f}" if "boxes" in out[lab] else "")
    print("decision:", res["decision"], res.get("implied_sw", ""))
    runlog.write(OD, {"inputs": ["data/extract/myd08_m3i", "data/raw/oisst_icec"]}, {"inflation": INFL})


def g79b():
    """G79b (pre-registered 2026-11-24T15:07:52Z): G79 with T = 20 S-20 N as the control; gate on the 2003-2015 S - T half-width."""
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    F, v5, have, _ = load()
    assert have[g24.tmask(T0, T1)].all(), "extract incomplete"
    res = {"registration": "G79b", "verification": {"v1_v3": "as G79, passed 2026-11-24 (outputs/g79/result.json)"}}
    P = {k: band(F, v5, k, T0, T1) for k in ("40-60S", "40-60N", "T")}
    res["verification"]["v4_T_boxes"] = {"boxes": P["T"]["boxes"], "pass": bool(P["T"]["boxes"] >= 50)}
    print(json.dumps(res["verification"], indent=1, default=float), flush=True)
    if not res["verification"]["v4_T_boxes"]["pass"]:
        (OD / "result_g79b.json").write_text(json.dumps(res, indent=1, default=float)); print("verification failed; stopping"); return
    pre = {k: band(F, v5, k, T0, PRE1) for k in ("40-60S", "T")}
    hS, hT = (trd(pre[k]["ser"]["x_tau"], pre[k]["sm"])["ci95"] for k in ("40-60S", "T"))
    hp = float(np.hypot(hS, hT)); proj = float(hp * (13 / 20) ** 1.5)
    res["power"] = {"pre_hS": hS, "pre_hT": hT, "pre_SminusT_halfwidth": hp, "projected": proj, "gate": GATE, "pass": bool(proj <= GATE)}
    print("power", res["power"], flush=True)
    if "--verify-only" in sys.argv:
        print("verify-only: no trends reported"); return
    if not res["power"]["pass"]:
        (OD / "result_g79b.json").write_text(json.dumps(res, indent=1, default=float)); print("power gate failed; not run"); return
    out = {}
    for k, lab in (("40-60S", "S"), ("40-60N", "N"), ("T", "T")):
        out[lab] = {q: trd(P[k]["ser"][q], P[k]["sm"]) for q in QTY} | {"boxes": P[k]["boxes"],
                                                                          "mean_fi": float(np.nanmean(P[k]["raw"]["fi_raw"][P[k]["sm"]]))}
    out["S-T"] = {q: diff(out["S"][q], out["T"][q]) for q in QTY}
    out["S-N"] = {q: diff(out["S"][q], out["N"][q]) for q in QTY}
    res["trends"] = out
    s, d = out["S"]["x_tau"], out["S-T"]["x_tau"]
    below = lambda x: x["slope"] + x["ci95"] < 0
    notbelow = lambda x: x["slope"] - x["ci95"] <= 0 <= x["slope"] + x["ci95"] or x["slope"] - x["ci95"] > 0
    res["decision"] = ("southern ice-cloud thinning is present" if below(s) and below(d) else
                       "not present" if notbelow(s) and notbelow(d) else "undetermined")
    if s["slope"] < 0:
        res["implied_sw"] = {"W_m2_dec": out["S"]["mean_fi"] * DADLNT * SBAR * (-s["slope"] / 100), "needed": NEED}
    (OD / "result_g79b.json").write_text(json.dumps(res, indent=1, default=float))
    for lab in ("S", "T", "N", "S-T", "S-N"):
        print(lab.ljust(4), "  ".join(f"{q} {out[lab][q]['slope']:+.2f}±{out[lab][q]['ci95']:.2f}" for q in QTY),
              f"boxes {out[lab]['boxes']} f_i {out[lab]['mean_fi']:.3f}" if "boxes" in out[lab] else "")
    print("decision:", res["decision"], res.get("implied_sw", ""))
    runlog.write(OD / "g79b_log", {"inputs": ["data/extract/myd08_m3i", "data/raw/oisst_icec"]}, {"inflation": INFL})


if __name__ == "__main__":
    g79b() if "--g79b" in sys.argv else main()
