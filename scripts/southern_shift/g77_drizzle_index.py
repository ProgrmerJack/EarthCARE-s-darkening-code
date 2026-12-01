"""G77 (docs/analysis_plan.md, pre-registered 2026-11-24T11:41:25Z; sha256 in docs/prereg_hashes.txt): a southern-specific rise of the
drizzle-and-heterogeneity index g = ln(r_e,2.1 / r_e,3.7) of liquid clouds, beyond sub-pixel heterogeneity chi = 10^<log10 tau> / <tau>?

Aqua MYD08_M3 (2003-2022) and CLDPROP Aqua / SNPP (2012-03..2022-12); ice-free ocean 1-degree cells; bands 40-60 S, 40-60 N, 20 S-20 N.
.venv/bin/python scripts/southern_shift/g77_drizzle_index.py -> outputs/g77/result.json (+ run_log.json)
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
from darkening.config import OUT, RAW, ROOT  # noqa: E402
from darkening.grids import land_fraction_1deg  # noqa: E402
from darkening.stats import linear_trend  # noqa: E402
from darkening import runlog  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
OD = OUT / "g77"
EX = ROOT / "data" / "extract"
INFL, GATE = 1.5, 0.5
BANDS = {"S": (-60, -40), "N": (40, 60), "T": (-20, 20)}
R21, R37 = "Cloud_Effective_Radius_Liquid_Mean_Mean", "Cloud_Effective_Radius_37_Liquid_Mean_Mean"
TAU, LTAU = "Cloud_Optical_Thickness_Liquid_Mean_Mean", "Cloud_Optical_Thickness_Liquid_Log_Mean_Mean"


def stack(src, t0, t1, names):
    times, out = [], {n: [] for n in names}
    for f in sorted((EX / src).glob(f"{src}_*.nc")):
        y, m = int(f.stem[-6:-2]), int(f.stem[-2:])
        t = pd.Timestamp(y, m, 1)
        if not (pd.Timestamp(t0) <= t <= pd.Timestamp(t1)):
            continue
        with xr.open_dataset(f) as d:
            for n in names:
                out[n].append(d[n].isel(time=0).values.astype(np.float64) if "time" in d[n].dims else d[n].values.astype(np.float64))
        times.append(t)
    return pd.DatetimeIndex(times), {n: np.array(v) for n, v in out.items()}


def masks():
    lat = np.arange(-89.5, 90, 1.0); lon = np.arange(0.5, 360, 1.0)
    lf = land_fraction_1deg().reindex(lat=lat, lon=lon, method="nearest", tolerance=1e-6).values
    ice = xr.open_dataset(RAW / "oisst_icec" / "icec.mon.mean.nc").icec.sel(time=slice("2003-01", "2022-12"))
    imax = ice.max("time").coarsen(lat=4, lon=4, boundary="trim").max().fillna(0)
    imax = imax.assign_coords(lat=np.round(imax.lat.values, 1), lon=np.round(imax.lon.values, 1))
    icefree = imax.interp(lat=lat, lon=lon, method="nearest").values <= 0.15
    oc = (lf < 0.5) & np.nan_to_num(icefree, nan=0).astype(bool)
    return lat, lon, {b: ((lat >= lo) & (lat <= hi))[:, None] & oc for b, (lo, hi) in BANDS.items()}


def bmean(x, m, lat):
    """cos-lat weighted band mean over cells finite in every month (x: time, lat, lon)."""
    allfin = m & np.isfinite(x).all(0)
    w = np.where(allfin, np.cos(np.deg2rad(lat))[:, None], 0.0)
    return (np.where(allfin[None], x, 0) * w[None]).sum((1, 2)) / w.sum(), int(allfin.sum())


def deseason(s, times):
    s = pd.Series(s, index=times)
    return s - s.groupby(s.index.month).transform("mean")


def ann_trend(s):
    a = s.groupby(s.index.year).agg(["mean", "count"]); a = a[a["count"] >= 10]["mean"]
    x = a.index.values.astype(float); y = a.values; n = len(x)
    b, c = np.polyfit(x, y, 1); r = y - (b * x + c)
    se = np.sqrt(np.sum(r ** 2) / (n - 2) / np.sum((x - x.mean()) ** 2))
    return {"slope": float(b * 10), "ci95": float(INFL * stats.t.ppf(0.975, n - 2) * se * 10), "n_years": int(n)}


def main():
    OD.mkdir(parents=True, exist_ok=True)
    lat, lon, M = masks()
    res = {"verification": {}, "cells": {}}
    tA, A = stack("myd08_m3x", "2003-01-01", "2022-12-01", [R21, R37, TAU, LTAU])
    ser = {}
    for b, m in M.items():
        r21, n1 = bmean(A[R21], m, lat); r37, _ = bmean(A[R37], m, lat)
        tau, _ = bmean(A[TAU], m, lat); lt, _ = bmean(A[LTAU], m, lat)
        chi = 10 ** lt / tau
        ser[b] = {"g": 100 * np.log(r21 / r37), "chi": chi, "lr21": 100 * np.log(r21), "lr37": 100 * np.log(r37)}
        res["cells"][f"aqua_{b}"] = n1
    # v1: G24 window Jul 2003-Jun 2019 with linear_trend (G24 values: r21 +0.86 S, +2.49 N; r37 +0.18 S, +1.77 N)
    w = (tA >= "2003-07-01") & (tA <= "2019-06-01")
    ref = {"S": (0.86, 0.18), "N": (2.49, 1.77)}
    v1 = {}
    for b in ("S", "N"):
        a21 = float(linear_trend(deseason(ser[b]["lr21"], tA).values[w])["slope"]); a37 = float(linear_trend(deseason(ser[b]["lr37"], tA).values[w])["slope"])
        v1[b] = {"r21": a21, "r37": a37, "diff21": a21 - ref[b][0], "diff37": a37 - ref[b][1]}
    v1max = max(abs(v[k]) for v in v1.values() for k in ("diff21", "diff37"))
    res["verification"]["v1_g24"] = {"values": v1, "max_abs_diff": v1max, "within_0.1": bool(v1max <= 0.1), "pass": bool(v1max <= 0.3)}
    res["verification"]["v2_chi_range"] = {"pass": bool(all(((ser[b]["chi"] > 0) & (ser[b]["chi"] <= 1)).all() for b in ser))}
    dSN = deseason(ser["S"]["g"] - ser["N"]["g"], tA)
    lin = abs(ann_trend(dSN)["slope"] - (ann_trend(deseason(ser["S"]["g"], tA))["slope"] - ann_trend(deseason(ser["N"]["g"], tA))["slope"]))
    res["verification"]["v3_linearity"] = {"abs": lin, "pass": bool(lin <= 1e-9)}
    ok = all(v["pass"] for v in res["verification"].values())
    print(json.dumps(res["verification"], indent=1, default=float), flush=True)
    if not ok:
        (OD / "result.json").write_text(json.dumps(res, indent=1, default=float)); print("verification failed; stopping"); return
    pre = dSN[dSN.index.year <= 2015]
    hp = ann_trend(pre)["ci95"] * (12 / 19) ** 1.5
    res["power"] = {"pre_halfwidth": ann_trend(pre)["ci95"], "projected": hp, "gate": GATE, "pass": bool(hp <= GATE)}
    print("power", res["power"], flush=True)
    if not res["power"]["pass"]:
        (OD / "result.json").write_text(json.dumps(res, indent=1, default=float)); print("power gate failed; not run"); return
    # trends
    out = {}
    def partial(g, chi):
        ga, ca = deseason(g, tA), deseason(chi, tA)
        b = np.polyfit(ca.values, ga.values, 1)[0]
        return ga - b * ca, float(b)
    for b in BANDS:
        gr, beta = partial(ser[b]["g"], ser[b]["chi"])
        out[b] = {k: ann_trend(deseason(ser[b][k], tA)) for k in ("g", "lr21", "lr37")} | \
                 {"chi_pct": ann_trend(deseason(100 * ser[b]["chi"], tA)), "g_partial_chi": ann_trend(gr), "beta_g_on_chi": beta}
    gS, _ = partial(ser["S"]["g"], ser["S"]["chi"]); gN, _ = partial(ser["N"]["g"], ser["N"]["chi"])
    out["S-N"] = {"g": ann_trend(dSN), "g_partial_chi": ann_trend(gS - gN)}
    # CLDPROP 2012-03..2022-12
    cp = {}
    for src in ("cldprop_aqua", "cldprop_snpp"):
        tC, C = stack(src, "2012-03-01", "2022-12-01", [R21, R37])
        gg = {}
        for b in ("S", "N"):
            r21, n1 = bmean(C[R21], M[b], lat); r37, _ = bmean(C[R37], M[b], lat)
            gg[b] = 100 * np.log(r21 / r37); res["cells"][f"{src}_{b}"] = n1
        cp[src] = {"S": ann_trend(deseason(gg["S"], tC)), "N": ann_trend(deseason(gg["N"], tC)), "S-N": ann_trend(deseason(gg["S"] - gg["N"], tC)),
                   "months": int(len(tC))}
    out["cldprop"] = cp
    # Pacific minus rest (descriptive)
    P = M["S"] & ((lon >= 150) & (lon < 210))[None, :]; Rr = M["S"] & ~((lon >= 150) & (lon < 210))[None, :]
    gp = 100 * np.log(bmean(A[R21], P, lat)[0] / bmean(A[R37], P, lat)[0]); grr = 100 * np.log(bmean(A[R21], Rr, lat)[0] / bmean(A[R37], Rr, lat)[0])
    out["pacific_minus_rest_g"] = ann_trend(deseason(gp - grr, tA))
    res["trends"] = out
    c1 = out["S-N"]["g"]["slope"] - out["S-N"]["g"]["ci95"] > 0
    c2 = out["S-N"]["g_partial_chi"]["slope"] - out["S-N"]["g_partial_chi"]["ci95"] > 0
    c3 = cp["cldprop_aqua"]["S-N"]["slope"] > 0 and cp["cldprop_snpp"]["S-N"]["slope"] > 0
    contains0 = (out["S-N"]["g"]["slope"] - out["S-N"]["g"]["ci95"] <= 0) and (out["S-N"]["g"]["slope"] + out["S-N"]["g"]["ci95"] >= 0)
    res["decision"] = ("a southern-specific drizzle signature is present" if (c1 and c2 and c3) else
                       "not southern-specific" if contains0 else "undetermined")
    (OD / "result.json").write_text(json.dumps(res, indent=1, default=float))
    for k, v in out.items():
        if k == "cldprop":
            for s_, x in v.items():
                print(s_, {q: (round(x[q]["slope"], 2), round(x[q]["ci95"], 2)) for q in ("S", "N", "S-N")})
        elif k == "pacific_minus_rest_g":
            print(k, round(v["slope"], 2), round(v["ci95"], 2))
        else:
            print(k, {q: (round(x["slope"], 2), round(x["ci95"], 2)) for q, x in v.items() if isinstance(x, dict)})
    print("decision:", res["decision"])
    runlog.write(OD, {"inputs": ["data/extract/myd08_m3x", "data/extract/cldprop_aqua", "data/extract/cldprop_snpp", "data/raw/oisst_icec"]}, {"inflation": INFL})


# ------------------------------------------------------------------------------------------------ G77b: G24 construction and sample
def g24_mode():
    import g24_property_budget as g24
    OD.mkdir(parents=True, exist_ok=True)
    res = {"registration": "G77b", "verification": {}}
    def band_parts(src, t0, t1, band, with_chi=False):
        Fs, Fr = g24.get_feat(src, "std"), g24.get_feat(src, "re37")
        sm = g24.tmask(t0, t1) & np.isin(g24.MON, g24.SUN[band])
        cand = g24.cand_boxes(g24.LAND_OCEAN) & g24.BAND2D[band]
        valid = Fs["valid5"] & Fr["valid5"]
        boxes = g24.box_set(valid, sm, cand)
        both = valid & np.isfinite(Fs["xr"]) & np.isfinite(Fr["xr"])
        x21 = np.where(both, Fs["xr"], np.nan); x37 = np.where(both, Fr["xr"], np.nan)
        out = {"boxes": int(boxes.sum()), "x21": g24.bseries(g24.anomaly(x21, sm, boxes), boxes, band),
               "x37": g24.bseries(g24.anomaly(x37, sm, boxes), boxes, band),
               "g": g24.bseries(g24.anomaly(x21 - x37, sm, boxes), boxes, band), "sm": sm}
        if with_chi:
            lchi = np.where(both, Fs["logtau"] - Fs["xtau"], np.nan)
            out["lchi_raw_max"] = float(np.nanmax(lchi[sm]))
            out["lchi"] = g24.bseries(g24.anomaly(lchi, sm, boxes), boxes, band)
        return out
    T = lambda s, sm: g24.tr(np.where(sm, s, np.nan), 100.0)
    # v1
    ref = {"S": (0.86, 0.18), "N": (2.49, 1.77)}; v1 = {}
    for b, band in (("S", "40-60S"), ("N", "40-60N")):
        P = band_parts("myd08", "2003-07", "2019-06", band)
        a21, a37 = T(P["x21"], P["sm"])["slope"], T(P["x37"], P["sm"])["slope"]
        v1[b] = {"x21": a21, "x37": a37, "boxes": P["boxes"], "d21": a21 - ref[b][0], "d37": a37 - ref[b][1],
                 "g_minus_diff": T(P["g"], P["sm"])["slope"] - (a21 - a37)}
    res["verification"]["v1_g24_sunlit"] = {"values": v1, "pass": bool(all(abs(v[k]) <= 0.05 for v in v1.values() for k in ("d21", "d37")))}
    res["verification"]["v3_g_linearity"] = {"pass": bool(all(abs(v["g_minus_diff"]) <= 1e-9 for v in v1.values()))}
    PS = band_parts("myd08", "2003-07", "2022-06", "40-60S", True); PN = band_parts("myd08", "2003-07", "2022-06", "40-60N", True)
    res["verification"]["v2_lnchi_le_0"] = {"max": max(PS["lchi_raw_max"], PN["lchi_raw_max"]), "pass": bool(max(PS["lchi_raw_max"], PN["lchi_raw_max"]) <= 1e-12)}
    ok = all(v["pass"] for v in res["verification"].values())
    print(json.dumps(res["verification"], indent=1, default=float), flush=True)
    if not ok:
        (OD / "result_g77b.json").write_text(json.dumps(res, indent=1, default=float)); print("verification failed; stopping"); return
    # power gate
    pre = {b: band_parts("myd08", "2003-07", "2015-12", band) for b, band in (("S", "40-60S"), ("N", "40-60N"))}
    hS = INFL * T(pre["S"]["g"], pre["S"]["sm"])["ci95"]; hN = INFL * T(pre["N"]["g"], pre["N"]["sm"])["ci95"]
    proj = float(np.hypot(hS, hN) * (12.5 / 19) ** 1.5)
    res["power"] = {"pre_hS": hS, "pre_hN": hN, "projected": proj, "gate": GATE, "pass": bool(proj <= GATE)}
    print("power", res["power"], flush=True)
    if not res["power"]["pass"]:
        (OD / "result_g77b.json").write_text(json.dumps(res, indent=1, default=float)); print("power gate failed; not run"); return
    def trd(s, sm):
        t = T(s, sm); return {"slope": t["slope"], "ci95": INFL * t["ci95"]}
    def partial(P):
        g, c = np.where(P["sm"], P["g"], np.nan), np.where(P["sm"], P["lchi"], np.nan)
        ok_ = np.isfinite(g) & np.isfinite(c)
        b = np.polyfit(c[ok_], g[ok_], 1)[0]
        return g - b * c, float(b)
    out = {}
    for b, P in (("S", PS), ("N", PN)):
        gr, beta = partial(P)
        out[b] = {"boxes": P["boxes"], "x21": trd(P["x21"], P["sm"]), "x37": trd(P["x37"], P["sm"]), "g": trd(P["g"], P["sm"]),
                  "lnchi": trd(P["lchi"], P["sm"]), "g_partial_chi": trd(gr, P["sm"]), "beta_g_on_lnchi": beta}
    def diff(k):
        a, c = out["S"][k], out["N"][k]
        return {"slope": a["slope"] - c["slope"], "ci95": float(np.hypot(a["ci95"], c["ci95"]))}
    out["S-N"] = {"g": diff("g"), "g_partial_chi": diff("g_partial_chi")}
    cp = {}
    for src in ("aqua", "snpp"):
        q = {b: band_parts(src, "2012-03", "2022-06", band) for b, band in (("S", "40-60S"), ("N", "40-60N"))}
        gs, gn = trd(q["S"]["g"], q["S"]["sm"]), trd(q["N"]["g"], q["N"]["sm"])
        cp[src] = {"S": gs, "N": gn, "S-N": {"slope": gs["slope"] - gn["slope"], "ci95": float(np.hypot(gs["ci95"], gn["ci95"]))}}
    out["cldprop"] = cp
    res["trends"] = out
    d1, d2 = out["S-N"]["g"], out["S-N"]["g_partial_chi"]
    c1, c2 = d1["slope"] - d1["ci95"] > 0, d2["slope"] - d2["ci95"] > 0
    c3 = cp["aqua"]["S-N"]["slope"] > 0 and cp["snpp"]["S-N"]["slope"] > 0
    contains0 = d1["slope"] - d1["ci95"] <= 0 <= d1["slope"] + d1["ci95"]
    res["decision"] = ("a southern-specific drizzle signature is present" if (c1 and c2 and c3) else
                       "not southern-specific" if contains0 else "undetermined")
    (OD / "result_g77b.json").write_text(json.dumps(res, indent=1, default=float))
    for k in ("S", "N"):
        print(k, {q: (round(x["slope"], 2), round(x["ci95"], 2)) for q, x in out[k].items() if isinstance(x, dict)}, "boxes", out[k]["boxes"])
    print("S-N", {q: (round(x["slope"], 2), round(x["ci95"], 2)) for q, x in out["S-N"].items()})
    for s_, x in cp.items():
        print(s_, {q: (round(v["slope"], 2), round(v["ci95"], 2)) for q, v in x.items()})
    print("decision:", res["decision"])
    runlog.write(OD / "g77b_log", {"inputs": ["data/extract/myd08_m3", "data/extract/myd08_m3x", "data/extract/cldprop_aqua", "data/extract/cldprop_snpp"]}, {"inflation": INFL})


if __name__ == "__main__":
    g24_mode() if "--g24" in sys.argv else main()
