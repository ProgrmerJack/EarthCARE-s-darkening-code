"""G73 (docs/analysis_plan.md, pre-registered 2026-11-24T03:42:24Z; sha256 in docs/prereg_hashes.txt): can one CERES SW gain change,
the same at every latitude, carry the mid-latitude residual (observed minus sonde-consistent CCF reconstruction) when the tropics,
where the reconstruction closes, bound that gain?

A gain change g scales all-sky and clear-sky reflected SW alike, so it moves the cloud effect C = clr - all by g * Cbar.
gamma_b = r_b / |Cbar_b| (gain drift per decade needed in band b); gamma_T,max = (|r_T| + h_T) / |Cbar_T|.
.venv/bin/python scripts/radiometry/g73_calibration_ceiling.py -> outputs/g73/result.json (+ run_log.json)
"""
import json, os, sys, warnings
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):   # one BLAS thread per pool worker, set before numpy is
    os.environ.setdefault(_v, "1")                                         # imported (G73b first run oversubscribed: FAILURES.md)

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g5_ccf_ensemble as g5  # noqa: E402
from g5_ccf_ensemble import anomalies, month_index, to5, T0, T1, TT0, TT1  # noqa: E402
from g10_sh_cloudtypes import merged  # noqa: E402
from darkening.config import OUT  # noqa: E402
from darkening.stats import zone_weights, linear_trend  # noqa: E402
from darkening import runlog  # noqa: E402

OD = OUT / "g73"
INFL = 1.5
BANDS = {"T": (-20, 20), "S": (-60, -40), "N": (40, 60), "S2040": (-40, -20), "N2040": (20, 40)}
G17F = {"S": 0.7176828389310567, "T": 0.5232815555534794, "N": 0.619046792004969}
G21R = {"S": -0.3627776827827145, "N": -0.3316875051336705}


def target():
    t5 = xr.open_dataset(g5.OD / "target5.nc").swcre_low
    f, ins = merged(lambda d: {"cre": d.clr_sw - d.all_sw}, lat=(-60.0, 60.0))
    cre_n = f["cre"] * ins.sel(time=slice(TT0, TT1)).mean("time") / ins.where(ins > 0)
    return to5(month_index(cre_n.compute())).sel(time=slice(T0, T1)).reindex(lat=t5.lat, lon=t5.lon, method="nearest", tolerance=0.01)


def annual_trend(s, times):
    """Jul-Jun year means regressed on year; t interval on n-2 df (per decade)."""
    y = pd.Series(s, index=times)
    yr = np.array([t.year if t.month >= 7 else t.year - 1 for t in times])
    a = y.groupby(yr).mean(); n = a.size
    x = a.index.values.astype(float)
    b, c = np.polyfit(x, a.values, 1)
    r = a.values - (b * x + c)
    se = np.sqrt(np.sum(r ** 2) / (n - 2) / np.sum((x - x.mean()) ** 2))
    return {"slope": float(b * 10), "ci95": float(stats.t.ppf(0.975, n - 2) * se * 10), "n_years": int(n)}


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    OD.mkdir(parents=True, exist_ok=True)
    tgt = target()
    boxes = xr.open_dataset(OUT / "g13" / "allcloud_boxes.nc")
    lat = boxes.lat.values
    assert np.allclose(tgt.lat.values, lat) and np.allclose(tgt.lon.values, boxes.lon.values)
    w = zone_weights(boxes.lat).values[:, None] * np.ones((1, boxes.lon.size))
    mem = [m for m in boxes.member.values if m.split("|")[0] in ("era5", "merra2")]
    obs_map = boxes.obs_trend.values
    rec = boxes.recon_trend.sel(member=mem).values
    _, a = anomalies(tgt)
    a = a.sel(time=slice(TT0, TT1)); times = pd.DatetimeIndex(a.time.values)
    av = a.transpose("time", "lat", "lon").values.astype(np.float64)
    tv = tgt.sel(time=slice(TT0, TT1)).transpose("time", "lat", "lon").values.astype(np.float64)
    res = {"members": len(mem), "inflation": INFL, "bands": {}, "verification": {}}

    def area(v, m):
        ok = np.isfinite(v) & m
        return float(np.sum(v[ok] * w[ok]) / w[ok].sum())

    for b, (lo, hi) in BANDS.items():
        m = ((lat > lo) & (lat < hi))[:, None] & np.ones((1, boxes.lon.size), bool)
        o = area(obs_map, m)
        rm = np.array([area(rec[k], m) for k in range(len(mem))])
        # band-mean anomaly series over boxes finite in every month
        fin = m & np.isfinite(av).all(0)
        ww = np.where(fin, w, 0.0)
        s = (np.where(np.isfinite(av), av, 0) * ww[None]).sum((1, 2)) / ww.sum()
        lt = linear_trend(s); at = annual_trend(s, times)
        h_obs = INFL * max(float(lt["ci95"]), at["ci95"])
        cbar = float((np.where(np.isfinite(tv), tv, 0) * ww[None]).sum((1, 2)).mean() / ww.sum())
        r = o - rm.mean(); h = float(np.hypot(h_obs, 2 * rm.std(ddof=1)))
        res["bands"][b] = {"obs": o, "recon_mean": float(rm.mean()), "recon_sd": float(rm.std(ddof=1)), "r": r, "h": h,
                           "obs_series_trend_linear": {"slope": float(lt["slope"]), "ci95": float(lt["ci95"])}, "obs_series_trend_annual": at,
                           "h_obs": h_obs, "Cbar": cbar, "gamma_pct_per_dec": 100 * r / abs(cbar), "gamma_lo_pct_per_dec": 100 * (r - h) / abs(cbar),
                           "gamma_hi_pct_per_dec": 100 * (r + h) / abs(cbar), "boxes_series": int(fin.sum()), "boxes_map": int(m.sum())}
    B = res["bands"]
    v1 = {k: B[k]["obs"] - G17F[k] for k in G17F}
    res["verification"]["v1_obs_vs_g17f"] = {"diff": v1, "pass": bool(all(abs(x) <= 0.005 for x in v1.values()))}
    v2 = {k: B[k]["recon_mean"] - G21R[k] for k in G21R}
    res["verification"]["v2_recon_vs_g21"] = {"diff": v2, "pass": bool(all(abs(x) <= 0.005 for x in v2.values()))}
    res["verification"]["v3_cbar_negative"] = {"values": {k: v["Cbar"] for k, v in B.items()}, "pass": bool(all(v["Cbar"] < 0 for v in B.values()))}
    ok = all(v["pass"] for v in res["verification"].values())
    print(json.dumps(res["verification"], indent=1, default=float), flush=True)
    if not ok:
        (OD / "result.json").write_text(json.dumps(res, indent=1, default=float)); print("verification failed; stopping"); return
    gTmax = (abs(B["T"]["r"]) + B["T"]["h"]) / abs(B["T"]["Cbar"])
    res["gamma_T_max_pct_per_dec"] = 100 * gTmax
    for b in B:
        B[b]["share_carried_by_gamma_T_max"] = gTmax * abs(B[b]["Cbar"]) / B[b]["r"] if B[b]["r"] != 0 else None
    lows = {b: (B[b]["r"] - B[b]["h"]) / abs(B[b]["Cbar"]) for b in ("S", "N")}
    pts = {b: B[b]["r"] / abs(B[b]["Cbar"]) for b in ("S", "N")}
    if all(v > gTmax for v in lows.values()):
        dec = "a latitude-uniform CERES gain change cannot carry the mid-latitude residuals"
    elif all(v <= gTmax for v in pts.values()):
        dec = "it could carry them"
    else:
        dec = "undetermined"
    res["decision"] = dec
    # G60 Aqua ratio step as a CERES gain step at 2016-01
    g60 = json.loads((OUT / "g60" / "result.json").read_text())["per_satellite"]
    n = len(times); c = int(np.where((times.year == 2016) & (times.month == 1))[0][0])
    wstep = 6 * c * (n - c) / n ** 3 * 120          # trend per decade of a unit step
    res["trend_weight_unit_step_2016_01_per_dec"] = wstep
    gs = {}
    for sat in ("aqua", "terra"):
        for b, key in (("S", "S4060"), ("T", "T2020"), ("N", "N4060")):
            q = g60[sat][key]["Q"]; qmax = (abs(q["step_pct"]) + q["ci95_pct"]) / 100
            art = qmax * abs(B[b]["Cbar"]) * wstep
            gs[f"{sat}_{b}"] = {"Q_step_pct": q["step_pct"], "Q_ci95_pct": q["ci95_pct"], "artefact_trend_upper": art,
                                "share_of_r": art / B[b]["r"] if abs(B[b]["r"]) > 1e-9 else None}
    res["g60_step_as_gain"] = gs
    (OD / "result.json").write_text(json.dumps(res, indent=1, default=float))
    for b, v in B.items():
        print(f"{b:6s} obs {v['obs']:+.3f} rec {v['recon_mean']:+.3f}±{v['recon_sd']:.3f} r {v['r']:+.3f}±{v['h']:.3f}  Cbar {v['Cbar']:+.1f}"
              f"  gamma {v['gamma_pct_per_dec']:+.2f} [{v['gamma_lo_pct_per_dec']:+.2f},{v['gamma_hi_pct_per_dec']:+.2f}] %/dec"
              f"  share by gTmax {v['share_carried_by_gamma_T_max']:+.2f}")
    print(f"gamma_T,max {100 * gTmax:.2f} %/dec   decision: {dec}")
    for k, v in gs.items():
        print(k, {q: round(x, 3) if isinstance(x, float) else x for q, x in v.items()})
    runlog.write(OD, {"inputs": ["data/extract/fbct42_ta_4a", "data/extract/fbct42_n20_1b", "outputs/g13/allcloud_boxes.nc", "outputs/g60/result.json"]},
                 {"inflation": INFL})


def residual_mode():
    """G73b (pre-registered 2026-11-24T03:44:17Z): h_b from each band's residual series (G21 Norm refit on the three bands)."""
    import g21_structural as g21
    prev = json.loads((OD / "result.json").read_text())
    rows = [0, 1, 2, 3] + list(range(8, 16)) + [20, 21, 22, 23]
    N = g21.Norm([(i, j) for i in rows for j in range(72)], g21.WORKERS)
    v = N.verify()
    out = {"registration": "G73b", "norm_verify_passed": bool(v["passed"]), "norm_verify": v, "bands": {}, "verification": {}}
    if not v["passed"]:
        (OD / "result_g73b.json").write_text(json.dumps(out, indent=1, default=float)); print("Norm.verify failed; stopping"); return
    la = N.lat.values; one = np.ones((la.size, 72), bool)
    masks = {"T": (np.abs(la) < 20)[:, None] & one, "S": (la < -40)[:, None] & one, "N": (la > 40)[:, None] & one}
    yh = N.Y_mean("E", N.names_w); e_box = np.where(np.isfinite(N.ya), N.ya - yh, np.nan)
    w = (N.times >= pd.Timestamp(TT0 + "-01")) & (N.times <= pd.Timestamp(TT1 + "-01"))
    for b, mk in masks.items():
        e = g21.band_series(e_box, mk & N.fitted, N.wlat)
        lag1 = g21.trend_ci(e, N.times); bs = g21.mbb_trend(e[w]); ann = annual_trend(e[w], N.times[w])
        Rm = N.R("E", N.names_w, mk); O = g21.band_area(N.obs, N.lat, mk)
        h_res = INFL * max(lag1["ci95"], ann["ci95"]); h = float(np.hypot(h_res, 2 * Rm.std(ddof=1)))
        cbar = prev["bands"][b]["Cbar"]; r = float(lag1["slope"])
        out["bands"][b] = {"r": r, "O_minus_R": float(O - Rm.mean()), "lag1": lag1, "annual": ann, "bootstrap": bs, "recon_sd": float(Rm.std(ddof=1)),
                           "h_res": h_res, "h": h, "Cbar": cbar, "gamma_pct_per_dec": 100 * r / abs(cbar),
                           "gamma_lo_pct_per_dec": 100 * (r - h) / abs(cbar), "n_boxes_fitted": int((mk & N.fitted).sum())}
    B = out["bands"]
    t21 = json.loads((OUT / "g21" / "structural.json").read_text())["T21e"]
    vv = {k: (B[k]["r"] - t21[g]["residual_trend"]["slope"], B[k]["lag1"]["ci95"] - t21[g]["residual_trend"]["ci95"]) for k, g in (("S", "40-60S"), ("N", "40-60N"))}
    out["verification"]["v_t21e"] = {"diff": vv, "pass": bool(all(abs(a) <= 0.01 and abs(c) <= 0.01 for a, c in vv.values()))}
    out["verification"]["v_rT_vs_g73"] = {"diff": B["T"]["r"] - prev["bands"]["T"]["r"], "pass": bool(abs(B["T"]["r"] - prev["bands"]["T"]["r"]) <= 0.02)}
    out["verification"]["v_r_equals_O_minus_R"] = {"max": max(abs(B[k]["r"] - B[k]["O_minus_R"]) for k in B), "pass": bool(max(abs(B[k]["r"] - B[k]["O_minus_R"]) for k in B) <= 0.02)}
    ok = all(x["pass"] for x in out["verification"].values())
    print(json.dumps(out["verification"], indent=1, default=float), flush=True)
    if ok:
        gTmax = (abs(B["T"]["r"]) + B["T"]["h"]) / abs(B["T"]["Cbar"])
        out["gamma_T_max_pct_per_dec"] = 100 * gTmax
        for b in B:
            B[b]["share_carried_by_gamma_T_max"] = gTmax * abs(B[b]["Cbar"]) / B[b]["r"]
        lows = {b: (B[b]["r"] - B[b]["h"]) / abs(B[b]["Cbar"]) for b in ("S", "N")}
        pts = {b: B[b]["r"] / abs(B[b]["Cbar"]) for b in ("S", "N")}
        out["decision"] = ("a latitude-uniform CERES gain change cannot carry the mid-latitude residuals" if all(x > gTmax for x in lows.values())
                           else "it could carry them" if all(x <= gTmax for x in pts.values()) else "undetermined")
        for b, x in B.items():
            print(f"{b} r {x['r']:+.3f} lag1 ±{x['lag1']['ci95']:.3f} annual ±{x['annual']['ci95']:.3f} boot {x['bootstrap']['boot_ci95']} h {x['h']:.3f}"
                  f" gamma {x['gamma_pct_per_dec']:+.2f} lo {x['gamma_lo_pct_per_dec']:+.2f} %/dec share {x['share_carried_by_gamma_T_max']:+.2f}")
        print(f"gamma_T,max {100 * gTmax:.2f} %/dec  decision: {out['decision']}")
    (OD / "result_g73b.json").write_text(json.dumps(out, indent=1, default=float))
    runlog.write(OD / "g73b_log", {"inputs": ["outputs/g5/ccf5.nc", "outputs/g5/target5.nc", "data/extract/fbct42_ta_4a", "data/extract/fbct42_n20_1b",
                                              "outputs/g73/result.json", "outputs/g21/structural.json"]}, {"inflation": INFL})


def tropics_split():
    """G84 (pre-registered 2026-11-24T12:13:21Z): G73b with the tropical control split into 20 S-0 and 0-20 N."""
    import g21_structural as g21
    g73b = json.loads((OD / "result_g73b.json").read_text())
    rows = [0, 1, 2, 3] + list(range(8, 16)) + [20, 21, 22, 23]
    N = g21.Norm([(i, j) for i in rows for j in range(72)], g21.WORKERS)
    v = N.verify()
    out = {"registration": "G84", "norm_verify_passed": bool(v["passed"]), "halves": {}, "verification": {}}
    la = N.lat.values; one = np.ones((la.size, 72), bool)
    masks = {"T_S": ((la > -20) & (la < 0))[:, None] & one, "T_N": ((la > 0) & (la < 20))[:, None] & one, "T": (np.abs(la) < 20)[:, None] & one}
    yh = N.Y_mean("E", N.names_w); e_box = np.where(np.isfinite(N.ya), N.ya - yh, np.nan)
    w = (N.times >= pd.Timestamp(TT0 + "-01")) & (N.times <= pd.Timestamp(TT1 + "-01"))
    tgt = N.tgt.transpose("time", "lat", "lon").values.astype(np.float64)
    for b, mk in masks.items():
        e = g21.band_series(e_box, mk & N.fitted, N.wlat)
        lag1 = g21.trend_ci(e, N.times); ann = annual_trend(e[w], N.times[w])
        Rm = N.R("E", N.names_w, mk)
        cbar = float(np.nanmean(g21.band_series(tgt, mk & N.fitted, N.wlat)[w]))
        h = float(np.hypot(INFL * max(lag1["ci95"], ann["ci95"]), 2 * Rm.std(ddof=1)))
        out["halves"][b] = {"r": float(lag1["slope"]), "h": h, "Cbar": cbar, "gamma_max_pct": 100 * (abs(lag1["slope"]) + h) / abs(cbar),
                            "weight": float((N.wlat[:, None] * (mk & N.fitted)).sum())}
    H = out["halves"]
    comb = (H["T_S"]["r"] * H["T_S"]["weight"] + H["T_N"]["r"] * H["T_N"]["weight"]) / (H["T_S"]["weight"] + H["T_N"]["weight"])
    out["verification"]["v_combination_vs_g73b"] = {"combined": comb, "g73b_rT": g73b["bands"]["T"]["r"], "pass": bool(abs(comb - g73b["bands"]["T"]["r"]) <= 0.01)}
    out["verification"]["v_norm"] = {"pass": bool(v["passed"])}
    ok = all(x["pass"] for x in out["verification"].values())
    need = {"S": g73b["bands"]["S"]["gamma_lo_pct_per_dec"], "N": None}
    need_lo = min((g73b["bands"][b]["r"] - g73b["bands"][b]["h"]) / abs(g73b["bands"][b]["Cbar"]) * 100 for b in ("S", "N"))
    if ok:
        gm = [H["T_S"]["gamma_max_pct"], H["T_N"]["gamma_max_pct"]]
        n_ok = sum(need_lo > x for x in gm)
        out["needed_lower_end_min_pct"] = need_lo
        out["decision"] = ("G73b's bound is robust to the tropical split" if n_ok == 2 else "it holds with one half only" if n_ok == 1 else "not robust")
    (OD / "result_g84.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: v for k, v in out.items() if k != "norm_verify" and k != "halves"}, indent=1, default=float))
    for b, x in H.items():
        print(b, {k: round(v, 3) for k, v in x.items()})


if __name__ == "__main__":
    tropics_split() if "--tropics-split" in sys.argv else residual_mode() if "--residual" in sys.argv else main()
