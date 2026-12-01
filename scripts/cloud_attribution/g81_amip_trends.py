"""G81 (docs/analysis_plan.md, pre-registered 2026-11-24T12:06:13Z) and G81a (12:13:21Z): 2003-2019 trends of the SW cloud effect in
observed-ocean-forced atmospheres (CESM2, NorESM2, HadGEM3, GFDL AM4; varying and fixed forcing) against EBAF, bands 40-60 S ocean (S),
20 S-20 N ocean (T), 40-60 N ocean (N); G81a adds AM4 2003-2020 and model cloud water (cllvi, clivi).
Series: outputs/g81/series (scripts/southern_shift/g66_ensembles.py fetch_nird / fetch_am4 with G66_OUT=g81, G66_Y0=2001, G66_Y1=2020);
outputs/g81a/series (fetch_nird with G66_VARS=cllvi,clivi).
.venv/bin/python scripts/cloud_attribution/g81_amip_trends.py -> outputs/g81/result.json (+ run_log.json)
"""
import json, sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g65_amip_step as g65  # noqa: E402
from darkening.config import OUT, RAW  # noqa: E402
from darkening.stats import zone_weights, linear_trend  # noqa: E402
from darkening import runlog  # noqa: E402

OD = OUT / "g81"; SER = OD / "series"; SERA = OUT / "g81a" / "series"
EBAF = RAW / "ceres_ebaf_ed4.2.1" / "CERES_EBAF_Edition4.2.1_200003-202605.nc"
P0, P1 = "2003-01", "2019-12"
INFL = 1.5
BANDS = ("S", "T", "N")
G66_ARMS = json.loads((OUT / "g66" / "result.json").read_text())["arms"]


def months(a, b):
    return [str(p) for p in pd.period_range(a, b, freq="M")]


def deseason(s):
    idx = pd.PeriodIndex(s.index, freq="M")
    s = pd.Series(s.values, index=idx)
    return s - s.groupby(s.index.month).transform("mean")


def ols_dec(s):
    x = np.array([p.year + (p.month - 0.5) / 12 for p in s.index]); y = s.values
    ok = np.isfinite(y)
    return float(np.polyfit(x[ok], y[ok], 1)[0] * 10)


def tint(v):
    v = np.asarray(v, float); n = v.size
    return {"mean": float(v.mean()), "ci95": float(stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan"), "n": int(n)}


def split_trend(C, f):
    """G72's exact split C = fbar cbar + cbar f' + fbar c' + f'c' with c = C/f, trends of A (cover) and B (per unit cover)."""
    month = np.array([int(str(p)[5:7]) for p in C.index]); c = C.values / f.values
    fb = np.empty_like(f.values); cb = np.empty_like(c)
    for m in range(1, 13):
        k = month == m; fb[k] = f.values[k].mean(); cb[k] = c[k].mean()
    A = pd.Series(cb * (f.values - fb), index=C.index); B = pd.Series(fb * (c - cb), index=C.index)
    return ols_dec(A), ols_dec(B)


def label(arm, O):
    if O <= 0:
        return "no label (O <= 0)"
    if arm["mean"] - arm["ci95"] > 0 and arm["mean"] >= 0.5 * O:
        return "reproduces the trend"
    if arm["mean"] + arm["ci95"] < 0.5 * O:
        return "does not reproduce it"
    return "undetermined"


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    OD.mkdir(parents=True, exist_ok=True)
    res = {"verification": {}, "arms": {}, "observed": {}}
    # EBAF on the G65 masks
    d = xr.open_dataset(EBAF); t = pd.DatetimeIndex(d.time.values).to_period("M")
    m = g65.masks(); w = zone_weights(xr.DataArray(g65.GRID_LAT, dims="lat")).values[:, None] * np.ones((1, 360))
    C = (d.toa_sw_clr_t_mon - d.toa_sw_all_mon).sel(lat=slice(-69.5, 69.5)).values
    F = d.cldarea_total_daynight_mon.sel(lat=slice(-69.5, 69.5)).values / 100.0
    obs = {b: pd.Series(g65.bmean(C, m[b], w), index=t) for b in BANDS}; obsf = {b: pd.Series(g65.bmean(F, m[b], w), index=t) for b in BANDS}
    for b in BANDS:
        s = obs[b][(obs[b].index >= pd.Period(P0, "M")) & (obs[b].index <= pd.Period(P1, "M"))]
        tr = linear_trend(deseason(s).values)
        A, B = split_trend(s, obsf[b][s.index])
        s20 = obs[b][(obs[b].index >= pd.Period(P0, "M")) & (obs[b].index <= pd.Period("2020-12", "M"))]
        res["observed"][b] = {"trend": float(tr["slope"]), "ci95": INFL * float(tr["ci95"]), "A_cover": A, "B_per_unit": B,
                              "trend_2003_2020": float(linear_trend(deseason(s20).values)["slope"])}
    sS = obs["S"].copy(); sS.index = sS.index.astype(str)
    st = g65.wstep(sS, g65.BEFORE, g65.AFTER)                                    # G65's own window-step function
    res["verification"]["v3_ebaf_S_step"] = {"here": st["step"], "g65": 1.0783962430693237, "pass": bool(abs(st["step"] - 1.0783962430693237) <= 0.001)}
    # members
    want = months(P0, P1); per = {}; incomplete = []
    for p in sorted(SER.glob("*.csv")):
        fam, arm, mem = p.stem.split("__")
        df = pd.read_csv(p, index_col=0)
        if not set(want) <= set(df.index):
            incomplete.append(p.stem); continue
        rec = {}
        for b in BANDS:
            Cm = (df[f"rsutcs_{b}"] - df[f"rsut_{b}"]).loc[want]; Cm.index = pd.PeriodIndex(Cm.index, freq="M")
            rec[f"trend_{b}"] = ols_dec(deseason(Cm))
            if f"clt_{b}" in df:
                fm = df[f"clt_{b}"].loc[want].astype(float); fm = fm / 100.0 if np.nanmax(fm) > 1.5 else fm; fm.index = Cm.index
                rec[f"A_{b}"], rec[f"B_{b}"] = split_trend(Cm, fm)
            # window step (v1), G66's own function and windows
            rec[f"step_{b}"] = g65.wstep(df[f"rsutcs_{b}"] - df[f"rsut_{b}"], g65.BEFORE, g65.AFTER)["step"]
        if fam == "AM4":
            w20 = months(P0, "2020-12")
            if set(w20) <= set(df.index):
                for b in BANDS:
                    Cm = (df[f"rsutcs_{b}"] - df[f"rsut_{b}"]).loc[w20]; Cm.index = pd.PeriodIndex(Cm.index, freq="M")
                    rec[f"trend2020_{b}"] = ols_dec(deseason(Cm))
        per.setdefault(f"{fam}|{arm}", []).append(rec)
    res["verification"]["v2_incomplete_members_excluded"] = {"list": incomplete, "pass": True}
    v1 = {}
    for k, rs in per.items():
        if k in G66_ARMS:
            v1[k] = float(np.mean([r["step_S"] for r in rs]) - G66_ARMS[k]["S"]["P"])
    res["verification"]["v1_window_steps_vs_g66"] = {"diff": v1, "pass": bool(all(abs(x) <= 0.01 for x in v1.values()))}
    ok = all(v["pass"] for v in res["verification"].values())
    print(json.dumps(res["verification"], indent=1, default=float), flush=True)
    if "--verify-only" in sys.argv:
        print("verify-only: no trends reported"); return
    if not ok:
        (OD / "result.json").write_text(json.dumps(res, indent=1, default=float)); print("verification failed; stopping"); return
    for k, rs in per.items():
        a = {"n": len(rs)}
        for b in BANDS:
            tr = tint([r[f"trend_{b}"] for r in rs]); a[b] = tr | {"label": label(tr, res["observed"][b]["trend"])}
            if f"A_{b}" in rs[0]:
                a[f"A_{b}"] = tint([r[f"A_{b}"] for r in rs])["mean"]; a[f"B_{b}"] = tint([r[f"B_{b}"] for r in rs])["mean"]
            if f"trend2020_{b}" in rs[0]:
                a[f"trend2020_{b}"] = tint([r[f"trend2020_{b}"] for r in rs])
        res["arms"][k] = a
    fams = ("CESM2", "NorESM2", "HadGEM3", "AM4")
    res["decision"] = {}
    for b in BANDS:
        if res["observed"][b]["trend"] <= 0:
            res["decision"][b] = "no decision (observed trend <= 0)"; continue
        nrep = sum(1 for f in fams if res["arms"].get(f"{f}|varying", {}).get(b, {}).get("label") == "reproduces the trend")
        res["decision"][b] = ("observed-ocean-forced atmospheres generally do not reproduce the trend" if nrep <= 1 else
                              "generally reproduce" if nrep >= 3 else "model-dependent") + f" ({nrep} of 4 varying arms reproduce)"
    # POST-HOC (added 2026-11-24 after registration, before any trend was seen; outside reviewer's request): global rows.
    # Models: true global cos-lat mean (the series hold no 60 S-60 N band); EBAF: gtoa global means (same footing), plus EBAF
    # 60 S-60 N (G20's domain) for reference. Calibration scale: G85b's paired CERES-minus-IAP upper end (+0.28 W m-2 dec-1, net) read as
    # a uniform SW gain drift, translated to the SW cloud effect: 0.28 * |Cbar_g| / Rbar_g.
    gC = pd.Series((d.gtoa_sw_clr_t_mon - d.gtoa_sw_all_mon).values, index=t)
    gs = gC[(gC.index >= pd.Period(P0, "M")) & (gC.index <= pd.Period(P1, "M"))]
    gt = linear_trend(deseason(gs).values)
    w6 = zone_weights(d.lat.sel(lat=slice(-60, 60))).broadcast_like(d.toa_sw_all_mon.isel(time=0).sel(lat=slice(-60, 60)))
    C6 = ((d.toa_sw_clr_t_mon - d.toa_sw_all_mon).sel(lat=slice(-60, 60)) * w6).sum(("lat", "lon")) / w6.sum()
    c6 = pd.Series(C6.values, index=t); c6 = c6[(c6.index >= pd.Period(P0, "M")) & (c6.index <= pd.Period(P1, "M"))]
    t6 = linear_trend(deseason(c6).values)
    Rg = float(d.gtoa_sw_all_mon.to_series().loc["2003":"2019"].mean())
    ph = {"observed_global": {"trend": float(gt["slope"]), "ci95": INFL * float(gt["ci95"]), "Cbar": float(gs.mean())},
          "observed_60S60N": {"trend": float(t6["slope"]), "ci95": INFL * float(t6["ci95"])},
          "calibration_scale_C": 0.28 * abs(float(gs.mean())) / Rg, "arms": {}}
    for p in sorted(SER.glob("*.csv")):
        fam, arm, mem = p.stem.split("__")
        if p.stem in incomplete:
            continue
        df = pd.read_csv(p, index_col=0)
        Cm = (df["rsutcs_global"] - df["rsut_global"]).loc[want]; Cm.index = pd.PeriodIndex(Cm.index, freq="M")
        ph["arms"].setdefault(f"{fam}|{arm}", []).append(ols_dec(deseason(Cm)))
    ph["arms"] = {k: tint(v) for k, v in ph["arms"].items()}
    res["posthoc_global"] = ph
    # G81a: model cloud water
    cw = {}
    for p in sorted(SERA.glob("*.csv")) if SERA.exists() else []:
        fam, arm, mem = p.stem.split("__"); df = pd.read_csv(p, index_col=0)
        if not set(want) <= set(df.index):
            continue
        for var in ("cllvi", "clivi"):
            for b in ("S", "N"):
                col = f"{var}_{b}"
                if col in df:
                    s = df[col].loc[want].astype(float); s.index = pd.PeriodIndex(s.index, freq="M")
                    cw.setdefault(f"{fam}|{arm}|{var}|{b}", []).append(100 * ols_dec(deseason(np.log(s.clip(lower=1e-9)))))
    res["g81a_cloud_water_pct_per_dec"] = {k: tint(v) for k, v in cw.items()}
    (OD / "result.json").write_text(json.dumps(res, indent=1, default=float))
    print("observed", {b: {k: round(v, 3) for k, v in o.items()} for b, o in res["observed"].items()})
    for k, a in res["arms"].items():
        print(f"{k:20s} n {a['n']:2d} " + "  ".join(f"{b} {a[b]['mean']:+.2f}±{a[b]['ci95']:.2f} [{a[b]['label'][:12]}]"
                                                     + (f" A {a[f'A_{b}']:+.2f} B {a[f'B_{b}']:+.2f}" if f"A_{b}" in a else "") for b in BANDS))
    print("decision", res["decision"])
    ph = res["posthoc_global"]
    print("POST-HOC global: EBAF global %+.3f ± %.3f, EBAF 60S-60N %+.3f ± %.3f, calibration scale %.3f" % (
        ph["observed_global"]["trend"], ph["observed_global"]["ci95"], ph["observed_60S60N"]["trend"], ph["observed_60S60N"]["ci95"], ph["calibration_scale_C"]))
    for k, v in ph["arms"].items():
        print(f"  {k:20s} global {v['mean']:+.3f} ± {v['ci95']:.3f} (n {v['n']})")
    for k, v in res["g81a_cloud_water_pct_per_dec"].items():
        print("G81a", k, round(v["mean"], 2), "±", round(v["ci95"], 2), "n", v["n"])
    runlog.write(OD, {"inputs": ["outputs/g81/series", "outputs/g81a/series", str(EBAF.relative_to(RAW.parent.parent))]}, {"inflation": INFL})


if __name__ == "__main__":
    main()
