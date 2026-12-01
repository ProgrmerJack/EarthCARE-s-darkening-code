"""G32 (pre-registered in docs/analysis_plan.md, 2026-11-12T10:22:19Z): is the southern darkening a step after 2016, and is
that step the cloud response to the Southern Ocean warming of 2016, or something in the measurement chain?

Part A  G13/G21 controlling-factor ridge model (all-cloud S-bar/S-normalised FBCT SW CRE, 16 primary members, 5-degree boxes
        centred 42.5-57.5 S and N) trained Jan 2003-Dec 2015, predicting Jan 2016-Jun 2024 from the observed predictors.
Part B  CERES SSF overcast low liquid ocean footprints (class 1): a = ln F - ln L, geometry x calendar-month fixed effects,
        trends of ln F, ln L, a, and the step of a (Mar 2016-Feb 2019 minus Mar 2013-Feb 2016).

Stages (`python scripts/southern_shift/g32_step.py verify 1 | verify 2 | a | b [--workers N]`):
  verify 1  whole-record (training to Dec 2022) 16-member fit reproduces the committed G21 T21a O and R_withEIS mean to 0.01
            (both bands). No split fit is run.
  verify 2  Part B: footprint count, optical-depth tercile check (decides the bins), sign of T_F against G31, identity
            T_F = T_L + T_a to 1e-6. T_L and T_a are not stored or printed here.
  a, b      refuse to start unless the stored verification item of their part passed.
Code reused: g21_structural.prepare / run_fits / band_series (G5 ridge, g17.coef_box, g18.skill_box), g13 area / recon,
p1e_ssf_test.load / TAU_EDGES / SEED / NB, darkening.febootstrap.FEStats.
Output: outputs/g32/step.json, run_log.json
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, sys, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_d) for _d in sorted((ROOT / "scripts").iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g5_ccf_ensemble as g5
import g21_structural as g21
from g5_ccf_ensemble import CCFS
from g13_global_allcloud import area, recon
import g17_referee as g17
from p1e_ssf_test import load as ssf_load, TAU_EDGES, SEED, NB
from darkening.febootstrap import FEStats, T0
from darkening.config import OUT
from darkening.stats import zone_weights
from darkening import runlog

warnings.filterwarnings("ignore", category=RuntimeWarning)
OD = OUT / "g32"
DEST = OD / "step.json"
WORKERS = g21.WORKERS
TOL_A = 0.01
TOL_ID = 1e-6
MIN_FP = 50000
TERCILE_TOL = 0.005
TERCILE_MIN_CELL = 100
SPLIT_TR1 = "2015-12"
WHOLE_TR1 = g5.TR1                                   # 2022-12, the committed G13/G21 training end
BANDS_A = ("40-60S", "40-60N")
WINDOWS = {"onset_2017_2019": (2017, 2019), "later_2020_2023": (2020, 2023)}
LAST_MONTH = "2024-06-01"
BANDS_B = {"40-60S": (-60.0, -40.0), "40-60N": (40.0, 60.0), "control_20S-20N": (-20.0, 20.0)}
SATS = {"aqua": ("ssf_aqua", 2003, 2022), "terra": ("ssf_terra", 2003, 2019)}
STEP0, STEP1, STEP2 = pd.Timestamp("2013-03-01"), pd.Timestamp("2016-03-01"), pd.Timestamp("2019-03-01")
G31_JSON = OUT / "g31" / "dcc_absolute.json"


def jdump(o):
    return json.loads(json.dumps(o, default=float))


def load_json():
    return json.loads(DEST.read_text()) if DEST.exists() else {}


def save_json(d):
    OD.mkdir(parents=True, exist_ok=True)
    DEST.write_text(json.dumps(d, indent=1, default=float))


def require(item):
    v = load_json().get("verification", {})
    if not v.get(f"item{item}", {}).get("passed"):
        raise SystemExit(f"stored verification item {item} has not passed: run `verify {item}` first")


# ================================================================================================== Part A
def fit_members(tr1):
    """Set the G5 training end, build the 16-member design on the all-cloud target, fit the band boxes."""
    g5.TR1 = tr1                                      # g5.anomalies reads this module global at call time
    ccf, t5, tgt, mem = g17.base_inputs()
    lat = t5.lat
    g, Xfull, Xt, ya, obs = g21.prepare(tgt, ccf, mem)
    rows = [0, 1, 2, 3, 20, 21, 22, 23]
    boxes = [(i, j) for i in rows for j in range(72)]
    t0 = time.time()
    fits = g21.run_fits(g, boxes, True, WORKERS)
    print(f"fits (training end {tr1}): {len(fits)} of {len(boxes)} boxes x {len(mem)} members in {time.time() - t0:.0f} s", flush=True)
    return {"ccf": ccf, "tgt": tgt, "mem": mem, "lat": lat, "g": g, "Xfull": Xfull, "Xt": Xt, "ya": ya, "obs": obs, "fits": fits}


def masks(lat):
    return g21.band_masks(lat)


def verify_item1():
    F = fit_members(WHOLE_TR1)
    lat, mem = F["lat"], F["mem"]
    shape = F["ya"].shape
    C, Y, _ = g21.postprocess(F["fits"], list(mem), F["Xfull"], F["Xt"], shape)
    ref = json.loads((OUT / "g21" / "structural.json").read_text())["T21a"]
    ref_b = None
    import xarray as xr
    d = xr.open_dataset(OUT / "g13" / "allcloud_boxes.nc")
    fitted = np.zeros(shape[1:], bool)
    for i, j, _, _ in F["fits"]:
        fitted[i, j] = True
    diffs = [float(np.nanmax(np.abs(recon(C[m])[fitted & np.isfinite(d.recon_trend.sel(member=m).values)] -
                                    d.recon_trend.sel(member=m).values[fitted & np.isfinite(d.recon_trend.sel(member=m).values)]))) for m in mem]
    out = {"tolerance": TOL_A, "bands": {}, "box_level_max_abs_diff_vs_g13_allcloud_boxes": float(np.nanmax(diffs))}
    ok = True
    for b, mk in masks(lat).items():
        O = area(F["obs"], lat, mk)
        R = float(np.mean([area(recon(C[m]), lat, mk) for m in mem]))
        r = {"O": float(O), "O_g21": ref[b]["O"], "diff_O": float(O - ref[b]["O"]),
             "R_withEIS_mean": R, "R_withEIS_mean_g21": ref[b]["R_withEIS"]["mean"], "diff_R": float(R - ref[b]["R_withEIS"]["mean"]),
             "n_boxes_fitted": int((mk & fitted).sum())}
        r["pass"] = bool(abs(r["diff_O"]) <= TOL_A and abs(r["diff_R"]) <= TOL_A)
        ok &= r["pass"]
        out["bands"][b] = r
        print(f"VERIFY 1 {b}: O {O:+.4f} (G21 {ref[b]['O']:+.4f}) | R_withEIS mean {R:+.4f} (G21 {ref[b]['R_withEIS']['mean']:+.4f}) | "
              f"{'PASS' if r['pass'] else 'FAIL'}", flush=True)
    out["passed"] = bool(ok)
    print(f"VERIFY 1 {'PASS' if ok else 'FAIL'} (tolerance {TOL_A}); box-level max |diff| vs g13 boxes {out['box_level_max_abs_diff_vs_g13_allcloud_boxes']:.2e}", flush=True)
    return out


def per_ccf_series(F, mk, wlat):
    """Member x month band-mean series of the prediction (total, SST, EIS, rest) from the fitted coefficients times the
    full-record standardised predictor anomalies (NaN anomalies -> 0, as in the fit)."""
    mem = F["mem"]; Xfull = F["Xfull"]; nt, nlat, nlon = F["ya"].shape
    fitted = np.zeros((nlat, nlon), bool)
    for i, j, _, _ in F["fits"]:
        fitted[i, j] = True
    names = list(mem)
    Yc = {m: {c: np.full((nt, nlat, nlon), np.nan) for c in ("SST", "EIS", "rest", "total")} for m in names}
    for i, j, coefs, _ in F["fits"]:
        for m in names:
            b, idx = coefs[m]
            cols = np.nan_to_num(np.column_stack([Xfull[k][:, r, q] for k, r, q in idx]))
            ci = np.array([k.split("_")[0] for k, _, _ in idx])
            parts = {c: cols[:, ci == c] @ b[ci == c] for c in set(ci)}
            tot = cols @ b
            Yc[m]["total"][:, i, j] = tot
            Yc[m]["SST"][:, i, j] = parts.get("SST", 0.0)
            Yc[m]["EIS"][:, i, j] = parts.get("EIS", 0.0)
            Yc[m]["rest"][:, i, j] = tot - parts.get("SST", 0.0) - parts.get("EIS", 0.0)
    mm = mk & fitted
    ser = {c: np.array([g21.band_series(Yc[m][c], mm, wlat) for m in names]) for c in ("SST", "EIS", "rest", "total")}
    obs = g21.band_series(F["ya"], mm, wlat)
    return obs, ser, mm


def window_stats(yearly, years, base_years, win):
    """Window mean minus base mean for yearly values, with the year-to-year standard error of each mean."""
    sel = np.isin(years, np.arange(win[0], win[1] + 1)); base = np.isin(years, base_years)
    w, bs = yearly[sel], yearly[base]
    d = float(w.mean() - bs.mean())
    se = float(np.sqrt(w.std(ddof=1) ** 2 / w.size + bs.std(ddof=1) ** 2 / bs.size))
    return d, se, int(w.size), int(bs.size)


def stage_a():
    require(1)
    F = fit_members(SPLIT_TR1)
    lat, mem = F["lat"], F["mem"]; names = list(mem)
    wlat = zone_weights(lat).values
    times = pd.DatetimeIndex(F["tgt"].time.values)
    keep = times <= pd.Timestamp(LAST_MONTH)
    tk = times[keep]
    base = tk <= pd.Timestamp("2015-12-01")
    years = np.arange(2003, 2025)
    yidx = tk.year.values
    base_years = np.arange(2003, 2016)
    res = {"training": "Jan 2003-Dec 2015", "prediction": "Jan 2016-Jun 2024", "n_members": len(names), "members": names,
           "n_months": int(keep.sum()), "bands": {}}
    # out-of-fold skill (G18 aggregation) in the training period
    sk = {(i, j): s for i, j, _, s in F["fits"]}
    fitted = np.zeros(F["ya"].shape[1:], bool)
    for i, j, _, _ in F["fits"]:
        fitted[i, j] = True
    for b, mk in masks(lat).items():
        obs, ser, mm = per_ccf_series(F, mk, wlat)
        obs = obs[keep] - obs[keep][base].mean()
        ser = {c: v[:, keep] - v[:, keep][:, base].mean(1, keepdims=True) for c, v in ser.items()}
        ann = lambda s: np.array([np.nanmean(s[yidx == y]) for y in years])
        yo = ann(obs); yp = {c: np.array([ann(s) for s in ser[c]]) for c in ser}            # [member, year]
        # skill
        V2 = np.full(fitted.shape, np.nan); V1 = np.full(fitted.shape, np.nan)
        for (i, j), s in sk.items():
            V2[i, j] = np.mean([s[m][0] for m in names]); V1[i, j] = np.mean([s[m][1] for m in names])
        skill = {"cv_r2_training": float(area(V2, lat, mk)), "lowfreq_r_training": float(area(V1, lat, mk))}
        r = {"n_boxes_fitted": int(mm.sum()), "years": years.tolist(),
             "yearly": {"observed": yo.tolist(), "pred_median": np.median(yp["total"], 0).tolist(),
                        "pred_min": yp["total"].min(0).tolist(), "pred_max": yp["total"].max(0).tolist(),
                        "SST_median": np.median(yp["SST"], 0).tolist(), "EIS_median": np.median(yp["EIS"], 0).tolist(),
                        "rest_median": np.median(yp["rest"], 0).tolist()},
             "skill_training": skill, "windows": {}}
        for wn, win in WINDOWS.items():
            d_o, se_o, kw, kb = window_stats(yo, years, base_years, win)
            lo, hi = d_o - 1.96 * se_o, d_o + 1.96 * se_o
            dp = np.array([window_stats(yp["total"][k], years, base_years, win)[0] for k in range(len(names))])
            dterm = {c: np.array([window_stats(yp[c][k], years, base_years, win)[0] for k in range(len(names))]) for c in ("SST", "EIS", "rest")}
            ratio = dp / d_o if d_o != 0 else np.full(dp.size, np.nan)
            w = {"n_years_window": kw, "n_years_base": kb, "delta_obs": d_o, "delta_obs_se": se_o, "delta_obs_ci95": [lo, hi],
                 "delta_pred_median": float(np.median(dp)), "delta_pred_min": float(dp.min()), "delta_pred_max": float(dp.max()),
                 "ratio_median": float(np.median(ratio)), "ratio_min": float(ratio.min()), "ratio_max": float(ratio.max()),
                 "terms_median": {c: float(np.median(v)) for c, v in dterm.items()},
                 "delta_pred_members": dict(zip(names, map(float, dp)))}
            if not lo > 0:
                w["verdict"] = "no verdict: delta_obs not positive with its interval"
            elif w["ratio_median"] >= 0.5 and w["ratio_min"] > 0.25:
                w["verdict"] = "reproduces"
            elif w["ratio_median"] < 0.25:
                w["verdict"] = "does not"
            else:
                w["verdict"] = "partly"
            r["windows"][wn] = w
        m24 = yidx == 2024                                                       # Jan-Jun 2024, reported only
        r["half_year_2024"] = {"delta_obs": float(obs[m24].mean()), "delta_pred_median": float(np.median([s[m24].mean() for s in ser["total"]])),
                               "delta_pred_min": float(min(s[m24].mean() for s in ser["total"])), "delta_pred_max": float(max(s[m24].mean() for s in ser["total"])),
                               "n_months": int(m24.sum())}
        r["approach_wrong"] = {"lowfreq_r_below_0.3": bool(skill["lowfreq_r_training"] < 0.3)}
        res["bands"][b] = r
        for wn, w in r["windows"].items():
            print(f"A {b} {wn}: dObs {w['delta_obs']:+.3f} [{w['delta_obs_ci95'][0]:+.3f},{w['delta_obs_ci95'][1]:+.3f}] dPred med {w['delta_pred_median']:+.3f} "
                  f"[{w['delta_pred_min']:+.3f},{w['delta_pred_max']:+.3f}] ratio med {w['ratio_median']:+.2f} [{w['ratio_min']:+.2f},{w['ratio_max']:+.2f}] -> {w['verdict']}", flush=True)
        print(f"A {b} skill (training, out of fold): CV R2 {skill['cv_r2_training']:.3f}, 12-month running-mean r {skill['lowfreq_r_training']:.3f}", flush=True)
    d = load_json(); d["A"] = jdump(res); save_json(d)


# ================================================================================================== Part B
def load_sat(sat):
    name, y0, y1 = SATS[sat]
    df, nfiles = ssf_load(name, cols=["time", "sw_rad", "sw_flux", "insol", "sza", "vza", "raa", "lat", "tau", "cls"])
    df = df[(df.cls == 1) & (df.sw_rad > 0) & (df.sw_flux > 0) & (df.insol > 0) & (df.tau > 0) & np.isfinite(df.tau)]
    df = df[(df.dt.dt.year >= y0) & (df.dt.dt.year <= y1)].copy()
    df["lnL"] = np.log(df.sw_rad.astype(np.float64)); df["lnF"] = np.log(df.sw_flux.astype(np.float64)); df["a"] = df.lnF - df.lnL
    df["geo"] = ((df.sza // 10).astype(np.int64) * 10000 + (df.vza // 10).astype(np.int64) * 100 + (df.raa // 30).astype(np.int64))
    df["month"] = df.dt.dt.month
    df["tbin"] = np.digitize(df.tau, TAU_EDGES)
    return df[["day", "year", "lat", "tau", "lnL", "lnF", "a", "geo", "month", "tbin"]], nfiles


def tercile_check(d, y0):
    """Within-geometry-bin spread of mean a across optical-depth terciles in the first three years."""
    e = d[d.day.dt.year < y0 + 3]
    q = np.quantile(e.tau, [1 / 3, 2 / 3])
    e = e.assign(terc=np.digitize(e.tau, q))
    c = e.groupby(["geo", "terc"]).a.agg(["count", "mean", "std"]).reset_index()
    rng_, wts, ses = [], [], []
    for geo, h in c.groupby("geo"):
        if len(h) == 3 and (h["count"] >= TERCILE_MIN_CELL).all():
            rng_.append(h["mean"].max() - h["mean"].min()); wts.append(h["count"].sum())
            ses.append(np.sqrt((h["std"] ** 2 / h["count"]).sum() * 2 / 3))        # rough SE of a range of three means
    if not rng_:
        return {"n_bins": 0, "flag": False, "note": "no bin has all three terciles populated"}
    rng_, wts = np.array(rng_), np.array(wts, float)
    return {"n_bins": len(rng_), "weighted_mean_range": float(np.average(rng_, weights=wts)), "max_range": float(rng_.max()),
            "median_range": float(np.median(rng_)), "weighted_mean_se_of_range": float(np.average(ses, weights=wts)),
            "tercile_edges_tau": q.tolist(), "n_footprints_first3y": int(len(e)), "flag": bool(np.average(rng_, weights=wts) > TERCILE_TOL)}


def make_bins(d, with_tau):
    b = d.geo * 100 + d.month
    return b * 10 + d.tbin if with_tau else b


def bin_days(d, with_tau):
    d = d.assign(bin=make_bins(d, with_tau).values)
    g = d.groupby(["bin", "day"]).agg(lnL=("lnL", "mean"), lnF=("lnF", "mean"), a=("a", "mean"), year=("year", "mean"), n=("a", "size")).reset_index()
    g["yr"] = g.year.astype(int)
    return g


def yearly_a(g):
    """Count-weighted yearly mean of a minus its bin mean (anomalies within bins), % ."""
    w = g.n.values.astype(float)
    bm = (g.a * g.n).groupby(g.bin).transform("sum") / g.n.groupby(g.bin).transform("sum")
    an = (g.a - bm) * g.n
    out = an.groupby(g.yr).sum() / g.n.groupby(g.yr).sum()
    return {int(k): float(100 * v) for k, v in out.items()}


def fit_trends(g, M, years):
    """Slopes per year (ln units) of lnF, lnL, a with shared year multiplicities; returns point and bootstrap arrays."""
    out = {}
    for v in ("lnF", "lnL", "a"):
        st = FEStats(g, v, years=years)
        out[v] = (st.slope(), np.array([st.slope(m) for m in M]))
    return out


def step_fit(g, years_seed_only=True):
    gs = g[(g.day >= STEP0) & (g.day < STEP2)].copy()
    gs["year"] = T0 + (gs.day >= STEP1).astype(float)                 # FEStats regresses on year - T0: the window indicator
    yrs = np.array(sorted(gs.yr.unique()))
    st = FEStats(gs, "a", years=yrs)
    M = st.multiplicities(np.random.default_rng(SEED), NB)
    return 100 * st.slope(), 100 * np.array([st.slope(m) for m in M]), int(gs.n.sum())


def summ(pt, bt, scale):
    """Point value and 95 % percentile interval; draws without a defined slope (a step draw whose resampled years hold only
    one of the two windows gives 0/0) are dropped and counted (fix after the first b run printed NaN step intervals)."""
    b = scale * np.asarray(bt); ok = np.isfinite(b)
    return {"pct": float(scale * pt), "ci95": [float(np.percentile(b[ok], 2.5)), float(np.percentile(b[ok], 97.5))], "n_draws_dropped": int((~ok).sum())}


def analyse(d, with_tau, years):
    g = bin_days(d, with_tau)
    M = FEStats(g, "a", years=years).multiplicities(np.random.default_rng(SEED), NB)
    tr = fit_trends(g, M, years)
    return g, tr


def verify_item2():
    ref = json.loads(G31_JSON.read_text())["periods"]["2003-2022"]["low"]["trends"]["ceres_albedo"]["pct_per_decade"]
    out = {"g31_low_ceres_albedo_trend_2003_2022_pct_dec": ref, "cells": {}, "failures": []}
    for sat, (name, y0, y1) in SATS.items():
        d, nfiles = load_sat(sat)
        for b, (lo, hi) in BANDS_B.items():
            db = d[(d.lat >= lo) & (d.lat < hi)]
            c = {"n_footprints": int(len(db)), "n_files": nfiles, "tercile": tercile_check(db, y0)}
            c["with_tau_bins"] = bool(c["tercile"]["flag"])
            years = np.array(sorted(db.day.dt.year.unique()))
            g = bin_days(db, c["with_tau_bins"])
            M = FEStats(g, "a", years=years).multiplicities(np.random.default_rng(SEED), NB)
            tr = fit_trends(g, M, years)
            ident = max(abs(tr["lnF"][0] - tr["lnL"][0] - tr["a"][0]), float(np.max(np.abs(tr["lnF"][1] - tr["lnL"][1] - tr["a"][1]))))
            c["identity_max_abs_diff_ln_per_year"] = float(ident)
            c["identity_pass"] = bool(ident <= TOL_ID)
            c["T_F_sign"] = int(np.sign(tr["lnF"][0]))
            out["cells"][f"{sat}|{b}"] = c
            print(f"VERIFY 2 {sat} {b}: footprints {c['n_footprints']}, tercile weighted mean range {c['tercile'].get('weighted_mean_range', float('nan')):.4f} "
                  f"(flag {c['tercile']['flag']}), identity diff {ident:.2e}, sign(T_F) {c['T_F_sign']:+d}", flush=True)
        del d
    s = out["cells"]["aqua|40-60S"]
    out["sign_check"] = {"aqua_40-60S_sign_T_F": s["T_F_sign"], "g31_sign": int(np.sign(ref)), "pass": bool(s["T_F_sign"] == np.sign(ref))}
    out["footprints_check"] = {"aqua_40-60S": s["n_footprints"], "min": MIN_FP, "pass": bool(s["n_footprints"] >= MIN_FP)}
    out["identity_pass_all"] = bool(all(c["identity_pass"] for c in out["cells"].values()))
    out["passed"] = bool(out["sign_check"]["pass"] and out["identity_pass_all"] and out["footprints_check"]["pass"])
    print(f"VERIFY 2 sign check: Aqua 40-60S sign(T_F) {out['sign_check']['aqua_40-60S_sign_T_F']:+d} vs G31 low-class ceres_albedo "
          f"2003-2022 {ref:+.3f} %/dec -> {'PASS' if out['sign_check']['pass'] else 'FAIL'}; identity (all cells) "
          f"{'PASS' if out['identity_pass_all'] else 'FAIL'}; footprints {'PASS' if out['footprints_check']['pass'] else 'FAIL'}", flush=True)
    print(f"VERIFY 2 {'PASS' if out['passed'] else 'FAIL'}", flush=True)
    return out


def sign_ok(x):
    return int(np.sign(x))


def stage_b():
    require(2)
    v2 = load_json()["verification"]["item2"]
    res = {"bands": {}, "note": "T in % per decade; step in %; yearly_a in % (anomalies within bins); primary bins per the tercile check"}
    for sat, (name, y0, y1) in SATS.items():
        d, nfiles = load_sat(sat)
        for b, (lo, hi) in BANDS_B.items():
            db = d[(d.lat >= lo) & (d.lat < hi)]
            years = np.array(sorted(db.day.dt.year.unique()))
            primary_tau = v2["cells"][f"{sat}|{b}"]["with_tau_bins"]
            cell = {"n_footprints": int(len(db)), "tercile_check": v2["cells"][f"{sat}|{b}"]["tercile"], "primary_bins": "geometry x month x tau bin" if primary_tau else "geometry x month", "variants": {}}
            for with_tau in (False, True):
                g, tr = analyse(db, with_tau, years)
                TF, TL, Ta = (summ(*tr[k], 1000) for k in ("lnF", "lnL", "a"))
                st_pt, st_bt, n_step = step_fit(g)
                step = summ(st_pt, st_bt, 1)
                TF_, Ta_ = TF["pct"], Ta["pct"]
                carries = bool(sign_ok(Ta_) == sign_ok(TF_) and (Ta["ci95"][0] > 0 or Ta["ci95"][1] < 0) and abs(Ta_) >= 0.2 * abs(TF_))
                stepflag = bool(abs(step["pct"]) > 0.2 and (step["ci95"][0] > 0 or step["ci95"][1] < 0))
                verdict = ("conversion carries part of the trend AND a step at the change of cloud input" if carries and stepflag else
                           "the conversion carries part of the trend" if carries else
                           "a step at the change of cloud input" if stepflag else "the change is in the radiance")
                cell["variants"]["geometry+tau" if with_tau else "geometry"] = {
                    "n_bin_days": int(len(g)), "n_bins": int(g.bin.nunique()), "T_F": TF, "T_L": TL, "T_a": Ta,
                    "T_a_over_T_F": float(Ta_ / TF_) if TF_ != 0 else None, "step_a": step, "n_footprints_step_windows": n_step,
                    "carries_part_of_trend": carries, "step_flag": stepflag, "verdict": verdict, "yearly_a_pct": yearly_a(g),
                    "identity_max_abs_diff_ln_per_year": float(max(abs(tr["lnF"][0] - tr["lnL"][0] - tr["a"][0]), np.max(np.abs(tr["lnF"][1] - tr["lnL"][1] - tr["a"][1]))))}
            cell["primary"] = cell["variants"]["geometry+tau" if primary_tau else "geometry"]
            res["bands"][f"{sat}|{b}"] = cell
            p = cell["primary"]
            print(f"B {sat} {b} [{cell['primary_bins']}] n={cell['n_footprints']}: T_F {p['T_F']['pct']:+.3f} {p['T_F']['ci95']} T_L {p['T_L']['pct']:+.3f} "
                  f"T_a {p['T_a']['pct']:+.3f} {p['T_a']['ci95']} step {p['step_a']['pct']:+.3f} {p['step_a']['ci95']} -> {p['verdict']}", flush=True)
        del d
    dd = load_json(); dd["B"] = jdump(res); save_json(dd)


def main():
    t0 = time.time()
    args = [a for a in sys.argv[1:] if a in ("verify", "a", "b", "1", "2")]
    if not args:
        raise SystemExit("usage: g32_step.py verify 1 | verify 2 | a | b [--workers N]")
    stage = args[0]
    d = load_json()
    if stage == "verify":
        items = [int(x) for x in args[1:]] or [1, 2]
        v = d.get("verification", {})
        for it in items:
            v[f"item{it}"] = jdump({1: verify_item1, 2: verify_item2}[it]())
            d["verification"] = v; save_json(d)
    elif stage == "a":
        stage_a()
    elif stage == "b":
        stage_b()
    d = load_json(); d.setdefault("meta", {})["prereg"] = "docs/analysis_plan.md G32, 2026-11-12T10:22:19Z"
    d["meta"].update({"workers": WORKERS, "seed": SEED, "n_boot": NB, f"wall_seconds_{stage}_{'_'.join(args[1:])}": time.time() - t0})
    save_json(d)
    runlog.write(OD / "log", {"inputs": ["outputs/g5/ccf5.nc", "outputs/g5/target5.nc", "outputs/g21/structural.json", "outputs/g13/allcloud_boxes.nc",
                                          "outputs/g31/dcc_absolute.json", "data/extract/ssf_aqua", "data/extract/ssf_terra", "data/extract/fbct42_ta_4a", "data/extract/fbct42_n20_1b"]},
                {"stage": args, "workers": WORKERS})


if __name__ == "__main__":
    main()
