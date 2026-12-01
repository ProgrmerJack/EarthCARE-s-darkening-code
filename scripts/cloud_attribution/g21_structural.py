"""G21: does the mid-latitude sign failure depend on the stability term, on land, on season, or on the definition of the
cloud signal? (pre-registered in docs/analysis_plan.md, 2026-11-10 08:48 UTC; text sha256 in outputs/logs/prereg_hashes.txt)

Set-up exactly G13/G17 (all-cloud S-bar/S-normalised FBCT SW CRE, 5-degree boxes, 16 primary members, training
Jan 2003-Dec 2022, 5 x 5 neighbourhood, 5 contiguous folds, CV alpha, trends Jul 2003-Jun 2024). Bands: boxes centred
42.5-57.5 S and 42.5-57.5 N, equal-area (zone_weights) weights. Only the 288 + 288 band boxes are fitted (each box's
fit is independent of every other box, so this is identical to the full-grid fit for those boxes).

Code reused, not copied: g17_referee.base_inputs / coef_box (CV-alpha ridge coefficients of one member for one box, the
G5 design), g18_cv_skill.skill_box (out-of-fold CV R^2 and 12-month-running-mean r), g13 area / recon, g19 band_mean,
p1a_t4_masking.kramer, stats.linear_trend / deseasonalize / zone_weights, grids.land_fraction_1deg.

Parts (rerun individually; results are merged into outputs/g21/structural.json):
  a  T21a  refit without EIS (8 members) -> verdict on R_noEIS; contributions by factor; CV R^2, running-mean r
  b  T21b  Delta r (12-month running-mean r, with minus without EIS); epoch differences (descriptive)
  c  T21c  land / ocean split
  d  T21d  sunlit half-year, raw target
  e  T21e  confidence interval of the residual itself (lag-1 CI and moving-block bootstrap)
  f  T21f  Kramer kernel cloud term vs FBCT and EBAF CRE band trends (descriptive)
  The with-EIS verification (committed G13/G17/G18 values) is part of the fit stage of a, b, c, e and (raw target) d.

Usage: python scripts/cloud_attribution/g21_structural.py [a b c d e f] [--workers N] [--smoke]
  --smoke: 8 boxes only, box-level comparison with outputs/g13/allcloud_boxes.nc, writes outputs/g21/smoke.json
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats as sps

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g5_ccf_ensemble as g5
from g5_ccf_ensemble import anomalies, box_trend, month_index, to5, CCFS, T0, T1, TT0, TT1
from g13_global_allcloud import area, recon, members
import g17_referee as g17
import g18_cv_skill as g18
from g10_sh_cloudtypes import merged
from g19_clearsky_split import band_mean
from darkening.config import RAW, OUT
from darkening.grids import land_fraction_1deg
from darkening.stats import zone_weights, linear_trend, deseasonalize
from darkening import runlog

OD = OUT / "g21"
SEED = 20261110
NBLOCK, NRES = 24, 2000
WORKERS = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 2
SMOKE = "--smoke" in sys.argv
BAND_NAMES = ("40-60S", "40-60N")
SUN_MONTHS = {"40-60S": (10, 11, 12, 1, 2, 3), "40-60N": (4, 5, 6, 7, 8, 9)}
TOL_VERIF, TOL_E = 0.005, 0.02


# ------------------------------------------------------------------------------------------------ set-up and fits
def band_masks(lat):
    la = lat.values
    return {"40-60S": np.broadcast_to((la < -40)[:, None], (la.size, 72)), "40-60N": np.broadcast_to((la > 40)[:, None], (la.size, 72))}


def prepare(tgt, ccf, mem):
    """Standardised design arrays exactly as g17.part_a (anomalies of g5, training-sd standardisation)."""
    keys = sorted(set(sum(mem.values(), [])))
    y_dt, y_a = anomalies(tgt)
    Xd, Xfull, Xt, sd = {}, {}, {}, {}
    for k in keys:
        d, a = anomalies(ccf[k]); s = d.std("time"); s = s.where(s > 0)
        Xd[k] = (d / s).sel(time=y_dt.time).transpose("time", "lat", "lon").values.astype(np.float64)
        Xfull[k] = (a / s).sel(time=tgt.time).transpose("time", "lat", "lon").values.astype(np.float64)
        Xt[k] = box_trend(a / s).transpose("lat", "lon").values
        sd[k] = s.transpose("lat", "lon").values
    yv = y_dt.transpose("time", "lat", "lon").values.astype(np.float64)
    ya = y_a.sel(time=tgt.time).transpose("time", "lat", "lon").values.astype(np.float64)
    obs = box_trend(y_a).transpose("lat", "lon").values
    return {"y": yv, "Xd": Xd, "sd": sd, "members": mem}, Xfull, Xt, ya, obs


def _init(g):
    g17._init(g); g18._init(g)


def _task(args):
    """One box, every member in _G: CV-alpha ridge coefficients (g17.coef_box) and, optionally, CV skill (g18.skill_box)."""
    (i, j), do_skill = args
    coefs = {}
    for m in g17._G["members"]:
        r = g17.coef_box((i, j, m))
        if r is None:
            return (i, j, None, None)
        coefs[m] = (r[3], r[4])                                   # coefficients b, design index [(key, row, col)]
    sk = g18.skill_box((i, j))[2] if do_skill else None
    return (i, j, coefs, sk)


def run_fits(g, boxes, do_skill, workers):
    with Pool(workers, initializer=_init, initargs=(g,)) as pool:
        out = [r for r in pool.imap_unordered(_task, [(b, do_skill) for b in boxes], chunksize=2)]
    out.sort(key=lambda r: (r[0], r[1]))                          # pool results arrive unordered: fixed (i, j) order
    return [r for r in out if r[2] is not None]


def col_slopes(cols, t):
    """OLS slope of every column of cols[nt, p] on t, NaN-skipping (decade units are applied by the caller)."""
    ok = np.isfinite(cols); n = ok.sum(0)
    tm = (ok * t[:, None]).sum(0) / n; xm = np.where(ok, cols, 0).sum(0) / n
    dt = (t[:, None] - tm) * ok
    return (np.where(ok, cols - xm, 0) * dt).sum(0) / (dt ** 2).sum(0)


def postprocess(fits, names, Xfull, Xt, shape, sun_rows=None, tdec=None):
    """C[m][lat, lon, ccf] trend contributions at the CV alpha (as g13.fit_boxes), Y[m][t, lat, lon] = sum beta X(t)
    (NaN anomalies -> 0, as in the fit), S[m][lat, lon] = sum beta * (OLS trend of each predictor in sun_rows)."""
    nt, nlat, nlon = shape
    C = {m: np.full((nlat, nlon, len(CCFS)), np.nan) for m in names}
    Y = {m: np.full(shape, np.nan) for m in names}
    S = {m: np.full((nlat, nlon), np.nan) for m in names} if sun_rows is not None else None
    for i, j, coefs, _ in fits:
        for m in names:
            b, idx = coefs[m]
            cols = np.column_stack([Xfull[k][:, r, q] for k, r, q in idx])
            ci = np.array([CCFS.index(k.split("_")[0]) for k, _, _ in idx])
            C[m][i, j] = np.bincount(ci, weights=b * np.array([Xt[k][r, q] for k, r, q in idx]), minlength=len(CCFS))
            Y[m][:, i, j] = np.nan_to_num(cols) @ b
            if S is not None:
                S[m][i, j] = float(np.sum(b * col_slopes(cols[sun_rows], tdec[sun_rows]))) * 10.0
    return C, Y, S


def band_series(arr, mask, wlat):
    """Equal-area band-mean series of arr[t, lat, lon] over mask (NaN-aware per month)."""
    w = wlat[None, :, None] * mask[None]
    ok = np.isfinite(arr) & (w > 0)
    den = (w * ok).sum((1, 2))
    return np.where(den > 0, (np.where(ok, arr, 0) * w).sum((1, 2)) / np.where(den > 0, den, 1), np.nan)


def trend_ci(s, times):
    """Repo trend (OLS slope per decade, lag-1-adjusted 95 % CI half-width) of s over the Jul 2003-Jun 2024 window."""
    w = (times >= pd.Timestamp(TT0 + "-01")) & (times <= pd.Timestamp(TT1 + "-01"))
    t = linear_trend(s[w])
    return {"slope": float(t["slope"]), "ci95": float(t["ci95"]), "n": int(t["n"]), "r1": float(t["r1"]), "n_eff": float(t["n_eff"])}


def mbb_trend(e, nblock=NBLOCK, nres=NRES, seed=SEED):
    """Moving-block bootstrap (overlapping blocks of nblock months) of the detrended residuals of an OLS line fit;
    bootstrap series = fitted line + resampled residuals, slope per decade refitted; 95 % percentile interval."""
    e = np.asarray(e, float); n = e.size; t = np.arange(n, dtype=float); tc = t - t.mean()
    slope = (e - e.mean()) @ tc / (tc @ tc)
    line = e.mean() + slope * tc
    resid = e - line
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / nblock))
    starts = rng.integers(0, n - nblock + 1, size=(nres, nb))
    idx = (starts[:, :, None] + np.arange(nblock)[None, None, :]).reshape(nres, -1)[:, :n]
    rb = resid[idx]
    null = (rb - rb.mean(1, keepdims=True)) @ tc / (tc @ tc) * 120.0
    boot = slope * 120.0 + null                                   # slope of line + resampled residuals
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"slope": float(slope * 120.0), "boot_ci95": [float(lo), float(hi)], "boot_se": float(boot.std(ddof=1)),
            "null_p_abs": float(np.mean(np.abs(null) >= abs(slope * 120.0))), "n": int(n), "block": nblock, "n_resamples": nres, "seed": seed}


def rule3(O, ci, Rs):
    """T21c / T21d rule. O, ci: observed trend and CI half-width; Rs: member values of R."""
    mx, mean = float(np.max(Rs)), float(np.mean(Rs))
    if O - ci > 0 and mx < 0.25 * O:
        return "holds"
    if O - ci <= 0 or mean >= 0.5 * O:
        return "does not hold"
    return "intermediate"


def rule_a(O, Rs):
    if not O > 0:
        return "undefined: O not positive"
    if float(np.max(Rs)) < 0.25 * O:
        return "failure independent of EIS"
    if float(np.mean(Rs)) >= 0.5 * O:
        return "failure produced by EIS"
    return "intermediate"


def rule_b(dr):
    return "EIS carries low-frequency skill" if dr >= 0.05 else "no low-frequency EIS skill" if dr <= 0.02 else "weak"


def stat3(v):
    v = np.asarray(v, float)
    return {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max()), "n_members": int(v.size)}


def band_area(v, lat, mask):
    return area(v, lat, mask)


# ----------------------------------------------------------------------------------------------- normalised-target fits
class Norm:
    """With-EIS (16) and no-EIS (8) fits on the G13 normalised all-cloud target, plus verification against the commits."""

    def __init__(self, boxes, workers):
        t0 = time.time()
        self.ccf, self.t5, self.tgt, mem16 = g17.base_inputs()
        self.lat = self.t5.lat; self.wlat = zone_weights(self.lat).values
        self.times = pd.DatetimeIndex(self.tgt.time.values)
        self.masks = band_masks(self.lat)
        self.mem16 = mem16
        noeis = {}
        for m, srcs in mem16.items():
            a, o = m.split("|")[1:]
            ks = [k for k in srcs if not k.startswith("EIS_")]
            assert noeis.setdefault(f"{a}|{o}", ks) == ks
        self.names_w = list(mem16); self.names_n = list(noeis)
        mem = {**{f"E|{m}": v for m, v in mem16.items()}, **{f"N|{m}": v for m, v in noeis.items()}}
        g, Xfull, Xt, self.ya, self.obs = prepare(self.tgt, self.ccf, mem)
        self.fits = run_fits(g, boxes, True, workers)
        shape = self.ya.shape
        self.C, self.Y, _ = postprocess(self.fits, list(mem), Xfull, Xt, shape)
        self.fitted = np.zeros(shape[1:], bool)
        for i, j, _, _ in self.fits:
            self.fitted[i, j] = True
        self.sk = {(i, j): s for i, j, _, s in self.fits}
        print(f"normalised-target fits: {len(self.fits)} boxes x {len(mem)} members in {time.time() - t0:.0f} s", flush=True)

    def R(self, prefix, names, mask):
        return np.array([band_area(recon(self.C[f"{prefix}|{m}"]), self.lat, mask) for m in names])

    def skill(self, prefix, names, mask, which):
        """Band mean of the member-mean per-box skill (g18 aggregation); which 0 = CV R^2, 1 = running-mean r."""
        V = np.full(self.fitted.shape, np.nan)
        for (i, j), s in self.sk.items():
            V[i, j] = np.mean([s[f"{prefix}|{m}"][which] for m in names])
        return band_area(V, self.lat, mask)

    def verify(self):
        v = {"tolerance": TOL_VERIF, "bands": {}}
        pg = json.loads((OUT / "g17" / "part_g.json").read_text()); pf = json.loads((OUT / "g17" / "part_f.json").read_text())
        g18j = json.loads((OUT / "g18" / "cv_skill.json").read_text())
        ok_all = True
        for b in BAND_NAMES:
            mk = self.masks[b]
            O = band_area(self.obs, self.lat, mk)
            R = self.R("E", self.names_w, mk).mean()
            ys = band_series(self.Y_mean("E", self.names_w), mk & self.fitted, self.wlat)
            yh_tr = trend_ci(ys, self.times)["slope"]
            r = {"R_total_reproduced": float(R), "R_total_committed_g17_part_g": pg[b]["total"], "diff_R": float(R - pg[b]["total"]),
                 "O_reproduced": float(O), "O_committed_g17_part_f": pf["observed"][b], "diff_O": float(O - pf["observed"][b]),
                 "trend_of_member_mean_band_mean_yhat": float(yh_tr), "diff_yhat_trend_vs_R": float(yh_tr - R),
                 "cv_r2_reproduced": float(self.skill("E", self.names_w, mk, 0)), "cv_r2_committed_g18": g18j["bands"][b]["cv_r2"],
                 "lowfreq_r_reproduced": float(self.skill("E", self.names_w, mk, 1)), "lowfreq_r_committed_g18": g18j["bands"][b]["lowfreq_r"],
                 "n_boxes_fitted": int((mk & self.fitted).sum())}
            r["pass_R"] = bool(abs(r["diff_R"]) <= TOL_VERIF); r["pass_O"] = bool(abs(r["diff_O"]) <= TOL_VERIF)
            r["pass_yhat_equivalence"] = bool(abs(r["diff_yhat_trend_vs_R"]) <= TOL_VERIF)
            ok_all &= r["pass_R"] and r["pass_O"] and r["pass_yhat_equivalence"]
            v["bands"][b] = r
        d = xr.open_dataset(OUT / "g13" / "allcloud_boxes.nc")
        diffs = []
        for m in self.names_w:
            ref = d.recon_trend.sel(member=m).values; mine = recon(self.C[f"E|{m}"])
            f = self.fitted & np.isfinite(ref)
            diffs.append(np.max(np.abs(mine[f] - ref[f])) if f.any() else np.nan)
        v["box_level_max_abs_diff_vs_g13_allcloud_boxes"] = float(np.nanmax(diffs))
        v["box_level_fitted_but_not_finite_in_g13"] = int((self.fitted & ~np.isfinite(d.recon_trend.sel(member=self.names_w[0]).values)).sum())
        v["passed"] = bool(ok_all)
        return v

    def Y_mean(self, prefix, names):
        return np.mean([self.Y[f"{prefix}|{m}"] for m in names], 0)


def part_a(N):
    out = {}
    for b in BAND_NAMES:
        mk = N.masks[b]; O = band_area(N.obs, N.lat, mk)
        Rn = N.R("N", N.names_n, mk); Rw = N.R("E", N.names_w, mk)
        byf = lambda pre, names: {c: float(np.mean([band_area(N.C[f"{pre}|{m}"][:, :, k], N.lat, mk) for m in names])) for k, c in enumerate(CCFS)}
        fn = byf("N", N.names_n); fn.pop("EIS")
        out[b] = {"O": float(O), "R_noEIS_members": dict(zip(N.names_n, map(float, Rn))), "R_noEIS": stat3(Rn),
                  "R_withEIS": stat3(Rw), "contributions_noEIS_by_factor": fn, "contributions_withEIS_by_factor": byf("E", N.names_w),
                  "noEIS_total_check": float(sum(fn.values())),
                  "cv_r2_noEIS": N.skill("N", N.names_n, mk, 0), "lowfreq_r_noEIS": N.skill("N", N.names_n, mk, 1),
                  "cv_r2_withEIS": N.skill("E", N.names_w, mk, 0), "lowfreq_r_withEIS": N.skill("E", N.names_w, mk, 1),
                  "frac_max": float(Rn.max() / O), "frac_mean": float(Rn.mean() / O), "verdict": rule_a(O, Rn)}
    return out


def epoch_diff(s, times):
    late = (times >= pd.Timestamp("2014-07-01")) & (times <= pd.Timestamp("2024-06-01"))
    early = (times >= pd.Timestamp("2003-07-01")) & (times <= pd.Timestamp("2014-06-01"))
    return float(np.nanmean(s[late]) - np.nanmean(s[early])), int(late.sum()), int(early.sum())


def part_b(N):
    out = {}
    for b in BAND_NAMES:
        mk = N.masks[b]; fm = mk & N.fitted
        rw, rn = N.skill("E", N.names_w, mk, 1), N.skill("N", N.names_n, mk, 1)
        pairs = {}
        # per-pair with-EIS band r: mean over the two EIS-source members, then band mean (same as G18 aggregation)
        for m in N.names_n:
            a, o = m.split("|")
            ws = [f"{e}|{a}|{o}" for e in ("era5", "merra2")]
            V1 = np.full(N.fitted.shape, np.nan); V0 = np.full(N.fitted.shape, np.nan)
            for (i, j), s in N.sk.items():
                V1[i, j] = np.mean([s[f"E|{w}"][1] for w in ws]); V0[i, j] = s[f"N|{m}"][1]
            pairs[m] = {"with": band_area(V1, N.lat, mk), "without": band_area(V0, N.lat, mk)}
        ys = band_series(N.ya, fm, N.wlat)
        yw = band_series(N.Y_mean("E", N.names_w), fm, N.wlat); yn = band_series(N.Y_mean("N", N.names_n), fm, N.wlat)
        et, nl, ne = epoch_diff(ys, N.times); ew, _, _ = epoch_diff(yw, N.times); en, _, _ = epoch_diff(yn, N.times)
        dr = rw - rn
        out[b] = {"lowfreq_r_with": float(rw), "lowfreq_r_without": float(rn), "delta_r": float(dr), "verdict": rule_b(dr),
                  "delta_r_pairs": {m: float(p["with"] - p["without"]) for m, p in pairs.items()}, "pairs": pairs,
                  "cv_r2_with": N.skill("E", N.names_w, mk, 0), "cv_r2_without": N.skill("N", N.names_n, mk, 0),
                  "epoch_diff_descriptive": {"definition": "mean Jul 2014-Jun 2024 minus mean Jul 2003-Jun 2014",
                                             "n_months_late": nl, "n_months_early": ne, "target": et,
                                             "model_with_EIS_full_record": ew, "model_without_EIS_full_record": en,
                                             "target_minus_with": et - ew, "target_minus_without": et - en}}
    return out


def part_c(N):
    lf = land_fraction_1deg().sel(lat=slice(-60, 60)).coarsen(lat=5, lon=5, boundary="trim").mean()
    lf5 = lf.reindex(lat=N.lat, lon=N.t5.lon, method="nearest", tolerance=0.01).values
    assert np.isfinite(lf5).all()
    classes = {"ocean": lf5 < 0.1, "land": lf5 > 0.5}
    out = {"land_fraction_definition": "ERA5 lsm (0.25 deg) -> 1 deg (grids.land_fraction_1deg) -> 5 x 5 mean; ocean < 0.1, land > 0.5"}
    for b in BAND_NAMES:
        out[b] = {"n_boxes_band": int(N.masks[b].sum()), "n_mixed_excluded": int((N.masks[b] & ~classes["ocean"] & ~classes["land"]).sum())}
        for cn, cm in classes.items():
            mk = N.masks[b] & cm; fm = mk & N.fitted
            r = {"n_boxes": int(mk.sum()), "n_boxes_fitted": int(fm.sum())}
            if fm.sum() < 20:
                r["verdict"] = "not evaluated (< 20 boxes)"
                out[b][cn] = r; continue
            ser = band_series(N.ya, fm, N.wlat)
            O = trend_ci(ser, N.times); Rs = N.R("E", N.names_w, mk)
            r |= {"O": O, "O_mean_of_box_trends": band_area(N.obs, N.lat, mk), "R": stat3(Rs), "frac_max": float(Rs.max() / O["slope"]),
                  "frac_mean": float(Rs.mean() / O["slope"]), "verdict": rule3(O["slope"], O["ci95"], Rs)}
            out[b][cn] = r
    return out


def part_e(N):
    out = {"check_tolerance": TOL_E}
    for b in BAND_NAMES:
        mk = N.masks[b]; fm = mk & N.fitted
        ys = N.ya.copy(); yh = N.Y_mean("E", N.names_w)
        e_box = np.where(np.isfinite(ys), ys - yh, np.nan)
        e = band_series(e_box, fm, N.wlat)
        w = (N.times >= pd.Timestamp(TT0 + "-01")) & (N.times <= pd.Timestamp(TT1 + "-01"))
        lag1 = trend_ci(e, N.times); bs = mbb_trend(e[w])
        O = band_area(N.obs, N.lat, mk); R = float(N.R("E", N.names_w, mk).mean())
        sig = bool(abs(lag1["slope"]) > lag1["ci95"] and (bs["boot_ci95"][0] > 0 or bs["boot_ci95"][1] < 0))
        out[b] = {"residual_trend": lag1, "bootstrap": bs, "O": float(O), "R_member_mean": R, "O_minus_R": float(O - R),
                  "check_diff_trend_e_vs_O_minus_R": float(lag1["slope"] - (O - R)),
                  "check_pass": bool(abs(lag1["slope"] - (O - R)) <= TOL_E),
                  "verdict": "residual trend significant" if sig else "not significant"}
    return out


# ------------------------------------------------------------------------------------------------------ T21d (raw)
def part_d(boxes, workers, smoke):
    t0 = time.time()
    ccf = xr.open_dataset(g5.OD / "ccf5.nc"); t5 = xr.open_dataset(g5.OD / "target5.nc").swcre_low
    f, _ = merged(lambda d: {"cre": d.clr_sw - d.all_sw}, lat=(-60.0, 60.0))                  # raw, as g17.part_b
    tgt = to5(month_index(f["cre"].compute())).sel(time=slice(T0, T1)).reindex(lat=t5.lat, lon=t5.lon, method="nearest", tolerance=0.01)
    mem = {m: v for m, v in members().items() if m.split("|")[0] in g17.PRIMARY}                   # as g17.base_inputs
    lat = t5.lat; wlat = zone_weights(lat).values; masks = band_masks(lat)
    times = pd.DatetimeIndex(tgt.time.values)
    tdec = times.year.values + (times.month.values - 0.5) / 12.0
    inwin = (times >= pd.Timestamp(TT0 + "-01")) & (times <= pd.Timestamp(TT1 + "-01"))
    g, Xfull, Xt, ya, obs = prepare(tgt, ccf, mem)
    fits = run_fits(g, boxes, False, workers)
    fitted = np.zeros(ya.shape[1:], bool)
    for i, j, _, _ in fits:
        fitted[i, j] = True
    names = list(mem)
    pb = json.loads((OUT / "g17" / "part_b.json").read_text())["posthoc_bands_primary"]
    out = {"verification_all_months_vs_g17_part_b": {}, "tolerance": TOL_VERIF}
    res = {}
    for b in BAND_NAMES:
        mk = masks[b]; fm = mk & fitted
        sun = inwin & np.isin(times.month.values, SUN_MONTHS[b])
        C, Y, S = postprocess(fits, names, Xfull, Xt, ya.shape, sun_rows=sun, tdec=tdec)
        Rall = np.array([band_area(recon(C[m]), lat, mk) for m in names]); O_all = band_area(obs, lat, mk)
        ref = pb[b]
        out["verification_all_months_vs_g17_part_b"][b] = {
            "O_reproduced": float(O_all), "O_committed": ref["observed"], "R_mean_reproduced": float(Rall.mean()), "R_mean_committed": ref["reconstructed_mean"],
            "R_min_reproduced": float(Rall.min()), "R_min_committed": ref["reconstructed_min"], "R_max_reproduced": float(Rall.max()),
            "R_max_committed": ref["reconstructed_max"],
            "pass": bool(max(abs(O_all - ref["observed"]), abs(Rall.mean() - ref["reconstructed_mean"]),
                             abs(Rall.min() - ref["reconstructed_min"]), abs(Rall.max() - ref["reconstructed_max"])) <= TOL_VERIF)}
        ser = band_series(ya, fm, wlat)
        s = ser[sun]; t = tdec[sun]; n = s.size
        tc = t - t.mean(); sl = (s - s.mean()) @ tc / (tc @ tc); resid = s - s.mean() - sl * tc
        se = np.sqrt(resid @ resid / (n - 2) / (tc @ tc))
        O = {"slope": float(sl * 10), "ci95": float(sps.t.ppf(0.975, n - 2) * se * 10), "n": int(n), "se": float(se * 10)}
        # sensitivity: deseasonalised with the series' own calendar-month climatology over the window instead
        sd_ = deseasonalize(xr.DataArray(ser[inwin], dims="time", coords={"time": times[inwin]})).values
        sm = np.isin(times[inwin].month.values, SUN_MONTHS[b]); s2 = sd_[sm]; t2 = tdec[inwin][sm]; tc2 = t2 - t2.mean()
        sl2 = (s2 - s2.mean()) @ tc2 / (tc2 @ tc2)
        Rs = np.array([band_area(S[m], lat, mk) for m in names])
        res[b] = {"months": SUN_MONTHS[b], "n_months": int(sun.sum()), "O_sun": O, "O_sun_own_climatology_sensitivity_slope": float(sl2 * 10),
                  "R_sun": stat3(Rs), "R_sun_members": dict(zip(names, map(float, Rs))), "frac_max": float(Rs.max() / O["slope"]),
                  "frac_mean": float(Rs.mean() / O["slope"]), "O_all_months_raw": float(O_all), "R_all_months_raw_mean": float(Rall.mean()),
                  "verdict": rule3(O["slope"], O["ci95"], Rs), "n_boxes_fitted": int(fm.sum())}
    out.update(res)
    print(f"T21d fits: {len(fits)} boxes x {len(names)} members in {time.time() - t0:.0f} s", flush=True)
    return out


# --------------------------------------------------------------------------------------------------- T21f (Kramer)
def part_f():
    from p1a_t4_masking import kramer
    kc = kramer("clouds"); kn = kramer("netrad")
    kc = kc.assign_coords(time=pd.DatetimeIndex(kc.time.values).to_period("M").to_timestamp())
    kn = kn.assign_coords(time=pd.DatetimeIndex(kn.time.values).to_period("M").to_timestamp())
    out = {"kramer_file": "TOA_Fluxanom_clouds_Results_KCloudSat_AIRSCLIMCAPS_2003to2023_forShare.nc", "variable": "fluxanom_sw_c",
           "units": "W/m^2", "n_months": int(kc.time.size), "time_axis": "index 1..252 in the file; mapped to Jan 2003 .. Dec 2023 as p1a_t4_masking.kramer (checked below by lag scan)",
           "lat_range": [float(kc.lat.min()), float(kc.lat.max())], "lat_step": 2.0, "lon_step": 2.5}
    eb = xr.open_dataset(sorted((RAW / "ceres_ebaf_ed4.2.1").glob("CERES_EBAF_Edition4.2.1_*.nc"))[0])
    eb = eb.assign_coords(lon=eb.lon % 360).sortby("lon").sortby("lat")
    eb_cre = month_index(eb.toa_sw_clr_c_mon - eb.toa_sw_all_mon)
    eb_abs = month_index(eb.solar_mon - eb.toa_sw_all_mon)
    # ---- sign / time-axis check against the global mean (|lat| < 80, Kramer's coverage)
    kg = band_mean(kc.fluxanom_sw_c, (-80.0, 80.0)); eg = band_mean(eb_cre.sel(lat=slice(-80, 80)), (-80.0, 80.0))
    kng = band_mean(kn.netrad_sw_tot, (-80.0, 80.0)); eag = band_mean(eb_abs.sel(lat=slice(-80, 80)), (-80.0, 80.0))
    chk = {}
    for name, ks, es in (("cloud_sw_vs_EBAF_CRE(clr-all reflected)", kg, eg), ("netrad_sw_tot_vs_EBAF_absorbed_SW", kng, eag)):
        r = {}
        for lag in (-2, -1, 0, 1, 2):
            a = deseasonalize(ks.sel(time=slice("2003-07", "2023-06"))).values
            tt = pd.date_range("2003-07-01", "2023-06-01", freq="MS") + pd.DateOffset(months=lag)
            bb = deseasonalize(es.sel(time=tt)).values
            r[str(lag)] = float(np.corrcoef(a, bb)[0, 1])
        a = deseasonalize(ks.sel(time=slice("2003-07", "2023-06"))).values; bb = deseasonalize(es.sel(time=slice("2003-07", "2023-06"))).values
        chk[name] = {"corr_kramer_t_vs_ebaf_t_plus_lag": r, "best_lag": int(max(r, key=lambda k: r[k])),
                     "ols_slope_kramer_on_ebaf": float((a - a.mean()) @ (bb - bb.mean()) / ((bb - bb.mean()) @ (bb - bb.mean()))),
                     "sd_kramer": float(a.std()), "sd_ebaf": float(bb.std()),
                     "global_trend_kramer": linear_trend(a)["slope"], "global_trend_ebaf": linear_trend(bb)["slope"]}
    out["sign_check_global_mean"] = chk
    f, ins = merged(lambda d: {"clr": d.clr_sw, "all": d.all_sw}, lat=(-60.0, 60.0))
    fb_cre = month_index(f["clr"] - f["all"])
    W = ("2003-07", "2023-06")
    bands = {"40-60S": (-60.0, -40.0), "40-60N": (40.0, 60.0)}
    def tr(s, a, b):
        x = deseasonalize(month_index(s).sel(time=slice(a, b))).values
        t = linear_trend(x)
        return {"slope": float(t["slope"]), "ci95": float(t["ci95"]), "n": int(t["n"])}
    for b, bb in bands.items():
        ks = band_mean(kc.fluxanom_sw_c, bb); fs = band_mean(fb_cre, bb); es = band_mean(eb_cre.sel(lat=slice(-60, 60)), bb)
        cs = {n: deseasonalize(s.sel(time=slice(*W))).values for n, s in (("kramer", ks), ("fbct", fs), ("ebaf", es))}
        out[b] = {"window": list(W), "n_months": int(cs["kramer"].size),
                  "kramer_sw_cloud": tr(ks, *W), "fbct_cre_raw": tr(fs, *W), "ebaf_cre_raw": tr(es, *W),
                  "kramer_natural_window_Jul2003_Dec2023": tr(ks, "2003-07", "2023-12"),
                  "fbct_cre_raw_Jul2003_Jun2024": tr(fs, "2003-07", "2024-06"),
                  "corr_monthly_anomalies": {"kramer_fbct": float(np.corrcoef(cs["kramer"], cs["fbct"])[0, 1]),
                                             "kramer_ebaf": float(np.corrcoef(cs["kramer"], cs["ebaf"])[0, 1]),
                                             "fbct_ebaf": float(np.corrcoef(cs["fbct"], cs["ebaf"])[0, 1])},
                  "n_kramer_cells_lat": int(kc.sel(lat=slice(*bb)).lat.size)}
    out["note"] = ("Descriptive, no rule. Raw (not insolation-normalised) fluxes, positive = more absorbed SW. Kramer cloud SW term from "
                   "kernels with AIRS/CLIMCAPS temperatures; G6 rejects those sounders for 700 hPa trends, which concerns its LW terms mainly.")
    return out


# ----------------------------------------------------------------------------------------------------------- main
def verdicts(x, path=""):
    if not isinstance(x, dict):
        return {}
    out = {path.strip("/"): x["verdict"]} if "verdict" in x else {}
    for k, v in x.items():
        out |= verdicts(v, f"{path}/{k}")
    return out


def main():
    OD.mkdir(parents=True, exist_ok=True)
    parts = [p for p in sys.argv[1:] if len(p) == 1 and p in "abcdef"] or list("abcdef")
    dest = OD / ("smoke.json" if SMOKE else "structural.json")
    res = json.loads(dest.read_text()) if dest.exists() else {}
    res["meta"] = {"prereg": "docs/analysis_plan.md G21, 2026-11-10T08:48:04Z", "seed": SEED, "workers": WORKERS, "smoke": SMOKE,
                   "parts_last_run": parts, "bands": "boxes centred 42.5-57.5 S (40-60S) and 42.5-57.5 N (40-60N), zone_weights"}
    t0 = time.time()
    nlat, nlon = 24, 72
    rows = [0, 3, 20, 23] if SMOKE else [0, 1, 2, 3, 20, 21, 22, 23]
    cols = [5, 40] if SMOKE else range(nlon)
    boxes = [(i, j) for i in rows for j in cols]
    N = None
    if set(parts) & set("abce"):
        N = Norm(boxes, WORKERS)
        v = N.verify(); res["verification"] = v
        print(json.dumps(v, indent=1, default=float), flush=True)
        if SMOKE:
            print("smoke: band-level checks are not meaningful with 8 boxes; box-level diff vs g13:", v["box_level_max_abs_diff_vs_g13_allcloud_boxes"], flush=True)
        elif not v["passed"]:
            dest.write_text(json.dumps(res, indent=1, default=float))
            raise SystemExit("with-EIS verification FAILED: variants not trusted (see verification in the output)")
    for p in parts:
        t1 = time.time()
        if p == "d":
            res["T21d"] = part_d(boxes, WORKERS, SMOKE)
        elif p == "f":
            res["T21f"] = part_f()
        else:
            res[{"a": "T21a", "b": "T21b", "c": "T21c", "e": "T21e"}[p]] = {"a": part_a, "b": part_b, "c": part_c, "e": part_e}[p](N)
        print(f"== part {p} ({time.time() - t1:.0f} s) verdicts:", json.dumps(verdicts(res[{"a": "T21a", "b": "T21b", "c": "T21c", "d": "T21d", "e": "T21e", "f": "T21f"}[p]])), flush=True)
        dest.write_text(json.dumps(res, indent=1, default=float))
    res["meta"]["wall_seconds_last_run"] = time.time() - t0
    dest.write_text(json.dumps(res, indent=1, default=float))
    runlog.write(OD / ("smoke_log" if SMOKE else "log"), {"inputs": ["outputs/g5/ccf5.nc", "outputs/g5/target5.nc", "outputs/g13/allcloud_boxes.nc", "outputs/g17/part_f.json",
                 "outputs/g17/part_g.json", "outputs/g17/part_b.json", "outputs/g18/cv_skill.json", "data/extract/fbct42_ta_4a", "data/extract/fbct42_n20_1b",
                 "data/raw/era5_invariant/era5_lsm.nc", "data/raw/ceres_ebaf_ed4.2.1", "data/raw/kramer_kernel_decomp"]},
                {"parts": parts, "workers": WORKERS, "wall_seconds": time.time() - t0})


if __name__ == "__main__":
    main()
