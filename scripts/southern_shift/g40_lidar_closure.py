"""G40: how much of the CERES darkening, in its pattern and in its mean, goes with a change of opaque cloud seen by the lidar, in six belts?
(pre-registered in docs/analysis_plan.md, "G40", 2026-11-13T04:48:33Z)

Units: 12 thirty-degree sectors x 4 seasons (G34 season-year labels) of ocean cells in six belts (50-60 S, 40-50 S, 20 S-0, 0-20 N, 40-50 N, 50-60 N).
  Delta alpha      all-sky albedo (EBAF reflected SW / insolation), after (2017-2020) minus before (2010-2014)       [g34.albedo_units, season_table]
  Delta alpha_clr  the same with EBAF clear-sky reflected SW
  Delta F_op       opaque-column fraction of the lidar (CALIOP occ2, G36 definition), pooled day + night counts (night, day reported) [g39.lidar_units]
  b_var            monthly regression slope of the belt's albedo anomaly on its F_op anomaly, 2010-2015            [g36.regress]
Per belt: r = corr(Delta alpha, Delta F_op) with the 287-combination null (g39.test); across-unit slope (g39.sector_bootstrap_slope);
  mean Delta alpha, P = b_var x mean Delta F_op, U = mean Delta alpha - P (sector bootstrap x draw of b_var from N(b, se)).
Sun angle: the 24 belt-seasons, regression of U (and of U / mean before-albedo) on the mean cosine of the solar zenith angle (= insolation / 1361).

Choices not fixed by the registration are marked CHOICE.
Stages: `verify` (45-55 S reproductions of G39/G36 and synthetic tests; no new unit value is computed), `run` (refuses unless the stored verification passed).
Output: outputs/g40/lidar_closure.json, run_log.json
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, sys, time, warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g36_lidar_step as g36
import g34_ice_and_evenness as g34
import g39_lidar_sectors as g39
from g5_ccf_ensemble import month_index
from darkening.config import OUT
from darkening.grids import land_fraction_1deg
from darkening import runlog

warnings.filterwarnings("ignore", category=RuntimeWarning)
OD = OUT / "g40"
DEST = OD / "lidar_closure.json"
MONTHS = g36.MONTHS
YEARS = g34.YEARS
BEFORE, AFTER = g39.BEFORE, g39.AFTER
BELTS = {"50-60S": (-60.0, -50.0), "40-50S": (-50.0, -40.0), "20S-0": (-20.0, 0.0), "0-20N": (0.0, 20.0), "40-50N": (40.0, 50.0), "50-60N": (50.0, 60.0)}
# CHOICE: lidar rows (2-degree cells, centres at even degrees) with lo <= centre < hi (a partition of the belts: no row is in two belts); the EBAF 1-degree
# rows are those covering exactly these lidar rows (centre - 1 .. centre + 1), which for 45-55 S is G39's band.
MIN_COLS = 20000
MIN_OCEAN_FRAC = 0.30
MIN_UNITS = 30
S0 = 1361.0
N_BOOT = 5000
SEED = 20261113
P_LEVEL = 0.05
RATIO_ACCOUNTS = 0.5
LIGHTS = g39.LIGHTS
STEP_BEFORE, STEP_AFTER = ("2010-01", "2014-12"), ("2017-01", "2020-12")
G39_R = 0.8096565950792389
G39_B_POOLED = 0.24325833243817446
G36_REG = {"ocean_40-60S": {"night": (0.001, 0.005), "day": (-0.002, 0.007)}, "ocean_40-60N": {"night": (0.004, 0.007), "day": (0.000, 0.009)},
           "ocean_20S-20N": {"night": (-0.002, 0.005), "day": (-0.005, 0.006)}}


def _js(o):
    return o.tolist() if isinstance(o, np.ndarray) else float(o)


def jdump(o):
    return json.loads(json.dumps(o, default=_js))


def load_json():
    return json.loads(DEST.read_text()) if DEST.exists() else {}


def save_json(d):
    OD.mkdir(parents=True, exist_ok=True)
    DEST.write_text(json.dumps(d, indent=1, default=_js))


# ------------------------------------------------------------------------------------------------ geometry
def belt_rows(lat, lo, hi):
    return lat[(lat >= lo) & (lat < hi)]


def belt_ebaf(lat, lo, hi):
    r = belt_rows(lat, lo, hi)
    return (float(r.min() - 1.0), float(r.max() + 1.0))


def belt_masks(lat, lon, lf, lo, hi):
    """Sector masks (12) of the ocean cells and of all cells of the belt (lidar rows lo <= centre < hi; g39.sector_masks takes an inclusive range)."""
    ocean = g39.sector_masks(lat, lon, lf, (lo, hi - 0.5))
    allc = g39.sector_masks(lat, lon, np.zeros_like(lf), (lo, hi - 0.5))
    return ocean, allc


def lidar_units_belt(data, lf, lo, hi):
    """g39.lidar_units for another belt: g39.sector_masks is swapped for the duration of the call (its default band is bound at definition)."""
    orig = g39.sector_masks
    g39.sector_masks = lambda lat, lon, lf_, lat_band=None: orig(lat, lon, lf_, (lo, hi - 0.5))
    try:
        return g39.lidar_units(data, lf)
    finally:
        g39.sector_masks = orig


def ebaf_units(eb, lf1, rng_ebaf):
    """Season tables of the albedo (all-sky, clear-sky) and insolation by (year, season, sector) for the belt's EBAF rows."""
    ebc = SimpleNamespace(toa_sw_all_mon=eb.toa_sw_clr_t_mon, solar_mon=eb.solar_mon)
    out = {}
    for key, e in (("all", eb), ("clr", ebc)):
        tm, R, S = g34.albedo_units(rng_ebaf, e, lf1)
        rs, ss_ = g34.season_table(tm, R), g34.season_table(tm, S)
        out[key] = rs / ss_
        out["S"] = ss_
    return out


def window_delta(alpha, before=BEFORE, after=AFTER):
    yb = (YEARS >= before[0]) & (YEARS <= before[1])
    yw = (YEARS >= after[0]) & (YEARS <= after[1])
    return alpha[yw].mean(0) - alpha[yb].mean(0), alpha[yb].mean(0)


def belt_albedo_monthly(eb, lf1, rng_ebaf):
    lo, hi = rng_ebaf
    sw = month_index(eb.toa_sw_all_mon.sel(lat=slice(lo, hi)).load())
    so = month_index(eb.solar_mon.sel(lat=slice(lo, hi)).load())
    w = np.cos(np.deg2rad(sw.lat.values))[:, None] * (lf1.sel(lat=slice(lo, hi)).values < g34.LAND_MAX)
    a = (sw.values * w).sum((1, 2)) / (so.values * w).sum((1, 2))
    return pd.Series(a, index=pd.to_datetime(sw.time.values)).reindex(MONTHS)


def belt_units(data, lf, eb, lf1, lo, hi):
    """Everything per unit for one belt: dict of (4, 12) arrays and the sums needed for b_var."""
    lat, lon = data["night"]["lat"], data["night"]["lon"]
    rng_e = belt_ebaf(lat, lo, hi)
    ocean, allc = belt_masks(lat, lon, lf, lo, hi)
    lu, sums = lidar_units_belt(data, lf, lo, hi)
    tab = ebaf_units(eb, lf1, rng_e)
    da, a_before = window_delta(tab["all"])
    dclr, _ = window_delta(tab["clr"])
    cols = lu["pooled"]["columns"]
    ocean_frac = np.array([m.sum() / max(a.sum(), 1) for m, a in zip(ocean, allc)])
    return {"da": da, "dclr": dclr, "alpha_before": a_before, "S": tab["S"], "lu": lu, "sums": sums, "ocean_frac": ocean_frac,
            "n_cells": [int(m.sum()) for m in ocean], "n_cells_all": [int(a.sum()) for a in allc], "ebaf_rows": rng_e,
            "columns_before": cols["before"], "columns_after": cols["after"]}


def usable_mask(u):
    ok_sector = (u["ocean_frac"] >= MIN_OCEAN_FRAC)[None, :]
    dF = u["lu"]["pooled"]["delta"]["F_op"]
    return (np.isfinite(u["da"]) & np.isfinite(dF) & ok_sector & (u["columns_before"] >= MIN_COLS) & (u["columns_after"] >= MIN_COLS))


def b_var(u, alb, light):
    N = sum(u["sums"][light][k]["N"] for k in range(12))
    TA0 = sum(u["sums"][light][k]["TA0"] for k in range(12))
    return g36.regress(alb, pd.Series(TA0 / N, index=MONTHS), g36.REG_PERIOD)


# ------------------------------------------------------------------------------------------------ statistics
def _boot_means(x, usable, n, seed):
    """Sector bootstrap of the mean of x over the usable units: returns replicate means, (n,) belt-wide and (n, 4) by season, from the same sector draws."""
    rng = np.random.default_rng(seed)
    sec = np.flatnonzero(usable.any(0))
    pick = rng.choice(sec, (n, sec.size), replace=True)
    C = np.zeros((n, usable.shape[1]))
    for k in range(sec.size):
        np.add.at(C, (np.arange(n), pick[:, k]), 1.0)
    xu = np.where(usable, x, 0.0)
    num_all, den_all = C @ xu.sum(0), C @ usable.sum(0)
    num_s, den_s = C @ xu.T, C @ usable.T.astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return num_all / den_all, num_s / den_s


def pct(v, lo=2.5, hi=97.5):
    v = np.asarray(v)
    v = v[np.isfinite(v)]
    return [float(np.percentile(v, lo)), float(np.percentile(v, hi))] if v.size else [float("nan")] * 2


def mean_of(x, usable):
    return float(np.mean(x[usable])) if usable.any() else float("nan")


def closure(da, dF, dclr, usable, b, se_b, seed, n=N_BOOT):
    """Means, P, U and the ratio with 95 % percentile intervals from a sector bootstrap in which b_var is drawn from N(b, se_b) in every replicate.
    Replicates of the by-season quantities are returned too (same sector draws and b draws)."""
    rng = np.random.default_rng(seed + 7919)
    bd = rng.normal(b, se_b, n)
    s = 0
    ma, ma_s = _boot_means(da, usable, n, seed)
    mf, mf_s = _boot_means(dF, usable, n, seed)
    mc, mc_s = _boot_means(dclr, usable, n, seed)
    P, U = bd * mf, ma - bd * mf
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = P / ma
    pt = {"mean_dalpha": mean_of(da, usable), "mean_dalpha_clr": mean_of(dclr, usable), "mean_dF_op": mean_of(dF, usable)}
    pt["P"] = b * pt["mean_dF_op"]
    pt["U"] = pt["mean_dalpha"] - pt["P"]
    pt["P_over_mean_dalpha"] = pt["P"] / pt["mean_dalpha"] if pt["mean_dalpha"] != 0 else float("nan")
    ci = {"mean_dalpha": pct(ma), "mean_dalpha_clr": pct(mc), "mean_dF_op": pct(mf), "P": pct(P), "U": pct(U), "P_over_mean_dalpha": pct(ratio)}
    rep = {"by_season": {"da": ma_s, "dF": mf_s, "b": bd}}
    return {**{k: {"value": pt[k], "ci95": ci[k]} for k in pt}, "n_units": int(usable.sum())}, rep


def verdict_pattern(t):
    return bool(t["r"] > 0 and t["p"] < P_LEVEL)


def verdict_mean(c, b, stable, n_units):
    """The registered rule; returns (text, b_var positive with interval)."""
    b_ok = bool(b["slope"] - b["ci95"] > 0)
    if n_units < MIN_UNITS:
        t = "no mean verdict (fewer than 30 usable units)"
    elif not b_ok:
        t = "no mean verdict (b_var not positive with its interval)"
    elif not (c["mean_dalpha"]["ci95"][1] < 0):
        t = "no mean verdict (mean delta alpha not negative with its interval)"
    else:
        ratio, rci, pci = c["P_over_mean_dalpha"]["value"], c["P_over_mean_dalpha"]["ci95"], c["P"]["ci95"]
        p_excl = bool(pci[0] > 0 or pci[1] < 0)
        if ratio >= RATIO_ACCOUNTS and p_excl:
            t = "opaque cloud accounts for the mean darkening"
        elif rci[1] < RATIO_ACCOUNTS:
            t = "opaque cloud does not account for the mean darkening"
        else:
            t = "undetermined"
    if not stable:
        t += " [lidar stability not shown]"
    return t


def ols(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    xx = x[ok] - x[ok].mean()
    return float((xx * (y[ok] - y[ok].mean())).sum() / (xx ** 2).sum())


def sun_regression(U_rep, den, cosv, n=N_BOOT, seed=SEED):
    """U_rep (n, 24) replicates of U by belt-season, den (24,) the mean before-albedo (for the fractional version), cosv (24,).
    Point = regression of the point values; interval = for each replicate the 24 belt-seasons are resampled with replacement (pairs) and the replicate's U values regressed.
    CHOICE: nested (sector draws, b draw) then pairs bootstrap."""
    U0 = U_rep["point"]
    ok = np.isfinite(U0) & np.isfinite(cosv)
    idx = np.flatnonzero(ok)
    rng = np.random.default_rng(seed + 31)
    out = {}
    for name, scale in (("U", np.ones(24)), ("U_over_mean_albedo", 1.0 / den)):
        pt = ols(cosv[idx], (U0 * scale)[idx])
        sl = np.empty(n)
        for i in range(n):
            pick = idx[rng.integers(0, idx.size, idx.size)]
            y = (U_rep["rep"][i] * scale)[pick]
            x = cosv[pick]
            sl[i] = ols(x, y) if np.ptp(x) > 0 and np.isfinite(y).all() else np.nan
        ci = pct(sl)
        out[name] = {"slope": pt, "ci95": ci, "n_belt_seasons": int(idx.size), "n_boot_valid": int(np.isfinite(sl).sum()), "verdict": (
            "the unexplained part grows towards low sun" if (pt > 0 and ci[0] > 0) else "no growth towards low sun shown")}
    return out


# ------------------------------------------------------------------------------------------------ lidar stability series
def stability(data, lf, eb, lf1):
    lat, lon = data["night"]["lat"], data["night"]["lon"]
    m = g36.cell_mask(lat, lon, lf, "ocean_20S-20N")
    S = {l: g36.band_sums(data[l], m) for l in ("night", "day")}
    S["pooled"] = {k: S["night"][k] + S["day"][k] for k in S["night"]}
    ce = belt_albedo_monthly(eb, lf1, (-20.0, 20.0))
    cd = g36.dse(ce)
    ce_step = g36.step(g36.window(cd, STEP_BEFORE), g36.window(cd, STEP_AFTER))
    res = {"band": "ocean 20S-20N (G36 band, lidar rows -20..20)", "windows": {"before": STEP_BEFORE, "after": STEP_AFTER}, "ceres_albedo_step": ce_step,
           "ceres_albedo_yearly": g36.yearly(ce)}
    flag = {}
    for l in ("pooled", "night", "day"):
        N = S[l]["N"]
        F = pd.Series(S[l]["TA0"] / N, index=MONTHS)
        X = pd.Series(S[l]["NEXC"] / (S[l]["N"] + S[l]["NEXC"]), index=MONTHS)        # CHOICE: excluded / (evaluated + excluded)
        fs, xs = (g36.step(g36.window(g36.dse(s), STEP_BEFORE), g36.window(g36.dse(s), STEP_AFTER)) for s in (F, X))
        res[l] = {"F_op_yearly": g36.yearly(F), "frac_profiles_excluded_yearly": g36.yearly(X), "F_op_step": fs, "frac_excluded_step": xs,
                  "F_op_steps_beyond_interval": bool(abs(fs["step"]) > fs["ci95"]), "frac_excluded_steps_beyond_interval": bool(abs(xs["step"]) > xs["ci95"])}
        flag[l] = bool((abs(fs["step"]) > fs["ci95"] or abs(xs["step"]) > xs["ci95"]) and not abs(ce_step["step"]) > ce_step["ci95"])
    res["ceres_steps_beyond_interval"] = bool(abs(ce_step["step"]) > ce_step["ci95"])
    res["unstable_flag_by_light"] = flag
    res["unstable_flag"] = flag["pooled"]                                                # CHOICE: the pooled series decides the label
    return res


# ------------------------------------------------------------------------------------------------ verification
def verify():
    t0 = time.time()
    out = {}
    data = {l: g36.load_lidar(k) for l, k in g36.LIGHT.items()}
    lat, lon = data["night"]["lat"], data["night"]["lon"]
    lf = g36.lidar_land_fraction(lat, lon)
    # 1a. G36 band-mean F_op steps in all three bands, night and day, against the committed JSON and the registered (rounded) values
    ref = json.loads((OUT / "g36" / "lidar_step.json").read_text())["bands"]
    d1, ok1 = {}, True
    for band, regs in G36_REG.items():
        m = g36.cell_mask(lat, lon, lf, band)
        for l in ("night", "day"):
            S = g36.band_sums(data[l], m)
            Q = {k: pd.Series(v, index=MONTHS) for k, v in g36.quantities(S).items()}
            st = g36.step_of(Q["F_op"])
            c = ref[band][l]["steps"]["F_op"]
            good = bool(abs(st["step"] - c["step"]) < 1e-12 and abs(st["ci95"] - c["ci95"]) < 1e-12
                        and abs(st["step"] - regs[l][0]) <= 0.001 and abs(st["ci95"] - regs[l][1]) <= 0.001)   # registered text is rounded to 3 decimals; 40-60 N day ci95 is 0.00846, registered as 0.009
            d1[f"{band}_{l}"] = {"step": st["step"], "ci95": st["ci95"], "committed": [c["step"], c["ci95"]], "registered_rounded": regs[l], "pass": good}
            ok1 &= good
            print(f"item 1a [{band} {l}] F_op step {st['step']:+.6f} +- {st['ci95']:.6f}  committed {c['step']:+.6f} +- {c['ci95']:.6f}  registered {regs[l]}  pass {good}", flush=True)
    out["item1a_g36_band_steps"] = {**d1, "passed": bool(ok1)}
    # 1b. G39 45-55 S: r and the units through this script's belt functions (the 45-55 S belt = G39's lidar rows -54..-46 and EBAF rows -55..-45)
    eb = g34.ebaf()
    lf1 = land_fraction_1deg()
    lo, hi = -55.0, -45.0
    rows = belt_rows(lat, lo, hi)
    ebr = belt_ebaf(lat, lo, hi)
    u = belt_units(data, lf, eb, lf1, lo, hi)
    d39 = json.loads(g39.DEST.read_text())
    ut = d39["units_table"]
    dmax_a = dmax_f = 0.0
    for r in ut:
        s, k = g34.SEASONS.index(r["season"]), r["sector_lon0"] // 30
        dmax_a = max(dmax_a, abs(u["da"][s, k] - r["delta_alpha"]))
        dmax_f = max(dmax_f, abs(u["lu"]["pooled"]["delta"]["F_op"][s, k] - r["delta_F_op_pooled"]))
    us = usable_mask(u)
    t = g39.test(np.where(us, u["lu"]["pooled"]["delta"]["F_op"], np.nan), np.where(us, u["da"], np.nan), +1)
    # G39 units (all 48 usable there): the same set must be usable here for the comparison to be like for like
    ok1b = bool(abs(t["r"] - G39_R) < 1e-9 and round(t["r"], 3) == 0.810 and dmax_a < 1e-12 and dmax_f < 1e-12 and int(us.sum()) == d39["units"]["n_usable"] and rows.size == 5
                and ebr == (-55.0, -45.0))
    out["item1b_g39_r"] = {"r": t["r"], "p": t["p"], "g39_r": G39_R, "max_abs_diff_delta_alpha": dmax_a, "max_abs_diff_delta_F_op_pooled": dmax_f, "n_usable_here": int(us.sum()),
                           "n_usable_g39": d39["units"]["n_usable"], "lidar_rows": rows.tolist(), "ebaf_rows": ebr, "passed": ok1b}
    print(f"item 1b 45-55S pooled r {t['r']:.10f}  G39 {G39_R:.10f}  max|d alpha| {dmax_a:.1e}  max|d F_op| {dmax_f:.1e}  usable {int(us.sum())}/{d39['units']['n_usable']}  pass {ok1b}", flush=True)
    # 1c. G39 monthly regression of band albedo on F_op (45-55 S) through this script's b_var
    alb = belt_albedo_monthly(eb, lf1, ebr)
    bv = {l: b_var(u, alb, l) for l in LIGHTS}
    ref_reg = d39["regression_band_albedo_on_F_op_monthly_2010-2015"]
    dd = max(abs(bv[l][k] - ref_reg[l][k]) for l in LIGHTS for k in ("slope", "se"))
    ok1c = bool(dd < 1e-12 and abs(bv["pooled"]["slope"] - G39_B_POOLED) < 1e-12)
    out["item1c_g39_b_var"] = {"slope_pooled": bv["pooled"]["slope"], "g39_slope_pooled": G39_B_POOLED, "max_abs_diff_slope_se_all_lights": dd, "passed": ok1c}
    print(f"item 1c b_var pooled {bv['pooled']['slope']:.10f}  G39 {G39_B_POOLED:.10f}  max diff {dd:.1e}  pass {ok1c}", flush=True)
    # 2. geometry of the six belts (counts only): lidar rows disjoint, five rows each, EBAF rows cover the same rows, ocean sector cells exist
    geo, ok2, seen = {}, True, set()
    for bn, (blo, bhi) in BELTS.items():
        r = belt_rows(lat, blo, bhi)
        e = belt_ebaf(lat, blo, bhi)
        om, am = belt_masks(lat, lon, lf, blo, bhi)
        nrow = int(round((bhi - blo) / 2))
        good = bool(r.size == nrow and not (set(r.tolist()) & seen) and abs((e[1] - e[0]) - (bhi - blo)) < 1e-9 and all(a.sum() == nrow * 12 for a in am)
                    and all(m.sum() >= 0 for m in om))
        seen |= set(r.tolist())
        geo[bn] = {"lidar_rows": r.tolist(), "ebaf_rows": e, "ocean_cells_per_sector": [int(m.sum()) for m in om], "all_cells_per_sector": [int(a.sum()) for a in am],
                   "sectors_with_ocean_frac_ge_0.30": int(sum(1 for m, a in zip(om, am) if m.sum() / a.sum() >= MIN_OCEAN_FRAC)), "pass": good}
        ok2 &= good
        print(f"item 2 [{bn}] lidar rows {r.tolist()} EBAF rows {e}  sectors with ocean >= 30 %: {geo[bn]['sectors_with_ocean_frac_ge_0.30']}/12  pass {good}", flush=True)
    out["item2_belt_geometry"] = {"belts": geo, "passed": bool(ok2)}
    # 3. synthetic closure: uniform offset with no change of F_op -> U; change of F_op with the variability slope -> P; each to 2 %
    rng = np.random.default_rng(SEED)
    b0, se0 = 0.25, 0.02
    use = np.ones((4, 12), bool)
    syn = {}
    # (a) offset only
    off = -0.012
    c, _ = closure(np.full((4, 12), off), np.zeros((4, 12)), np.full((4, 12), off), use, b0, se0, SEED, n=1000)
    syn["offset_only"] = {"U": c["U"]["value"], "P": c["P"]["value"], "target_U": off, "pass": bool(abs(c["U"]["value"] - off) <= 0.02 * abs(off) and c["P"]["value"] == 0.0)}
    # (b) F_op change only, with the variability slope
    dF = -0.02 + 0.01 * rng.standard_normal((4, 12))
    c, _ = closure(b0 * dF, dF, b0 * dF, use, b0, se0, SEED, n=1000)
    m = float(np.mean(b0 * dF))
    syn["Fop_change_only"] = {"P": c["P"]["value"], "target_P": m, "U": c["U"]["value"], "ratio": c["P_over_mean_dalpha"]["value"],
                              "pass": bool(abs(c["P"]["value"] - m) <= 0.02 * abs(m) and abs(c["U"]["value"]) <= 0.02 * abs(m) and abs(c["P_over_mean_dalpha"]["value"] - 1) <= 0.02)}
    # (c) both, with usable mask removing units: P and U separate
    usub = rng.random((4, 12)) > 0.2
    c, _ = closure(b0 * dF + off, dF, b0 * dF + off, usub, b0, se0, SEED, n=1000)
    pt, ut_ = b0 * float(np.mean(dF[usub])), off
    syn["both_subset"] = {"P": c["P"]["value"], "target_P": pt, "U": c["U"]["value"], "target_U": ut_,
                          "pass": bool(abs(c["P"]["value"] - pt) <= 0.02 * abs(pt) and abs(c["U"]["value"] - ut_) <= 0.02 * abs(ut_) and c["n_units"] == int(usub.sum())
                                       and c["P"]["ci95"][0] < pt < c["P"]["ci95"][1])}
    # (d) verdict rule on the synthetic cases
    vb = {"slope": b0, "ci95": 0.04}
    c_all, _ = closure(b0 * dF, dF, b0 * dF, use, b0, se0, SEED, n=1000)
    c_off, _ = closure(np.full((4, 12), off) + 0.001 * rng.standard_normal((4, 12)), np.zeros((4, 12)), np.zeros((4, 12)), use, b0, se0, SEED, n=1000)
    syn["verdict_rule"] = {"F_op_only": verdict_mean(c_all, vb, True, 48), "offset_only": verdict_mean(c_off, vb, True, 48),
                           "unstable_label": verdict_mean(c_all, vb, False, 48), "b_not_positive": verdict_mean(c_all, {"slope": 0.01, "ci95": 0.04}, True, 48),
                           "pass": False}
    syn["verdict_rule"]["pass"] = bool(syn["verdict_rule"]["F_op_only"] == "opaque cloud accounts for the mean darkening"
                                      and syn["verdict_rule"]["offset_only"] == "opaque cloud does not account for the mean darkening"
                                      and syn["verdict_rule"]["unstable_label"].endswith("[lidar stability not shown]")
                                      and syn["verdict_rule"]["b_not_positive"].startswith("no mean verdict (b_var"))
    # (e) the sun-angle regression recovers a known slope; resampled-sector replicates agree with the point values on average
    cosv = np.linspace(0.05, 0.9, 24)
    Utrue = -0.02 + 0.03 * cosv
    rep = {"point": Utrue, "rep": Utrue[None, :] + 0.002 * rng.standard_normal((1000, 24))}
    sr = sun_regression(rep, np.full(24, 0.5), cosv, n=1000)
    syn["sun_regression"] = {"slope": sr["U"]["slope"], "true": 0.03, "ci95": sr["U"]["ci95"], "verdict": sr["U"]["verdict"],
                             "pass": bool(abs(sr["U"]["slope"] - 0.03) <= 0.02 * 0.03 and sr["U"]["ci95"][0] > 0 and sr["U"]["verdict"].startswith("the unexplained"))}
    rep0 = {"point": np.full(24, -0.01), "rep": -0.01 + 0.002 * rng.standard_normal((1000, 24))}
    sr0 = sun_regression(rep0, np.full(24, 0.5), cosv, n=1000)
    syn["sun_regression_flat"] = {"slope": sr0["U"]["slope"], "ci95": sr0["U"]["ci95"], "verdict": sr0["U"]["verdict"], "pass": bool(sr0["U"]["verdict"].startswith("no growth"))}
    # (f) the monthly-regression helper recovers a known slope through the b_var path (synthetic series)
    x = pd.Series(0.4 + 0.05 * np.sin(np.arange(len(MONTHS)) / 5.0) + 0.02 * rng.standard_normal(len(MONTHS)), index=MONTHS)
    y = 0.3 + 0.25 * x + 0.002 * rng.standard_normal(len(MONTHS))
    rg = g36.regress(y, x, g36.REG_PERIOD)
    syn["regress_helper"] = {"slope": rg["slope"], "true": 0.25, "ci95": rg["ci95"], "pass": bool(abs(rg["slope"] - 0.25) < 0.02)}
    ok3 = all(v["pass"] for v in syn.values())
    out["item3_synthetic"] = {**syn, "passed": bool(ok3)}
    for k, v in syn.items():
        print(f"item 3 [{k}] {json.dumps({a: b for a, b in v.items()}, default=float)}", flush=True)
    out["passed"] = bool(all(v["passed"] for k, v in out.items() if isinstance(v, dict) and "passed" in v))
    out["wall_seconds"] = time.time() - t0
    return out


# ------------------------------------------------------------------------------------------------ run
def run():
    t0 = time.time()
    data = {l: g36.load_lidar(k) for l, k in g36.LIGHT.items()}
    lat, lon = data["night"]["lat"], data["night"]["lon"]
    lf = g36.lidar_land_fraction(lat, lon)
    eb = g34.ebaf()
    lf1 = land_fraction_1deg()
    stab = stability(data, lf, eb, lf1)
    stable = not stab["unstable_flag"]
    res = {"definitions": {"windows": {"before": BEFORE, "after": AFTER}, "belts": {k: list(v) for k, v in BELTS.items()},
                           "belt_rule": "lidar rows with lo <= centre < hi (5 rows of 2 deg); EBAF rows covering exactly these rows",
                           "usable_unit": "finite delta alpha and pooled delta F_op, >= 30 % of the belt-sector lidar cells ocean (land fraction < 0.1), >= 20000 columns in each window (pooled)",
                           "b_var": "g36.regress of the belt's monthly EBAF all-sky albedo (ocean cells) on the pooled/night/day F_op, deseasonalised, 2010-2015",
                           "bootstrap": f"{N_BOOT} sector resamples; b_var drawn from N(slope, se) in each replicate; 95 % percentile intervals",
                           "P": "b_var x mean delta F_op (the same light as the b_var)", "U": "mean delta alpha - P"},
           "stability": stab, "belts": {}}
    reps_pooled, den, cosv, names = {}, [], [], []
    for bi, (bn, (lo, hi)) in enumerate(BELTS.items()):
        seed = SEED + 100 * (bi + 1)
        u = belt_units(data, lf, eb, lf1, lo, hi)
        us = usable_mask(u)
        alb = belt_albedo_monthly(eb, lf1, u["ebaf_rows"])
        bvs = {l: b_var(u, alb, l) for l in LIGHTS}
        B = {"lat_range": [lo, hi], "lidar_rows": belt_rows(lat, lo, hi).tolist(), "ebaf_rows": u["ebaf_rows"], "n_ocean_cells_per_sector": u["n_cells"], "n_all_cells_per_sector": u["n_cells_all"],
             "ocean_fraction_per_sector": u["ocean_frac"], "n_usable_units": int(us.sum()), "n_units_total": 48,
             "n_failing_ocean_rule": int((~(u["ocean_frac"] >= MIN_OCEAN_FRAC)).sum() * 4),
             "n_failing_columns": int(((u["columns_before"] < MIN_COLS) | (u["columns_after"] < MIN_COLS)).sum()), "approach_wrong": {"fewer_than_30_usable_units": bool(us.sum() < MIN_UNITS)}}
        B["b_var"] = {l: {**bvs[l], "positive_with_interval": bool(bvs[l]["slope"] - bvs[l]["ci95"] > 0)} for l in LIGHTS}
        B["approach_wrong"]["b_var_not_positive_with_interval_pooled"] = not B["b_var"]["pooled"]["positive_with_interval"]
        B["pattern"], B["across_unit_slope"], B["closure"] = {}, {}, {}
        for l in LIGHTS:
            dF = np.where(us, u["lu"][l]["delta"]["F_op"], np.nan)
            dA = np.where(us, u["da"], np.nan)
            B["pattern"][l] = g39.test(dF, dA, +1)
            B["across_unit_slope"][l] = g39.sector_bootstrap_slope(dF, dA, seed=seed)
            usl = us & np.isfinite(u["lu"][l]["delta"]["F_op"])
            c, rep = closure(u["da"], np.where(np.isfinite(u["lu"][l]["delta"]["F_op"]), u["lu"][l]["delta"]["F_op"], 0.0), u["dclr"], usl, bvs[l]["slope"], bvs[l]["se"], seed)
            B["closure"][l] = c
            if l == "pooled":
                reps_pooled[bn] = (rep, usl, u, bvs[l])
                B["closure_by_season"] = {}
                for s in range(4):
                    n_s = int(usl[s].sum())
                    sd = {"n_units": n_s}
                    if n_s:
                        da_s, dF_s = rep["by_season"]["da"][:, s], rep["by_season"]["dF"][:, s]
                        Ub = da_s - rep["by_season"]["b"] * dF_s
                        mdc = float(np.mean(u["dclr"][s][usl[s]]))
                        da_pt, dF_pt = float(np.mean(u["da"][s][usl[s]])), float(np.mean(u["lu"][l]["delta"]["F_op"][s][usl[s]]))
                        cosm = float(np.mean(u["S"][(YEARS >= BEFORE[0]) & (YEARS <= AFTER[1]) & ((YEARS <= BEFORE[1]) | (YEARS >= AFTER[0]))][:, s][:, np.flatnonzero(usl[s])]) / S0)
                        ab = float(np.mean(u["alpha_before"][s][usl[s]]))
                        sd.update({"mean_dalpha": {"value": da_pt, "ci95": pct(da_s)}, "mean_dalpha_clr": mdc, "mean_dF_op": {"value": dF_pt, "ci95": pct(dF_s)},
                                   "P": {"value": bvs[l]["slope"] * dF_pt, "ci95": pct(rep["by_season"]["b"] * dF_s)},
                                   "U": {"value": da_pt - bvs[l]["slope"] * dF_pt, "ci95": pct(Ub)}, "mean_cos_sza": cosm, "mean_alpha_before": ab})
                    B["closure_by_season"][g34.SEASONS[s]] = sd
        B["pattern_confirmed"] = verdict_pattern(B["pattern"]["pooled"])
        B["pattern_confirmed_night"], B["pattern_confirmed_day"] = verdict_pattern(B["pattern"]["night"]), verdict_pattern(B["pattern"]["day"])
        B["mean_verdict"] = verdict_mean(B["closure"]["pooled"], B["b_var"]["pooled"], stable, int(us.sum()))
        B["slope_comparison_pooled"] = {"across_units": B["across_unit_slope"]["pooled"]["slope"], "across_ci95": B["across_unit_slope"]["pooled"]["ci95_percentile"],
                                        "b_var": bvs["pooled"]["slope"], "b_var_ci95": [bvs["pooled"]["slope"] - bvs["pooled"]["ci95"], bvs["pooled"]["slope"] + bvs["pooled"]["ci95"]]}
        res["belts"][bn] = B
        print(f"[{bn}] units {int(us.sum())}  r {B['pattern']['pooled']['r']:+.3f} p {B['pattern']['pooled']['p']:.4f}  b_var {bvs['pooled']['slope']:.3f}+-{bvs['pooled']['ci95']:.3f}  "
              f"-> {B['mean_verdict']}", flush=True)
    # north as a whole
    res["north_pattern_confirmed_both_belts"] = bool(res["belts"]["40-50N"]["pattern_confirmed"] and res["belts"]["50-60N"]["pattern_confirmed"])
    # sun angle: 24 belt-seasons
    order = [(bn, s) for bn in BELTS for s in range(4)]
    point, cosv, denv, rows = np.full(24, np.nan), np.full(24, np.nan), np.full(24, np.nan), []
    rep = np.full((N_BOOT, 24), np.nan)
    for i, (bn, s) in enumerate(order):
        sd = res["belts"][bn]["closure_by_season"][g34.SEASONS[s]]
        r_, usl, u, bv = reps_pooled[bn]
        if sd["n_units"]:
            point[i], cosv[i], denv[i] = sd["U"]["value"], sd["mean_cos_sza"], sd["mean_alpha_before"]
            rep[:, i] = r_["by_season"]["da"][:, s] - r_["by_season"]["b"] * r_["by_season"]["dF"][:, s]
        rows.append({"belt": bn, "season": g34.SEASONS[s], "n_units": sd["n_units"], "mean_cos_sza": cosv[i], "U": point[i], "mean_alpha_before": denv[i]})
    res["sun_angle"] = {"belt_seasons": rows, **sun_regression({"point": point, "rep": rep}, np.where(np.isfinite(denv), denv, 1.0), cosv)}
    res["stability_label_applied"] = bool(not stable)
    res["meta"] = {"wall_seconds": time.time() - t0, "n_boot": N_BOOT, "seed": SEED}
    return res


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    t0 = time.time()
    d = load_json()
    if stage == "verify":
        v = verify()
        d["verification"] = jdump(v)
        for k, x in v.items():
            if isinstance(x, dict) and "passed" in x:
                print(f"VERIFY {k}: {'PASS' if x['passed'] else 'FAIL'}", flush=True)
        print(f"VERIFY overall: {'PASS' if v['passed'] else 'FAIL'}", flush=True)
        save_json(d)
        raise SystemExit(0 if v["passed"] else 1)
    if stage == "run":
        if not d.get("verification", {}).get("passed"):
            raise SystemExit("stored verification has not passed: run `verify` first")
        r = run()
        d.update(jdump(r))
        save_json(d)
        runlog.write(OD, {"inputs": ["data/extract/calipso_occ2_n", "data/extract/calipso_occ2_d", "data/raw/ceres_ebaf_ed4.2.1"]}, {"stage": "run", "wall_seconds": time.time() - t0})
        print(f"wrote {DEST} ({time.time() - t0:.0f} s)", flush=True)
        return
    raise SystemExit("usage: g40_lidar_closure.py verify | run")


if __name__ == "__main__":
    main()
