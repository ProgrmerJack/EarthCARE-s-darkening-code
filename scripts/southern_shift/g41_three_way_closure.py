"""G41: does the loss of cloud droplets account for the part of the CERES darkening that the lidar does not see?
(pre-registered in docs/analysis_plan.md, "G41", 2026-11-13T05:00:23Z)

Units: the G40 units (six belts x 12 thirty-degree sectors x 4 seasons, ocean; windows 2010-2014 and 2017-2020) with Delta-alpha and Delta-F_op (pooled
day + night) from the G40 functions, and Delta x_N = change of the mean ln N_d (Aqua MODIS myd08_m3 2.1 um primary and 3.7 um; VIIRS cldprop_snpp 2.1 um) by the
G37 unit aggregation (anomaly means, season-year blocks, valid fraction >= 0.60).
Model per belt: Delta-alpha = a + b Delta-F_op + c Delta-x_N (OLS; sector bootstrap), and pooled over the belts with one intercept per belt.
Also: a* = mean Delta-alpha - b_var mean Delta-F_op - c mean Delta-x_N with c imposed (0.034, 0.066; the tropical range for the tropical belts).

Stages (`python scripts/southern_shift/g41_three_way_closure.py verify | run`):
  verify  1 G40's U per belt and the G40 belt/window functions (placebo windows) reproduced; 2 G37's per-unit Delta-x_N and slope (0.080, 45-55 S, its own
          windows) reproduced by this script's aggregation, which is generalised to four seasons; 3 the tropical Twomey range fixed (from FBCT liquid amount and EBAF
          insolation only); 4 synthetic units with known a, b, c. No droplet quantity on the lidar windows and no joint fit of real data is computed.
  run     everything else; refuses to start unless the stored verification passed.
Choices not fixed by the registration are marked CHOICE.
Output: outputs/g41/three_way_closure.json, run_log.json
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, sys, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g24_property_budget as g24
import g34_ice_and_evenness as g34
import g36_lidar_step as g36
import g37_droplets_and_ice as g37
import g39_lidar_sectors as g39
import g40_lidar_closure as g40
from darkening.config import OUT
from darkening.grids import land_fraction_1deg
from darkening import runlog

warnings.filterwarnings("ignore", category=RuntimeWarning)
OD = OUT / "g41"
DEST = OD / "three_way_closure.json"
BELTS = g40.BELTS
BELT_NAMES = list(BELTS)
WIN_MAIN = {"before": (2010, 2014), "after": (2017, 2020)}
WIN_PLACEBO = {"before": (2010, 2012), "after": (2013, 2015)}
SEP_MAIN, SEP_PLACEBO = 6.5, 3.0              # years between window centres (mean of the window's season-year labels)
RETR = {"aqua21": ("myd08_m3", "std"), "aqua37": ("myd08_m3", "re37"), "viirs21": ("cldprop_snpp", "std")}
# CHOICE: seasons with unreliable retrieval dropped per belt (index into g34.SEASONS = DJF, MAM, JJA, SON)
DROP = {"50-60S": (2,), "40-50S": (2,), "20S-0": (), "0-20N": (), "40-50N": (0,), "50-60N": (0,)}
FRAC_MIN = g37.FRAC_MIN
UNITS_MIN = 30
TWOMEY_MID = (0.034, 0.066)
S_REF = 290.0
N_BOOT = 5000
SEED_OFF = {"aqua21": 1, "aqua37": 2, "viirs21": 3}
SEED = 20261113
LAT_ROWS = (-61.0, 59.0)                      # 1-degree rows (centres) loaded; covers every belt's EBAF rows
COLLINEAR = 0.7
REG_J, REG_S = 0.08016182012671756, 0.080      # G37 slope (aqua21, 45-55 S) committed / registered (rounded)


# ------------------------------------------------------------------------------------------------ io
def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    return o


def load_json():
    return json.loads(DEST.read_text()) if DEST.exists() else {}


def save_json(d):
    OD.mkdir(parents=True, exist_ok=True)
    DEST.write_text(json.dumps(clean(d), indent=1))


# ------------------------------------------------------------------------------------------------ droplet aggregation (G37 generalised to any seasons)
def year_masks4(have, win, seasons):
    return {s: {k: g37.complete_years(have, s, *win[k]) for k in ("before", "after")} for s in seasons}


def unit_changes4(x, wmask, ym, seasons):
    """g37.unit_changes (same anomaly, weights, season-year blocks, sector rule) for an arbitrary tuple of seasons. Returns dx, valid fraction (n_seasons, 12) and
    the number of season-years (n_seasons, 12, 2)."""
    used = np.zeros(g24.NT, bool)
    for s in seasons:
        for k in ("before", "after"):
            for y in ym[s][k]:
                used |= (g37.SIDX == s) & (g37.YLAB == y)
    xa = g37.anomalies(x, used)
    sec = (np.arange(360) // 30).astype(int)
    n = len(seasons)
    dx = np.full((n, 12), np.nan); vf = np.full((n, 12), np.nan); ny = np.zeros((n, 12, 2), int)
    for i, s in enumerate(seasons):
        for k in range(12):
            cols = sec == k
            w = wmask[:, cols]
            if w.sum() == 0:
                continue
            nval = ntot = 0
            val = {"before": [], "after": []}
            for kind in ("before", "after"):
                for y in ym[s][kind]:
                    m = np.flatnonzero((g37.SIDX == s) & (g37.YLAB == y))
                    a = xa[m][:, :, cols]
                    ok = np.isfinite(a) & (w > 0)[None]
                    ww = np.where(ok, w[None], 0.0)
                    nval += int(ok.sum()); ntot += int((w > 0).sum()) * m.size
                    if ww.sum() > 0:
                        val[kind].append(float((np.where(ok, a, 0.0) * ww).sum() / ww.sum()))
            ny[i, k] = [len(val["before"]), len(val["after"])]
            vf[i, k] = nval / ntot if ntot else np.nan
            if val["before"] and val["after"]:
                dx[i, k] = np.mean(val["after"]) - np.mean(val["before"])
    return dx, vf, ny


def rows_weights(lat, lf1, rng_e):
    """cos(lat) x ocean (land fraction < g34.LAND_MAX) x lat centre inside the belt's EBAF rows, on the loaded rows (the weights of g34.albedo_units / g37.belt_weights)."""
    lfs = lf1.sel(lat=slice(*LAT_ROWS))
    assert np.allclose(lfs.lat.values, lat), "land-fraction rows differ from the MODIS rows"
    return np.cos(np.deg2rad(lat))[:, None] * (lfs.values < g34.LAND_MAX) * ((lat > rng_e[0]) & (lat < rng_e[1]))[:, None]


def load_xN(src, pair, lat_sel=LAT_ROWS):
    f = g37.load_fields(src, pair, lat_sel=lat_sel)
    return {"xN": f["xN"], "have": f["have"], "lat": f["lat"]}


# ------------------------------------------------------------------------------------------------ lidar / albedo units for any windows
def belt_units_win(data, lf, eb, lf1, lo, hi, before, after):
    """g40.belt_units for other windows: the g39 window globals are set for the lidar call; Delta-alpha with explicit windows."""
    lat, lon = data["night"]["lat"], data["night"]["lon"]
    saved = (g39.BEFORE, g39.AFTER)
    g39.BEFORE, g39.AFTER = before, after
    try:
        lu, sums = g40.lidar_units_belt(data, lf, lo, hi)
    finally:
        g39.BEFORE, g39.AFTER = saved
    rng_e = g40.belt_ebaf(lat, lo, hi)
    ocean, allc = g40.belt_masks(lat, lon, lf, lo, hi)
    tab = g40.ebaf_units(eb, lf1, rng_e)
    da, a_before = g40.window_delta(tab["all"], before, after)
    cols = lu["pooled"]["columns"]
    u = {"da": da, "alpha_before": a_before, "S": tab["S"], "lu": lu, "sums": sums, "ebaf_rows": rng_e,
         "ocean_frac": np.array([m.sum() / max(a.sum(), 1) for m, a in zip(ocean, allc)]), "columns_before": cols["before"], "columns_after": cols["after"]}
    u["usable"] = g40.usable_mask(u)
    u["dF"] = lu["pooled"]["delta"]["F_op"]
    return u


def mean_insolation(u, usable):
    """Mean EBAF insolation (W m-2) of the usable units over the season-years of the two main windows."""
    y = g34.YEARS
    sel = ((y >= WIN_MAIN["before"][0]) & (y <= WIN_MAIN["before"][1])) | ((y >= WIN_MAIN["after"][0]) & (y <= WIN_MAIN["after"][1]))
    return float(np.mean(np.mean(u["S"][sel], 0)[usable]))


# ------------------------------------------------------------------------------------------------ the model
def design(dF, dx, belt, nb):
    U = len(dF)
    D = np.zeros((U, nb + 2))
    D[np.arange(U), belt] = 1.0
    D[:, nb], D[:, nb + 1] = dF, dx
    return D


def sector_counts(sec, n, seed):
    rng = np.random.default_rng(seed)
    secs = np.unique(sec)
    pick = rng.choice(secs, (n, secs.size), replace=True)
    C = np.zeros((n, 12))
    for k in range(secs.size):
        np.add.at(C, (np.arange(n), pick[:, k]), 1.0)
    return C


def pct(v, lo=2.5, hi=97.5):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return [float(np.percentile(v, lo)), float(np.percentile(v, hi))] if v.size else [float("nan")] * 2


def fit_model(da, dF, dx, belt, sec, nb, n_boot, seed):
    """OLS of da on belt intercepts, dF, dx over the units; sector bootstrap (units of a drawn sector enter with its multiplicity; sector draws shared by all belts).
    Returns the point estimate (beta (nb+2,), weighted means) and replicate arrays."""
    U = len(da)
    D = design(dF, dx, belt, nb)
    beta = np.linalg.lstsq(D, da, rcond=None)[0]
    C = sector_counts(sec, n_boot, seed)
    W = C[:, sec]                                           # (n, U)
    XtWX = np.einsum("nu,up,uq->npq", W, D, D)
    XtWy = np.einsum("nu,up,u->np", W, D, da)
    onehot = np.zeros((U, nb)); onehot[np.arange(U), belt] = 1.0
    zero_belts = ((W @ onehot) == 0).sum(1)
    rk = np.linalg.matrix_rank(XtWX)
    valid = rk >= (nb + 2 - zero_belts)
    bb = np.einsum("npq,nq->np", np.linalg.pinv(XtWX, hermitian=True), XtWy)
    bb[~valid] = np.nan
    sW = W.sum(1)
    rep = {"beta": bb, "m_da": (W @ da) / sW, "m_dF": (W @ dF) / sW, "m_dx": (W @ dx) / sW, "W": W, "n_valid": int(valid.sum())}
    pt = {"beta": beta, "m_da": float(da.mean()), "m_dF": float(dF.mean()), "m_dx": float(dx.mean())}
    return pt, rep


def summarize_fit(pt, rep, nb, alpha_before_mean, twomey, sep=SEP_MAIN):
    """Fitted a (mean of the belt intercepts weighted by units = mean da - b mF - c mx), b, c, terms, shares, remainder in % of albedo per decade, with intervals."""
    b, c = pt["beta"][nb], pt["beta"][nb + 1]
    a = pt["m_da"] - b * pt["m_dF"] - c * pt["m_dx"]
    rb, rc = rep["beta"][:, nb], rep["beta"][:, nb + 1]
    ra = rep["m_da"] - rb * rep["m_dF"] - rc * rep["m_dx"]
    rd, ro = rc * rep["m_dx"], rb * rep["m_dF"]
    f = 100.0 / alpha_before_mean * 10.0 / sep
    out = {"a": {"value": a, "ci95": pct(ra)}, "b": {"value": b, "ci95": pct(rb)}, "c": {"value": c, "ci95": pct(rc)},
           "mean_dalpha": {"value": pt["m_da"], "ci95": pct(rep["m_da"])}, "mean_dF_op": {"value": pt["m_dF"], "ci95": pct(rep["m_dF"])},
           "mean_dxN": {"value": pt["m_dx"], "ci95": pct(rep["m_dx"])},
           "terms": {"remainder": {"value": a, "ci95": pct(ra)}, "opaque": {"value": b * pt["m_dF"], "ci95": pct(ro)}, "droplet": {"value": c * pt["m_dx"], "ci95": pct(rd)}},
           "shares_of_mean_dalpha": {"remainder": {"value": a / pt["m_da"], "ci95": pct(ra / rep["m_da"])}, "opaque": {"value": b * pt["m_dF"] / pt["m_da"], "ci95": pct(ro / rep["m_da"])},
                                     "droplet": {"value": c * pt["m_dx"] / pt["m_da"], "ci95": pct(rd / rep["m_da"])}},
           "remainder_pct_of_albedo_per_decade": {"value": a * f, "ci95": [v * f for v in pct(ra)]}, "mean_alpha_before": alpha_before_mean,
           "n_boot_valid": rep["n_valid"]}
    out["verdict"] = verdict(out, twomey)
    return out


def verdict(fit, twomey):
    """Registered rules for a fitted (a, c)."""
    a, c = fit["a"], fit["c"]
    lo, hi = twomey
    c_pos = bool(c["ci95"][0] > 0)
    c_in = bool(0.5 * lo <= c["value"] <= 2 * hi)
    a_zero = bool(a["ci95"][0] <= 0 <= a["ci95"][1])
    a_below = bool(a["ci95"][1] < 0)
    c_zero = bool(c["ci95"][0] <= 0 <= c["ci95"][1])
    accounts = bool(c_pos and c_in and a_zero)
    stays = a_below
    no_carry = bool(c_zero and stays)
    if accounts:
        label = "droplets account for the unexplained part"
    elif no_carry:
        label = "droplets do not carry it (a remainder stays)"
    elif stays:
        label = "a remainder stays"
    else:
        label = "no verdict (terms listed)"
    return {"droplets_account": accounts, "remainder_stays": stays, "droplets_do_not_carry_it": no_carry, "label": label, "c_interval_above_zero": c_pos,
            "c_between_half_lower_and_twice_upper": c_in, "a_interval_includes_zero": a_zero, "twomey_range_used": [lo, hi]}


def a_star(da, dF, dx, belt, sec, rep, bvar, c0, nb, seed):
    """a* = mean da - b_var mean dF - c0 mean dx with c0 imposed; b_var per belt (slope, se) drawn from N(slope, se) in every replicate, the sector draws of `rep`."""
    rng = np.random.default_rng(seed + 7919)
    bd = np.stack([rng.normal(s, e, rep["W"].shape[0]) for s, e in bvar], 1)       # (n, nb)
    bu = bd[:, belt]                                                                # (n, U)
    W = rep["W"]
    num = W @ da - np.einsum("nu,u->n", W * bu, dF) - c0 * (W @ dx)
    ra = num / W.sum(1)
    b_pt = np.array([bvar[j][0] for j in range(nb)])[belt]
    pt = float(da.mean() - (b_pt * dF).mean() - c0 * dx.mean())
    return {"value": pt, "ci95": pct(ra), "c_imposed": c0}


# ------------------------------------------------------------------------------------------------ Twomey range for the tropical belts
def liquid_amount_clim(lf1, lidar_lat):
    """Liquid cloud amount (sum over the 42 FBCT types of amount_liq / 100, the `a` of G24) by calendar month, Jul 2003-Jun 2019, ocean cells, cos-lat weighted;
    returns {name: mean} for 40-60 S and 40-60 N over their sunlit months (g24.SUN), and for each belt over all months."""
    files = [f for f in g24._stack_files("fbct42_ta_4a") if g24.FB_T0.replace("-", "") <= f.name[-9:-3] <= g24.FB_T1.replace("-", "")]
    assert len(files) == 192, len(files)
    acc = np.zeros((12, 180, 360)); cnt = np.zeros(12)
    for f in files:
        ds = xr.open_dataset(f)
        al = np.nan_to_num(ds["amount_liq"].isel(time=0).values.astype(np.float64)) / 100.0
        ds.close()
        m = int(f.name[-5:-3]) - 1
        acc[m] += al.sum((0, 1)); cnt[m] += 1
    assert (cnt == 16).all(), cnt
    clim = acc / cnt[:, None, None]
    lat = np.arange(-89.5, 90, 1.0)
    oc = lf1.values < g34.LAND_MAX

    def zone(lo, hi, months):
        r = (lat > lo) & (lat < hi)
        w = np.cos(np.deg2rad(lat[r]))[:, None] * oc[r]
        return float(np.mean([(clim[m - 1][r] * w).sum() / w.sum() for m in months]))
    out = {"40-60S_sunlit": zone(-60, -40, g24.SUN["40-60S"]), "40-60N_sunlit": zone(40, 60, g24.SUN["40-60N"])}
    for bn in ("20S-0", "0-20N"):
        e = g40.belt_ebaf(lidar_lat, *BELTS[bn])
        out[bn] = zone(e[0], e[1], range(1, 13))
    return out


def tropical_twomey(lf1, S_belt, lidar_lat):
    la = liquid_amount_clim(lf1, lidar_lat)
    a_mid = 0.5 * (la["40-60S_sunlit"] + la["40-60N_sunlit"])
    ref = json.loads((OUT / "g24" / "property_budget.json").read_text())["samples"]["primary"]
    g24_sum_a = {b: ref[b]["K"]["sunlit_mean"]["sum_a"] for b in ("40-60S", "40-60N")}
    out = {"liquid_amount_fbct": la, "a_mid": a_mid, "g24_sum_a_sunlit": g24_sum_a, "mean_insolation_W_m2": S_belt, "S_ref_W_m2": S_REF, "belts": {}}
    for bn in BELT_NAMES:
        if bn in ("20S-0", "0-20N"):
            ratio = la[bn] / a_mid
            sk3 = [c * S_REF * (S_belt[bn] / S_REF) * ratio for c in TWOMEY_MID]          # W m-2 per unit ln N_d: (S K / 3)_mid x (S_belt / 290) x (a_belt / a_mid)
            c = [x / S_belt[bn] for x in sk3]                                              # converted to albedo with the belt's mean insolation
            out["belts"][bn] = {"liquid_amount_ratio": ratio, "SK3_W_m2": sk3, "c_range": c, "rule": "scaled from the mid-latitude range"}
        else:
            out["belts"][bn] = {"c_range": list(TWOMEY_MID), "rule": "registered mid-latitude range"}
    return out


# ------------------------------------------------------------------------------------------------ verification
def _belt_context():
    data = {l: g36.load_lidar(k) for l, k in g36.LIGHT.items()}
    lat, lon = data["night"]["lat"], data["night"]["lon"]
    lf = g36.lidar_land_fraction(lat, lon)
    eb = g34.ebaf()
    lf1 = land_fraction_1deg()
    return data, lf, eb, lf1


def verify_item1(ctx):
    data, lf, eb, lf1 = ctx
    ref = json.loads(g40.DEST.read_text())
    out, ok = {"belts": {}}, True
    S_belt = {}
    for bn, (lo, hi) in BELTS.items():
        u = g40.belt_units(data, lf, eb, lf1, lo, hi)
        us = g40.usable_mask(u)
        alb = g40.belt_albedo_monthly(eb, lf1, u["ebaf_rows"])
        bv = g40.b_var(u, alb, "pooled")
        dF = u["lu"]["pooled"]["delta"]["F_op"]
        U = float(np.mean(u["da"][us]) - bv["slope"] * np.mean(dF[us]))
        Uc = ref["belts"][bn]["closure"]["pooled"]["U"]["value"]
        # the same through this script's window-parametrised function at the main windows
        w = belt_units_win(data, lf, eb, lf1, lo, hi, WIN_MAIN["before"], WIN_MAIN["after"])
        dd = float(max(np.nanmax(np.abs(w["da"] - u["da"])), np.nanmax(np.abs(w["dF"] - dF))))
        same_mask = bool(np.array_equal(w["usable"], us))
        S_belt[bn] = mean_insolation(u, us)
        good = bool(abs(U - Uc) < 1e-12 and dd < 1e-12 and same_mask and int(us.sum()) == ref["belts"][bn]["n_usable_units"])
        out["belts"][bn] = {"U": U, "U_committed": Uc, "n_usable": int(us.sum()), "max_abs_diff_window_function": dd, "same_usable_mask": same_mask, "pass": good,
                            "b_var": bv["slope"]}
        ok &= good
        print(f"item 1 [{bn}] U {U:+.6f}  G40 {Uc:+.6f}  units {int(us.sum())}  window-function max|diff| {dd:.1e}  same mask {same_mask}  pass {good}", flush=True)
    reg = [-0.00593, -0.00425, -0.00176, -0.00192, -0.00409, -0.00275]
    reg_ok = all(abs(round(out["belts"][b]["U"], 5) - r) < 1e-12 for b, r in zip(BELT_NAMES, reg))
    print(f"item 1 [U rounded to 5 decimals equals the six values of the task: {reg}] {reg_ok}", flush=True)
    out["rounded_equals_task_values"] = bool(reg_ok)
    out["passed"] = bool(ok and reg_ok)
    return out, S_belt


def verify_item2(ctx):
    """G37's per-unit Delta x_N (45-55 S, its windows, DJF/MAM/SON) and slope reproduced by unit_changes4 and the row weights of this script."""
    data, lf, eb, lf1 = ctx
    ref = json.loads((OUT / "g37" / "droplets_and_ice.json").read_text())["run"]["belts"]["45-55S"]
    itimes, iarea = g34.load_ice()
    seasons = g37.SEAS_IDX
    out, ok = {}, True
    belt = g37.BELTS["45-55S"]
    for key, (src, pair), win in (("aqua21", RETR["aqua21"], g37.WIN_AQUA), ("aqua37", RETR["aqua37"], g37.WIN_AQUA), ("viirs21", RETR["viirs21"], g37.WIN_VIIRS)):
        L = load_xN(src, pair)
        ym = year_masks4(L["have"], win, seasons)
        w = rows_weights(L["lat"], lf1, belt)
        dx, vf, ny = unit_changes4(L["xN"], w, ym, seasons)
        # G37 units
        md, mv, n = 0.0, 0.0, 0
        for e in ref["units"]:
            i, k = g37.SEAS.index(e["season"]), e["sector_lon0"] // 30
            for mine, theirs, kind in ((dx[i, k], e[f"{key}_delta_xN"], "x"), (vf[i, k], e[f"{key}_valid_fraction"], "v")):
                if (theirs is None) != (not np.isfinite(mine)):
                    ok = False
                elif theirs is not None:
                    d = abs(mine - theirs); n += 1
                    if kind == "x":
                        md = max(md, d)
                    else:
                        mv = max(mv, d)
        if key == "aqua21":
            ymA = ym                                           # G37 uses the Aqua season-years for Delta-alpha in every variant
        da, _ = g37.alpha_ice(belt, ymA, eb, lf1, itimes, iarea)
        usable = np.isfinite(dx) & (vf >= FRAC_MIN)
        b = g37.ols(np.where(usable, dx, np.nan), da)
        want = ref["variants"][key]["slope_b_dalpha_on_dxN"]["b"]
        good = bool(md < 1e-12 and mv < 1e-12 and abs(b["b"] - want) < 1e-9 and n > 0)
        out[key] = {"max_abs_diff_dxN": md, "max_abs_diff_valid_fraction": mv, "n_compared": n, "slope": b["b"], "slope_committed": want, "n_units": b["n"], "pass": good}
        ok &= good
        print(f"item 2 [{key} 45-55S, G37 windows] {n} values, max|diff| dxN {md:.1e}, valid fraction {mv:.1e}; slope {b['b']:.5f} (G37 {want:.5f}) units {b['n']}  pass {good}", flush=True)
    reg_ok = bool(round(out["aqua21"]["slope"], 3) == REG_S and abs(out["aqua21"]["slope"] - REG_J) < 1e-9)
    print(f"item 2 [slope 0.080 at 45-55 S, aqua21] {out['aqua21']['slope']:.5f}  {reg_ok}", flush=True)
    out["slope_0.080_reproduced"] = reg_ok
    out["passed"] = bool(ok and reg_ok)
    return out


def verify_item3(ctx, S_belt):
    data, lf, eb, lf1 = ctx
    tw = tropical_twomey(lf1, S_belt, data["night"]["lat"])
    la = tw["liquid_amount_fbct"]
    near = all(abs(la[f"{h}_sunlit"] - tw["g24_sum_a_sunlit"][h]) < 0.05 for h in ("40-60S", "40-60N"))
    for h in ("40-60S", "40-60N"):
        print(f"item 3 [liquid amount {h}, sunlit months] this script {la[h + '_sunlit']:.4f}  G24 sum_a {tw['g24_sum_a_sunlit'][h]:.4f}", flush=True)
    for bn in ("20S-0", "0-20N"):
        t = tw["belts"][bn]
        print(f"item 3 [{bn}] liquid amount {la[bn]:.4f} (ratio to mid-latitude {t['liquid_amount_ratio']:.3f}), mean insolation {S_belt[bn]:.1f} W m-2, S K/3 {t['SK3_W_m2'][0]:.2f}-{t['SK3_W_m2'][1]:.2f} W m-2 "
              f"per unit ln N_d  ->  c range {t['c_range'][0]:.4f}-{t['c_range'][1]:.4f}", flush=True)
    print("item 3 [mean insolation of the units, all six belts] " + ", ".join(f"{b} {S_belt[b]:.0f}" for b in BELT_NAMES), flush=True)
    tw["passed"] = bool(near and all(np.isfinite(tw["belts"][b]["c_range"]).all() and tw["belts"][b]["c_range"][0] < tw["belts"][b]["c_range"][1] for b in BELT_NAMES))
    return tw


def synth_units(rng, a_belt, b, c, noise, nb=6, corr=0.3):
    belt, sec, dF, dx = [], [], [], []
    for j in range(nb):
        for s in range(4):
            for k in range(12):
                belt.append(j); sec.append(k)
    belt, sec = np.array(belt), np.array(sec)
    U = belt.size
    dF = 0.01 * rng.standard_normal(U)
    dx = -0.03 + 0.05 * (corr * dF / 0.01 + np.sqrt(1 - corr ** 2) * rng.standard_normal(U))
    da = np.asarray(a_belt)[belt] + b * dF + c * dx + noise * rng.standard_normal(U)
    return da, dF, dx, belt, sec


def verify_item4():
    out = {}
    rng = np.random.default_rng(41)
    a_belt, b, c = [-0.006, -0.004, -0.002, -0.002, -0.004, -0.003], 0.25, 0.05
    da, dF, dx, belt, sec = synth_units(rng, a_belt, b, c, 0.002)
    nb = 6
    # pooled with belt intercepts
    pt, rep = fit_model(da, dF, dx, belt, sec, nb, 2000, 1)
    s = summarize_fit(pt, rep, nb, 0.3, (0.034, 0.066))
    a_true = float(np.mean(np.asarray(a_belt)[belt]))
    pooled_ok = bool(s["b"]["ci95"][0] < b < s["b"]["ci95"][1] and s["c"]["ci95"][0] < c < s["c"]["ci95"][1] and s["a"]["ci95"][0] < a_true < s["a"]["ci95"][1]
                     and abs(s["c"]["value"] - c) < 0.01 and abs(s["a"]["value"] - a_true) < 0.0005)
    out["pooled_known_a_b_c"] = {"true": {"a": a_true, "b": b, "c": c}, "fit": {k: s[k] for k in ("a", "b", "c")}, "pass": pooled_ok}
    # the per-belt fits: every belt's point estimates near the truth and the intervals cover (belt-by-belt, 6 belts)
    cover, near = [], []
    for j in range(nb):
        m = belt == j
        p1, r1 = fit_model(da[m], dF[m], dx[m], np.zeros(m.sum(), int), sec[m], 1, 2000, 10 + j)
        s1 = summarize_fit(p1, r1, 1, 0.3, (0.034, 0.066))
        cover.append(bool(s1["a"]["ci95"][0] < a_belt[j] < s1["a"]["ci95"][1] and s1["c"]["ci95"][0] < c < s1["c"]["ci95"][1] and s1["b"]["ci95"][0] < b < s1["b"]["ci95"][1]))
        near.append(float(s1["c"]["value"] - c))
    out["per_belt_known_a_b_c"] = {"all_intervals_cover_truth": cover, "c_errors": near, "pass": bool(sum(cover) >= 5)}   # 6 belts x 3 parameters at 95 %: at least 5 belts fully covered
    # the bootstrap se of c agrees with the classical OLS se for iid units (sector-clustered draws of independent units)
    D = design(dF, dx, belt, nb)
    r_ = da - D @ pt["beta"]
    se_c = float(np.sqrt(np.linalg.inv(D.T @ D)[-1, -1] * (r_ @ r_) / (len(da) - D.shape[1])))
    bs_se = float(np.nanstd(rep["beta"][:, nb + 1], ddof=1))
    out["bootstrap_se_vs_ols_se_c"] = {"bootstrap": bs_se, "ols": se_c, "pass": bool(0.6 < bs_se / se_c < 1.5)}
    # a* with c imposed at the truth and b_var at the true b recovers a
    bvar = [(b, 0.01)] * nb
    ast = a_star(da, dF, dx, belt, sec, rep, bvar, c, nb, 5)
    out["a_star_at_true_c"] = {"a_star": ast, "true": a_true, "pass": bool(ast["ci95"][0] < a_true < ast["ci95"][1] and abs(ast["value"] - a_true) < 0.0005)}
    # c imposed wrong (0): a* absorbs the droplet term
    ast0 = a_star(da, dF, dx, belt, sec, rep, bvar, 0.0, nb, 5)
    out["a_star_at_c0_absorbs_droplet_term"] = {"a_star": ast0, "expected": float(a_true + c * np.mean(dx)), "pass": bool(abs(ast0["value"] - (a_true + c * np.mean(dx))) < 0.0005)}
    # verdict rules
    v = {}
    for name, (aa, cc) in {"droplets_only": (0.0, 0.05), "remainder_no_droplets": (-0.004, 0.0), "remainder_and_droplets": (-0.004, 0.05)}.items():
        d2, f2, x2, b2, s2 = synth_units(rng, [aa] * 6, b, cc, 0.0015)
        p2, r2 = fit_model(d2, f2, x2, b2, s2, 6, 1000, 3)
        v[name] = summarize_fit(p2, r2, 6, 0.3, (0.034, 0.066))["verdict"]["label"]
    out["verdicts"] = {**v, "pass": bool(v["droplets_only"] == "droplets account for the unexplained part" and v["remainder_no_droplets"].startswith("droplets do not carry")
                                         and v["remainder_and_droplets"] == "a remainder stays")}
    # collinear design: dx = dF -> flagged by |r| > 0.7
    r = float(np.corrcoef(dF, dF + 0.1 * dF.std() * rng.standard_normal(dF.size))[0, 1])
    out["collinearity_flag"] = {"r": r, "pass": bool(abs(r) > COLLINEAR)}
    # percent per decade
    pt1 = {"beta": np.array([0.0, 0.0, 0.0]), "m_da": -0.003, "m_dF": 0.0, "m_dx": 0.0}
    rp = {"beta": np.zeros((5, 3)), "m_da": np.full(5, -0.003), "m_dF": np.zeros(5), "m_dx": np.zeros(5), "W": np.ones((5, 2)), "n_valid": 5}
    pt1["beta"] = np.array([-0.003, 0.0, 0.0]); rp["beta"][:] = [-0.003, 0.0, 0.0]
    sp = summarize_fit(pt1, rp, 1, 0.20, (0.034, 0.066))
    exp = -0.003 / 0.20 * 100 * 10 / 6.5
    out["pct_per_decade"] = {"value": sp["remainder_pct_of_albedo_per_decade"]["value"], "expected": exp, "pass": bool(abs(sp["remainder_pct_of_albedo_per_decade"]["value"] - exp) < 1e-12)}
    # droplet aggregation with four seasons: an imposed step on one unit is returned
    have = np.ones(g24.NT, bool)
    ym = year_masks4(have, WIN_MAIN, (0, 1, 2, 3))
    x = np.zeros((g24.NT, 20, 360))
    msel = (g37.SIDX == 2) & (g37.YLAB >= 2017) & (g37.YLAB <= 2020)
    for t in np.flatnonzero(msel):
        x[t, :, 120:150] = -0.1
    x += np.arange(20)[None, :, None] * 0.01 + np.sin(g24.MON[:, None, None] * 0.5)
    dx4, vf4, ny4 = unit_changes4(x, np.ones((20, 360)), ym, (0, 1, 2, 3))
    exp4 = np.zeros((4, 12)); exp4[2, 4] = -0.1
    err = float(np.nanmax(np.abs(dx4 - exp4)))
    out["aggregation_4_seasons"] = {"max_abs_err": err, "n_years": [int(ny4[..., 0].min()), int(ny4[..., 1].min())], "pass": bool(err < 1e-12 and ny4[..., 0].min() == 5 and ny4[..., 1].min() == 4 and np.allclose(vf4, 1.0))}
    for k, vv in out.items():
        print(f"item 4 [{k}] {json.dumps(clean(vv))[:330]}", flush=True)
    out["passed"] = bool(all(v["pass"] for v in out.values() if isinstance(v, dict) and "pass" in v))
    return out


def verify():
    t0 = time.time()
    ctx = _belt_context()
    out = {}
    out["item1_g40_U_and_windows"], S_belt = verify_item1(ctx)
    out["item2_g37_dxN_and_slope"] = verify_item2(ctx)
    out["item3_twomey_range_fixed_before_fit"] = verify_item3(ctx, S_belt)
    out["item4_synthetic"] = verify_item4()
    out["passed"] = bool(all(v["passed"] for v in out.values() if isinstance(v, dict)))
    out["wall_seconds"] = time.time() - t0
    return out


# ------------------------------------------------------------------------------------------------ run
def fit_block(u_da, u_dF, u_dx, usable, ab, twomey, bvar, seed, n_boot=N_BOOT, sep=SEP_MAIN):
    """One belt, one retrieval: fit, terms, a* at c = 0.034 / 0.066 and at the belt's own range ends."""
    m = usable & np.isfinite(u_dx)
    n = int(m.sum())
    out = {"n_units": n}
    if n < 6:
        out["note"] = "too few units for a fit"
        return out, None
    s_idx = np.broadcast_to(np.arange(12)[None, :], m.shape)[m]
    da, dF, dx = u_da[m], u_dF[m], u_dx[m]
    belt = np.zeros(n, int)
    pt, rep = fit_model(da, dF, dx, belt, s_idx, 1, n_boot, seed)
    fit = summarize_fit(pt, rep, 1, float(np.mean(ab[m])), twomey, sep)
    out.update(fit)
    out["r_dxN_dF_op"] = float(np.corrcoef(dx, dF)[0, 1])
    out["collinear_abs_r_above_0.7"] = bool(abs(out["r_dxN_dF_op"]) > COLLINEAR)
    out["a_star"] = {}
    for c0 in sorted(set([TWOMEY_MID[0], TWOMEY_MID[1], twomey[0], twomey[1]])):
        a = a_star(da, dF, dx, belt, s_idx, rep, [bvar], c0, 1, seed)
        a["pct_of_albedo_per_decade"] = {"value": a["value"] * 100 / out["mean_alpha_before"] * 10 / sep, "ci95": [v * 100 / out["mean_alpha_before"] * 10 / sep for v in a["ci95"]]}
        out["a_star"][f"c={c0:.4f}"] = a
    lo, hi = twomey
    out["a_star_rule"] = {"ends_used": [lo, hi], "remainder_stays_under_twomey_slope": bool(out["a_star"][f"c={lo:.4f}"]["ci95"][1] < 0 and out["a_star"][f"c={hi:.4f}"]["ci95"][1] < 0)}
    out["verdict_applicable"] = bool(n >= UNITS_MIN)
    return out, (pt, rep, m)


def pooled_block(units, tw, bvars, seed, n_boot=N_BOOT, retr="aqua21"):
    """Pool the belts' usable units for one retrieval; one intercept per belt; common b and c."""
    names = [bn for bn in BELT_NAMES if units[bn][retr]["m"].sum() >= 1]
    da, dF, dx, belt, sec, ab = [], [], [], [], [], []
    for j, bn in enumerate(names):
        t = units[bn][retr]
        m = t["m"]
        da.append(units[bn]["da"][m]); dF.append(units[bn]["dF"][m]); dx.append(t["dx"][m]); belt.append(np.full(m.sum(), j)); ab.append(units[bn]["ab"][m])
        sec.append(np.broadcast_to(np.arange(12)[None, :], m.shape)[m])
    da, dF, dx, belt, sec, ab = (np.concatenate(v) for v in (da, dF, dx, belt, sec, ab))
    nb = len(names)
    n = da.size
    w = np.array([units[bn][retr]["m"].sum() for bn in names], float)
    tmy = tuple(float(np.sum([tw[bn]["c_range"][i] * w[j] for j, bn in enumerate(names)]) / w.sum()) for i in (0, 1))
    pt, rep = fit_model(da, dF, dx, belt, sec, nb, n_boot, seed)
    fit = summarize_fit(pt, rep, nb, float(ab.mean()), tmy)
    out = {"n_units": n, "belts": names, "n_units_by_belt": {bn: int(wj) for bn, wj in zip(names, w)}, "twomey_range_unit_weighted": list(tmy)}
    out.update(fit)
    out["belt_intercepts"] = {bn: float(pt["beta"][j]) for j, bn in enumerate(names)}
    out["r_dxN_dF_op"] = float(np.corrcoef(dx, dF)[0, 1])
    out["a_star"] = {}
    bvar = [bvars[bn] for bn in names]
    for c0 in sorted(set([TWOMEY_MID[0], TWOMEY_MID[1], tmy[0], tmy[1]])):
        a = a_star(da, dF, dx, belt, sec, rep, bvar, c0, nb, seed)
        a["pct_of_albedo_per_decade"] = {"value": a["value"] * 100 / out["mean_alpha_before"] * 10 / SEP_MAIN, "ci95": [v * 100 / out["mean_alpha_before"] * 10 / SEP_MAIN for v in a["ci95"]]}
        out["a_star"][f"c={c0:.4f}"] = a
    out["a_star_rule"] = {"ends_used": list(tmy), "remainder_stays_under_twomey_slope": bool(out["a_star"][f"c={tmy[0]:.4f}"]["ci95"][1] < 0 and out["a_star"][f"c={tmy[1]:.4f}"]["ci95"][1] < 0)}
    return out


def run():
    t0 = time.time()
    d = load_json()
    tw = d["verification"]["item3_twomey_range_fixed_before_fit"]["belts"]
    data, lf, eb, lf1 = _belt_context()
    # droplet fields (loaded once); windows for main and placebo
    F = {k: load_xN(*v) for k, v in RETR.items()}
    res = {"definitions": {"windows_main": WIN_MAIN, "windows_placebo": WIN_PLACEBO, "separation_years": {"main": SEP_MAIN, "placebo": SEP_PLACEBO},
                           "seasons_dropped": {b: [g34.SEASONS[s] for s in v] for b, v in DROP.items()}, "valid_fraction_min": FRAC_MIN, "units_min_for_verdict": UNITS_MIN,
                           "twomey_range": {b: tw[b]["c_range"] for b in BELT_NAMES}, "n_boot": N_BOOT, "seed": SEED,
                           "model": "delta alpha = a + b delta F_op + c delta x_N, OLS over the usable units; 95 % percentile intervals from 5000 sector resamples (units of a sector enter together; "
                                    "the same sector draws in all belts for the pooled fit)",
                           "a_star": "mean delta alpha - b_var mean delta F_op - c mean delta x_N, b_var (G40, pooled light) drawn from N(slope, se) in each replicate",
                           "retrievals": {"aqua21": "Aqua MODIS 2.1 um (primary)", "aqua37": "Aqua MODIS 3.7 um", "viirs21": "S-NPP VIIRS 2.1 um (CLDPROP)"}}, "belts": {}}
    store = {}
    for bi, (bn, (lo, hi)) in enumerate(BELTS.items()):
        seed = SEED + 100 * (bi + 1)
        B = {"lat_range": [lo, hi]}
        per = {}
        for tag, win, sep in (("main", WIN_MAIN, SEP_MAIN), ("placebo", WIN_PLACEBO, SEP_PLACEBO)):
            u = belt_units_win(data, lf, eb, lf1, lo, hi, win["before"], win["after"])
            keep = np.ones((4, 12), bool)
            for s in DROP[bn]:
                keep[s] = False
            rng_e = u["ebaf_rows"]
            alb = g40.belt_albedo_monthly(eb, lf1, rng_e)
            bv = g40.b_var(u, alb, "pooled")
            r = {"u": u, "bvar": (bv["slope"], bv["se"]), "keep": keep, "retr": {}}
            for key in RETR:
                f = F[key]
                ym = year_masks4(f["have"], win, (0, 1, 2, 3))
                w = rows_weights(f["lat"], lf1, rng_e)
                dx, vf, ny = unit_changes4(f["xN"], w, ym, (0, 1, 2, 3))
                ok = np.isfinite(dx) & (vf >= FRAC_MIN)
                r["retr"][key] = {"dx": np.where(ok, dx, np.nan), "vf": vf, "ny": ny, "m": u["usable"] & keep & ok}
            per[tag] = r
        main, plc = per["main"], per["placebo"]
        u = main["u"]
        B.update({"lidar_rows": belt_rows_list(data, lo, hi), "ebaf_rows": u["ebaf_rows"], "n_units_g40_usable": int(u["usable"].sum()), "n_units_after_season_drop": int((u["usable"] & main["keep"]).sum()),
                  "seasons_dropped": [g34.SEASONS[s] for s in DROP[bn]], "twomey_range": tw[bn]["c_range"], "twomey_rule": tw[bn]["rule"],
                  "mean_insolation_W_m2": mean_insolation(u, u["usable"]),
                  "b_var_pooled_light": {"slope": main["bvar"][0], "se": main["bvar"][1]}, "retrievals": {}, "placebo": {}})
        units_tab = []
        store[bn] = {"da": u["da"], "dF": u["dF"], "ab": u["alpha_before"]}
        for key in RETR:
            rm = main["retr"][key]
            blk, _ = fit_block(u["da"], u["dF"], rm["dx"], rm["m"], u["alpha_before"], tw[bn]["c_range"], main["bvar"], seed + SEED_OFF[key], N_BOOT)
            B["retrievals"][key] = blk
            store[bn][key] = {"m": rm["m"], "dx": rm["dx"]}
            rp = plc["retr"][key]
            pl, _ = fit_block(plc["u"]["da"], plc["u"]["dF"], rp["dx"], rp["m"], plc["u"]["alpha_before"], tw[bn]["c_range"], plc["bvar"], seed + 17, 2000, sep=SEP_PLACEBO)
            if "a" in pl:
                main_pyr = blk["a"]["value"] / SEP_MAIN if "a" in blk else float("nan")
                pyr = pl["a"]["value"] / SEP_PLACEBO
                pl["remainder_per_year_of_separation"] = {"placebo": pyr, "placebo_ci95": [v / SEP_PLACEBO for v in pl["a"]["ci95"]], "main": main_pyr,
                                                          "abs_placebo_at_least_abs_main": bool(abs(pyr) >= abs(main_pyr)) if np.isfinite(main_pyr) else None,
                                                          "same_sign": bool(np.sign(pyr) == np.sign(main_pyr)) if np.isfinite(main_pyr) else None}
            B["placebo"][key] = {k: pl[k] for k in pl if k in ("n_units", "a", "b", "c", "mean_dalpha", "mean_dF_op", "mean_dxN", "remainder_per_year_of_separation", "note", "remainder_pct_of_albedo_per_decade")}
        for e in range(48):
            s, k = divmod(e, 12)
            row = {"season": g34.SEASONS[s], "sector_lon0": 30 * k, "g40_usable": bool(u["usable"][s, k]), "season_kept": bool(main["keep"][s, k]), "dalpha": u["da"][s, k], "dF_op": u["dF"][s, k]}
            for key in RETR:
                row[f"dxN_{key}"] = main["retr"][key]["dx"][s, k]
                row[f"valid_fraction_{key}"] = main["retr"][key]["vf"][s, k]
                row[f"used_{key}"] = bool(main["retr"][key]["m"][s, k])
            units_tab.append(row)
        B["units"] = units_tab
        # flags across retrievals
        cs = {k: B["retrievals"][k]["c"]["value"] for k in RETR if "c" in B["retrievals"][k]}
        B["retrieval_dependence"] = {"c_by_retrieval": cs, "retrieval_dependent": bool(len(cs) >= 2 and len({int(np.sign(v)) for v in cs.values()}) > 1),
                                     "rule": "the fitted c differs in sign among the 2.1 um, 3.7 um and VIIRS retrievals"}
        res["belts"][bn] = B
        bp = B["retrievals"]["aqua21"]
        if "a" in bp:
            print(f"[{bn}] n {bp['n_units']}  mean da {bp['mean_dalpha']['value']:+.5f} dF {bp['mean_dF_op']['value']:+.5f} dx {bp['mean_dxN']['value']:+.4f}  "
                  f"c {bp['c']['value']:+.4f} {bp['c']['ci95']}  a {bp['a']['value']:+.5f} {bp['a']['ci95']}  -> {bp['verdict']['label']}", flush=True)
        for key in ("aqua37", "viirs21"):
            bk = B["retrievals"][key]
            if "a" in bk:
                print(f"     {key}: n {bk['n_units']}  c {bk['c']['value']:+.4f} {bk['c']['ci95']}  a {bk['a']['value']:+.5f}", flush=True)
    # pooled
    res["pooled"] = {}
    bvars = {bn: tuple(res["belts"][bn]["b_var_pooled_light"].values()) for bn in BELT_NAMES}
    for key in RETR:
        res["pooled"][key] = pooled_block(store, tw, bvars, SEED + 9000, N_BOOT, key)
        p = res["pooled"][key]
        print(f"[pooled {key}] n {p['n_units']}  c {p['c']['value']:+.4f} {p['c']['ci95']}  b {p['b']['value']:+.3f}  a {p['a']['value']:+.5f} {p['a']['ci95']}  -> {p['verdict']['label']}", flush=True)
    res["pooled_retrieval_dependence"] = {"c": {k: res["pooled"][k]["c"]["value"] for k in RETR},
                                          "retrieval_dependent": bool(len({int(np.sign(res["pooled"][k]["c"]["value"])) for k in RETR}) > 1)}
    # common remainder
    res["common_remainder"] = common_remainder(res)
    res["priors"] = {"registered": "droplets account for it in the two northern belts; a remainder stays in the south and the tropics under the Twomey slope",
                     "northern_belts_droplets_account_aqua21": {bn: res["belts"][bn]["retrievals"]["aqua21"].get("verdict", {}).get("droplets_account") for bn in ("40-50N", "50-60N")},
                     "southern_and_tropical_belts_remainder_under_twomey_aqua21": {bn: res["belts"][bn]["retrievals"]["aqua21"].get("a_star_rule", {}).get("remainder_stays_under_twomey_slope")
                                                                                    for bn in ("50-60S", "40-50S", "20S-0", "0-20N")}}
    res["meta"] = {"wall_seconds": time.time() - t0}
    return res


def belt_rows_list(data, lo, hi):
    return g40.belt_rows(data["night"]["lat"], lo, hi).tolist()


def common_remainder(res):
    """If a remainder stays (fitted a, interval below zero, >= 30 units, 2.1 um) in at least four belts: max - min of the % of albedo per decade against the mean's size."""
    rows = {}
    for bn in BELT_NAMES:
        b = res["belts"][bn]["retrievals"]["aqua21"]
        if "a" in b:
            rows[bn] = {"n_units": b["n_units"], "pct_per_decade": b["remainder_pct_of_albedo_per_decade"]["value"], "stays": bool(b["verdict_applicable"] and b["verdict"]["remainder_stays"])}
    out = {"per_belt": rows}
    st = [v["pct_per_decade"] for v in rows.values() if v["stays"]]
    out["n_belts_where_remainder_stays"] = len(st)
    if len(st) >= 4:
        mean, spread = float(np.mean(st)), float(max(st) - min(st))
        out.update({"mean": mean, "max_minus_min": spread, "verdict": "common to the belts" if spread < abs(mean) else "not common to the belts"})
    else:
        out["verdict"] = "not evaluated (a remainder stays in fewer than four belts)"
    allv = [v["pct_per_decade"] for v in rows.values()]
    out["descriptive_all_belts"] = {"values": {k: v["pct_per_decade"] for k, v in rows.items()}, "mean": float(np.mean(allv)), "max_minus_min": float(max(allv) - min(allv)),
                                    "spread_below_mean_in_size": bool(max(allv) - min(allv) < abs(np.mean(allv))), "note": "all six belts irrespective of unit count and verdict; descriptive only"}
    return out


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    t0 = time.time()
    d = load_json()
    if stage == "verify":
        v = verify()
        d["verification"] = clean(v)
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
        d.update(clean(r))
        save_json(d)
        runlog.write(OD, {"inputs": ["data/extract/calipso_occ2_n", "data/extract/calipso_occ2_d", "data/raw/ceres_ebaf_ed4.2.1", "data/extract/myd08_m3", "data/extract/cldprop_snpp",
                                      "outputs/g40/lidar_closure.json", "outputs/g37/droplets_and_ice.json"]}, {"stage": "run", "wall_seconds": time.time() - t0})
        print(f"wrote {DEST} ({time.time() - t0:.0f} s)", flush=True)
        return
    raise SystemExit("usage: g41_three_way_closure.py verify | run")


if __name__ == "__main__":
    main()
