"""G37: does the loss of cloud droplets at the southern shift follow the Antarctic sea-ice retreat, and does the darkening follow the
droplets? (pre-registered in docs/analysis_plan.md, "G37", 2026-11-12T15:49:01Z)

Units: 12 thirty-degree longitude sectors x 3 seasons (DJF, MAM, SON), ocean 1-degree cells of 45-55 S (sensitivity belts 40-45 S, 50-60 S).
Per unit: change of the mean ln N_d (Aqua MODIS 2.1 um primary, 3.7 um, VIIRS), ln r_e, ln tau; of the EBAF all-sky albedo; of the sea-ice area of
the sector (G34 functions); of the liquid retrieval fraction. Statistics: r1 = corr(dxN, dI), r2 = corr(dalpha, dxN), r0 = corr(dalpha, dI),
partial r0|N, rotation x season-permutation nulls (71), slope b of dalpha on dxN, verdicts.

Stages (`python scripts/southern_shift/g37_droplets_and_ice.py verify [1 2 3] | run`):
  verify  item 1 (G34 r and per-unit Delta-alpha / Delta-I reproduced from its functions), item 2 (G24 band trend of x_N from the G24 code;
          my 1-degree loader against the G24 5-degree features), item 3 (synthetic checks of the unit aggregation and the statistics).
          No droplet quantity by sector is computed. Writes "verification" of outputs/g37/droplets_and_ice.json.
  run     everything else; refuses to start unless all three stored verification items passed.
Choices not fixed by the registration are marked CHOICE.
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import itertools, json, sys, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats as sps

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g24_property_budget as g24
import g34_ice_and_evenness as g34
from darkening.config import OUT
from darkening.grids import land_fraction_1deg
from darkening import runlog

warnings.filterwarnings("ignore", category=RuntimeWarning)
OD = OUT / "g37"
DEST = OD / "droplets_and_ice.json"
SEAS_IDX = (0, 1, 3)                                    # DJF, MAM, SON of g34.SEASONS (JJA dropped)
SEAS = ("DJF", "MAM", "SON")
WIN_AQUA = {"before": (2003, 2014), "after": (2017, 2021)}
WIN_VIIRS = {"before": (2012, 2015), "after": (2017, 2021)}      # season-years that are complete inside the VIIRS record (CHOICE)
BELTS = {"45-55S": (-55.0, -45.0), "40-45S": (-45.0, -40.0), "50-60S": (-60.0, -50.0)}
FRAC_MIN = 0.60
UNITS_MIN = 30
TWOMEY = (0.034, 0.066)
SECTORS = np.arange(12) * 30
LAT_SEL = (-60.0, -40.0)                                # 1-degree rows used (centres -59.5 ... -40.5)
TOL_R, TOL_X = 6e-4, 0.005
REG_R, REG_XN = 0.635, -2.941


def jdump(o):
    return json.loads(json.dumps(o, default=float))


def load_json():
    return json.loads(DEST.read_text()) if DEST.exists() else {}


def save_json(d):
    OD.mkdir(parents=True, exist_ok=True)
    DEST.write_text(json.dumps(d, indent=1, default=float))


def require_all():
    v = load_json().get("verification", {})
    bad = [i for i in (1, 2, 3) if not v.get(f"item{i}", {}).get("passed")]
    if bad:
        raise SystemExit(f"stored verification items {bad} have not passed: run `verify` first")


# ------------------------------------------------------------------------------------------------ calendar helpers
SIDX, YLAB = g34.season_year(g24.MASTER)                 # DJF labelled by the year of its January and February (G34)


def complete_years(have, s, y0, y1):
    """Season-years of season index s with label y0..y1 whose three months are all present in `have` (data files)."""
    out = []
    for y in range(y0, y1 + 1):
        sel = (SIDX == s) & (YLAB == y)
        if sel.sum() == 3 and have[sel].all():
            out.append(y)
    return out


def year_masks(have, win):
    """{season index: {'before': [years], 'after': [years]}}"""
    return {s: {k: complete_years(have, s, *win[k]) for k in ("before", "after")} for s in SEAS_IDX}


# ------------------------------------------------------------------------------------------------ droplet fields
def load_fields(src_dir, pair, extra=None, lat_sel=LAT_SEL):
    """1-degree fields of the ocean rows lat_sel from the g24 stack reader: dict of float64 (NT, L, 360) xN/xr/xtau (NaN where no retrieval,
    validity and N_d as g24.pair_1deg) and the optional extra raw fields; plus `have` and the latitudes."""
    tau_v, re_v = g24.PAIRS[pair]
    names = [tau_v, re_v] + ([extra] if extra else [])
    st, have = g24.load_stack(src_dir, names)
    lat = np.arange(-89.5, 90, 1.0)
    rows = (lat > lat_sel[0]) & (lat < lat_sel[1])
    valid, lg, _ = g24.pair_1deg(st[tau_v][:, rows], st[re_v][:, rows])
    out = {"xN": lg["xN"], "xr": lg["xr"], "xtau": lg["xtau"], "have": have, "lat": lat[rows], "valid": valid}
    if extra:
        out["extra"] = np.asarray(st[extra][:, rows], np.float64)
    return out


def anomalies(x, used):
    """x (T, L, 360) -> anomaly about the per-cell calendar-month mean over the months of `used` (bool (T,)); NaN outside `used`."""
    out = np.full(x.shape, np.nan)
    for m in range(1, 13):
        sel = used & (g24.MON == m)
        if sel.any():
            out[sel] = x[sel] - np.nanmean(x[sel], 0)
    return out


def unit_changes(x, wmask, ym, anomaly=True):
    """Per-unit change of the mean of x (T, L, 360; NaN = no value) between the 'before' and 'after' season-years of `ym`.
    wmask (L, 360): cos(lat) weight x belt-ocean mask. Season-year value = weighted mean over the valid cell-months of its 3 months and the
    cells of the sector; window value = mean over its season-years; change = after - before. anomaly=True: x first minus the per-cell
    calendar-month mean over all used months (CHOICE: removes changes of which cells are valid; the raw mean is reported as a sensitivity).
    Returns dx (3,12), valid fraction (3,12) of ocean cell-months over all used season-years, number of season-years (3,12,2)."""
    used = np.zeros(g24.NT, bool)
    for s in SEAS_IDX:
        for k in ("before", "after"):
            for y in ym[s][k]:
                used |= (SIDX == s) & (YLAB == y)
    xa = anomalies(x, used) if anomaly else np.where(used[:, None, None], x, np.nan)
    sec = (np.arange(360) // 30).astype(int)                                   # longitude centre 0.5 + i -> sector i // 30 (as g34: lon // 30)
    dx = np.full((3, 12), np.nan); vf = np.full((3, 12), np.nan); ny = np.zeros((3, 12, 2), int)
    for i, s in enumerate(SEAS_IDX):
        for k in range(12):
            cols = sec == k
            w = wmask[:, cols]
            if w.sum() == 0:
                continue
            nval = ntot = 0
            val = {"before": [], "after": []}
            for kind in ("before", "after"):
                for y in ym[s][kind]:
                    m = np.flatnonzero((SIDX == s) & (YLAB == y))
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


def belt_weights(lat, lf, belt):
    """cos(lat) x (ocean = ERA5 land fraction < g34.LAND_OCEAN as G34) x (lat inside the belt) on the loaded rows."""
    lo, hi = belt
    lfs = lf.sel(lat=slice(*LAT_SEL))
    assert np.allclose(lfs.lat.values, lat), "land-fraction rows differ from the MODIS rows"
    oc = (lfs.values < g34.LAND_MAX)
    inb = (lat > lo) & (lat < hi)
    return np.cos(np.deg2rad(lat))[:, None] * oc * inb[:, None]


# ------------------------------------------------------------------------------------------------ albedo and ice per unit
def alpha_ice(belt, ym, eb, lf, itimes, iarea):
    """Delta-alpha (3,12) and Delta-I (3,12, relative change of the sector's ice area, same season) with the G34 functions and the season-years
    of ym (list of years per season and window); NaN where the ice base is not positive."""
    tm, R, S = g34.albedo_units(belt, eb, lf)
    alpha = g34.season_table(tm, R) / g34.season_table(tm, S)                   # (21, 4, 12)
    ice = g34.season_table(itimes, iarea)
    yi = {y: i for i, y in enumerate(g34.YEARS)}
    da = np.full((3, 12), np.nan); di = np.full((3, 12), np.nan)
    for i, s in enumerate(SEAS_IDX):
        b = [yi[y] for y in ym[s]["before"]]; a = [yi[y] for y in ym[s]["after"]]
        da[i] = alpha[a, s].mean(0) - alpha[b, s].mean(0)
        base = ice[b, s].mean(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            di[i] = np.where(base > 0, (ice[a, s].mean(0) - base) / np.where(base > 0, base, np.nan), np.nan)
    return da, di


# ------------------------------------------------------------------------------------------------ statistics
def pcorr(da, di, dn):
    ok = np.isfinite(da) & np.isfinite(di) & np.isfinite(dn)
    if ok.sum() < 4:
        return float("nan")
    r0, r1, r2 = g34.corr(da[ok], di[ok]), g34.corr(dn[ok], di[ok]), g34.corr(da[ok], dn[ok])
    return float((r0 - r1 * r2) / np.sqrt((1 - r1 ** 2) * (1 - r2 ** 2)))


def null_ops():
    """All 12 sector rotations x 6 season permutations of the 3 seasons, identity excluded: 71 operations on an array (3, 12)."""
    return [(s, p) for s in range(12) for p in itertools.permutations(range(3)) if not (s == 0 and p == (0, 1, 2))]


def apply_op(a, op):
    s, p = op
    return np.roll(a[list(p)], s, axis=1)


def null_block(obs, f, second):
    """f(second_variant) -> statistic; nulls apply every operation to `second`. p one-sided = (1 + #null >= obs) / (n_null + 1)."""
    nl = np.array([f(apply_op(second, op)) for op in null_ops()])
    fin = nl[np.isfinite(nl)]
    return {"obs": obs, "n_null": int(nl.size), "n_null_finite": int(fin.size), "null_mean": float(fin.mean()), "null_sd": float(fin.std(ddof=1)),
            "null_min": float(fin.min()), "null_q025": float(np.quantile(fin, 0.025)), "null_median": float(np.median(fin)),
            "null_q975": float(np.quantile(fin, 0.975)), "null_max": float(fin.max()),
            "p_one_sided": float((1 + np.sum(fin >= obs)) / (nl.size + 1)), "p_two_sided": float((1 + np.sum(np.abs(fin) >= abs(obs))) / (nl.size + 1)),
            "null_values": [float(v) for v in nl]}


def ols(dn, da):
    ok = np.isfinite(dn) & np.isfinite(da)
    x, y = dn[ok], da[ok]
    n = int(ok.sum())
    if n < 4 or x.std() == 0:
        return {"b": float("nan"), "ci95_lo": float("nan"), "ci95_hi": float("nan"), "n": n}
    fit = sps.linregress(x, y)
    t = sps.t.ppf(0.975, n - 2)
    return {"b": float(fit.slope), "se": float(fit.stderr), "ci95_lo": float(fit.slope - t * fit.stderr), "ci95_hi": float(fit.slope + t * fit.stderr),
            "intercept": float(fit.intercept), "n": n, "interval": "ordinary least squares t interval, n - 2 degrees of freedom, units treated as independent"}


def verdicts(r1b, r2b, rp, r0, b):
    link1 = bool(r1b["obs"] > 0 and r1b["p_one_sided"] < 0.05)
    link2 = bool(r2b["obs"] > 0 and r2b["p_one_sided"] < 0.05)
    half = bool(abs(rp) < 0.5 * abs(r0)) if np.isfinite(rp) and np.isfinite(r0) else False
    inb = bool(0.5 * TWOMEY[0] <= b["b"] <= 2 * TWOMEY[1]) if np.isfinite(b["b"]) else False
    if link1 and link2 and half and inb:
        cat = "droplet route"
    elif not link1 and not link2:
        cat = "chain not supported"
    else:
        cat = f"links as they fall: droplet loss follows the ice = {link1}, darkening follows the droplets = {link2}"
    return {"link1_droplet_loss_follows_ice": link1, "link2_darkening_follows_droplets": link2, "partial_below_half_r0": half,
            "b_between_half_low_and_twice_high": inb, "b_range_checked": [0.5 * TWOMEY[0], 2 * TWOMEY[1]], "category": cat}


def stat_block(da, di, dn, dfrac=None):
    """da, di, dn (3,12) with NaN where a unit is not usable; the common finite set is used for every statistic."""
    ok = np.isfinite(da) & np.isfinite(di) & np.isfinite(dn)
    da, di, dn = (np.where(ok, v, np.nan) for v in (da, di, dn))
    out = {"n_usable_units": int(ok.sum())}
    if ok.sum() < 5:
        return out | {"error": "too few units"}
    r1, r2, r0 = g34.corr(dn, di), g34.corr(da, dn), g34.corr(da, di)
    rp = pcorr(da, di, dn)
    b1 = null_block(r1, lambda v: g34.corr(dn, v), di)
    b2 = null_block(r2, lambda v: g34.corr(da, v), dn)
    b0 = null_block(r0, lambda v: g34.corr(da, v), di)
    bp = null_block(rp, lambda v: pcorr(da, v, dn), di)
    b = ols(dn, da)
    out |= {"r1_dxN_dI": b1, "r2_dalpha_dxN": b2, "r0_dalpha_dI": b0, "partial_r0_given_N": bp, "slope_b_dalpha_on_dxN": b,
            "verdicts": verdicts(b1, b2, rp, r0, b), "expected_b_range": list(TWOMEY)}
    out["approach_wrong"] = {"fewer_than_30_usable_units": bool(ok.sum() < UNITS_MIN), "r0_not_positive": bool(not r0 > 0),
                             "r_dxN_dfrac": None if dfrac is None else g34.corr(np.where(ok, dn, np.nan), np.where(ok, dfrac, np.nan)),
                             "abs_r_dxN_dfrac_above_0.5": None if dfrac is None else bool(abs(g34.corr(np.where(ok, dn, np.nan), np.where(ok, dfrac, np.nan))) > 0.5)}
    return out


def means(a):
    return {"by_sector_lon0": {int(l): float(v) for l, v in zip(SECTORS, np.nanmean(a, 0))}, "by_season": {s: float(v) for s, v in zip(SEAS, np.nanmean(a, 1))},
            "mean_all": float(np.nanmean(a))}


# ------------------------------------------------------------------------------------------------ verification
def verify_item1():
    """G34 reproduced: r (45-55 S, 2017-2023, same season) from part_a() against 0.635 and the committed JSON; and this script's alpha_ice() on
    G34's windows against G34's per-unit Delta-alpha / Delta-I."""
    com = json.loads((OUT / "g34" / "ice_and_evenness.json").read_text())["A"]["belts"]["45-55S"]["main_2017_2023"]
    A = g34.part_a()
    pm = A["belts"]["45-55S"]["main_2017_2023"]
    r, nu = pm["same_season"]["r"], pm["same_season"]["n_units"]
    out = {"r_reproduced": r, "r_committed": com["same_season"]["r"], "r_registered": REG_R, "n_units": nu}
    ok = abs(r - REG_R) <= TOL_R and abs(r - com["same_season"]["r"]) < 1e-9 and nu == 48
    print(f"item 1 [G34 r, 45-55S 2017-2023 same season] reproduced {r:.4f}  registered {REG_R}  committed {com['same_season']['r']:.4f}  units {nu}  pass {ok}", flush=True)
    eb, lf = g34.ebaf(), land_fraction_1deg()
    itimes, iarea = g34.load_ice()
    ym = {s: {"before": list(range(2003, 2015)), "after": list(range(2017, 2024))} for s in SEAS_IDX}
    da, di = alpha_ice(BELTS["45-55S"], ym, eb, lf, itimes, iarea)
    units = {(u["season"], u["sector_lon0"]): u for u in pm["units"]}
    md = mi = 0.0
    n = 0
    for i, s in enumerate(SEAS_IDX):
        for k in range(12):
            u = units[(g34.SEASONS[s], k * 30)]
            for mine, theirs, key in ((da[i, k], u["delta_alpha"], "a"), (di[i, k], u["delta_ice_same"], "i")):
                if np.isnan(theirs) != np.isnan(mine):
                    ok = False
                elif np.isfinite(theirs):
                    d = abs(mine - theirs); n += 1
                    if key == "a": md = max(md, d)
                    else: mi = max(mi, d)
    out |= {"alpha_ice_helper_max_abs_diff_alpha": md, "alpha_ice_helper_max_abs_diff_ice": mi, "n_compared": n}
    ok2 = bool(md < 1e-12 and mi < 1e-12 and n > 0)
    print(f"item 1 [alpha_ice helper vs G34 units] {n} values compared, max |diff| alpha {md:.2e} ice {mi:.2e}  pass {ok2}", flush=True)
    out["passed"] = bool(ok and ok2)
    return out


def verify_item2():
    """G24 band trend of x_N (40-60 S, primary sample) from the G24 code against -2.941 % per decade and the committed JSON; this script's
    1-degree loader (rows 60-40 S) rebuilt into 5-degree box means against the G24 features."""
    ref = json.loads((OUT / "g24" / "property_budget.json").read_text())["samples"]["primary"]["40-60S"]
    F = g24.get_feat("myd08", "std")
    sp = g24.SPECS["primary"]
    b = "40-60S"
    smask = g24.sample_mask(sp["t0"], sp["t1"], g24.SUN[b])
    boxes = g24.box_set(F["valid5"], smask, g24.cand_boxes(sp["lf"]) & g24.BAND2D[b])
    got = g24.tr(g24.swin(g24.bseries(g24.anomaly(F["xN"], smask, boxes), boxes, b), sp["t0"], sp["t1"]), 100.0)
    want = ref["trends_pct_per_dec"]["x_N"]["slope"]
    ok = bool(abs(got["slope"] - REG_XN) <= TOL_X and abs(got["slope"] - want) <= TOL_X and int(boxes.sum()) == ref["n_boxes"])
    print(f"item 2 [G24 x_N trend 40-60S primary] reproduced {got['slope']:+.4f}  registered {REG_XN:+.3f}  committed {want:+.4f}  boxes {int(boxes.sum())}/{ref['n_boxes']}  pass {ok}", flush=True)
    L = load_fields("myd08_m3", "std")
    full = np.full((g24.NT, 180, 360), np.nan); vfull = np.zeros((g24.NT, 180, 360), bool)
    rows = np.flatnonzero((np.arange(-89.5, 90, 1.0) > LAT_SEL[0]) & (np.arange(-89.5, 90, 1.0) < LAT_SEL[1]))
    full[:, rows] = L["xN"]; vfull[:, rows] = L["valid"]
    cnt = np.rint(g24.to5np(vfull.astype(np.float64)) * 25.0)
    x5 = np.where(cnt >= g24.NVALID_MIN, g24.to5np(full), np.nan)
    same_valid = bool(np.array_equal(cnt[:, :4] >= g24.NVALID_MIN, F["valid5"][:, :4]))
    d = np.nanmax(np.abs(x5[:, :4] - F["xN"][:, :4]))
    same_nan = bool(np.array_equal(np.isnan(x5[:, :4]), np.isnan(F["xN"][:, :4])))
    ok2 = bool(same_valid and same_nan and d < 1e-12 and np.array_equal(L["have"], F["have"]))
    print(f"item 2 [loader rows 60-40S -> 5-degree boxes vs G24 features] same validity {same_valid}, same NaN pattern {same_nan}, max |diff| {d:.2e}, same month set {np.array_equal(L['have'], F['have'])}  pass {ok2}", flush=True)
    return {"x_N_trend_pct_per_dec": got, "registered": REG_XN, "committed": want, "n_boxes": int(boxes.sum()), "n_boxes_g24": ref["n_boxes"],
            "loader_max_abs_diff": float(d), "loader_same_validity": same_valid, "loader_same_nan": same_nan, "passed": bool(ok and ok2)}


def verify_item3():
    """Synthetic checks (no data): unit aggregation recovers an imposed step; null set; partial correlation; slope."""
    out, ok = {}, True
    # (a) aggregation: -0.1 imposed on sector 2 (60-90 E), MAM, season-years 2017-2021; everything valid; noise-free
    have = np.ones(g24.NT, bool)
    ym = year_masks(have, WIN_AQUA)
    x = np.zeros((g24.NT, 20, 360))
    msel = (SIDX == 1) & (YLAB >= 2017) & (YLAB <= 2021)
    for t in np.flatnonzero(msel):
        x[t, :, 60:90] = -0.1
    # a seasonal cycle and a spatial pattern must not matter
    x += (np.arange(20)[None, :, None] * 0.01 + np.sin(g24.MON[:, None, None] * 0.5))
    w = np.ones((20, 360))
    dx, vf, ny = unit_changes(x, w, ym)
    exp = np.zeros((3, 12)); exp[1, 2] = -0.1
    err = float(np.nanmax(np.abs(dx - exp)))
    a_ok = bool(err < 1e-12 and np.allclose(vf, 1.0) and ny[..., 0].min() >= 11 and ny[0, 0, 1] == 5)
    out["aggregation"] = {"max_abs_err": err, "valid_fraction_all_one": bool(np.allclose(vf, 1.0)), "n_years_before_min": int(ny[..., 0].min()),
                          "n_years_after_DJF": int(ny[0, 0, 1]), "pass": a_ok}
    # DJF labelling: DJF 2003 (Dec 2002 + Jan-Feb 2003) is in the 'before' list
    djf = [y for y in ym[0]["before"]]
    a_ok &= bool(djf[0] == 2003 and djf[-1] == 2014)
    # a missing month removes its season-year; a missing-data half removes valid fraction
    h2 = have.copy(); h2[np.flatnonzero((g24.MON == 4) & (YLAB == 2005))] = False
    ym2 = year_masks(h2, WIN_AQUA)
    a_ok &= bool(2005 not in ym2[1]["before"] and 2005 in ym2[0]["before"])
    xh = x.copy(); xh[:, :, :180] = np.nan
    _, vf2, _ = unit_changes(xh, w, ym)
    a_ok &= bool(np.allclose(vf2[:, :6], 0.0) and np.allclose(vf2[:, 6:], 1.0))
    out["calendar_and_validity_pass"] = a_ok
    ok &= a_ok
    print(f"item 3 [aggregation recovers imposed step; calendar; valid fraction] max err {err:.2e}  pass {a_ok}", flush=True)
    # (b) null set and p
    ops = null_ops()
    n_ok = len(ops) == 71 and (0, (0, 1, 2)) not in ops and len(set((s, p) for s, p in ops)) == 71
    rng = np.random.default_rng(37)
    di = rng.normal(size=(3, 12))
    da = di + 0.05 * rng.normal(size=(3, 12))
    blk = null_block(g34.corr(da, di), lambda v: g34.corr(da, v), di)
    p_ok = bool(abs(blk["p_one_sided"] - 1 / 72) < 1e-12 and blk["n_null"] == 71)
    out["nulls"] = {"n_null": len(ops), "identity_excluded": bool(n_ok), "p_for_near_perfect_correlation": blk["p_one_sided"], "pass": bool(n_ok and p_ok)}
    ok &= bool(n_ok and p_ok)
    print(f"item 3 [71 nulls, identity excluded, p = 1/72 for near-perfect r] {n_ok and p_ok}", flush=True)
    # (c) partial correlation against residual correlation; slope against numpy polyfit with known truth
    dn = rng.normal(size=(3, 12)); di = 0.6 * dn + rng.normal(size=(3, 12)) * 0.5; da = 0.05 * dn + 0.02 * di + 0.01 * rng.normal(size=(3, 12))
    rp = pcorr(da, di, dn)
    rd = da.ravel() - np.polyval(np.polyfit(dn.ravel(), da.ravel(), 1), dn.ravel()); ri = di.ravel() - np.polyval(np.polyfit(dn.ravel(), di.ravel(), 1), dn.ravel())
    rp2 = float(np.corrcoef(rd, ri)[0, 1])
    sl = ols(dn, da)
    pf = np.polyfit(dn.ravel(), da.ravel(), 1)[0]
    c_ok = bool(abs(rp - rp2) < 1e-10 and abs(sl["b"] - pf) < 1e-12 and sl["ci95_lo"] < sl["b"] < sl["ci95_hi"])
    dn2 = rng.normal(size=(3, 12)); da2 = 0.05 * dn2 + 1e-3 * rng.normal(size=(3, 12)); s2 = ols(dn2, da2)
    c_ok &= bool(s2["ci95_lo"] < 0.05 < s2["ci95_hi"])
    out["partial_and_slope"] = {"partial": rp, "partial_via_residuals": rp2, "slope": sl["b"], "slope_polyfit": float(pf), "pass": c_ok}
    ok &= c_ok
    print(f"item 3 [partial correlation = residual correlation ({rp:+.6f} vs {rp2:+.6f}); OLS slope = polyfit; interval covers the truth] {c_ok}", flush=True)
    out["passed"] = bool(ok)
    return out


def verify(items):
    d = load_json()
    v = d.get("verification", {})
    for i in items:
        v[f"item{i}"] = jdump({1: verify_item1, 2: verify_item2, 3: verify_item3}[i]())
        print(f"VERIFY ITEM {i} {'PASSED' if v[f'item{i}']['passed'] else 'FAILED'}", flush=True)
    d["verification"] = v
    save_json(d)
    runlog.write(OD / "verify_log", {"inputs": ["outputs/g34/ice_and_evenness.json", "outputs/g24/property_budget.json", "data/raw/ceres_ebaf_ed4.2.1",
                                                 "data/raw/oisst_icec", "data/extract/myd08_m3", "data/extract/myd08_m3x"]},
                 {"stage": "verify", "items": items, "passed": {k: x["passed"] for k, x in v.items()}})
    return all(v[f"item{i}"]["passed"] for i in items)


# ------------------------------------------------------------------------------------------------ run
def build_units(belt, wm, fields, ymA, ymV, EBinfo):
    """Per-unit arrays (3,12) of one belt."""
    eb, lf, itimes, iarea = EBinfo
    W = {k: belt_weights(fields[k]["lat"], lf, belt) for k in ("aqua", "viirs")}
    U = {}
    for key, qs, src, ym in (("aqua21", ("xN", "xr", "xtau"), "aqua", ymA), ("aqua37", ("xN", "xr", "xtau"), "aqua37", ymA), ("viirs21", ("xN", "xr", "xtau"), "viirs", ymV)):
        f = fields[src]; w = W["aqua" if src != "viirs" else "viirs"]
        U[key] = {}
        for q in qs:
            dx, vf, ny = unit_changes(f[q], w, ym)
            U[key][q] = dx
            if q == "xN":
                U[key]["valid_fraction"] = vf; U[key]["n_season_years"] = ny
                U[key]["dxN_raw_mean"] = unit_changes(f["xN"], w, ym, anomaly=False)[0]
    fa = fields["aqua"]
    U["aqua21"]["dfrac"], U["aqua21"]["frac_valid_fraction"], _ = unit_changes(fa["extra"], W["aqua"], ymA)
    U["da_aquawin"], U["dI_aquawin"] = alpha_ice(belt, ymA, eb, lf, itimes, iarea)
    U["da_viirswin"], U["dI_viirswin"] = alpha_ice(belt, ymV, eb, lf, itimes, iarea)
    return U


def analyse_belt(U):
    out = {"units": [], "variants": {}}
    dfrac = U["aqua21"]["dfrac"]
    for key in ("aqua21", "aqua37", "viirs21"):
        u = U[key]
        usable = np.isfinite(u["xN"]) & (u["valid_fraction"] >= FRAC_MIN)
        dn = np.where(usable, u["xN"], np.nan)
        dropped = int((np.isfinite(u["xN"]) & ~usable).sum() + (~np.isfinite(u["xN"])).sum())
        blk = stat_block(U["da_aquawin"], U["dI_aquawin"], dn, dfrac) | {"n_units_dropped_valid_fraction_below_60pct_or_no_change": dropped}
        if key == "viirs21":
            blk["dfrac_note"] = "the liquid retrieval fraction is not in the CLDPROP extract; the check uses the Aqua change of the same units"
            blk["sensitivity_viirs_windows_for_alpha_and_ice"] = stat_block(U["da_viirswin"], U["dI_viirswin"], dn, dfrac)
        if key == "aqua21":
            raw = np.where(np.isfinite(u["dxN_raw_mean"]) & (u["valid_fraction"] >= FRAC_MIN), u["dxN_raw_mean"], np.nan)
            blk["sensitivity_raw_mean_instead_of_anomaly"] = stat_block(U["da_aquawin"], U["dI_aquawin"], raw, dfrac)
        out["variants"][key] = blk
    v = out["variants"]
    sig = lambda b: (b["verdicts"]["link1_droplet_loss_follows_ice"], b["verdicts"]["link2_darkening_follows_droplets"]) if "verdicts" in b else None
    out["labels"] = {"retrieval": "retrieval-robust" if sig(v["aqua21"]) == sig(v["aqua37"]) else "retrieval-dependent",
                     "instrument": "instrument-robust" if sig(v["aqua21"]) == sig(v["viirs21"]) else "instrument-dependent",
                     "link_verdicts": {k: sig(b) for k, b in v.items()}, "categories": {k: b["verdicts"]["category"] for k, b in v.items() if "verdicts" in b},
                     "rule": "the pair (droplet loss follows the ice, darkening follows the droplets) of the variant equals that of the 2.1 um Aqua primary"}
    for i, s in enumerate(SEAS):
        for k in range(12):
            e = {"sector_lon0": int(k * 30), "season": s, "delta_alpha": U["da_aquawin"][i, k], "delta_ice": U["dI_aquawin"][i, k], "delta_liquid_retrieval_fraction": dfrac[i, k]}
            for key in ("aqua21", "aqua37", "viirs21"):
                for q in ("xN", "xr", "xtau"):
                    e[f"{key}_delta_{q}"] = U[key][q][i, k]
                e[f"{key}_valid_fraction"] = U[key]["valid_fraction"][i, k]
                e[f"{key}_n_season_years_before_after"] = U[key]["n_season_years"][i, k].tolist()
                e[f"{key}_usable"] = bool(np.isfinite(U[key]["xN"][i, k]) and U[key]["valid_fraction"][i, k] >= FRAC_MIN and np.isfinite(U["da_aquawin"][i, k]) and np.isfinite(U["dI_aquawin"][i, k]))
            out["units"].append(e)
    M = {"delta_alpha": U["da_aquawin"], "delta_ice": U["dI_aquawin"], "delta_liquid_retrieval_fraction": dfrac}
    for key in ("aqua21", "aqua37", "viirs21"):
        for q in ("xN", "xr", "xtau"):
            M[f"{key}_delta_{q}"] = U[key][q]
        M[f"{key}_valid_fraction"] = U[key]["valid_fraction"]
    out["means"] = {k: means(a) for k, a in M.items()}
    return out


def run():
    t0 = time.time()
    lf = land_fraction_1deg()
    eb = g34.ebaf()
    itimes, iarea = g34.load_ice()
    A = load_fields("myd08_m3", "std", extra=g24.EXTRA_VARS["frac"])
    A37 = load_fields("myd08_m3", "re37")
    V = load_fields("cldprop_snpp", "std")
    fields = {"aqua": A, "aqua37": A37, "viirs": V}
    ymA, ymV = year_masks(A["have"], WIN_AQUA), year_masks(V["have"], WIN_VIIRS)
    ym37 = year_masks(A37["have"], WIN_AQUA)
    assert ymA == ym37, "2.1 and 3.7 um stacks have different months"
    res = {"meta": {"windows_aqua": WIN_AQUA, "windows_viirs": WIN_VIIRS, "seasons": list(SEAS), "belts": BELTS, "valid_fraction_min": FRAC_MIN,
                    "season_years_aqua": {SEAS[i]: ymA[s] for i, s in enumerate(SEAS_IDX)}, "season_years_viirs": {SEAS[i]: ymV[s] for i, s in enumerate(SEAS_IDX)},
                    "quantities": "Delta x = mean of the season-year weighted means of the per-cell anomaly (about the per-cell calendar-month mean over all used months) of ln N_d / ln r_e / ln tau, after minus before; cos(lat) weights, ocean cells (land fraction < 0.1)",
                    "delta_alpha_and_ice": "G34 functions on the season-years of the Aqua windows (also for VIIRS; sensitivity with the VIIRS season-years in 'sensitivity_viirs_windows_for_alpha_and_ice')",
                    "nulls": "12 sector rotations x 6 season permutations, identity excluded (71), applied to the second variable; p one-sided = (1 + #null >= obs) / 72",
                    "partial_null": "the same 71 operations applied to Delta-I, Delta-alpha and Delta-x_N held fixed",
                    "expected_b": list(TWOMEY)}, "belts": {}}
    for bn, belt in BELTS.items():
        U = build_units(belt, None, fields, ymA, ymV, (eb, lf, itimes, iarea))
        res["belts"][bn] = analyse_belt(U)
        v = res["belts"][bn]["variants"]
        for key in ("aqua21", "aqua37", "viirs21"):
            b = v[key]
            if "verdicts" not in b:
                print(f"[{bn} {key}] n usable {b['n_usable_units']} (too few)", flush=True)
                continue
            print(f"[{bn} {key}] n {b['n_usable_units']}  r1 {b['r1_dxN_dI']['obs']:+.3f} (p {b['r1_dxN_dI']['p_one_sided']:.3f})  r2 {b['r2_dalpha_dxN']['obs']:+.3f} (p {b['r2_dalpha_dxN']['p_one_sided']:.3f})  "
                  f"r0 {b['r0_dalpha_dI']['obs']:+.3f} (p {b['r0_dalpha_dI']['p_one_sided']:.3f})  r0|N {b['partial_r0_given_N']['obs']:+.3f}  b {b['slope_b_dalpha_on_dxN']['b']:+.4f} "
                  f"[{b['slope_b_dalpha_on_dxN']['ci95_lo']:+.4f}, {b['slope_b_dalpha_on_dxN']['ci95_hi']:+.4f}]  {b['verdicts']['category']}", flush=True)
        print(f"[{bn}] labels {res['belts'][bn]['labels']['retrieval']}, {res['belts'][bn]['labels']['instrument']}", flush=True)
    res["primary"] = {"belt": "45-55S", "variant": "aqua21", "prior": "both links hold; droplet route",
                      "category": res["belts"]["45-55S"]["variants"]["aqua21"]["verdicts"]["category"],
                      "labels": res["belts"]["45-55S"]["labels"]}
    res["meta"]["wall_seconds"] = time.time() - t0
    return res


if __name__ == "__main__":
    t0 = time.time()
    args = sys.argv[1:]
    stage = args[0] if args else ""
    if stage == "verify":
        items = [int(a) for a in args[1:]] or [1, 2, 3]
        raise SystemExit(0 if verify(items) else 1)
    if stage == "run":
        require_all()
        d = load_json()
        d["run"] = jdump(run())
        save_json(d)
        runlog.write(OD, {"inputs": ["data/raw/ceres_ebaf_ed4.2.1", "data/raw/oisst_icec", "data/extract/myd08_m3", "data/extract/cldprop_snpp"]},
                     {"stage": "run", "wall_seconds": time.time() - t0})
        print(f"wrote {DEST} ({time.time() - t0:.0f} s)", flush=True)
    else:
        raise SystemExit("usage: g37_droplets_and_ice.py verify [1 2 3] | run")
