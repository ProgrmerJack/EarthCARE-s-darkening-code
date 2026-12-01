"""G39: does the lidar see the sector pattern of the southern shift? (pre-registered in docs/analysis_plan.md, "G39", 2026-11-12T20:25:12Z)

Units: 12 thirty-degree longitude sectors x 4 seasons (G34 season-year labels), ocean cells of 45-55 S.
  Delta alpha  all-sky albedo (EBAF) after (2017-2020) minus before (2010-2014)      [g34.albedo_units, season_table]
  L = -Delta I Antarctic sea-ice area of the sector and season (OISST), fractional change, sign reversed (retreat positive) [g34.load_ice]
  Delta F_op   opaque-column fraction (CALIOP occ2, G36 definition), after minus before; pooled = day + night counts summed (primary)
  Delta F_cld  cloud-cover proxy (G36 definition), Delta share37 = 3-7 km share of cloud samples (G36 definition)
Statistics: q0 = corr(da, L) (> 0), q1 = corr(dF, da) (> 0), q2 = corr(dF, L) (< 0). Null: the 287 combinations of 12 sector rotations x 24 season
permutations (identity excluded) applied to the second variable; p = (1 + #nulls at least as extreme in the stated direction) / 288.

Choices not fixed by the registration are marked CHOICE.
Stages: `verify` (no lidar quantity by sector is computed or printed), `run` (refuses unless the stored verification passed).
Output: outputs/g39/lidar_sectors.json, run_log.json
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import itertools, json, sys, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g36_lidar_step as g36
import g34_ice_and_evenness as g34
from g5_ccf_ensemble import month_index
from darkening.config import OUT
from darkening.grids import land_fraction_1deg
from darkening import runlog

warnings.filterwarnings("ignore", category=RuntimeWarning)
OD = OUT / "g39"
DEST = OD / "lidar_sectors.json"
MONTHS = g36.MONTHS
YEARS = g34.YEARS
BEFORE, AFTER = (2010, 2014), (2017, 2020)
LAT_BAND = (-55.0, -45.0)                    # CHOICE: lidar cells with centre latitude in [-55, -45] (rows -54..-46 = exactly 55-45 S)
MIN_COLS = 20000
MIN_UNITS = 40
SIZE_CHANGE = 0.30
MAX_SIZE_UNITS = 5
P_LEVEL = 0.05
LIGHTS = ("pooled", "night", "day")
VARS = ("F_op", "F_cld_proxy", "share_3-7km")
N_BOOT = 5000
SEED = 20261113
G34_R_STORED = 0.6348591794821636
REG_PERIOD = g36.REG_PERIOD


def jdump(o):
    return json.loads(json.dumps(o, default=float))


def load_json():
    return json.loads(DEST.read_text()) if DEST.exists() else {}


def save_json(d):
    OD.mkdir(parents=True, exist_ok=True)
    DEST.write_text(json.dumps(d, indent=1, default=float))


# ------------------------------------------------------------------------------------------------ nulls
PERMS = [p for p in itertools.permutations(range(4))]
COMBOS = [(s, p) for s in range(12) for p in PERMS if not (s == 0 and p == (0, 1, 2, 3))]
corr = g34.corr


def null_values(x, y):
    """x, y (4 seasons, 12 sectors). Null: y with the season order permuted (p) and the sectors rotated (s); 287 combinations, identity excluded."""
    return np.array([corr(x.ravel(), np.roll(y[list(p)], s, axis=1).ravel()) for s, p in COMBOS])


def test(x, y, direction):
    """r = corr(x, y) and p = (1 + #{null at least as extreme in `direction`}) / (1 + #nulls); NaN nulls count as not extreme."""
    r = corr(x.ravel(), y.ravel())
    nl = null_values(x, y)
    ext = (nl >= r) if direction > 0 else (nl <= r)
    n_ext = int(np.sum(ext & np.isfinite(nl)))
    return {"r": r, "p": float((1 + n_ext) / (1 + nl.size)), "n_null": int(nl.size), "n_null_extreme": n_ext, "n_null_nan": int((~np.isfinite(nl)).sum()),
            "n_units": int((np.isfinite(x) & np.isfinite(y)).sum()), "direction": "> 0" if direction > 0 else "< 0",
            "null_min": float(np.nanmin(nl)), "null_max": float(np.nanmax(nl))}


def ols_slope(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.ptp(x[ok]) == 0:
        return float("nan")
    xx = x[ok] - x[ok].mean()
    return float((xx * (y[ok] - y[ok].mean())).sum() / (xx ** 2).sum())


def sector_bootstrap_slope(x, y, n=N_BOOT, seed=SEED):
    """Slope of y on x over the units; interval from resampling whole sectors (columns of the (4, 12) arrays) with replacement."""
    rng = np.random.default_rng(seed)
    sec = np.flatnonzero((np.isfinite(x) & np.isfinite(y)).any(0))
    sl = []
    for _ in range(n):
        pick = rng.choice(sec, sec.size, replace=True)
        s = ols_slope(x[:, pick].ravel(), y[:, pick].ravel())
        if np.isfinite(s):
            sl.append(s)
    sl = np.array(sl)
    return {"slope": ols_slope(x.ravel(), y.ravel()), "ci95_percentile": [float(np.percentile(sl, 2.5)), float(np.percentile(sl, 97.5))], "n_boot_valid": int(sl.size),
            "n_sectors": int(sec.size)}


# ------------------------------------------------------------------------------------------------ albedo and ice (non-lidar)
def alpha_ice(before, after, eb, lf, itimes, iarea, belt_name="45-55S"):
    """Delta alpha (4, 12) and L = -Delta I (4, 12) for the windows (inclusive season-year ranges), as G34 part A (same-season ice)."""
    belt = g34.BELTS[belt_name]
    tm, R, S = g34.albedo_units(belt, eb, lf)
    rs, ss_ = g34.season_table(tm, R), g34.season_table(tm, S)
    alpha = rs / ss_
    s0, y0 = g34.season_year(tm)
    t45, R45, S45 = g34.albedo_units(g34.BELTS["45-55S"], eb, lf)
    ins = [float(np.nanmean(S45[(s0 == ss) & (y0 >= g34.BEFORE[0]) & (y0 <= g34.BEFORE[1])])) for ss in range(4)]
    keep = np.array([v >= g34.INS_MIN for v in ins])           # CHOICE: the G34 insolation rule on its own 2003-2014 window (all four seasons kept)
    yb = (YEARS >= before[0]) & (YEARS <= before[1])
    yw = (YEARS >= after[0]) & (YEARS <= after[1])
    da = alpha[yw].mean(0) - alpha[yb].mean(0)
    ice = g34.season_table(itimes, iarea)
    base = ice[yb].mean(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        dI = np.where(base > 0, (ice[yw].mean(0) - base) / np.where(base > 0, base, np.nan), np.nan)
    da[~keep] = np.nan
    dI[~keep] = np.nan
    return da, -dI, {"insolation_before_2003_2014": ins, "seasons_kept": [g34.SEASONS[i] for i in range(4) if keep[i]]}


# ------------------------------------------------------------------------------------------------ lidar sector sums
def sector_masks(lat, lon, lf, lat_band=LAT_BAND):
    base = (lat[:, None] >= lat_band[0]) & (lat[:, None] <= lat_band[1]) & (lf < g36.LF_MAX) & np.ones((1, lon.size), bool)
    sec = (lon // 30).astype(int)
    return [base & (sec[None, :] == k) for k in range(12)]


def season_quantities(S):
    """Monthly sums S (dict of (T,) / (T, 12) arrays) -> G36 quantities per (year, season) block: ratio of block sums (season_table gives block means of the
    sums, the factor 1/3 cancels in every ratio). Returns dict of (21, 4) arrays; 'N_mean' is the mean monthly column count of the block."""
    blocks = {k: g34.season_table(MONTHS, v) for k, v in S.items()}
    flat = {k: v.reshape((-1,) + v.shape[2:]) for k, v in blocks.items()}
    q = g36.quantities(flat)
    out = {k: np.asarray(v).reshape(YEARS.size, 4) for k, v in q.items()}
    out["N_block_sum"] = 3.0 * blocks["N"]
    return out


def window_mean(q, years):
    sel = (YEARS >= years[0]) & (YEARS <= years[1])
    return np.nanmean(np.where(np.isfinite(q[sel]), q[sel], np.nan), 0), np.isfinite(q[sel]).sum(0)


def lidar_units(data, lf):
    """Per light (night, day, pooled): quantities per sector -> before/after window means (4, 12) of F_op, F_cld_proxy, share_3-7km, and column counts."""
    masks = sector_masks(data["night"]["lat"], data["night"]["lon"], lf)
    sums = {}
    for l in ("night", "day"):
        sums[l] = [g36.band_sums(data[l], m) for m in masks]
    sums["pooled"] = [{k: sums["night"][i][k] + sums["day"][i][k] for k in sums["night"][i]} for i in range(12)]
    out = {}
    for l in LIGHTS:
        res = {v: {"before": np.full((4, 12), np.nan), "after": np.full((4, 12), np.nan)} for v in VARS}
        cols = {"before": np.full((4, 12), np.nan), "after": np.full((4, 12), np.nan)}
        meanN = {"before": np.full((4, 12), np.nan), "after": np.full((4, 12), np.nan)}
        nyr = {"before": np.zeros((4, 12), int), "after": np.zeros((4, 12), int)}
        for k in range(12):
            q = season_quantities(sums[l][k])
            for wn, yrs in (("before", BEFORE), ("after", AFTER)):
                for v in VARS:
                    res[v][wn][:, k] = window_mean(q[v], yrs)[0]
                sel = (YEARS >= yrs[0]) & (YEARS <= yrs[1])
                cols[wn][:, k] = np.nansum(q["N_block_sum"][sel], 0)
                meanN[wn][:, k] = np.nanmean(q["N_block_sum"][sel], 0)
                nyr[wn][:, k] = np.isfinite(q["F_op"][sel]).sum(0)
        out[l] = {"delta": {v: res[v]["after"] - res[v]["before"] for v in VARS}, "mean": res, "columns": cols, "columns_per_block": meanN, "n_season_years": nyr}
    out["n_cells"] = [int(m.sum()) for m in masks]
    return out, sums


# ------------------------------------------------------------------------------------------------ verification
def verify():
    out = {}
    t0 = time.time()
    data = {l: g36.load_lidar(k) for l, k in g36.LIGHT.items()}
    lat, lon = data["night"]["lat"], data["night"]["lon"]
    lf = g36.lidar_land_fraction(lat, lon)
    # 1. G36 band-mean F_op steps (40-60 S) from the same extract and functions; registered values and the committed JSON
    ref = json.loads((OUT / "g36" / "lidar_step.json").read_text())["bands"]["ocean_40-60S"]
    reg = {"night": (0.0009, 0.0052), "day": (-0.0020, 0.0073)}
    d1, ok1 = {}, True
    m40 = g36.cell_mask(lat, lon, lf, "ocean_40-60S")
    for l in ("night", "day"):
        S = g36.band_sums(data[l], m40)
        Q = {k: pd.Series(v, index=MONTHS) for k, v in g36.quantities(S).items()}
        st = g36.step_of(Q["F_op"])
        c = ref[l]["steps"]["F_op"]
        good = (abs(st["step"] - c["step"]) < 1e-12 and abs(st["ci95"] - c["ci95"]) < 1e-12 and round(st["step"], 4) == reg[l][0] and round(st["ci95"], 4) == reg[l][1])
        d1[l] = {"step": st["step"], "ci95": st["ci95"], "committed_step": c["step"], "committed_ci95": c["ci95"], "registered_step_ci95": reg[l], "pass": bool(good)}
        ok1 &= good
        print(f"item 1 [{l}] F_op step {st['step']:+.6f} +- {st['ci95']:.6f}  committed {c['step']:+.6f} +- {c['ci95']:.6f}  registered {reg[l]}  pass {good}", flush=True)
    out["item1_g36_band_steps"] = {**d1, "passed": bool(ok1)}
    # 2. G34 r from its functions, and from this script's window-generic function with the G34 windows; no lidar involved
    eb = g34.ebaf()
    lf1 = land_fraction_1deg()
    itimes, iarea = g34.load_ice()
    da, L, info = alpha_ice(g34.BEFORE, g34.WINDOWS["main_2017_2023"], eb, lf1, itimes, iarea)
    r_mine = corr(da.ravel(), (-L).ravel())
    ref34 = json.loads((OUT / "g34" / "ice_and_evenness.json").read_text())["A"]["belts"]["45-55S"]["main_2017_2023"]
    u = {(x["season"], x["sector_lon0"]): x for x in ref34["units"]}
    dmax = max(abs(da[s, k] - u[(g34.SEASONS[s], 30 * k)]["delta_alpha"]) for s in range(4) for k in range(12) if np.isfinite(u[(g34.SEASONS[s], 30 * k)]["delta_alpha"]))
    imax = max(abs((-L)[s, k] - u[(g34.SEASONS[s], 30 * k)]["delta_ice_same"]) for s in range(4) for k in range(12) if np.isfinite(u[(g34.SEASONS[s], 30 * k)]["delta_ice_same"]))
    nulls34 = g34.nulls(da, -L)
    ok2 = bool(abs(r_mine - G34_R_STORED) < 1e-9 and round(r_mine, 4) == 0.6349 and dmax < 1e-12 and imax < 1e-12 and abs(nulls34["r"] - r_mine) < 1e-12)
    out["item2_g34_r"] = {"r_reproduced": r_mine, "r_stored": G34_R_STORED, "max_abs_diff_delta_alpha_units": float(dmax), "max_abs_diff_delta_ice_units": float(imax),
                          "g34_nulls_function_r": nulls34["r"], "info": info, "passed": ok2}
    print(f"item 2 r {r_mine:.6f}  stored {G34_R_STORED:.6f}  max|d alpha| {dmax:.2e}  max|d ice| {imax:.2e}  pass {ok2}", flush=True)
    # 3. sector partition of the sums (counts only, no ratio by sector): the 12 sector masks of the 40-60 S cells add up to the band masks' sums
    secs = []
    for k in range(12):
        sk = (lon // 30).astype(int) == k
        secs.append(m40 & sk[None, :])
    ok3, worst = True, 0.0
    for l in ("night", "day"):
        Sb = g36.band_sums(data[l], m40)
        Ss = [g36.band_sums(data[l], m) for m in secs]
        for f in Sb:
            tot = np.nansum([s[f] for s in Ss], 0)
            tot = np.where(np.isfinite(Sb[f]), tot, np.nan)
            dd = float(np.nanmax(np.abs(tot - Sb[f])))
            worst = max(worst, dd)
    ok3 = bool(worst == 0.0 and sum(m.sum() for m in secs) == m40.sum())
    out["item3_sector_partition"] = {"max_abs_difference": worst, "cells_band": int(m40.sum()), "cells_sectors_sum": int(sum(m.sum() for m in secs)), "passed": ok3}
    print(f"item 3 sector partition max |diff| {worst}  cells {int(m40.sum())} vs {int(sum(m.sum() for m in secs))}  pass {ok3}", flush=True)
    # 4. season-block aggregation on a known series (no data): block sum / 3 equals a hand sum, DJF of 2010 incomplete, absent month voids a block
    rng = np.random.default_rng(SEED)
    x = rng.integers(1, 1000, len(MONTHS)).astype(float)
    x[list(MONTHS).index(pd.Timestamp("2016-02-01"))] = np.nan
    tab = g34.season_table(MONTHS, x)
    def hand(season, year):
        months = {0: [(year - 1, 12), (year, 1), (year, 2)], 1: [(year, m) for m in (3, 4, 5)], 2: [(year, m) for m in (6, 7, 8)], 3: [(year, m) for m in (9, 10, 11)]}[season]
        vals = [x[list(MONTHS).index(pd.Timestamp(yy, mo, 1))] if pd.Timestamp(yy, mo, 1) in MONTHS else np.nan for yy, mo in months]
        return float(np.mean(vals))
    bad = 0
    for yi, yy in enumerate(YEARS):
        for s in range(4):
            h, t = hand(s, int(yy)), tab[yi, s]
            if not ((np.isnan(h) and np.isnan(t)) or abs(h - t) < 1e-9):
                bad += 1
    ok4 = bool(bad == 0 and np.isnan(tab[list(YEARS).index(2010), 0]) and np.isnan(tab[list(YEARS).index(2016), 0]) and np.isfinite(tab[list(YEARS).index(2011), 0]))
    out["item4_season_blocks"] = {"mismatches": bad, "passed": ok4}
    print(f"item 4 season blocks mismatches {bad}  pass {ok4}", flush=True)
    # 5. null construction and statistic on synthetic units
    unique = len({(s, p) for s, p in COMBOS})
    rng = np.random.default_rng(SEED)
    a = rng.standard_normal((4, 12))
    planted = test(a + 0.3 * rng.standard_normal((4, 12)), a, +1)
    planted_neg = test(-a + 0.3 * rng.standard_normal((4, 12)), a, -1)
    fp, ntr = 0, 300
    for _ in range(ntr):
        fp += test(rng.standard_normal((4, 12)), rng.standard_normal((4, 12)), +1)["p"] < P_LEVEL
    ident = np.array_equal(np.roll(a[list(PERMS[0])], 0, axis=1), a)
    ok5 = bool(len(COMBOS) == 287 and unique == 287 and PERMS[0] == (0, 1, 2, 3) and ident and planted["p"] < 0.01 and planted_neg["p"] < 0.01 and fp / ntr <= 0.12
               and abs(planted["p"] * 288 - round(planted["p"] * 288)) < 1e-9)
    out["item5_nulls"] = {"n_combos": len(COMBOS), "n_unique": unique, "planted_positive": {k: planted[k] for k in ("r", "p", "n_null_extreme")},
                          "planted_negative": {k: planted_neg[k] for k in ("r", "p", "n_null_extreme")}, "false_positive_rate_p_lt_0.05_independent_noise": fp / ntr, "passed": ok5}
    print(f"item 5 nulls {len(COMBOS)} unique {unique}  planted p {planted['p']:.4f} / {planted_neg['p']:.4f}  false-positive rate {fp / ntr:.3f}  pass {ok5}", flush=True)
    # 6. slope bootstrap recovers a known slope; regression helper recovers a known slope
    xs = rng.standard_normal((4, 12)) * 0.01
    ys = 2.0 * xs + 0.003 * rng.standard_normal((4, 12))
    bs = sector_bootstrap_slope(xs, ys, n=1000)
    ok6 = bool(bs["ci95_percentile"][0] < 2.0 < bs["ci95_percentile"][1] and abs(bs["slope"] - 2.0) < 0.5)
    out["item6_slope_bootstrap"] = {**bs, "true": 2.0, "passed": ok6}
    print(f"item 6 slope {bs['slope']:.3f} CI {bs['ci95_percentile']}  pass {ok6}", flush=True)
    # 7. the analysis cells exist in every sector (mask counts only)
    masks = sector_masks(lat, lon, lf)
    cells = [int(m.sum()) for m in masks]
    rows = int(((lat >= LAT_BAND[0]) & (lat <= LAT_BAND[1])).sum())
    ok7 = bool(min(cells) >= 1 and rows == 5)
    out["item7_cells"] = {"lat_rows": rows, "ocean_cells_per_sector": cells, "passed": ok7}
    print(f"item 7 lat rows {rows} ocean cells per sector {cells}  pass {ok7}", flush=True)
    out["passed"] = bool(all(v["passed"] for k, v in out.items() if isinstance(v, dict) and "passed" in v))
    out["wall_seconds"] = time.time() - t0
    return out


# ------------------------------------------------------------------------------------------------ run
def band_albedo_monthly(eb, lf1):
    lo, hi = LAT_BAND[0], LAT_BAND[1]
    sw = month_index(eb.toa_sw_all_mon.sel(lat=slice(lo, hi)).load())
    so = month_index(eb.solar_mon.sel(lat=slice(lo, hi)).load())
    w = np.cos(np.deg2rad(sw.lat.values))[:, None] * (lf1.sel(lat=slice(lo, hi)).values < g34.LAND_MAX)
    a = (sw.values * w).sum((1, 2)) / (so.values * w).sum((1, 2))
    return pd.Series(a, index=pd.to_datetime(sw.time.values)).reindex(MONTHS)


def run():
    t0 = time.time()
    data = {l: g36.load_lidar(k) for l, k in g36.LIGHT.items()}
    lat, lon = data["night"]["lat"], data["night"]["lon"]
    lf = g36.lidar_land_fraction(lat, lon)
    eb = g34.ebaf()
    lf1 = land_fraction_1deg()
    itimes, iarea = g34.load_ice()
    da, L, info = alpha_ice(BEFORE, AFTER, eb, lf1, itimes, iarea)
    lu, sums = lidar_units(data, lf)
    res = {"definitions": {"windows": {"before": BEFORE, "after": AFTER}, "lat_band_centres": LAT_BAND, "land_fraction_max": g36.LF_MAX, "min_columns": MIN_COLS,
                           "null": "12 sector rotations x 24 season permutations, identity excluded (287), applied to the second variable; p = (1 + n_extreme) / 288",
                           "season_blocks": "G34 season-year labels, complete 3-month blocks only; block value = ratio of sums; window value = mean over the complete block-years",
                           "pooled": "night + day counts summed (primary)"}, "alpha_ice_info": info}
    # usable units
    colp = lu["pooled"]["columns"]
    n_before, n_after = colp["before"], colp["after"]
    fin = np.isfinite(da) & np.isfinite(L) & np.all([np.isfinite(lu["pooled"]["delta"][v]) for v in VARS], 0)
    few = fin & ((n_before < MIN_COLS) | (n_after < MIN_COLS))
    usable = fin & ~few
    bpb, bpa = lu["pooled"]["columns_per_block"]["before"], lu["pooled"]["columns_per_block"]["after"]
    with np.errstate(invalid="ignore", divide="ignore"):
        chg = bpa / bpb - 1.0
    changed = usable & (np.abs(chg) > SIZE_CHANGE)
    res["units"] = {"n_total": 48, "n_finite_before_column_rule": int(fin.sum()), "n_dropped_fewer_than_20000_columns": int(few.sum()),
                    "n_usable": int(usable.sum()), "dropped_units_columns": [[g34.SEASONS[s], 30 * k, float(n_before[s, k]), float(n_after[s, k])] for s, k in zip(*np.nonzero(few))],
                    "n_units_sample_count_change_gt_30pct": int(changed.sum()),
                    "sample_count_change_per_block_pooled_quantiles": {q: float(np.nanpercentile(chg[usable], q)) for q in (0, 10, 50, 90, 100)},
                    "n_not_finite": int((~fin).sum()), "lidar_cells_per_sector": lu["n_cells"]}
    mk = lambda a, m=usable: np.where(m, a, np.nan)
    res["approach_wrong"] = {"fewer_than_40_usable_units": bool(usable.sum() < MIN_UNITS), "more_than_5_units_sample_count_change_gt_30pct": bool(changed.sum() > MAX_SIZE_UNITS),
                             "n_usable": int(usable.sum()), "n_changed": int(changed.sum()), "n_dropped_columns": int(few.sum())}
    res["approach_wrong"]["any"] = bool(res["approach_wrong"]["fewer_than_40_usable_units"] or res["approach_wrong"]["more_than_5_units_sample_count_change_gt_30pct"])
    # units table
    units = []
    for s in range(4):
        for k in range(12):
            u = {"sector_lon0": 30 * k, "season": g34.SEASONS[s], "usable": bool(usable[s, k]), "delta_alpha": float(da[s, k]), "L": float(L[s, k])}
            for l in LIGHTS:
                for v in VARS:
                    u[f"delta_{v}_{l}"] = float(lu[l]["delta"][v][s, k])
                u[f"columns_before_{l}"] = float(lu[l]["columns"]["before"][s, k])
                u[f"columns_after_{l}"] = float(lu[l]["columns"]["after"][s, k])
            u["n_season_years_before"] = int(lu["pooled"]["n_season_years"]["before"][s, k])
            u["n_season_years_after"] = int(lu["pooled"]["n_season_years"]["after"][s, k])
            u["sample_count_change_per_block_pooled"] = float(chg[s, k])
            units.append(u)
    res["units_table"] = units
    # statistics
    da_u, L_u = mk(da), mk(L)
    res["q0"] = test(da_u, L_u, +1)
    res["q"] = {}
    for l in LIGHTS:
        res["q"][l] = {}
        for v in VARS:
            dF = mk(lu[l]["delta"][v])
            res["q"][l][v] = {"q1_corr_dF_dalpha": test(dF, da_u, +1), "q2_corr_dF_L": test(dF, L_u, -1), "n_units": int(np.isfinite(dF).sum())}
    # slopes
    dFop = {l: mk(lu[l]["delta"]["F_op"]) for l in LIGHTS}
    res["slope_dalpha_on_dFop_across_units"] = {l: sector_bootstrap_slope(dFop[l], da_u) for l in LIGHTS}
    alb = band_albedo_monthly(eb, lf1)
    reg = {}
    for l in LIGHTS:
        N = sum(sums[l][k]["N"] for k in range(12))
        TA0 = sum(sums[l][k]["TA0"] for k in range(12))
        reg[l] = g36.regress(alb, pd.Series(TA0 / N, index=MONTHS), REG_PERIOD)
    res["regression_band_albedo_on_F_op_monthly_2010-2015"] = reg
    sl = res["slope_dalpha_on_dFop_across_units"]
    res["slope_comparison"] = {l: {"across_units": sl[l]["slope"], "ci95": sl[l]["ci95_percentile"], "monthly_regression": reg[l]["slope"], "monthly_ci95": reg[l]["ci95"],
                                   "monthly_inside_across_units_ci": bool(sl[l]["ci95_percentile"][0] <= reg[l]["slope"] <= sl[l]["ci95_percentile"][1])} for l in LIGHTS}
    # verdict
    q0, q1, q2 = res["q0"], res["q"]["pooled"]["F_op"]["q1_corr_dF_dalpha"], res["q"]["pooled"]["F_op"]["q2_corr_dF_L"]
    pre = bool(q0["r"] > 0 and q0["p"] < P_LEVEL)
    p1 = bool(q1["r"] > 0 and q1["p"] < P_LEVEL)
    p2 = bool(q2["r"] < 0 and q2["p"] < P_LEVEL)
    if not pre:
        v = "no verdict (precondition fails: the shorter windows do not show the G34 link)"
    elif p1 and p2:
        v = "The lidar sees the pattern"
    elif p1:
        v = "The lidar sees the CERES pattern but not its link to the ice"
    else:
        v = "the lidar does not see the pattern"
    res["verdict"] = {"text": v, "precondition_q0": pre, "q1_pass": p1, "q2_pass": p2, "primary": "pooled day+night F_op",
                      "approach_wrong_flag": res["approach_wrong"]["any"]}
    # means and within-season correlations
    def means(a, ax):
        return [float(x) for x in np.nanmean(a, ax)]
    res["sector_means"] = {"lon0": [30 * k for k in range(12)], "n_usable_units": [int(usable[:, k].sum()) for k in range(12)],
                           "delta_alpha": means(da_u, 0), "L": means(L_u, 0)}
    res["season_means"] = {"season": list(g34.SEASONS), "n_usable_units": [int(usable[s].sum()) for s in range(4)], "delta_alpha": means(da_u, 1), "L": means(L_u, 1)}
    for l in LIGHTS:
        for v in VARS:
            a = mk(lu[l]["delta"][v])
            res["sector_means"][f"delta_{v}_{l}"] = means(a, 0)
            res["season_means"][f"delta_{v}_{l}"] = means(a, 1)
    res["within_season_correlations"] = {}
    for v in VARS:
        a = mk(lu["pooled"]["delta"][v])
        res["within_season_correlations"][f"pooled_{v}"] = {g34.SEASONS[s]: {"q1_corr_dF_dalpha": corr(a[s], da_u[s]), "q2_corr_dF_L": corr(a[s], L_u[s]), "q0_corr_dalpha_L": corr(da_u[s], L_u[s]),
                                                                           "n": int((np.isfinite(a[s]) & np.isfinite(da_u[s]) & np.isfinite(L_u[s])).sum())} for s in range(4)}
    res["meta"] = {"wall_seconds": time.time() - t0}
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
        runlog.write(OD, {"inputs": ["data/extract/calipso_occ2_n", "data/extract/calipso_occ2_d", "data/raw/ceres_ebaf_ed4.2.1", "data/raw/oisst_icec"]},
                     {"stage": "run", "wall_seconds": time.time() - t0})
        print(f"wrote {DEST} ({time.time() - t0:.0f} s)", flush=True)
        return
    raise SystemExit("usage: g39_lidar_sectors.py verify | run")


if __name__ == "__main__":
    main()
