"""G34: does the southern mid-latitude shift follow the Antarctic sea-ice retreat (Part A), and did the liquid clouds become
more uneven (Part B)? (pre-registered in docs/analysis_plan.md, "G34", 2026-11-12T15:42:32Z)

Part A  per (30-degree longitude sector, season) unit: change of all-sky albedo over the ocean cells of 45-55 S between
        2003-2014 and 2017-2023 (sensitivity 2017-2019) against the change of Antarctic sea-ice area (OISST, conc >= 0.15) of the same
        sector and season, as a fraction of its 2003-2014 mean, and of the preceding season; correlation r, rotation and season nulls.
Part B  h = ln(mean tau) - mean(ln tau) of the Aqua MODIS liquid cloud (G24 boxes, myd08_m3 + myd08_m3x): shift 2017-2021 minus 2003-2014
        (yearly means of band-mean anomalies) and trend 2003-2022.

Stages (`python scripts/southern_shift/g34_ice_and_evenness.py verify [1 2] | a | b`):
  verify  item 1 (EBAF zonal table of the exploratory look; no sector statistic), item 2 (G24 trends of mean and log-mean tau;
          no h). Writes "verification" of outputs/g34/ice_and_evenness.json.
  a, b    each refuses to start unless the stored verification item of its part passed (1, 2).
Choices not fixed by the registration are marked CHOICE below.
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
from g5_ccf_ensemble import month_index
from darkening.config import RAW, OUT
from darkening.grids import land_fraction_1deg
from darkening import runlog

warnings.filterwarnings("ignore", category=RuntimeWarning)
OD = OUT / "g34"
DEST = OD / "ice_and_evenness.json"
EBAF_FILE = g24.EBAF_FILE
TOL1, TOL2 = 0.01, 0.005
SEASONS = ("DJF", "MAM", "JJA", "SON")
SEAS_OF_MONTH = {12: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1, 6: 2, 7: 2, 8: 2, 9: 3, 10: 3, 11: 3}
YEARS = np.arange(2003, 2024)
BEFORE = (2003, 2014)
WINDOWS = {"main_2017_2023": (2017, 2023), "sens_2017_2019": (2017, 2019)}
BELTS = {"45-55S": (-55.0, -45.0), "40-45S": (-45.0, -40.0), "50-60S": (-60.0, -50.0)}      # primary belt first
INS_MIN = 50.0
LAND_MAX = 0.1
ICE_THR = 0.15
R_EARTH_KM = 6371.0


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


def ebaf():
    return xr.open_dataset(EBAF_FILE)


# ------------------------------------------------------------------------------------------------ verification
def verify_item1():
    """Mean of calendar years 2017-2023 minus mean of 2003-2014 of the EBAF zonal mean (plain mean over rows and longitudes of a
    5-degree bin) of reflected SW (all-sky, clear-sky) against the exploratory table of the registration."""
    ref = {"all": {"40-45S": -0.34, "45-50S": -0.88, "50-55S": -0.87, "55-60S": -1.21},
           "clr": {"40-45S": 0.36, "45-50S": 0.40, "50-55S": 0.44, "55-60S": -0.84}}
    eb = ebaf()
    out, ok = {}, True
    yr = pd.to_datetime(eb.time.values).year.values
    for key, var in (("all", "toa_sw_all_mon"), ("clr", "toa_sw_clr_t_mon")):
        x = eb[var].load()
        out[key] = {}
        for bn, (lo, hi) in {"40-45S": (-45, -40), "45-50S": (-50, -45), "50-55S": (-55, -50), "55-60S": (-60, -55)}.items():
            z = x.sel(lat=slice(lo, hi)).mean(("lat", "lon")).values
            ann = {y: float(z[yr == y].mean()) for y in range(2003, 2024)}
            assert all((yr == y).sum() == 12 for y in range(2003, 2024))
            d = np.mean([ann[y] for y in range(2017, 2024)]) - np.mean([ann[y] for y in range(2003, 2015)])
            out[key][bn] = {"reproduced": float(d), "registered": ref[key][bn], "diff": float(d - ref[key][bn]), "pass": bool(abs(d - ref[key][bn]) <= TOL1)}
            ok &= out[key][bn]["pass"]
            print(f"item 1 [{key} {bn}] reproduced {d:+.4f}  registered {ref[key][bn]:+.2f}  diff {d - ref[key][bn]:+.4f}  pass {out[key][bn]['pass']}", flush=True)
    out["passed"] = bool(ok)
    return out


def verify_item2():
    """G24 trends (% per decade) of mean ln tau (x_tau) and log-mean tau, primary sample, from the G24 box set / anomaly / series / trend code."""
    ref = json.loads((OUT / "g24" / "property_budget.json").read_text())["samples"]["primary"]
    F = g24.get_feat("myd08", "std")
    sp = g24.SPECS["primary"]
    out, ok = {}, True
    for b in g24.BANDS:
        smask = g24.sample_mask(sp["t0"], sp["t1"], g24.SUN[b])
        boxes = g24.box_set(F["valid5"], smask, g24.cand_boxes(sp["lf"]) & g24.BAND2D[b])
        W = lambda s: g24.swin(s, sp["t0"], sp["t1"])
        got = {"x_tau": g24.tr(W(g24.bseries(g24.anomaly(F["xtau"], smask, boxes), boxes, b)), 100.0),
               "log_mean_tau": g24.tr(W(g24.bseries(g24.anomaly(F["logtau"], smask, boxes), boxes, b)), 100.0)}
        want = {"x_tau": ref[b]["trends_pct_per_dec"]["x_tau"]["slope"], "log_mean_tau": ref[b]["extras"]["log_mean_tau_pct_per_dec"]["slope"]}
        out[b] = {"n_boxes": int(boxes.sum()), "n_boxes_g24": ref[b]["n_boxes"]}
        for k in got:
            d = got[k]["slope"] - want[k]
            out[b][k] = {"reproduced": got[k]["slope"], "g24": want[k], "diff": float(d), "pass": bool(abs(d) <= TOL2)}
            ok &= out[b][k]["pass"]
            print(f"item 2 [{b} {k}] reproduced {got[k]['slope']:+.4f}  G24 {want[k]:+.4f}  diff {d:+.5f}  pass {out[b][k]['pass']}", flush=True)
        ok &= out[b]["n_boxes"] == out[b]["n_boxes_g24"]
    out["passed"] = bool(ok)
    return out


def verify(items):
    d = load_json()
    v = d.get("verification", {})
    for i in items:
        v[f"item{i}"] = jdump({1: verify_item1, 2: verify_item2}[i]())
        print(f"VERIFY ITEM {i} {'PASSED' if v[f'item{i}']['passed'] else 'FAILED'}", flush=True)
    d["verification"] = v
    save_json(d)
    runlog.write(OD / "verify_log", {"inputs": ["data/raw/ceres_ebaf_ed4.2.1", "data/extract/myd08_m3", "data/extract/myd08_m3x", "outputs/g24/property_budget.json"]},
                 {"stage": "verify", "items": items, "passed": {k: x["passed"] for k, x in v.items()}})
    return all(v[f"item{i}"]["passed"] for i in items)


# ------------------------------------------------------------------------------------------------ Part A
def season_year(times):
    """Season index (DJF..SON) and season-year label of monthly times. CHOICE: standard meteorological seasons, DJF labelled by the
    year of its January and February (Dec of the previous year)."""
    m = times.month.values
    s = np.array([SEAS_OF_MONTH[x] for x in m])
    y = times.year.values + (m == 12)
    return s, y


def load_ice():
    """Monthly Antarctic sea-ice area (1e6 km2, cells with concentration >= 0.15, ocean cells of the OISST land-sea mask) per 30-degree sector,
    Sep 2002 - Dec 2023: (T, 12)."""
    ice = xr.open_dataset(RAW / "oisst_icec" / "icec.mon.mean.nc").icec.sel(lat=slice(-90, 0), time=slice("2002-09", "2023-12"))
    lsm = xr.open_dataset(RAW / "oisst_icec" / "lsmask.oisst.nc").lsmask.isel(time=0, drop=True).sel(lat=slice(-90, 0))
    assert np.array_equal(lsm.lat.values, ice.lat.values) and ice.time.size == 256, ice.time.size
    x = ice.fillna(0.0).where(lsm == 1, 0.0)                 # concentration is a fraction (valid_range 0-1) although the attribute says percent
    assert float(x.max()) <= 1.0 + 1e-6
    lat = ice.lat.values.astype(np.float64)
    cell = (R_EARTH_KM ** 2) * np.deg2rad(0.25) ** 2 * np.cos(np.deg2rad(lat)) / 1e6          # 1e6 km2 per cell
    flag = (x.values >= ICE_THR) * cell[None, :, None]
    sec = (ice.lon.values // 30).astype(int)
    area = np.stack([flag[:, :, sec == k].sum((1, 2)) for k in range(12)], 1)
    return pd.to_datetime(ice.time.values), area


def season_table(times, vals, lag=False):
    """(years 2003-2023, 4, ...) seasonal means of monthly vals (T, ...) by season-year label; only complete 3-month blocks.
    lag=True: the preceding season's block (DJF of year y -> SON of y-1)."""
    s, y = season_year(times)
    out = np.full((YEARS.size, 4) + vals.shape[1:], np.nan)
    for iy, yy in enumerate(YEARS):
        for ss in range(4):
            if lag:
                sp, yp = (ss - 1) % 4, yy - (1 if ss == 0 else 0)
            else:
                sp, yp = ss, yy
            sel = (s == sp) & (y == yp)
            if sel.sum() == 3:
                out[iy, ss] = vals[sel].mean(0)
    return out


def albedo_units(belt, eb, lf):
    """Per-month all-sky albedo (reflected / insolation, cos-lat-weighted ocean cells, lf < 0.1) by sector for a belt: returns times, alb (T, 12),
    the seasonal mean reflected and insolation per sector (T, 12) and the band-mean insolation (T,) of the 45-55 S ocean cells."""
    lo, hi = belt
    sw = month_index(eb.toa_sw_all_mon.sel(lat=slice(lo, hi)).load())
    so = month_index(eb.solar_mon.sel(lat=slice(lo, hi)).load())
    oc = (lf.sel(lat=slice(lo, hi)).values < LAND_MAX)
    w = np.cos(np.deg2rad(sw.lat.values))[:, None] * oc
    sec = (sw.lon.values // 30).astype(int)
    R = np.full((sw.time.size, 12), np.nan); S = np.full((sw.time.size, 12), np.nan)
    for k in range(12):
        wk = w[:, sec == k]
        if wk.sum() == 0:
            continue
        R[:, k] = (sw.values[:, :, sec == k] * wk).sum((1, 2)) / wk.sum()
        S[:, k] = (so.values[:, :, sec == k] * wk).sum((1, 2)) / wk.sum()
    return pd.to_datetime(sw.time.values), R, S


def corr(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or a[ok].std() == 0 or b[ok].std() == 0:
        return float("nan")
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def nulls(da, di):
    """da, di: (4 seasons, 12 sectors). Rotation null: all 11 non-zero sector shifts of di (same shift in every season, within season);
    season null: all 23 non-identity permutations of the season order of di (the same permutation in every sector)."""
    r = corr(da.ravel(), di.ravel())
    rot = np.array([corr(da.ravel(), np.roll(di, s, axis=1).ravel()) for s in range(1, 12)])
    per = np.array([corr(da.ravel(), di[list(p)].ravel()) for p in itertools.permutations(range(4)) if p != (0, 1, 2, 3)])
    p = lambda nl: {"p_two_sided": float(np.mean(np.abs(nl) >= abs(r))), "p_one_sided": float(np.mean(nl >= r)),
                    "p_two_sided_plus1": float((1 + np.sum(np.abs(nl) >= abs(r))) / (1 + nl.size)), "n_null": int(nl.size), "null_values": [float(v) for v in nl]}
    return {"r": r, "n_units": int((np.isfinite(da) & np.isfinite(di)).sum()), "rotation": p(rot), "season_permutation": p(per)}


def part_a():
    t0 = time.time()
    eb = ebaf()
    lf = land_fraction_1deg()
    itimes, iarea = load_ice()
    ice_s = season_table(itimes, iarea)                     # (21, 4, 12)
    ice_lag = season_table(itimes, iarea, lag=True)
    yb = (YEARS >= BEFORE[0]) & (YEARS <= BEFORE[1])
    res = {"meta": {"before": BEFORE, "windows": WINDOWS, "belts": BELTS, "season_labels": SEASONS, "ice_area_unit": "1e6 km2",
                    "ice_area_definition": f"sum of cell areas with monthly-mean concentration >= {ICE_THR} (fraction), ocean cells of lsmask.oisst, whole Antarctic sector (all southern latitudes)",
                    "season_definition": "DJF = Dec of the previous year + Jan + Feb, labelled by the year of Jan/Feb; windows by season-year label",
                    "albedo_definition": "cos(lat)-weighted mean reflected all-sky SW / mean insolation over ocean cells (ERA5 land fraction < 0.1) of the sector and belt, seasonal mean of 3 months, per year",
                    "insolation_rule": f"season dropped if the 2003-2014 mean insolation of the 45-55 S ocean cells (all longitudes) < {INS_MIN} W m-2; the same set of seasons is used for every belt"}}
    # insolation rule from the 45-55 S belt
    tm, R0, S0 = albedo_units(BELTS["45-55S"], eb, lf)
    s0, y0 = season_year(tm)
    ins = {}
    for ss in range(4):
        sel = (s0 == ss) & (y0 >= BEFORE[0]) & (y0 <= BEFORE[1])
        ins[SEASONS[ss]] = float(np.nanmean(S0[sel]))
    keep_season = np.array([ins[x] >= INS_MIN for x in SEASONS])
    res["insolation_45_55S_by_season_W_m2"] = ins
    res["seasons_kept"] = [x for x, k in zip(SEASONS, keep_season) if k]
    print("insolation 45-55S by season", {k: round(v, 1) for k, v in ins.items()}, "kept", res["seasons_kept"], flush=True)
    # ice change per unit
    def dI(table):
        base = table[yb].mean(0)                                         # (4, 12)
        out = {}
        for wn, (a, b) in WINDOWS.items():
            w = (YEARS >= a) & (YEARS <= b)
            with np.errstate(invalid="ignore", divide="ignore"):
                out[wn] = np.where(base > 0, (table[w].mean(0) - base) / np.where(base > 0, base, np.nan), np.nan)
        return base, out
    base_s, dI_s = dI(ice_s)
    base_l, dI_l = dI(ice_lag)
    no_ice_any = ~(np.nan_to_num(ice_s) > 0).any(0)                      # (4,12): no ice in any year 2003-2023
    res["ice_base_mean_by_season_sector"] = {SEASONS[s]: [float(v) for v in base_s[s]] for s in range(4)}
    res["units_dropped_zero_ice_base"] = [[SEASONS[s], int(k) * 30] for s in range(4) for k in range(12) if keep_season[s] and not base_s[s, k] > 0]
    res["units_no_ice_at_any_time"] = [[SEASONS[s], int(k) * 30] for s in range(4) for k in range(12) if keep_season[s] and no_ice_any[s, k]]
    res["belts"] = {}
    for bn, belt in BELTS.items():
        tm, R, S = albedo_units(belt, eb, lf)
        rs, ss_ = season_table(tm, R), season_table(tm, S)               # (21,4,12)
        alpha = rs / ss_
        res["belts"][bn] = {}
        for wn, (a, b) in WINDOWS.items():
            w = (YEARS >= a) & (YEARS <= b)
            da = alpha[w].mean(0) - alpha[yb].mean(0)                    # (4,12)
            da[~keep_season] = np.nan
            dis, dil = dI_s[wn].copy(), dI_l[wn].copy()
            dis[~keep_season] = np.nan; dil[~keep_season] = np.nan
            dRw = rs[w].mean(0) - rs[yb].mean(0)
            dRw[~keep_season] = np.nan
            units = [{"sector_lon0": int(k) * 30, "season": SEASONS[s], "delta_alpha": float(da[s, k]), "delta_reflected_W_m2": float(dRw[s, k]),
                      "delta_ice_same": float(dis[s, k]), "delta_ice_lagged": float(dil[s, k]), "used_same": bool(np.isfinite(da[s, k]) and np.isfinite(dis[s, k])),
                      "used_lagged": bool(np.isfinite(da[s, k]) and np.isfinite(dil[s, k])), "ice_base_mean": float(base_s[s, k]),
                      "ice_base_mean_lagged_season": float(base_l[s, k])} for s in range(4) for k in range(12) if keep_season[s]]
            r = {"units": units, "same_season": nulls(da, dis), "lagged": nulls(da, dil)}
            rank = lambda v: sps.rankdata(v)
            for nm, di in (("same_season", dis), ("lagged", dil)):                    # supplementary, not in the rules
                ok = np.isfinite(da) & np.isfinite(di)
                r[nm]["spearman_supplementary"] = float(sps.spearmanr(da[ok], di[ok])[0]) if ok.sum() > 3 else float("nan")
            mk = lambda x, ax: [float(v) for v in np.nanmean(x, ax)]
            r["sector_means"] = {"lon0": [k * 30 for k in range(12)], "delta_alpha": mk(da, 0), "delta_ice_same": mk(dis, 0), "delta_ice_lagged": mk(dil, 0)}
            r["season_means"] = {"season": list(SEASONS), "delta_alpha": mk(da, 1), "delta_ice_same": mk(dis, 1), "delta_ice_lagged": mk(dil, 1)}
            r["mean_delta_alpha_all_used_units"] = float(np.nanmean(da))
            noice = np.zeros((4, 12), bool)
            for s, k in ((SEASONS.index(u[0]), u[1] // 30) for u in res["units_no_ice_at_any_time"]):
                noice[s, k] = True
            r["delta_alpha_units_no_ice"] = {"n": int(noice.sum()), "values": [float(v) for v in da[noice]] if noice.any() else [], "mean": float(np.nanmean(da[noice])) if noice.any() else None,
                                              "mean_delta_alpha_units_with_ice_base": float(np.nanmean(da[~noice & np.isfinite(dis)]))}
            res["belts"][bn][wn] = r
    # verdict (primary belt, main window)
    pm = res["belts"]["45-55S"]["main_2017_2023"]
    ps, pl = pm["same_season"], pm["lagged"]
    nuse = {"same": int(sum(u["used_same"] for u in pm["units"])), "lagged": int(sum(u["used_lagged"] for u in pm["units"]))}
    best = ps if ps["rotation"]["p_two_sided"] <= pl["rotation"]["p_two_sided"] else pl
    p_adj = min(1.0, 2 * best["rotation"]["p_two_sided"])
    follows = bool(best["r"] > 0 and p_adj < 0.05)
    res["verdict"] = {"n_usable_units": nuse, "fewer_than_30_usable_units": bool(min(nuse.values()) < 30),
                      "n_units_dropped_zero_ice_base": len(res["units_dropped_zero_ice_base"]),
                      "r_same": ps["r"], "p_rotation_same": ps["rotation"]["p_two_sided"], "r_lagged": pl["r"], "p_rotation_lagged": pl["rotation"]["p_two_sided"],
                      "version_with_smaller_p": "same_season" if best is ps else "lagged", "smaller_p_doubled": p_adj,
                      "category": "the shift follows the ice" if follows else "does not follow the ice",
                      "note": "p = share of the 11 rotation nulls with |r_null| >= |r| (g17.rot_test convention); the registration's rule is applied to r > 0 and 2 x the smaller p < 0.05"}
    # yearly series
    tm, R, S = albedo_units(BELTS["45-55S"], eb, lf)
    cosw = np.cos(np.deg2rad(eb.lat.sel(lat=slice(-55, -45)).values))
    lfb = (lf.sel(lat=slice(-55, -45)).values < LAND_MAX)
    sw = month_index(eb.toa_sw_all_mon.sel(lat=slice(-55, -45)).load()); so = month_index(eb.solar_mon.sel(lat=slice(-55, -45)).load())
    w2 = cosw[:, None] * lfb
    band_alb = (sw.values * w2).sum((1, 2)) / (so.values * w2).sum((1, 2))
    bt = pd.to_datetime(sw.time.values)
    sel = (bt.year >= 2003) & (bt.year <= 2023)
    a_m = pd.Series(band_alb[sel], index=bt[sel])
    a_an = a_m - a_m.groupby(a_m.index.month).transform("mean")
    ia = pd.Series(iarea.sum(1), index=itimes)
    ia = ia[(ia.index.year >= 2003) & (ia.index.year <= 2023)]
    i_an = ia - ia.groupby(ia.index.month).transform("mean")
    ya = a_an.groupby(a_an.index.year).mean().values
    yi = i_an.groupby(i_an.index.year).mean().values
    ser = {"years": [int(x) for x in YEARS], "band_albedo_anomaly": [float(v) for v in ya], "circumpolar_ice_area_anomaly_1e6km2": [float(v) for v in yi]}
    ser["correlation_yearly"] = {"r": corr(ya, yi), "n": int(YEARS.size), "p_naive": float(sps.pearsonr(ya, yi)[1])}
    ser["segments"] = {}
    for tag, brk in (("2003-2015|2016-2023_primary", 2016), ("2003-2014|2015-2023", 2015), ("2003-2016|2017-2023", 2017)):          # CHOICE: split not registered
        g1 = YEARS < brk
        res_a = ya - np.where(g1, ya[g1].mean(), ya[~g1].mean()); res_i = yi - np.where(g1, yi[g1].mean(), yi[~g1].mean())
        ser["segments"][tag] = {"r_residuals": corr(res_a, res_i), "p_naive": float(sps.pearsonr(res_a, res_i)[1]),
                                "segment_mean_diff_albedo": float(ya[~g1].mean() - ya[g1].mean()), "segment_mean_diff_ice": float(yi[~g1].mean() - yi[g1].mean())}
    res["yearly_series"] = ser
    res["meta"]["wall_seconds"] = time.time() - t0
    return res


# ------------------------------------------------------------------------------------------------ Part B
SHIFT_BEFORE, SHIFT_AFTER = (2003, 2014), (2017, 2021)
H_NEEDED = 0.01


def h_verdict(shift, ci):
    if shift - ci > H_NEEDED:
        return "clouds became more uneven by enough"
    if shift - ci > 0 and shift < H_NEEDED:
        return "more uneven, too little"
    if shift + ci < H_NEEDED and shift - ci <= 0:
        return "not more uneven"
    return "undetermined (outside the registered rules)"


def yearly_means(series, sm):
    return {int(y): float(np.nanmean(series[sm & (g24.YR == y)])) for y in range(2003, 2023) if np.isfinite(series[sm & (g24.YR == y)]).any()}


def stat_block(ser, sm, trend_window):
    """Yearly means, shift 2017-2021 minus 2003-2014 with the year-to-year (Welch) interval, trend over trend_window."""
    ym = yearly_means(ser, sm)
    a = [ym[y] for y in range(SHIFT_BEFORE[0], SHIFT_BEFORE[1] + 1)]
    b = [ym[y] for y in range(SHIFT_AFTER[0], SHIFT_AFTER[1] + 1)]
    sh = g24.welch(a, b) | {"mean_before": float(np.mean(a)), "mean_after": float(np.mean(b))}
    return {"yearly_means": ym, "shift": sh, "trend_per_decade": g24.tr(g24.swin(np.where(sm, ser, np.nan), *trend_window)), "n_months": int(sm.sum())}


def part_b():
    t0 = time.time()
    tau_v, re_v = g24.PAIRS["std"]
    st, have = g24.load_stack("myd08_m3", [tau_v, re_v])
    sx, hx = g24.load_stack("myd08_m3x", [g24.LOGTAU_VAR])
    assert np.array_equal(hx, have)
    valid, lg, _ = g24.pair_1deg(st[tau_v], st[re_v])
    lt = np.asarray(sx[g24.LOGTAU_VAR], np.float64) * g24.LN10                     # ln-units mean of ln tau (field is mean of log10 tau)
    both = valid & np.isfinite(lt)
    hcell = np.where(both, np.log(np.where(valid, np.asarray(st[tau_v], np.float64), 1.0)) - lt, np.nan)
    res = {"meta": {"definition": "h = ln(mean tau) - mean(ln tau) per 1-degree cell (cells with tau, r_e and log-mean tau), mean over 1-degree cells of the 5-degree box (>= 13 of 25 retrievals), G24 box sets",
                    "shift": "mean of yearly means 2017-2021 minus mean of yearly means 2003-2014 of the band-mean anomaly (about the calendar-month mean over the sample months), Welch interval of the yearly means (year-to-year)",
                    "second_instrument": "not run: data/extract/mod08_m3x does not exist"}}
    # value-range check of the log-mean field
    hv = hcell[both]
    res["value_range_check"] = {"n_cells": int(both.sum()), "h_cell_min": float(hv.min()), "h_cell_p1": float(np.percentile(hv, 1)), "h_cell_median": float(np.median(hv)),
                                "h_cell_p99": float(np.percentile(hv, 99)), "h_cell_max": float(hv.max()), "share_h_negative_below_minus1e-6": float((hv < -1e-6).mean()),
                                "share_h_negative_below_minus1e-3": float((hv < -1e-3).mean()),
                                "median_geometric_mean_tau_10_to_the_logmean": float(np.median(np.exp(lt[both]))),
                                "interpretation": "Jensen: ln(mean) >= mean(ln) for every cell if the field is the mean of log10 tau; negative values would show another quantity"}
    print("value range", res["value_range_check"], flush=True)
    F = g24.get_feat("myd08", "std")
    h5 = g24.to5np(hcell)
    h5 = np.where(F["valid5"], h5, np.nan)
    xt5 = g24.to5np(np.where(both, np.log(np.where(valid, np.asarray(st[tau_v], np.float64), 1.0)), np.nan)); xt5 = np.where(F["valid5"], xt5, np.nan)
    lt5 = g24.to5np(np.where(both, lt, np.nan)); lt5 = np.where(F["valid5"], lt5, np.nan)
    sp = g24.SPECS["primary"]
    res["bands"] = {}
    for b in g24.BANDS:
        smask_box = g24.sample_mask(sp["t0"], sp["t1"], g24.SUN[b])
        boxes = g24.box_set(F["valid5"], smask_box, g24.cand_boxes(sp["lf"]) & g24.BAND2D[b])
        r = {"n_boxes": int(boxes.sum()), "n_boxes_g24_primary": None}
        samples = {"all_months_2003_2022": (g24.sample_mask("2003-01", "2022-12", None), ("2003-01", "2022-12")),
                   "sunlit_months_2003_2022": (g24.sample_mask("2003-01", "2022-12", g24.SUN[b]), ("2003-07", "2022-06"))}
        for sn, (sm, tw) in samples.items():
            rs = {"trend_window": tw}
            for qn, arr, scale in (("h", h5, 1.0), ("mean_ln_tau_of_meantau", xt5, 1.0), ("log_mean_tau_ln_units", lt5, 1.0)):
                an = g24.anomaly(arr, sm, boxes)
                ser = g24.bseries(an, boxes, b)
                blk = stat_block(ser, sm, tw)
                rs[qn] = blk
            ser_raw = g24.bseries(np.where(boxes[None], h5, np.nan), boxes, b)
            rs["h_raw_level_yearly_means"] = yearly_means(ser_raw, sm)
            rs["verdict"] = {"category": h_verdict(rs["h"]["shift"]["diff"], rs["h"]["shift"]["ci95"]), "shift": rs["h"]["shift"]["diff"], "ci95": rs["h"]["shift"]["ci95"], "threshold": H_NEEDED}
            r[sn] = rs
        res["bands"][b] = r
    res["verdict_primary_southern_all_months"] = res["bands"]["40-60S"]["all_months_2003_2022"]["verdict"]
    res["meta"]["wall_seconds"] = time.time() - t0
    return res


if __name__ == "__main__":
    t0 = time.time()
    args = sys.argv[1:]
    stage = args[0] if args else ""
    if stage == "verify":
        items = [int(a) for a in args[1:]] or [1, 2]
        raise SystemExit(0 if verify(items) else 1)
    if stage in ("a", "b"):
        require({"a": 1, "b": 2}[stage])
        d = load_json()
        d[stage.upper()] = jdump({"a": part_a, "b": part_b}[stage]())
        save_json(d)
        runlog.write(OD, {"inputs": ["data/raw/ceres_ebaf_ed4.2.1", "data/raw/oisst_icec", "data/raw/era5_invariant/era5_lsm.nc", "data/extract/myd08_m3", "data/extract/myd08_m3x"]},
                     {"stage": stage, "wall_seconds": time.time() - t0})
        print(f"wrote {DEST} (stage {stage}, {time.time() - t0:.0f} s)", flush=True)
    else:
        raise SystemExit("usage: g34_ice_and_evenness.py verify [1 2] | a | b")
