"""G42: the lidar closure of the CERES darkening over the whole lidar record and every belt from 60 S to 60 N
(pre-registered in docs/analysis_plan.md, "G42", 2026-11-13T09:49:49Z)

Inputs: data/extract/calipso_occ3_{n,d} (scripts/acquisition/fetch_calipso.py N|D --occ3: CAL_LID_L3_Cloud_Occurrence-Standard-V2-00, every cell 60 S - 60 N, Jun 2006 - Jun 2023),
        EBAF all-sky reflected SW and insolation, ERA5 land fraction, MODIS Aqua/Terra (myd08_m3, mod08_m3) and VIIRS (cldprop_snpp) 3.7 um droplet number.
Regions: twelve 10-degree belts (lidar rows lo <= centre < hi as G40; EBAF rows centre-1 .. centre+1) and the bands 40-60 S, 40-60 N, 20-40 S, 20-40 N, 20 S-20 N, 60 S-60 N
(unions of the belts). Ocean = land fraction < 0.1.
Per region, monthly 2007-2022: albedo anomaly a' (EBAF, ocean cells, ratio of sums), opaque-fraction anomaly F' (sum TA0 / sum N, day + night counts pooled;
night and day alone are variants), both against the 2007-2022 calendar-month means. b_var = slope of a' on F' over 2007-2014 after removing each series' linear trend
(lag-1 inflated interval as g36.regress). rho = a' - b_var F'. Steps (before 2007-2014, after 2017-2022) by g36.step (lag-1 effective sample size); U = step of rho,
its interval with b_var's interval added in quadrature through the F_op step. Droplets: step of the belt-mean ln N_d anomaly (3.7 um).

Choices not fixed by the registration are marked CHOICE.
Stages (`python scripts/southern_shift/g42_lidar_closure_global.py verify | run`):
  verify  extract equals calipso_occ2 on every common cell and month; G40 belt values (mean delta-alpha, mean delta-F_op, U) reproduced from the new extract with G40's functions;
          this script's belt sums and belt albedo series equal G40's on G40's belts and months; synthetic series; liquid-amount check. No registered quantity outside the G40
          belts and 2010-2020 is computed.
  run     everything else; refuses to start unless the stored verification passed.
Output: outputs/g42/lidar_closure_global.json, run_log.json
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
import g40_lidar_closure as g40
import g41_three_way_closure as g41
from g5_ccf_ensemble import month_index
from darkening.config import OUT, ROOT
from darkening.grids import land_fraction_1deg
from darkening import runlog

warnings.filterwarnings("ignore", category=RuntimeWarning)
EX = ROOT / "data" / "extract"
OD = OUT / "g42"
DEST = OD / "lidar_closure_global.json"
MONTHS3 = pd.date_range("2007-01-01", "2022-12-01", freq="MS")
BEFORE_Y, AFTER_Y, AFTER_SHORT_Y = (2007, 2014), (2017, 2022), (2017, 2018)
REG_Y = (2007, 2014)
TREND_WINDOWS = ((2007, 2014), (2015, 2022))
SECTOR = g36.SECTOR                                   # 90 W - 0 (lidar longitudes 270 .. 360)
LF_MAX = g36.LF_MAX
RATIO_ACCOUNTS = 0.5
C_MID = (0.028, 0.045, 0.066)
C_PRIMARY = 0.045
FRAC_MONTH_MIN = 0.30       # CHOICE: a month enters the droplet series when its valid retrievals carry >= 30 % of the region's ocean weight
STEP_LIMIT = 0.005          # registered: yearly F_op step between 2016 and 2018 and between 2019 and 2021
BELTS12 = {"50-60S": (-60.0, -50.0), "40-50S": (-50.0, -40.0), "30-40S": (-40.0, -30.0), "20-30S": (-30.0, -20.0), "10-20S": (-20.0, -10.0), "0-10S": (-10.0, 0.0),
           "0-10N": (0.0, 10.0), "10-20N": (10.0, 20.0), "20-30N": (20.0, 30.0), "30-40N": (30.0, 40.0), "40-50N": (40.0, 50.0), "50-60N": (50.0, 60.0)}
BANDS6 = {"40-60S": (-60.0, -40.0), "20-40S": (-40.0, -20.0), "20S-20N": (-20.0, 20.0), "20-40N": (20.0, 40.0), "40-60N": (40.0, 60.0), "60S-60N": (-60.0, 60.0)}
MID_LAT = {"50-60S", "40-50S", "40-50N", "50-60N", "40-60S", "40-60N"}      # registered mid-latitude slopes used unscaled
RETR = {"aqua": ("myd08_m3", "re37", BEFORE_Y, AFTER_Y), "terra": ("mod08_m3", "re37", BEFORE_Y, (2017, 2019)), "viirs": ("cldprop_snpp", "re37", (2012, 2014), AFTER_Y)}
LIGHTS = ("night", "day")
FIELDS3 = ("N", "NEXC", "TA0")
SEED = 20261113


def jdump(o):
    return json.loads(json.dumps(g41.clean(o)))


def load_json():
    return json.loads(DEST.read_text()) if DEST.exists() else {}


def save_json(d):
    OD.mkdir(parents=True, exist_ok=True)
    DEST.write_text(json.dumps(g41.clean(d), indent=1))


# ------------------------------------------------------------------------------------------------ data
def load3(light, months, fields):
    """Monthly occ3 files of one lighting as int64 arrays on `months` (same structure as g36.load_lidar; `present` flags the months with a file)."""
    od = EX / f"calipso_occ3_{light}"
    files = {pd.Timestamp(p.stem[-7:] + "-01"): p for p in sorted(od.glob(f"calipso_occ3_{light}_????-??.nc"))}
    present = np.array([t in files for t in months])
    first = xr.open_dataset(files[months[np.flatnonzero(present)[0]]])
    lat, lon = first.lat.values, first.lon.values
    first.close()
    arr = {k: None for k in fields}
    for k in np.flatnonzero(present):
        with xr.open_dataset(files[months[k]]) as d:
            assert np.array_equal(d.lat.values, lat) and np.array_equal(d.lon.values, lon)
            for f in fields:
                v = d[f].isel(time=0).values.astype(np.int64)
                if arr[f] is None:
                    arr[f] = np.zeros((len(months),) + v.shape, np.int64)
                arr[f][k] = v
    return {"lat": lat, "lon": lon, "present": present, "attrs": None, **arr}


def cell_mask(lat, lon, lf, lo, hi, sector_out=False):
    m = (lat[:, None] >= lo) & (lat[:, None] < hi) & (lf < LF_MAX) & np.ones((1, lon.size), bool)
    if sector_out:
        m &= ~((lon[None, :] >= SECTOR[0]) & (lon[None, :] < SECTOR[1]))
    return m


def sums3(L, mask, fields=FIELDS3):
    out = {}
    for f in fields:
        out[f] = L[f][:, mask].sum(1).astype(float)
        out[f][~L["present"]] = np.nan
    return out


def ebaf_arrays(eb, months, lf1):
    sw = month_index(eb.toa_sw_all_mon.sel(time=slice(str(months[0].date()), str((months[-1] + pd.offsets.MonthEnd(1)).date()))).load()).reindex(time=months)
    so = month_index(eb.solar_mon.sel(time=slice(str(months[0].date()), str((months[-1] + pd.offsets.MonthEnd(1)).date()))).load()).reindex(time=months)
    lat, lon = sw.lat.values, sw.lon.values
    assert np.isfinite(sw.values).all() and np.isfinite(so.values).all(), "EBAF has missing months in the window"
    assert np.array_equal(lat, lf1.lat.values) and np.array_equal(lon, lf1.lon.values) and (np.diff(lat) > 0).all()
    return {"sw": sw.values, "so": so.values, "lat": lat, "lon": lon, "lf": lf1.values}


def albedo_series(E, months, lo, hi, lidar_lat, sector_out=False):
    """Monthly ocean albedo of the EBAF rows covering the lidar rows lo <= centre < hi (centre - 1 .. centre + 1); cos(lat) x (land fraction < g34.LAND_MAX) weights as g40.belt_albedo_monthly."""
    r = lidar_lat[(lidar_lat >= lo) & (lidar_lat < hi)]
    e0, e1 = float(r.min() - 1.0), float(r.max() + 1.0)
    rows = (E["lat"] >= e0) & (E["lat"] <= e1)
    w = np.cos(np.deg2rad(E["lat"]))[:, None] * (E["lf"] < g34.LAND_MAX) * rows[:, None] * np.ones((1, E["lon"].size))
    if sector_out:
        w = w * (~((E["lon"][None, :] >= SECTOR[0]) & (E["lon"][None, :] < SECTOR[1])))
    a = (E["sw"] * w).sum((1, 2)) / (E["so"] * w).sum((1, 2))
    return pd.Series(a, index=months), (e0, e1)


# ------------------------------------------------------------------------------------------------ statistics
def win(s, y0, y1):
    return s.loc[f"{y0}-01-01":f"{y1}-12-31"]


def step_y(s, before=BEFORE_Y, after=AFTER_Y):
    return g36.step(win(s, *before).values, win(s, *after).values)


def regress_detrended(a, f, period=REG_Y):
    """Slope of a on f over the period after removing a linear time trend from each series (on the months where both are finite); the interval is inflated by sqrt((1 + r)/(1 - r)),
    r the lag-1 autocorrelation of the residuals floored at 0 (as g36.regress)."""
    ya, xa = win(a, *period).values, win(f, *period).values
    ok = np.isfinite(ya) & np.isfinite(xa)
    t = np.arange(ya.size, dtype=float)[ok]
    y, x = ya[ok], xa[ok]
    y = y - np.polyval(np.polyfit(t, y, 1), t)
    x = x - np.polyval(np.polyfit(t, x, 1), t)
    xc = x - x.mean()
    slope = float((xc * (y - y.mean())).sum() / (xc ** 2).sum())
    res = (y - y.mean()) - slope * xc
    r = float(np.corrcoef(res[:-1], res[1:])[0, 1]) if res.size > 3 else 0.0
    r = max(r, 0.0)
    se = float(np.sqrt((res ** 2).sum() / (res.size - 2) / (xc ** 2).sum()) * np.sqrt((1 + r) / (1 - r)))
    return {"slope": slope, "se": se, "ci95": 1.96 * se, "n": int(ok.sum()), "r1_resid": r, "r2": float(np.corrcoef(x, y)[0, 1] ** 2),
            "positive_with_interval": bool(slope - 1.96 * se > 0)}


def trend(s, y0, y1):
    """Least-squares trend per decade of the monthly series over calendar years y0..y1; interval inflated by the lag-1 autocorrelation of the residuals (floored at 0)."""
    v = win(s, y0, y1).values
    t = np.arange(v.size) / 120.0
    ok = np.isfinite(v)
    tt, vv = t[ok], v[ok]
    tc = tt - tt.mean()
    slope = float((tc * (vv - vv.mean())).sum() / (tc ** 2).sum())
    res = (vv - vv.mean()) - slope * tc
    # lag-1 of the residuals on consecutive finite months
    full = np.full(v.size, np.nan)
    full[ok] = res
    p2 = np.isfinite(full[:-1]) & np.isfinite(full[1:])
    r = float(np.corrcoef(full[:-1][p2], full[1:][p2])[0, 1]) if p2.sum() > 3 else 0.0
    r = max(r, 0.0)
    se = float(np.sqrt((res ** 2).sum() / (res.size - 2) / (tc ** 2).sum()) * np.sqrt((1 + r) / (1 - r)))
    return {"slope_per_decade": slope, "se": se, "ci95": 1.96 * se, "n": int(ok.sum()), "r1_resid": r}


def timing_verdict(t1, t2):
    neg = lambda t: bool(t["slope_per_decade"] + t["ci95"] < 0)
    zero = lambda t: bool(abs(t["slope_per_decade"]) <= t["ci95"])
    if neg(t1) and neg(t2):
        return "steady"
    if neg(t2) and zero(t1):
        return "after 2014 only"
    if neg(t1) and zero(t2):
        return "before 2015 only"
    return "not resolved"


def mean_verdict(b, sa, P, ciP, U, ciU):
    """The registered rule. b: regress_detrended dict; sa: step of alpha'."""
    if not b["positive_with_interval"]:
        return "no verdict (b_var not positive with its interval)"
    if not (sa["step"] + sa["ci95"] < 0):
        return "no darkening to account for"
    ratio = P / sa["step"]
    if ratio >= RATIO_ACCOUNTS and P + ciP < 0:
        return "opaque cloud accounts for the darkening"
    if U + ciU < 0 and ratio < RATIO_ACCOUNTS:
        return "opaque cloud does not account for the darkening"
    return "undetermined"


def analyse_series(alpha, F, after=AFTER_Y):
    """Everything per region from two monthly series on MONTHS3 (raw albedo, raw opaque fraction)."""
    a, f = g36.dse(alpha), g36.dse(F)
    b = regress_detrended(a, f)
    rho = a - b["slope"] * f
    sa, sF, sU = step_y(a, after=after), step_y(f, after=after), step_y(rho, after=after)
    dF = sF["step"]
    P = b["slope"] * dF
    ciP = float(np.hypot(b["slope"] * sF["ci95"], dF * b["ci95"]))
    U = sU["step"]
    ciU = float(np.hypot(sU["ci95"], dF * b["ci95"]))
    d_alpha = sa["step"]
    ratio = P / d_alpha if d_alpha != 0 else float("nan")
    # delta-method interval of the ratio, ignoring the covariance of P and d_alpha (information only)
    ci_ratio = float(np.hypot(ciP / d_alpha, P * sa["ci95"] / d_alpha ** 2)) if d_alpha != 0 else float("nan")
    out = {"b_var": b, "delta_alpha": {"value": d_alpha, "ci95": sa["ci95"], "mean_before": sa["mean_before"], "mean_after": sa["mean_after"]},
           "delta_F_op": {"value": dF, "ci95": sF["ci95"]}, "b_var_delta_F_op": {"value": P, "ci95": ciP},
           "U": {"value": U, "ci95": ciU, "ci95_step_only": sU["ci95"]}, "ratio_bvarDeltaFop_over_delta_alpha": {"value": ratio, "ci95_delta_method": ci_ratio},
           "check_U_equals_dalpha_minus_P": float(abs((d_alpha - P) - U)), "mean_verdict": mean_verdict(b, sa, P, ciP, U, ciU)}
    return out, {"alpha": a, "F": f, "rho": rho}


# ------------------------------------------------------------------------------------------------ droplets
def dxN_step(anom, months_idx, w, before, after, frac_min=FRAC_MONTH_MIN):
    """Step (after - before, lag-1 interval) of the region's monthly mean anomaly of ln N_d. anom (T, L, 360) anomalies on g24.MASTER (NaN outside the used months and
    where there is no retrieval); w (L, 360) region weights. A month enters if its valid cells carry >= frac_min of the weight."""
    ok = np.isfinite(anom)
    num = np.nansum(anom * w[None], (1, 2))
    den = (ok * w[None]).sum((1, 2))
    share = den / w.sum()
    ser = np.where(share >= frac_min, num / np.where(den > 0, den, np.nan), np.nan)
    s = pd.Series(ser, index=g24.MASTER)
    sb = s.loc[f"{before[0]}-01-01":f"{before[1]}-12-31"].values
    sa = s.loc[f"{after[0]}-01-01":f"{after[1]}-12-31"].values
    st = g36.step(sb, sa)
    shr = pd.Series(np.where(share > 0, share, np.nan), index=g24.MASTER)
    st["months_before"], st["months_after"] = int(np.isfinite(sb).sum()), int(np.isfinite(sa).sum())
    st["mean_valid_weight_share_before"] = float(np.nanmean(np.where(np.isfinite(sb), shr.loc[f"{before[0]}-01-01":f"{before[1]}-12-31"].values, np.nan))) if np.isfinite(sb).any() else float("nan")
    st["mean_valid_weight_share_after"] = float(np.nanmean(np.where(np.isfinite(sa), shr.loc[f"{after[0]}-01-01":f"{after[1]}-12-31"].values, np.nan))) if np.isfinite(sa).any() else float("nan")
    return st


def used_months(have, before, after):
    yr = g24.YR
    return have & (((yr >= before[0]) & (yr <= before[1])) | ((yr >= after[0]) & (yr <= after[1])))


def liquid_clim():
    """Calendar-month climatology of the FBCT liquid cloud amount (sum of amount_liq / 100 over the 42 types, as G41), Jul 2003 - Jun 2019: (12, 180, 360)."""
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
    return acc / cnt[:, None, None]


def liquid_zone(clim, lf1, lo, hi, months):
    lat = np.arange(-89.5, 90, 1.0)
    r = (lat > lo) & (lat < hi)
    oc = lf1.values < g34.LAND_MAX
    w = np.cos(np.deg2rad(lat[r]))[:, None] * oc[r]
    return float(np.mean([(clim[m - 1][r] * w).sum() / w.sum() for m in months]))


# ------------------------------------------------------------------------------------------------ verification
def check_extract_equals_occ2():
    out, ok = {}, True
    for key in ("n", "d"):
        fa = {p.stem[-7:]: p for p in (EX / f"calipso_occ3_{key}").glob(f"calipso_occ3_{key}_????-??.nc")}
        fb = {p.stem[-7:]: p for p in (EX / f"calipso_occ2_{key}").glob(f"calipso_occ2_{key}_????-??.nc")}
        common = sorted(set(fa) & set(fb))
        mx, nvar, attr_bad, shape = 0.0, 0, [], None
        for m in common:
            with xr.open_dataset(fa[m]) as a, xr.open_dataset(fb[m]) as b:
                assert set(a.data_vars) == set(b.data_vars), m
                assert np.array_equal(a.lat.values, b.lat.values) and np.array_equal(a.lon.values, b.lon.values), m
                for v in a.data_vars:
                    mx = max(mx, float(np.abs(a[v].values.astype(np.int64) - b[v].values.astype(np.int64)).max()))
                    nvar += 1
                if dict(a.attrs) != dict(b.attrs):
                    attr_bad.append(m)
                shape = [int(a.sizes["lat"]), int(a.sizes["lon"])]
        out[key] = {"months_compared": len(common), "cells_per_month": shape, "variables_compared": nvar, "max_abs_difference": mx, "attribute_mismatch_months": attr_bad,
                    "months_in_occ3_not_in_occ2": len(set(fa) - set(fb))}
        ok &= bool(mx == 0 and len(common) >= 130 and not attr_bad)
    out["passed"] = bool(ok)
    return out


def check_manifest_and_completeness():
    out, ok = {}, True
    import fetch_calipso as fc
    for key in ("n", "d"):
        od = EX / f"calipso_occ3_{key}"
        man = json.loads((od / "MANIFEST.json").read_text())
        have = {p.name for p in od.glob(f"calipso_occ3_{key}_????-??.nc")}
        src = fc.granules(key.upper())
        want = {m for m in src if "2006-06" <= m <= "2023-06"}
        got = {n[-10:-3] for n in have}
        missing_source = [t.strftime("%Y-%m") for t in pd.date_range("2006-06-01", "2023-06-01", freq="MS") if t.strftime("%Y-%m") not in src]
        bad_attr, resid = [], 0
        for n in sorted(have):
            with xr.open_dataset(od / n) as a:
                resid = max(resid, int(a.attrs["partition_max_abs_residual"]))
                if a.attrs["reducer"] != fc.REDUCER2:
                    bad_attr.append(n)
        leftovers = [p.name for p in od.glob("_*.hdf")] + [p.name for p in od.glob("*.part")]
        full = all(all(k in man.get(n, {}) for k in ("source_url", "bytes", "sha256")) for n in have)
        out[key] = {"files": len(have), "source_granules_in_window": len(want), "files_equal_source_list": bool(got == want), "months_missing_at_source": missing_source,
                    "manifest_complete": bool(full and len(man) >= len(have)), "partition_max_abs_residual": resid, "wrong_reducer": bad_attr, "leftover_files": leftovers,
                    "total_bytes_downloaded": int(sum(man[n]["bytes"] for n in have if n in man))}
        ok &= bool(got == want and full and resid == 0 and not bad_attr and not leftovers)
    out["passed"] = bool(ok)
    return out


def check_g40_reproduction():
    """G40's belt functions on the new extract (G40's months, belts and windows): mean delta-alpha, mean delta-F_op, b_var and U equal the committed values; this script's belt sums
    and belt albedo series equal G40's on the same belts and months (the albedo to 1e-6: G40 sums float32
    products in float32, this script in float64; the observed difference is 4e-8 to 7e-8 in an albedo of about 0.3)."""
    ref = json.loads(g40.DEST.read_text())["belts"]
    data = {l: load3(k, g36.MONTHS, g36.CAL_FIELDS) for l, k in g36.LIGHT.items()}
    lat, lon = data["night"]["lat"], data["night"]["lon"]
    lf = g36.lidar_land_fraction(lat, lon)
    eb = g34.ebaf()
    lf1 = land_fraction_1deg()
    E = ebaf_arrays(eb, g36.MONTHS, lf1)
    out, ok = {"belts": {}}, True
    for bn, (lo, hi) in g40.BELTS.items():
        u = g40.belt_units(data, lf, eb, lf1, lo, hi)
        us = g40.usable_mask(u)
        alb = g40.belt_albedo_monthly(eb, lf1, u["ebaf_rows"])
        bv = g40.b_var(u, alb, "pooled")
        dF_all = u["lu"]["pooled"]["delta"]["F_op"]
        m_da, m_dF = float(np.mean(u["da"][us])), float(np.mean(dF_all[us]))
        U = m_da - bv["slope"] * m_dF
        c = ref[bn]["closure"]["pooled"]
        d = max(abs(m_da - c["mean_dalpha"]["value"]), abs(m_dF - c["mean_dF_op"]["value"]), abs(U - c["U"]["value"]))
        # this script's fast paths
        mask = cell_mask(lat, lon, lf, lo, hi)
        s_mine = sums3(data["night"], mask)
        s_g36 = g36.band_sums(data["night"], mask)
        d_sums = max(float(np.nanmax(np.abs(s_mine[k] - s_g36[k]))) for k in FIELDS3)
        alb_mine, (e0, e1) = albedo_series(E, g36.MONTHS, lo, hi, lat)
        d_alb = float(np.abs(alb_mine.values - alb.values).max())
        good = bool(d < 1e-12 and d_sums == 0 and d_alb < 1e-6 and (e0, e1) == tuple(u["ebaf_rows"]) and int(us.sum()) == ref[bn]["n_usable_units"])
        out["belts"][bn] = {"mean_dalpha": m_da, "mean_dalpha_committed": c["mean_dalpha"]["value"], "mean_dF_op": m_dF, "mean_dF_op_committed": c["mean_dF_op"]["value"], "U": U,
                            "U_committed": c["U"]["value"], "max_abs_diff_g40_values": d, "max_abs_diff_band_sums": d_sums, "max_abs_diff_albedo_series": d_alb,
                            "n_usable": int(us.sum()), "pass": good}
        ok &= good
        print(f"item G40 [{bn}] mean d_alpha {m_da:+.7f} (G40 {c['mean_dalpha']['value']:+.7f})  mean dF_op {m_dF:+.7f} (G40 {c['mean_dF_op']['value']:+.7f})  U {U:+.7f} (G40 {c['U']['value']:+.7f})  "
              f"max diff {d:.1e}  sums diff {d_sums:.0e}  albedo diff {d_alb:.1e}  pass {good}", flush=True)
    out["passed"] = bool(ok)
    return out


def synth_pair(rng, b=0.25, rho_fn=None, dF=-0.010, noise_F=0.01, noise_a=0.0012, r=0.5):
    n = len(MONTHS3)
    t = (MONTHS3.year.values - 2007) + (MONTHS3.month.values - 1) / 12.0
    def ar1(sd):
        e = np.zeros(n); z = rng.standard_normal(n) * sd * np.sqrt(1 - r ** 2)
        e[0] = rng.standard_normal() * sd
        for k in range(1, n):
            e[k] = r * e[k - 1] + z[k]
        return e
    seas = 0.02 * np.sin(2 * np.pi * (MONTHS3.month.values - 1) / 12.0)
    Fv = 0.40 + seas + ar1(noise_F) + np.where(MONTHS3.year.values >= 2017, dF, 0.0)
    rho = rho_fn(t) if rho_fn else np.zeros(n)
    av = 0.30 + 0.5 * seas + b * (Fv - 0.40 - seas) + rho + ar1(noise_a)
    return pd.Series(av, index=MONTHS3), pd.Series(Fv, index=MONTHS3), pd.Series(rho, index=MONTHS3)


def check_synthetic():
    out = {}
    rng = np.random.default_rng(SEED)
    b0, dF0 = 0.25, -0.010
    cases = {"steady": lambda t: -0.0040 * t / 10.0, "after_2014_only": lambda t: -0.0060 * np.clip(t - 8.0, 0, None) / 10.0, "none": lambda t: 0 * t}
    cover = {k: 0 for k in ("b", "dF", "U", "P")}
    nseed = 150
    for s in range(nseed):
        a, f, rho = synth_pair(rng, b0, cases["steady"], dF0)
        res, ser = analyse_series(a, f)
        rb = rho.loc["2007-01-01":"2014-12-31"].mean(); ra = rho.loc["2017-01-01":"2022-12-31"].mean()
        Ut = ra - rb
        cover["b"] += abs(res["b_var"]["slope"] - b0) <= res["b_var"]["ci95"]
        cover["dF"] += abs(res["delta_F_op"]["value"] - dF0) <= res["delta_F_op"]["ci95"]
        cover["U"] += abs(res["U"]["value"] - Ut) <= res["U"]["ci95"]
        cover["P"] += abs(res["b_var_delta_F_op"]["value"] - b0 * dF0) <= res["b_var_delta_F_op"]["ci95"]
    cov = {k: v / nseed for k, v in cover.items()}
    out["coverage_150_seeds_steady_case"] = {**cov, "expected_range": [0.85, 1.0], "pass": bool(all(0.85 <= v <= 1.0 for v in cov.values()))}
    # recovery and verdicts, one noise realisation per case (smaller noise so that the trends are resolved)
    rows = {}
    for name, fn in cases.items():
        a, f, rho = synth_pair(np.random.default_rng(SEED + 5), b0, fn, dF0, noise_F=0.006, noise_a=0.0006)
        res, ser = analyse_series(a, f)
        t1, t2 = (trend(ser["rho"], *w) for w in TREND_WINDOWS)
        tt = np.arange(len(MONTHS3)) / 12.0
        exp = {"steady": (-0.0040, -0.0040), "after_2014_only": (0.0, -0.0060), "none": (0.0, 0.0)}[name]
        rows[name] = {"b_var": res["b_var"]["slope"], "b_true": b0, "dF_op": res["delta_F_op"]["value"], "dF_true": dF0, "U": res["U"]["value"],
                      "U_true": float(rho.loc["2017":"2022"].mean() - rho.loc["2007":"2014"].mean()), "U_ci95": res["U"]["ci95"],
                      "trend_rho_2007_2014": t1["slope_per_decade"], "trend_rho_2015_2022": t2["slope_per_decade"], "trend_true": list(exp),
                      "timing": timing_verdict(t1, t2), "mean_verdict": res["mean_verdict"], "U_equals_dalpha_minus_P": res["check_U_equals_dalpha_minus_P"]}
    out["cases"] = rows
    s_ok = (abs(rows["steady"]["b_var"] - b0) < 0.03 and abs(rows["steady"]["dF_op"] - dF0) < 0.004 and abs(rows["steady"]["U"] - rows["steady"]["U_true"]) < rows["steady"]["U_ci95"]
            and rows["steady"]["timing"] == "steady" and rows["after_2014_only"]["timing"] == "after 2014 only" and rows["none"]["timing"] == "not resolved"
            and rows["steady"]["mean_verdict"] == "opaque cloud does not account for the darkening" and all(abs(r["U_equals_dalpha_minus_P"]) < 1e-12 for r in rows.values())
            and abs(rows["steady"]["trend_rho_2015_2022"] - (-0.0040)) < 0.0015 and abs(rows["after_2014_only"]["trend_rho_2015_2022"] - (-0.0060)) < 0.002)
    out["recovery_and_verdicts"] = {"pass": bool(s_ok)}
    # a belt whose darkening is carried by opaque cloud: alpha' = b F' only with F' falling
    a, f, rho = synth_pair(np.random.default_rng(SEED + 9), b0, None, -0.04, noise_F=0.006, noise_a=0.0006)
    res, _ = analyse_series(a, f)
    out["opaque_cloud_accounts"] = {"verdict": res["mean_verdict"], "ratio": res["ratio_bvarDeltaFop_over_delta_alpha"]["value"], "pass": bool(res["mean_verdict"] == "opaque cloud accounts for the darkening")}
    # b_var not positive with its interval: no relation
    a2 = pd.Series(0.3 + 0.001 * np.random.default_rng(3).standard_normal(len(MONTHS3)), index=MONTHS3)
    res2, _ = analyse_series(a2, f)
    out["b_not_positive"] = {"verdict": res2["mean_verdict"], "pass": bool(res2["mean_verdict"].startswith("no verdict (b_var"))}
    # timing rule, directly
    mk = lambda s, c: {"slope_per_decade": s, "ci95": c}
    tv = {"steady": timing_verdict(mk(-0.003, 0.001), mk(-0.004, 0.001)), "after": timing_verdict(mk(0.0005, 0.001), mk(-0.004, 0.001)), "before": timing_verdict(mk(-0.003, 0.001), mk(0.0, 0.001)),
          "unres": timing_verdict(mk(0.003, 0.001), mk(-0.004, 0.001))}
    out["timing_rule"] = {**tv, "pass": bool(tv == {"steady": "steady", "after": "after 2014 only", "before": "before 2015 only", "unres": "not resolved"})}
    # step of a belt series with a known step in the droplet field
    L, T = 6, g24.NT
    x = np.zeros((T, L, 360)) + np.sin(g24.MON[:, None, None] * 0.7)
    x[(g24.YR >= 2017)] += -0.03
    x += (np.arange(L)[None, :, None] * 0.01)
    have = np.ones(T, bool)
    used = used_months(have, BEFORE_Y, AFTER_Y)
    anom = g37.anomalies(x, used)
    st = dxN_step(anom, None, np.ones((L, 360)), BEFORE_Y, AFTER_Y)
    out["droplet_step"] = {"step": st["step"], "true": -0.03, "pass": bool(abs(st["step"] + 0.03) < 1e-12 and st["months_before"] == 96 and st["months_after"] == 72)}
    # a missing retrieval in half the cells of the after window changes nothing (anomaly about the per-cell mean) and a month with too little weight is dropped
    x2 = x.copy(); x2[(g24.YR >= 2020) & (g24.YR <= 2022), :, :180] = np.nan
    anom2 = g37.anomalies(x2, used)
    st2 = dxN_step(anom2, None, np.ones((L, 360)), BEFORE_Y, AFTER_Y)
    x3 = x.copy(); x3[(g24.YR == 2018), :, :] = np.nan
    st3 = dxN_step(g37.anomalies(x3, used), None, np.ones((L, 360)), BEFORE_Y, AFTER_Y)
    out["droplet_missing_cells"] = {"step_half_cells_missing_2020_22": st2["step"], "months_after_all_missing_2018": st3["months_after"], "step_2018_missing": st3["step"],
                                    "pass": bool(abs(st2["step"] + 0.03) < 0.01 and st3["months_after"] == 60 and abs(st3["step"] + 0.03) < 1e-12)}
    # percent per decade and a* arithmetic
    U, ciU, c, dx, cix = -0.004, 0.001, 0.045, -0.03, 0.004
    astar, ci_a = U - c * dx, float(np.hypot(ciU, c * cix))
    out["a_star_arithmetic"] = {"a_star": astar, "ci95": ci_a, "expected": [-0.004 + 0.00135, float(np.hypot(0.001, 0.045 * 0.004))], "pass": bool(abs(astar - (-0.00265)) < 1e-12)}
    out["passed"] = bool(all(v["pass"] for v in out.values() if isinstance(v, dict) and "pass" in v))
    for k, v in out.items():
        if isinstance(v, dict):
            print(f"item synthetic [{k}] {json.dumps(g41.clean(v))[:300]}", flush=True)
    return out


def check_liquid_and_dxN(lf1):
    """Liquid cloud amount of 40-60 S / 40-60 N against G24's sum_a (as G41), and the droplet step of this script (Aqua 3.7 um) against G41's unit mean on G40's belts and windows
    (information; gross-error gate only, the unit means drop seasons and are weighted differently)."""
    clim = liquid_clim()
    ref = json.loads((OUT / "g24" / "property_budget.json").read_text())["samples"]["primary"]
    out = {}
    for h, (lo, hi) in (("40-60S", (-60, -40)), ("40-60N", (40, 60))):
        mine = liquid_zone(clim, lf1, lo, hi, g24.SUN[h])
        theirs = ref[h]["K"]["sunlit_mean"]["sum_a"]
        out[f"liquid_amount_{h}"] = {"this_script": mine, "G24_sum_a": theirs, "pass": bool(abs(mine - theirs) < 0.05)}
        print(f"item liquid [{h} sunlit] {mine:.4f}  G24 sum_a {theirs:.4f}", flush=True)
    g41ref = json.loads((OUT / "g41" / "three_way_closure.json").read_text())["belts"]
    f = g41.load_xN("myd08_m3", "re37")
    lat = f["lat"]
    win_b, win_a = (2010, 2014), (2017, 2020)
    used = used_months(f["have"], win_b, win_a)
    anom = g37.anomalies(f["xN"], used)
    lidar_lat = np.arange(-60.0, 61.0, 2.0)
    rows, ok = {}, True
    for bn, (lo, hi) in g40.BELTS.items():
        r = lidar_lat[(lidar_lat >= lo) & (lidar_lat < hi)]
        w = g41.rows_weights(lat, lf1, (float(r.min() - 1), float(r.max() + 1)))
        st = dxN_step(anom, None, w, win_b, win_a)
        want = g41ref[bn]["retrievals"]["aqua37"]["mean_dxN"]["value"]
        rows[bn] = {"this_script_step": st["step"], "g41_unit_mean": want, "abs_diff": abs(st["step"] - want), "ci95": st["ci95"]}
        ok &= bool(np.sign(st["step"]) == np.sign(want) and abs(st["step"] - want) < 0.02)
        print(f"item dxN [{bn}] Aqua 3.7 um 2010-14 -> 2017-20: this script {st['step']:+.4f} +- {st['ci95']:.4f}  G41 unit mean {want:+.4f}", flush=True)
    out["dxN_against_g41_units"] = {"belts": rows, "pass": ok, "gate": "same sign and |difference| < 0.02 (units drop JJA/DJF and are weighted per unit)"}
    out["passed"] = bool(all(v["pass"] for v in out.values() if isinstance(v, dict) and "pass" in v))
    return out


def verify():
    t0 = time.time()
    out = {}
    out["item1_extract_equals_occ2"] = check_extract_equals_occ2()
    for k in ("n", "d"):
        v = out["item1_extract_equals_occ2"][k]
        print(f"item 1 [{k}] months compared {v['months_compared']}, cells per month {v['cells_per_month']}, variables {v['variables_compared']}, max abs difference {v['max_abs_difference']}, "
              f"attribute mismatches {len(v['attribute_mismatch_months'])}", flush=True)
    out["item2_manifest_and_completeness"] = check_manifest_and_completeness()
    for k in ("n", "d"):
        v = out["item2_manifest_and_completeness"][k]
        print(f"item 2 [{k}] files {v['files']} source {v['source_granules_in_window']} missing at source {v['months_missing_at_source']} manifest complete {v['manifest_complete']} "
              f"residual {v['partition_max_abs_residual']} bytes {v['total_bytes_downloaded']}", flush=True)
    out["item3_g40_reproduced_from_new_extract"] = check_g40_reproduction()
    out["item4_synthetic"] = check_synthetic()
    out["item5_liquid_amount_and_dxN"] = check_liquid_and_dxN(land_fraction_1deg())
    out["passed"] = bool(all(v["passed"] for v in out.values() if isinstance(v, dict)))
    out["wall_seconds"] = time.time() - t0
    return out


# ------------------------------------------------------------------------------------------------ run
def region_series(name, lo, hi, L, lf, E, lidar_lat, months):
    """Monthly albedo and opaque fractions (pooled, night, day), with and without the 90 W-0 sector, and the lidar bookkeeping."""
    out = {}
    for so in (False, True):
        mask = {l: cell_mask(L[l]["lat"], L[l]["lon"], lf, lo, hi, so) for l in LIGHTS}
        S = {l: sums3(L[l], mask[l]) for l in LIGHTS}
        F = {l: pd.Series(S[l]["TA0"] / S[l]["N"], index=months) for l in LIGHTS}
        F["pooled"] = pd.Series((S["night"]["TA0"] + S["day"]["TA0"]) / (S["night"]["N"] + S["day"]["N"]), index=months)
        alb, e = albedo_series(E, months, lo, hi, lidar_lat, so)
        out["nosector" if so else "all"] = {"F": F, "alpha": alb, "n_cells": int(mask["night"].sum()), "ebaf_rows": e, "S": S}
    return out


def decade_pct(x, alpha_before, sep):
    return x * 100.0 / alpha_before * 10.0 / sep


def run():
    t0 = time.time()
    d = load_json()
    L = {l: load3(k, MONTHS3, FIELDS3) for l, k in g36.LIGHT.items()}
    lat, lon = L["night"]["lat"], L["night"]["lon"]
    assert np.array_equal(lat, L["day"]["lat"]) and np.array_equal(lon, L["day"]["lon"])
    lf = g36.lidar_land_fraction(lat, lon)
    eb = g34.ebaf()
    lf1 = land_fraction_1deg()
    E = ebaf_arrays(eb, MONTHS3, lf1)
    regions = {**{k: (v, "belt") for k, v in BELTS12.items()}, **{k: (v, "band") for k, v in BANDS6.items()}}
    # droplet inputs
    F = {k: g41.load_xN(src, pair) for k, (src, pair, _, _) in RETR.items()}
    anoms = {}
    for k, (src, pair, wb, wa) in RETR.items():
        anoms[k] = g37.anomalies(F[k]["xN"], used_months(F[k]["have"], wb, wa))
    clim = liquid_clim()
    la_sun = {h: liquid_zone(clim, lf1, lo, hi, g24.SUN[h]) for h, (lo, hi) in (("40-60S", (-60, -40)), ("40-60N", (40, 60)))}
    a_mid = 0.5 * (la_sun["40-60S"] + la_sun["40-60N"])
    res = {"definitions": {
        "months": [str(MONTHS3[0].date()), str(MONTHS3[-1].date())], "windows": {"before": BEFORE_Y, "after": AFTER_Y, "after_short": AFTER_SHORT_Y, "b_var_regression": REG_Y, "trend_windows": TREND_WINDOWS},
        "belts": {k: list(v) for k, v in BELTS12.items()}, "bands": {k: list(v) for k, v in BANDS6.items()},
        "belt_rule": "lidar rows (2 degrees, centres at even degrees) with lo <= centre < hi; EBAF 1-degree rows centre - 1 .. centre + 1; ocean = land fraction < 0.1 on both grids",
        "anomalies": "against the calendar-month means of the whole 2007-2022 series of each regional series",
        "b_var": "slope of the albedo anomaly on the pooled F_op anomaly over 2007-2014, each series detrended linearly there; interval 1.96 se inflated by sqrt((1+r)/(1-r)) (r lag-1 of residuals, floored at 0)",
        "steps_and_intervals": "g36.step: window means of the monthly anomaly, interval from the lag-1 effective sample size (r1 floored at 0), 1.96 se",
        "U": "step of rho = a' - b_var F'; interval = hypot(step interval of rho, delta F_op x interval of b_var)",
        "b_var_deltaF_op_interval": "hypot(b_var x interval of the F_op step, delta F_op x interval of b_var)",
        "trends": "monthly series over calendar years, least squares per decade, interval 1.96 se inflated by the lag-1 autocorrelation of the residuals (floored at 0)",
        "droplets": {"retrievals": {k: {"source": v[0], "pair": v[1], "before": v[2], "after": v[3]} for k, v in RETR.items()}, "month_valid_weight_share_min": FRAC_MONTH_MIN,
                     "c_mid": C_MID, "c_primary": C_PRIMARY, "scaling": "belts and bands inside 40-60 degrees: c as registered; others c x (liquid cloud amount of the region, all months, FBCT 2003-07..2019-06) / a_mid",
                     "a_mid": a_mid, "liquid_amount_sunlit_40_60": la_sun}}, "regions": {}}
    sep = None
    store = {}
    for name, ((lo, hi), kind) in regions.items():
        t1 = time.time()
        rs = region_series(name, lo, hi, L, lf, E, lat, MONTHS3)
        base, var = rs["all"], rs["nosector"]
        R = {"lat_range": [lo, hi], "kind": kind, "n_ocean_lidar_cells": base["n_cells"], "n_ocean_lidar_cells_without_sector": var["n_cells"], "ebaf_rows": base["ebaf_rows"],
             "months_missing_pooled_F": [t.strftime("%Y-%m") for t in MONTHS3[~np.isfinite(base["F"]["pooled"].values)]]}
        main, ser = analyse_series(base["alpha"], base["F"]["pooled"])
        R.update(main)
        R["b_var_by_light"] = {l: regress_detrended(g36.dse(base["alpha"]), g36.dse(base["F"][l])) for l in LIGHTS}
        # timing
        tr_rho = [trend(ser["rho"], *w) for w in TREND_WINDOWS]
        tr_a = [trend(ser["alpha"], *w) for w in TREND_WINDOWS]
        R["trends_per_decade"] = {"rho": {f"{w[0]}-{w[1]}": t for w, t in zip(TREND_WINDOWS, tr_rho)}, "alpha_anomaly": {f"{w[0]}-{w[1]}": t for w, t in zip(TREND_WINDOWS, tr_a)}}
        R["timing_verdict"] = timing_verdict(*tr_rho)
        R["timing_verdict_alpha_anomaly"] = timing_verdict(*tr_a)
        # lidar's own changes
        V = {}
        r_s, _ = analyse_series(base["alpha"], base["F"]["pooled"], after=AFTER_SHORT_Y)
        V["after_2017_2018"] = r_s
        for l in LIGHTS:
            r_l, _ = analyse_series(base["alpha"], base["F"][l])
            V[f"{l}_only"] = r_l
        r_n, _ = analyse_series(var["alpha"], var["F"]["pooled"])
        V["without_sector_90W_0"] = r_n
        R["lidar_variants"] = {k: {"U": v["U"], "delta_alpha": v["delta_alpha"], "delta_F_op": v["delta_F_op"], "b_var": {"slope": v["b_var"]["slope"], "ci95": v["b_var"]["ci95"]},
                                   "mean_verdict": v["mean_verdict"], "verdict_changed": bool(v["mean_verdict"] != R["mean_verdict"])} for k, v in V.items()}
        R["lidar_dependent"] = bool(any(v["verdict_changed"] for v in R["lidar_variants"].values()))
        R["label"] = "lidar-dependent" if R["lidar_dependent"] else "none"
        # yearly means
        R["yearly"] = {"alpha_anomaly": g36.yearly(ser["alpha"]), "F_op_anomaly": g36.yearly(ser["F"]), "rho": g36.yearly(ser["rho"])}
        al_before = float(win(base["alpha"], *BEFORE_Y).mean())
        tt = MONTHS3.year.values + (MONTHS3.month.values - 0.5) / 12.0
        sep = float(tt[(MONTHS3.year >= AFTER_Y[0]) & (MONTHS3.year <= AFTER_Y[1])].mean() - tt[(MONTHS3.year >= BEFORE_Y[0]) & (MONTHS3.year <= BEFORE_Y[1])].mean())
        R["mean_albedo_before_window"], R["window_separation_years"] = al_before, sep
        U, ciU = R["U"]["value"], R["U"]["ci95"]
        R["U_pct_of_albedo_per_decade"] = {"value": decade_pct(U, al_before, sep), "ci95": decade_pct(ciU, al_before, sep)}
        # droplets
        rng_e = base["ebaf_rows"]
        la_reg = liquid_zone(clim, lf1, rng_e[0], rng_e[1], range(1, 13))
        scale = 1.0 if name in MID_LAT else la_reg / a_mid
        R["droplets"] = {"liquid_amount_region_all_months": la_reg, "c_scale": scale, "c_values": [c * scale for c in C_MID], "retrievals": {}}
        for k, (src, pair, wb, wa) in RETR.items():
            w = g41.rows_weights(F[k]["lat"], lf1, rng_e)
            st = dxN_step(anoms[k], None, w, wb, wa)
            rr = {"delta_xN": {"value": st["step"], "ci95": st["ci95"]}, "windows": {"before": wb, "after": wa}, "months_before": st["months_before"], "months_after": st["months_after"],
                  "mean_valid_weight_share": [st["mean_valid_weight_share_before"], st["mean_valid_weight_share_after"]], "a_star": {}}
            for c0, cm in zip(C_MID, R["droplets"]["c_values"]):
                term, ci_t = cm * st["step"], abs(cm) * st["ci95"]
                a_star, ci_a = U - term, float(np.hypot(ciU, ci_t))
                rr["a_star"][f"c={c0}"] = {"c_used": cm, "droplet_term": {"value": term, "ci95": ci_t}, "a_star": {"value": a_star, "ci95": ci_a},
                                           "a_star_pct_of_albedo_per_decade": {"value": decade_pct(a_star, al_before, sep), "ci95": decade_pct(ci_a, al_before, sep)},
                                           "remainder_stays": bool(a_star + ci_a < 0)}
            R["droplets"]["retrievals"][k] = rr
        prim = R["droplets"]["retrievals"]["aqua"]["a_star"][f"c={C_PRIMARY}"]
        R["remainder_verdict"] = "a remainder stays" if prim["remainder_stays"] else "no remainder shown (a* interval reaches zero or above)"
        res["regions"][name] = R
        print(f"[{name}] b_var {R['b_var']['slope']:.3f}+-{R['b_var']['ci95']:.3f}  d_alpha {R['delta_alpha']['value']:+.5f}+-{R['delta_alpha']['ci95']:.5f}  dF_op {R['delta_F_op']['value']:+.5f}  "
              f"U {U:+.5f}+-{ciU:.5f}  ratio {R['ratio_bvarDeltaFop_over_delta_alpha']['value']:+.2f}  -> {R['mean_verdict']}; timing {R['timing_verdict']}; {R['label']}; "
              f"dxN aqua {R['droplets']['retrievals']['aqua']['delta_xN']['value']:+.4f}  a*(0.045) {prim['a_star']['value']:+.5f} -> {R['remainder_verdict']}  ({time.time() - t1:.0f} s)", flush=True)
        store[name] = (base, R)
    # lidar step check, 60 S-60 N, pooled / night / day
    base, R60 = store["60S-60N"]
    chk = {}
    b60 = R60["b_var"]["slope"]
    a_y = g36.yearly(g36.dse(base["alpha"]))
    for l in ("pooled", "night", "day"):
        Fy = g36.yearly(base["F"][l])
        if l == "pooled":
            X = pd.Series((base["S"]["night"]["NEXC"] + base["S"]["day"]["NEXC"]) / (base["S"]["night"]["N"] + base["S"]["day"]["N"] + base["S"]["night"]["NEXC"] + base["S"]["day"]["NEXC"]), index=MONTHS3)
        else:
            X = pd.Series(base["S"][l]["NEXC"] / (base["S"][l]["N"] + base["S"][l]["NEXC"]), index=MONTHS3)
        steps = {}
        for y0, y1 in ((2016, 2018), (2019, 2021)):
            dF = Fy[y1] - Fy[y0]
            da = a_y[y1] - a_y[y0]
            implied = b60 * dF
            # CHOICE: the CERES change matches the lidar change if it is within half of the implied size of b_var x step
            matches = bool(abs(da - implied) <= 0.5 * abs(implied))
            steps[f"{y0}_to_{y1}"] = {"delta_F_op": dF, "exceeds_0.005": bool(abs(dF) > STEP_LIMIT), "ceres_albedo_change": da, "b_var_x_step": implied, "ceres_change_matches": matches,
                                      "lidar_change_flag": bool(abs(dF) > STEP_LIMIT and not matches)}
        chk[l] = {"F_op_yearly": Fy, "excluded_profile_fraction_yearly": g36.yearly(X), "steps": steps, "flag": bool(any(v["lidar_change_flag"] for v in steps.values()))}
    res["lidar_step_check_60S_60N"] = {**chk, "limit": STEP_LIMIT, "b_var_used": b60, "ceres_albedo_anomaly_yearly": a_y,
                                       "rule": "yearly band-mean F_op steps by more than 0.005 between 2016 and 2018 or between 2019 and 2021 without a CERES albedo change within half of b_var x step",
                                       "pooled_flag": chk["pooled"]["flag"]}
    if chk["pooled"]["flag"]:
        res["lidar_step_check_60S_60N"]["verdicts_resting_on_affected_years"] = "all base verdicts use 2017-2022 as the after window; the 2017-2018 variant is the unaffected one"
    # priors and the north
    rg = res["regions"]
    dn = lambda k: rg[k]["mean_verdict"] == "opaque cloud does not account for the darkening"
    res["north"] = {"40-60N": rg["40-60N"]["mean_verdict"], "20-40N": rg["20-40N"]["mean_verdict"], "rule": "the verdicts of 40-60 N and 20-40 N are the answer for the north"}
    res["priors"] = {"registered": ["opaque cloud does not account in at least nine of the twelve belts and in both northern bands", "the unexplained part is 'after 2014 only' at 60 S-60 N",
                                    "a remainder stays at 60 S-60 N"],
                     "n_belts_does_not_account": int(sum(dn(k) for k in BELTS12)), "belt_verdicts": {k: rg[k]["mean_verdict"] for k in BELTS12},
                     "both_northern_bands_do_not_account": bool(dn("40-60N") and dn("20-40N")),
                     "prior1_met": bool(sum(dn(k) for k in BELTS12) >= 9 and dn("40-60N") and dn("20-40N")),
                     "timing_60S_60N": rg["60S-60N"]["timing_verdict"], "prior2_met": bool(rg["60S-60N"]["timing_verdict"] == "after 2014 only"),
                     "remainder_60S_60N": rg["60S-60N"]["remainder_verdict"], "prior3_met": bool(rg["60S-60N"]["remainder_verdict"] == "a remainder stays")}
    res["what_would_show_the_approach_wrong"] = {"b_var_not_positive_with_interval": [k for k in rg if not rg[k]["b_var"]["positive_with_interval"]],
                                                 "extract_equals_occ2": d["verification"]["item1_extract_equals_occ2"]["passed"], "lidar_step_flag_60S_60N": chk["pooled"]["flag"]}
    res["meta"] = {"wall_seconds": time.time() - t0, "seed": SEED}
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
        runlog.write(OD, {"inputs": ["data/extract/calipso_occ3_n", "data/extract/calipso_occ3_d", "data/raw/ceres_ebaf_ed4.2.1", "data/extract/myd08_m3", "data/extract/mod08_m3",
                                      "data/extract/cldprop_snpp", "data/extract/fbct42_ta_4a"]}, {"stage": "run", "wall_seconds": time.time() - t0})
        print(f"wrote {DEST} ({time.time() - t0:.0f} s)", flush=True)
        return
    raise SystemExit("usage: g42_lidar_closure_global.py verify | run")


if __name__ == "__main__":
    main()
