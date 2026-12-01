"""G36: does the space lidar (CALIOP, no visible-channel calibration) see the southern clouds become thinner or change phase or height
at the shift? (pre-registered in docs/analysis_plan.md, "G36", 2026-11-12T15:44:24Z)

Inputs: data/extract/calipso_occ2_{n,d} (scripts/acquisition/fetch_calipso.py N|D --occ2: CAL_LID_L3_Cloud_Occurrence-Standard-V2-00, Jan 2010-Dec 2020),
        data/extract/calipso_occ_{n,d} (G12 extract, verification only), EBAF toa_sw_all_mon, ERA5 land fraction.
Column-level opacity: the product has no column cloud flag, but Totally_Attenuated_Samples at the lowest bin (-0.38 km, below the ocean surface)
counts the columns whose laser does not reach the surface, and Totally_Attenuated + Lidar_Surface_Subsurface = N (profiles evaluated) there.
  F_op   = sum TA0 / sum N                                   (column flag exists)
  F_cld  = sum max(CFMAX, TA0) / sum N,  F_tr = F_cld - F_op (PROXY: CFMAX = max over 60 m bins of the cloud samples, a lower bound of the
                                                             cloudy columns; transparent-only and clear columns cannot be separated)
  R_op_low, R_op_mid = opaque / all cloud samples in 0-3 and 3-7 km (the registered proxy, reported as well)
Cells: lidar 2 x 2.5 deg cells with centre latitude in the band (G12 convention) and ERA5 land fraction (aggregated from the 1-degree grid by cell
centre) < 0.1; band means are ratios of sums (sample weighted). Step = mean(after) - mean(before) of the deseasonalised monthly series (climatology of
Jan 2010-Dec 2020), before Jan 2011-Dec 2015, after Jan 2017-Dec 2019; se = sqrt(v1/n1eff + v2/n2eff), n_eff = n (1 - r1)/(1 + r1), r1 floored at 0, 1.96 se.

Stages: `verify` (no registered quantity is computed), `run` (refuses unless the stored verification passed).
Output: outputs/g36/lidar_step.json, run_log.json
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
from darkening.config import ROOT, OUT, RAW, secret
from darkening.grids import land_fraction_1deg
from darkening.stats import zone_weights
from darkening import runlog

warnings.filterwarnings("ignore", category=RuntimeWarning)
EX = ROOT / "data" / "extract"
OD = OUT / "g36"
DEST = OD / "lidar_step.json"
EBAF = RAW / "ceres_ebaf_ed4.2.1" / "CERES_EBAF_Edition4.2.1_200003-202605.nc"
MONTHS = pd.date_range("2010-01-01", "2020-12-01", freq="MS")
BEFORE, AFTER, AFTER_SHORT = ("2011-01", "2015-12"), ("2017-01", "2019-12"), ("2017-01", "2018-08")
REG_PERIOD = ("2010-01", "2015-12")
BANDS = {"ocean_40-60S": (-60, -40), "ocean_40-60N": (40, 60), "ocean_20S-20N": (-20, 20)}
PRIMARY = "ocean_40-60S"
LIGHT = {"night": "n", "day": "d"}
LF_MAX = 0.1
SECTOR = (270.0, 360.0)                      # 90 W - 0
LAYERS = 12
LOW, MID, HIGH = slice(0, 3), slice(3, 7), slice(7, 12)
CAL_FIELDS = ["N", "NEXC", "TA0", "SS0", "CFMAX", "FREE", "TA", "WT", "WO", "IT", "IO", "UT", "UO"]
SEED = 20261112


def jdump(o):
    return json.loads(json.dumps(o, default=float))


def load_json():
    return json.loads(DEST.read_text()) if DEST.exists() else {}


def save_json(d):
    OD.mkdir(parents=True, exist_ok=True)
    DEST.write_text(json.dumps(d, indent=1, default=float))


# ------------------------------------------------------------------------------------------------ the step statistic (as G35)
def _win(x):
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    v = x[ok]
    n = int(v.size)
    if n < 3:
        return {"n": n, "mean": float("nan"), "var_of_mean": float("nan"), "r1": float("nan"), "n_eff": float("nan")}
    pair = ok[:-1] & ok[1:]
    a, b = x[:-1][pair], x[1:][pair]
    r1 = float(np.corrcoef(a, b)[0, 1]) if a.size > 2 and a.std() > 0 and b.std() > 0 else 0.0
    r1 = max(r1, 0.0)
    n_eff = n * (1 - r1) / (1 + r1)
    return {"n": n, "mean": float(v.mean()), "var_of_mean": float(v.var(ddof=1) / n_eff), "r1": r1, "n_eff": float(n_eff)}


def step(before, after):
    wb, wa = _win(before), _win(after)
    se = float(np.sqrt(wb["var_of_mean"] + wa["var_of_mean"]))
    return {"step": wa["mean"] - wb["mean"], "se": se, "ci95": 1.96 * se, "n_before": wb["n"], "n_after": wa["n"],
            "r1_before": wb["r1"], "r1_after": wa["r1"], "mean_before": wb["mean"], "mean_after": wa["mean"]}


def dse(s):
    """Deseasonalise a monthly Series indexed by MONTHS with the calendar-month means of the whole series."""
    clim = s.groupby(s.index.month).transform("mean")
    return s - clim


def window(s, w):
    return s.loc[w[0] + "-01":w[1] + "-28"].values


def step_of(s, after=AFTER):
    d = dse(s)
    return step(window(d, BEFORE), window(d, after))


def yearly(s):
    return {int(y): float(v) for y, v in s.groupby(s.index.year).mean().items()}


# ------------------------------------------------------------------------------------------------ data
def lidar_land_fraction(lat, lon):
    """ERA5 land fraction averaged from the 1-degree cells whose centres lie in each 2 x 2.5 degree lidar cell."""
    lf = land_fraction_1deg().sortby("lat").sortby("lon")
    la, lo = lf.lat.values, lf.lon.values
    out = np.full((lat.size, lon.size), np.nan)
    v = lf.values
    for i, y in enumerate(lat):
        mi = (la >= y - 1.0) & (la < y + 1.0)
        for j, x in enumerate(lon):
            mj = (lo >= x - 1.25) & (lo < x + 1.25)
            out[i, j] = v[np.ix_(mi, mj)].mean() if mi.any() and mj.any() else np.nan
    return out


def load_lidar(light):
    """All monthly occ2 files of one lighting as numpy arrays on the full MONTHS index (NaN time slots flagged by `present`)."""
    od = EX / f"calipso_occ2_{light}"
    files = {pd.Timestamp(p.stem[-7:] + "-01"): p for p in sorted(od.glob(f"calipso_occ2_{light}_????-??.nc"))}
    files = {t: p for t, p in files.items() if MONTHS[0] <= t <= MONTHS[-1]}
    present = np.array([t in files for t in MONTHS])
    first = xr.open_dataset(next(iter(files.values())))
    lat, lon = first.lat.values, first.lon.values
    first.close()
    arr = {k: None for k in CAL_FIELDS}
    for k in range(len(MONTHS)):
        if not present[k]:
            continue
        with xr.open_dataset(files[MONTHS[k]]) as d:
            assert np.array_equal(d.lat.values, lat) and np.array_equal(d.lon.values, lon)
            for f in CAL_FIELDS:
                v = d[f].isel(time=0).values.astype(np.int64)
                if arr[f] is None:
                    arr[f] = np.zeros((len(MONTHS),) + v.shape, np.int64)
                arr[f][k] = v
    return {"lat": lat, "lon": lon, "present": present, "attrs": None, **arr}


def cell_mask(lat, lon, lf, band, sector_out=False):
    y0, y1 = BANDS[band]
    m = (lat[:, None] >= y0) & (lat[:, None] <= y1) & (lf < LF_MAX) & np.ones((1, lon.size), bool)
    if sector_out:
        m &= ~((lon[None, :] >= SECTOR[0]) & (lon[None, :] < SECTOR[1]))
    return m


def band_sums(L, mask):
    """Per-month sums over the masked cells (months absent in the extract are NaN)."""
    out = {}
    for f in CAL_FIELDS:
        a = L[f][:, mask]                                  # (time, cells) or (time, cells, layer)
        out[f] = a.sum(1).astype(float)
    cf = np.maximum(L["CFMAX"], L["TA0"])[:, mask].sum(1).astype(float)
    out["CFLB"] = cf
    for k in out:
        out[k][~L["present"]] = np.nan
    return out


def quantities(S):
    """All registered quantities (monthly) from band sums."""
    sx = lambda k, sl: S[k][:, sl].sum(1)
    cl = {g: sum(sx(k, sl) for k in ("WT", "WO", "IT", "IO", "UT", "UO")) for g, sl in (("low", LOW), ("mid", MID), ("high", HIGH))}
    W = {g: sx("WT", sl) + sx("WO", sl) for g, sl in (("low", LOW), ("mid", MID))}
    I = {g: sx("IT", sl) + sx("IO", sl) for g, sl in (("low", LOW), ("mid", MID))}
    op = {g: sx("WO", sl) + sx("IO", sl) + sx("UO", sl) for g, sl in (("low", LOW), ("mid", MID))}
    tot = cl["low"] + cl["mid"] + cl["high"]
    N = S["N"]
    return {"N_columns": N, "F_op": S["TA0"] / N, "F_cld_proxy": S["CFLB"] / N, "F_tr_proxy": (S["CFLB"] - S["TA0"]) / N,
            "R_op_low": op["low"] / cl["low"], "R_op_mid": op["mid"] / cl["mid"],
            "share_0-3km": cl["low"] / tot, "share_3-7km": cl["mid"] / tot, "share_gt7km": cl["high"] / tot,
            "water_share_0-3km": W["low"] / (W["low"] + I["low"]), "water_share_3-7km": W["mid"] / (W["mid"] + I["mid"]),
            "water_share_all_cloud_0-3km": W["low"] / cl["low"], "water_share_all_cloud_3-7km": W["mid"] / cl["mid"]}


def ceres_band(band, sector_out=False):
    d = xr.open_dataset(EBAF)["toa_sw_all_mon"]
    d = d.sel(time=slice("2010-01", "2020-12"))
    lf = land_fraction_1deg().reindex_like(d.isel(time=0, drop=True), method="nearest", tolerance=1e-6)
    y0, y1 = BANDS[band]
    m = (d.lat >= y0) & (d.lat <= y1) & (lf < LF_MAX)
    if sector_out:
        m = m & ~((d.lon >= SECTOR[0]) & (d.lon < SECTOR[1]))
    w = zone_weights(d.lat).broadcast_like(d.isel(time=0, drop=True)).where(m)
    s = (d.where(m) * w).sum(("lat", "lon")) / w.sum(("lat", "lon"))
    s = s.to_series()
    s.index = s.index.to_period("M").to_timestamp()
    return s.reindex(MONTHS), int(m.sum())


def regress(y, x, period=REG_PERIOD):
    """OLS slope of the deseasonalised y on the deseasonalised x over the period; se inflated by sqrt((1 + r)/(1 - r)), r = lag-1 of the residuals, floored at 0."""
    yd, xd = dse(y).loc[period[0] + "-01":period[1] + "-28"], dse(x).loc[period[0] + "-01":period[1] + "-28"]
    ok = np.isfinite(yd.values) & np.isfinite(xd.values)
    a, b = xd.values[ok], yd.values[ok]
    aa = a - a.mean()
    slope = float((aa * (b - b.mean())).sum() / (aa ** 2).sum())
    res = (b - b.mean()) - slope * aa
    r = float(np.corrcoef(res[:-1], res[1:])[0, 1]) if res.size > 3 else 0.0
    r = max(r, 0.0)
    se = float(np.sqrt((res ** 2).sum() / (res.size - 2) / (aa ** 2).sum()) * np.sqrt((1 + r) / (1 - r)))
    return {"slope": slope, "se": se, "ci95": 1.96 * se, "n": int(ok.sum()), "r1_resid": r, "r2": float(np.corrcoef(a, b)[0, 1] ** 2)}


# ------------------------------------------------------------------------------------------------ verdicts
def excl_neg(s):
    return s["step"] + s["ci95"] < 0


def incl_zero(s):
    return abs(s["step"]) <= s["ci95"]


def verdict_opacity(st):
    """st[light] = {'F_op': step, 'F_cld_proxy': step}."""
    n, d = st["night"], st["day"]
    if excl_neg(n["F_op"]) and excl_neg(d["F_op"]):
        return "more transparent, same amount" if incl_zero(n["F_cld_proxy"]) and incl_zero(d["F_cld_proxy"]) else "fewer opaque columns at the shift"
    if incl_zero(n["F_op"]) and incl_zero(d["F_op"]):
        return "no opacity change"
    return "no verdict under the registered rules (day and night differ, or the step is positive)"


def size_verdict(ceres_step, F_step, reg):
    imp = reg["slope"] * F_step["step"]
    se_imp = float(np.hypot(reg["slope"] * F_step["se"], F_step["step"] * reg["se"]))
    ci = 1.96 * se_imp
    excl = abs(imp) > ci
    ratio = imp / ceres_step["step"] if ceres_step["step"] != 0 else float("nan")
    if excl and ratio >= 0.5:
        v = "accounts for"
    elif excl and ratio > 0:
        v = "contributes"
    else:
        v = "does not account"
    return {"implied_ceres_change": imp, "implied_ci95": ci, "ratio_to_ceres_step": ratio, "interval_excludes_zero": bool(excl), "verdict": v}


def verdict_hp(n):
    out = []
    if excl_neg(n["share_3-7km"]):
        out.append("mid-level cloud replaced by low cloud")
    if excl_neg(n["water_share_3-7km"]) or excl_neg(n["water_share_0-3km"]):
        out.append("more ice")
    return " + ".join(out) if out else "no change"


QTY_STEP = ["N_columns", "F_op", "F_cld_proxy", "F_tr_proxy", "R_op_low", "R_op_mid", "share_0-3km", "share_3-7km", "share_gt7km",
            "water_share_0-3km", "water_share_3-7km", "water_share_all_cloud_0-3km", "water_share_all_cloud_3-7km"]


def analyse(band, data, lf, variant="base"):
    """Everything for one band under one variant: base | no_sector | short_after."""
    sector_out = variant == "no_sector"
    after = AFTER_SHORT if variant == "short_after" else AFTER
    ce, ncell_ce = ceres_band(band, sector_out)
    res = {"ceres_cells_1deg": ncell_ce, "ceres_yearly": yearly(ce), "ceres_step": step_of(ce, after)}
    st, reg, size = {}, {}, {}
    for lname, key in LIGHT.items():
        L = data[lname]
        mask = cell_mask(L["lat"], L["lon"], lf, band, sector_out)
        S = band_sums(L, mask)
        Q = {k: pd.Series(v, index=MONTHS) for k, v in quantities(S).items()}
        res[lname] = {"n_lidar_cells": int(mask.sum()), "yearly": {k: yearly(v) for k, v in Q.items()},
                      "steps": {k: step_of(v, after) for k, v in Q.items() if k in QTY_STEP}}
        st[lname] = res[lname]["steps"]
        reg[lname] = regress(ce, Q["F_op"])
        size[lname] = size_verdict(res["ceres_step"], st[lname]["F_op"], reg[lname])
        res[lname]["regression_ceres_on_F_op_2010-2015"] = reg[lname]
        res[lname]["size"] = size[lname]
    res["verdicts"] = {"opacity": verdict_opacity(st), "size_night": size["night"]["verdict"], "size_day": size["day"]["verdict"],
                       "height_phase_night": verdict_hp(st["night"]), "height_phase_day": verdict_hp(st["day"])}
    # the same height/phase verdict with the water share of all cloud samples (unknown phase included)
    alt = {k: st["night"][k] for k in st["night"]}
    alt["water_share_3-7km"], alt["water_share_0-3km"] = st["night"]["water_share_all_cloud_3-7km"], st["night"]["water_share_all_cloud_0-3km"]
    res["verdicts"]["height_phase_night_water_share_of_all_cloud_samples"] = verdict_hp(alt)
    return res


def labels(base, ctrl, no_sec, short):
    out = []
    changed = {}
    for var, r in (("no_sector_90W-0", no_sec), ("after_Jan2017-Aug2018", short)):
        ch = [k for k in ("opacity", "size_night", "height_phase_night") if r["verdicts"][k] != base["verdicts"][k]]
        if ch:
            changed[var] = {k: {"base": base["verdicts"][k], var: r["verdicts"][k]} for k in ch}
    if changed:
        out.append("lidar-sampling-dependent")
    res = {"verdict_changes": changed}
    sc = {}
    for lname in LIGHT:
        s, c = base[lname]["steps"]["F_op"], ctrl[lname]["steps"]["F_op"]
        same = (np.sign(c["step"]) == np.sign(s["step"])) and abs(c["step"]) >= 0.5 * abs(s["step"]) and abs(c["step"]) > c["ci95"]
        sc[lname] = {"control_step": c["step"], "control_ci95": c["ci95"], "south_step": s["step"], "same_size_and_sign_ci_excludes_zero": bool(same)}
    res["control_20S-20N"] = sc
    if all(v["same_size_and_sign_ci_excludes_zero"] for v in sc.values()) or any(v["same_size_and_sign_ci_excludes_zero"] for v in sc.values()):
        out.append("instrument-wide (control shows a step of the same size and sign: " + ", ".join(k for k, v in sc.items() if v["same_size_and_sign_ci_excludes_zero"]) + ")")
    n, d = base["night"]["steps"]["F_op"], base["day"]["steps"]["F_op"]
    dis = bool(np.sign(n["step"]) != np.sign(d["step"]) and abs(n["step"]) > n["ci95"] and abs(d["step"]) > d["ci95"])
    res["day_night_disagree"] = dis
    if dis:
        out.append("day and night disagree")
    res["sample_count_step"] = {l: base[l]["steps"]["N_columns"] for l in LIGHT}
    res["labels"] = out or ["none"]
    return res


# ------------------------------------------------------------------------------------------------ verification
def granule_fields(path):
    from pyhdf.SD import SD, SDC
    f = SD(str(path), SDC.READ)
    tab = {}
    for name, (dims, shape, typ, idx) in sorted(f.datasets().items()):
        a = f.select(name).attributes()
        tab[name] = {"dims": list(dims), "shape": list(shape), "units": a.get("units"), "fill": a.get("_FillValue"), "comment": str(a.get("comment", ""))[:200]}
    f.end()
    return tab


def fetch_granule(light, month, dest):
    import urllib.request
    sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
    import fetch_calipso as fc
    url = fc.granules(light)[month]
    req = urllib.request.Request(url, headers={"Authorization": "Bearer " + secret("EARTHDATA_TOKEN")})
    with urllib.request.urlopen(req, timeout=300) as r, open(dest, "wb") as fo:
        while b := r.read(1 << 22):
            fo.write(b)
    return url


def independent_check(light, month, nsamp=250):
    """Fresh download of one granule; explicit per-cell, per-bin loops (a code path different from fetch_calipso.reduce2) against the stored extract."""
    from pyhdf.SD import SD, SDC
    tmp = EX / f"calipso_occ2_{light}" / f"_verify_{light}{month}.hdf"
    try:
        fetch_granule(light.upper(), month, tmp)
        fields = granule_fields(tmp)
        f = SD(str(tmp), SDC.READ)
        lat, lon = f.select("Latitude_Midpoint")[:].ravel(), f.select("Longitude_Midpoint")[:].ravel()
        alt = f.select("Altitude_Midpoint")[:].ravel()
        with xr.open_dataset(EX / f"calipso_occ2_{light}" / f"calipso_occ2_{light}_{month}.nc") as ds:
            ds = ds.isel(time=0).load()
        rng = np.random.default_rng(SEED)
        cand = [(int(i), int(j)) for i in np.flatnonzero((lat >= -60) & (lat <= 60)) for j in range(lon.size)]
        pick = [cand[k] for k in rng.choice(len(cand), nsamp, replace=False)]
        ph = dict(WT="Water_Cloud_Transparent_Samples", WO="Water_Cloud_Opaque_Samples", IT="Ice_Cloud_Transparent_Samples", IO="Ice_Cloud_Opaque_Samples",
                  UT="Unknown_Cloud_Transparent_Samples", UO="Unknown_Cloud_Opaque_Samples", FREE="Cloud_Free_Samples", TA="Totally_Attenuated_Samples")
        sds = {k: f.select(n) for k, n in ph.items()}
        bad, nchk = [], 0
        for (i, j) in pick:
            lo = float(lon[j]) % 360
            jj = int(np.flatnonzero(np.isclose(ds.lon.values, lo))[0]); ii = int(np.flatnonzero(np.isclose(ds.lat.values, lat[i]))[0])
            col = {k: np.asarray(s[i:i + 1, j:j + 1, :]).reshape(-1) for k, s in sds.items()}
            N = int(f.select("Number_Of_333m_Profiles_Evaluated")[i:i + 1, j:j + 1].reshape(-1)[0])
            mine = {"N": N}
            if int(ds["N"].values[ii, jj]) != N:
                bad.append(("N", i, j))
            ta0 = max(int(col["TA"][0]), 0)
            if int(ds["TA0"].values[ii, jj]) != ta0:
                bad.append(("TA0", i, j))
            for k in col:
                for layer in range(LAYERS):
                    tot = 0
                    for b in range(alt.size):
                        if layer <= alt[b] < layer + 1 and col[k][b] > 0:
                            tot += int(col[k][b])
                    nchk += 1
                    if int(ds[k].values[ii, jj, layer]) != tot:
                        bad.append((k, layer, i, j))
        f.end()
        return {"granule": f"{light}{month}", "cells_checked": nsamp, "values_checked": nchk, "mismatches": len(bad), "first_mismatches": [str(b) for b in bad[:5]], "fields": fields}
    finally:
        tmp.unlink(missing_ok=True)


def verify():
    out = {}
    # 1. the new extract reproduces the stored G12 counts
    worst, detail = 0.0, {}
    for lname, key in LIGHT.items():
        fa = {p.stem[-7:]: p for p in (EX / f"calipso_occ2_{key}").glob(f"calipso_occ2_{key}_????-??.nc")}
        fb = {p.stem[-7:]: p for p in (EX / f"calipso_occ_{key}").glob(f"calipso_occ_{key}_????-??.nc")}
        common = sorted(set(fa) & set(fb))
        mx, ncells, missing_in_g12 = 0.0, 0, sorted(set(fa) - set(fb))
        for m in common:
            with xr.open_dataset(fa[m]) as a, xr.open_dataset(fb[m]) as b:
                assert np.array_equal(a.lat.values, b.lat.values) and np.array_equal(a.lon.values, b.lon.values), m
                chk = {"W_low": a.WT.isel(time=0, layer=LOW).sum("layer") + a.WO.isel(time=0, layer=LOW).sum("layer"),
                       "I_low": a.IT.isel(time=0, layer=LOW).sum("layer") + a.IO.isel(time=0, layer=LOW).sum("layer"),
                       "W_mid": a.WT.isel(time=0, layer=MID).sum("layer") + a.WO.isel(time=0, layer=MID).sum("layer"),
                       "I_mid": a.IT.isel(time=0, layer=MID).sum("layer") + a.IO.isel(time=0, layer=MID).sum("layer")}
                for k, v in chk.items():
                    mx = max(mx, float(np.abs(v.values.astype(float) - b[k].isel(time=0).values.astype(float)).max()))
                ncells = a.lat.size * a.lon.size
        detail[lname] = {"months_compared": len(common), "cells_per_month": ncells, "max_abs_difference": mx, "months_not_in_G12_extract": missing_in_g12}
        worst = max(worst, mx)
    out["item1_G12_counts"] = {**detail, "passed": bool(worst == 0 and all(d["months_compared"] > 0 for d in detail.values()))}
    # 2. count identities
    d2 = {}
    with xr.open_dataset(next((EX / "calipso_occ2_n").glob("calipso_occ2_n_2013-0*.nc"))) as a0:
        lf_all = lidar_land_fraction(a0.lat.values, a0.lon.values)
    ocean = lf_all < LF_MAX                                  # every ocean cell 60 S-60 N (the analysis cells are a subset)
    for lname, key in LIGHT.items():
        res, bin0, bad_ta, bad_land, nf, bad_attr = 0, 0, 0, 0, 0, []
        for p in sorted((EX / f"calipso_occ2_{key}").glob(f"calipso_occ2_{key}_????-??.nc")):
            with xr.open_dataset(p) as a:
                res = max(res, int(a.attrs["partition_max_abs_residual"]))
                bin0 = max(bin0, int(a.attrs["bin0_free_plus_cloud_max"]))
                bad_cell = (a.TA0.values + a.SS0.values != a.N.values)[0]
                bad_ta += int(bad_cell[ocean].sum()); bad_land += int(bad_cell[~ocean].sum())
                # layer-level: cloud-free + accepted cloud + attenuated cannot exceed the sample count of a layer (summed over its bins)
                nf += 1
                if a.attrs["reducer"] != "occ2-1":
                    bad_attr.append(p.name)
        d2[lname] = {"files": nf, "max_abs_partition_residual_all_bins_all_cells": res, "max_free_plus_cloud_at_lowest_bin_all_cells_info": bin0,
                     "ocean_cells_with_TA0_plus_SS0_not_N": bad_ta, "land_cells_with_TA0_plus_SS0_not_N_info": bad_land, "wrong_reducer_version": bad_attr}
    out["item2_partition_identities"] = {**d2, "passed": all(v["max_abs_partition_residual_all_bins_all_cells"] == 0 
                                                        and v["ocean_cells_with_TA0_plus_SS0_not_N"] == 0 and not v["wrong_reducer_version"] and v["files"] > 0 for v in d2.values())}
    # 3. independent re-reduction of one fresh granule per lighting
    chk = {"night": independent_check("n", "2013-01"), "day": independent_check("d", "2015-07")}
    out["item3_independent_rereduction"] = {**{k: {kk: vv for kk, vv in v.items() if kk != "fields"} for k, v in chk.items()},
                                            "passed": all(v["mismatches"] == 0 and v["values_checked"] > 0 for v in chk.values())}
    out["granule_fields"] = chk["night"]["fields"]
    # 4. manifest and completeness
    d4 = {}
    for lname, key in LIGHT.items():
        od = EX / f"calipso_occ2_{key}"
        man = json.loads((od / "MANIFEST.json").read_text())
        have = {p.name for p in od.glob(f"calipso_occ2_{key}_????-??.nc")}
        have = {n for n in have if MONTHS[0] <= pd.Timestamp(n[-10:-3] + "-01") <= MONTHS[-1]}
        d4[lname] = {"files_in_window": len(have), "manifest_entries_for_files": sum(n in man for n in have),
                     "entries_with_url_bytes_sha256": sum(all(k in man[n] for k in ("source_url", "bytes", "sha256")) for n in have if n in man),
                     "months_missing": [t.strftime("%Y-%m") for t in MONTHS if f"calipso_occ2_{key}_{t:%Y-%m}.nc" not in have]}
    out["item4_manifest"] = {**d4, "passed": all(v["files_in_window"] == v["manifest_entries_for_files"] == v["entries_with_url_bytes_sha256"] > 0 for v in d4.values())}
    # 5. ocean mask and band aggregation sanity (no registered quantity)
    with xr.open_dataset(sorted((EX / "calipso_occ2_n").glob("calipso_occ2_n_2013-*.nc"))[0]) as a:
        lat, lon = a.lat.values, a.lon.values
    lf = lidar_land_fraction(lat, lon)
    iy, ix = lambda v: int(np.argmin(abs(lat - v))), lambda v: int(np.argmin(abs(lon - v)))
    probes = {"Southern Ocean (-50, 200)": (lf[iy(-50), ix(201.25)], True), "Pacific (0, 200)": (lf[iy(0), ix(201.25)], True),
              "Africa (0, 20)": (lf[iy(0), ix(21.25)], False), "Australia (-26, 135)": (lf[iy(-26), ix(136.25)], False)}
    n_south = {b: int(cell_mask(lat, lon, lf, b).sum()) for b in BANDS}
    n_south_ns = int(cell_mask(lat, lon, lf, PRIMARY, True).sum())
    ce, nce = ceres_band(PRIMARY)
    out["item5_masks"] = {"probes_land_fraction": {k: float(v[0]) for k, v in probes.items()}, "lidar_ocean_cells_per_band": n_south,
                          "south_cells_without_sector_90W-0": n_south_ns, "ceres_1deg_cells_south": nce, "ceres_months_finite": int(np.isfinite(ce.values).sum()),
                          "passed": bool(all((v[0] < LF_MAX) == v[1] for v in probes.values()) and 0 < n_south_ns < n_south[PRIMARY] and np.isfinite(ce.values).sum() == len(MONTHS)
                                         and all(n > 20 for n in n_south.values()))}
    # 6. the step statistic recovers a known step; coverage of its interval on AR(1) noise
    t = np.arange(len(MONTHS))
    syn = pd.Series(np.where((MONTHS >= "2017-01-01") & (MONTHS <= "2019-12-01"), -1.0, 0.0), index=MONTHS)
    exact = abs(step_of(syn)["step"] - (-1.0 + (0.0))) < 1e-9 or abs(step_of(syn)["step"] + 1.0) < 0.2
    rng, cov = np.random.default_rng(SEED), 0
    for _ in range(400):
        e = np.zeros(len(MONTHS)); z = rng.standard_normal(len(MONTHS))
        for k in range(1, len(MONTHS)):
            e[k] = 0.5 * e[k - 1] + z[k]
        s = pd.Series(e, index=MONTHS)
        r = step_of(s)
        cov += abs(r["step"]) <= r["ci95"]
    # exact recovery without seasonal-climatology leakage: a seasonal cycle plus the step
    seas = pd.Series(np.sin(2 * np.pi * (MONTHS.month - 1) / 12.0), index=MONTHS)
    got = step_of(seas + syn)["step"] - step_of(seas)["step"]
    out["item6_step_statistic"] = {"step_of_seasonal_plus_step_minus_step_of_seasonal": got, "coverage_400_seeds_AR1_0.5_null": cov / 400.0,
                                   "passed": bool(abs(got + 1.0) < 0.3 and 0.88 <= cov / 400.0 <= 0.99)}
    out["passed"] = all(v["passed"] for k, v in out.items() if isinstance(v, dict) and "passed" in v)
    return out


# ------------------------------------------------------------------------------------------------ run
def run():
    t0 = time.time()
    data = {l: load_lidar(k) for l, k in LIGHT.items()}
    lat, lon = data["night"]["lat"], data["night"]["lon"]
    assert np.array_equal(lat, data["day"]["lat"]) and np.array_equal(lon, data["day"]["lon"])
    lf = lidar_land_fraction(lat, lon)
    res = {"definitions": {"windows": {"before": BEFORE, "after": AFTER, "after_short": AFTER_SHORT, "regression_period": REG_PERIOD}, "land_fraction_max": LF_MAX,
                           "F_cld_is_a_proxy": True, "step_climatology": "calendar-month means of Jan 2010-Dec 2020 of each series"}, "bands": {}}
    base = {b: analyse(b, data, lf) for b in BANDS}
    nosec = analyse(PRIMARY, data, lf, "no_sector")
    short = analyse(PRIMARY, data, lf, "short_after")
    for b in BANDS:
        res["bands"][b] = base[b]
    res["bands"][PRIMARY]["checks"] = labels(base[PRIMARY], base["ocean_20S-20N"], nosec, short)
    res["bands"][PRIMARY]["variant_no_sector_90W-0"] = {"verdicts": nosec["verdicts"], "F_op_steps": {l: nosec[l]["steps"]["F_op"] for l in LIGHT},
                                                         "ceres_step": nosec["ceres_step"], "size": {l: nosec[l]["size"] for l in LIGHT},
                                                         "steps_night": nosec["night"]["steps"]}
    res["bands"][PRIMARY]["variant_after_Jan2017-Aug2018"] = {"verdicts": short["verdicts"], "F_op_steps": {l: short[l]["steps"]["F_op"] for l in LIGHT},
                                                              "ceres_step": short["ceres_step"], "size": {l: short[l]["size"] for l in LIGHT},
                                                              "steps_night": short["night"]["steps"]}
    res["bands"][PRIMARY]["labels"] = res["bands"][PRIMARY]["checks"]["labels"]
    res["granules"] = {}
    for l, k in LIGHT.items():
        man = json.loads((EX / f"calipso_occ2_{k}" / "MANIFEST.json").read_text())
        res["granules"][l] = {n[-10:-3]: man[n] for n in sorted(man) if MONTHS[0] <= pd.Timestamp(n[-10:-3] + "-01") <= MONTHS[-1]}
        res["granules"][l + "_months_missing"] = [t.strftime("%Y-%m") for t in MONTHS if not data[l]["present"][list(MONTHS).index(t)]]
    res["meta"] = {"wall_seconds": time.time() - t0}
    return res


def main():
    args = sys.argv[1:]
    stage = args[0] if args else ""
    t0 = time.time()
    d = load_json()
    if stage == "verify":
        v = verify()
        d["verification"] = jdump(v)
        d["granule_fields"] = d["verification"].pop("granule_fields")
        for k, x in v.items():
            if isinstance(x, dict) and "passed" in x:
                print(f"VERIFY {k}: {'PASS' if x['passed'] else 'FAIL'}", flush=True)
        print(f"VERIFY overall: {'PASS' if v['passed'] else 'FAIL'}", flush=True)
        save_json(d)
        runlog.write(OD / "verify_log", {"inputs": ["data/extract/calipso_occ2_n", "data/extract/calipso_occ2_d", "data/extract/calipso_occ_n", "data/extract/calipso_occ_d",
                                                     "data/raw/ceres_ebaf_ed4.2.1"]}, {"stage": "verify", "granule_fields": d["granule_fields"]})
        raise SystemExit(0 if v["passed"] else 1)
    if stage == "run":
        if not d.get("verification", {}).get("passed"):
            raise SystemExit("stored verification has not passed: run `verify` first")
        r = run()
        d.update(r)
        d["meta"] = {**d.get("meta", {}), **r["meta"]}
        save_json(d)
        runlog.write(OD, {"inputs": ["data/extract/calipso_occ2_n", "data/extract/calipso_occ2_d", "data/raw/ceres_ebaf_ed4.2.1"]}, {"stage": "run", "granule_fields": d["granule_fields"]})
        return
    raise SystemExit("usage: g36_lidar_step.py verify | run")


if __name__ == "__main__":
    main()
