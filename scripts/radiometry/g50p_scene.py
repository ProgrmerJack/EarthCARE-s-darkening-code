"""G50-P: scene dependence of the CERES-ScaRaB drift (post-hoc). Registered in docs/analysis_plan.md ("### G50-P: scene dependence of the
CERES-ScaRaB drift (post-hoc, written 2026-11-16 before computing it)"). Outputs only under outputs/g50p/ (nothing is written to outputs/g50).

Imports scripts/radiometry/g50_coincident.py (matching inputs, month validity, series, steps) and scripts/radiometry/g48_scarab_ceres.py (month_samples, masks,
deseason, annual_trend, step_est, MONTHS) and changes neither. The per-sample CERES albedo is C / toa_sw_insol of the matched CERES cell-hour
(both in the SSF1deg-Hour extracts).
Stages: verify | run   (run refuses unless outputs/g50p/verification.json is stored as passed).
  verify  orbit-screen cache complete (5 orbits dropped as in G50); G48 tercile edges reproduced; on 2016-01 the sets of this script
          (ocean, land, ocean SZA < 40 / >= 40) equal G50's matches exactly and the class sets partition the ocean set.
  run     reproduces G50's annual T (primary, Terra, Aqua, land, SZA split) from this script's sums before any new quantity is formed
          (stops otherwise); then items 1-4 of the registration, 40-60 S from data/extract/ssf1deg_hour_aqua_sh
          (scripts/acquisition/fetch_extract.py SSF1DEG_HOUR_AQUA_SH 2012-01 2020-12 --days 15).
Heavy: run it as its own systemd unit with a memory cap. One BLAS thread; pool workers are processes.

Choices not fixed by the registration (written before any class-resolved quantity was computed):
 1. Matching, filters, valid-month rule (>= 5 dates, >= 1000 matched samples, in the class concerned), deseasonalisation, annual means (>= 6
    valid months), T and its t interval on n - 2: exactly G50's. A class (or tercile) series whose annual means cover < 3 years has its T
    withheld; one with < 7 years is flagged (G50's registered minimum applied to the primary only).
 2. Class of a matched sample = class of C / toa_sw_insol of the matched CERES cell-hour (registered), edges 0.10, 0.20, 0.35, 0.55 (class k:
    edge[k-1] <= albedo < edge[k]); samples whose insolation is not finite or <= 0 are counted ("undefined") and in no class. Because the
    class is chosen on C itself, a class mean of ln(sum C / sum F) carries a selection effect (high-C samples have F below C on average); it is
    steady in time unless sampling changes. Added as a post-hoc sensitivity, same classes on F / insolation ("F-classes": the selection
    effect then has the opposite sign) and the cell-climatology terciles (no selection on the samples).
 3. Terciles: G48's (equal-count over ocean 30 S-30 N cells of SYN 2012-2014 sum(obs_all)/sum(insol)); edges checked against
    outputs/g48/scarab_ceres.json.
 4. Dark-minus-bright difference = slope (per decade, t on n - 2) of the year-by-year difference of the annual means (deseasonalised, years
    with >= 6 valid months in both series), classes <0.10 minus >= 0.55 (registered pair). If the >= 0.55 class has < 6 common years with
    <0.10, the brightest class that has >= 6 common years is used instead (stated in the output). Also <0.10 minus every other class and
    darkest minus brightest tercile. No multiplicity adjustment (reported as is).
 5. Ocean minus land: ocean (combined, primary) minus land (combined, G50 "land_combined"), same paired construction.
 6. 40-60 S (item 3): CERES SSF1deg-Hour Aqua, the 15th of each month 2012-01..2020-12 (108 granules; the matched ScaRaB samples exist only
    30 S-30 N, so no ScaRaB match there). A cell-hour counts if ocean (land fraction < 0.1), all_toa_sw finite and > 0, insolation > 0 and
    centre-footprint SZA < 80 (ScaRaB's own SZA filter, applied to the CERES geometry); class from C / insolation with the same edges. Share
    of class k = sum_cells(cos(lat) C) over class / over all classes (reflected-flux weighted, area weighted). Sensitivities: no cos(lat), no
    SZA filter. Class T = the combined T of item 1 (primary); Aqua-only class T as sensitivity. Implied drift = sum share_k T_k, interval
    sqrt(sum (share_k * ci_k)^2) (class intervals independent: stated, not checked; shares treated as fixed, their day-resampling spread is
    reported separately). If a class with share > 5 % has no T, the implied drift is reported as two bounds (that class's T set to the
    nearest available class's T, and to 0), neither a registered result. Conversion to G45 units: 1000 * alpha * SEP * T / 100, alpha =
    G45's 40-60 S all-sky albedo, SEP = 0.9 decades (scripts/southern_shift/g45_joint_budget.py), reproduced against G45's calibration term.
 8. Item 5 (post-hoc, "### G50-P item 5"): S^alb = ln(sum C I_F/I_C / sum F), I_F = F / ScaRaB Albedo, I_C = CERES cell-hour toa_sw_insol; matches lacking
    a finite Albedo > 0 or insolation > 0 are dropped from this statistic (counts reported); validity of months as G50's (all matches).
 7. Monthly OLS and step-term fits (item 4): own functions below. Residuals are those of the months actually used (calendar-month grid);
    the lag-1 autocorrelation is taken between consecutive calendar months both present, floored at 0; two interval conventions are given:
    G48's (n_eff = n (1 - r)/(1 + r), s2 = RSS/(n_eff - p), t on n_eff - p; withheld when n_eff <= p + 1) and g42's (se inflated by
    sqrt((1 + r)/(1 - r)), 1.96). The autocorrelation over the compressed series (gaps removed) is also given.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as sps
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g48_scarab_ceres as g
import g50_coincident as g50
from darkening.config import OUT, ROOT
from darkening.grids import land_fraction_1deg
from darkening import runlog

OD = OUT / "g50p"
SATS = g50.SATS
MONTHS = g50.MONTHS
NY, NX, NCELL = g.NY, g.NX, g.NCELL
EDGES = (0.10, 0.20, 0.35, 0.55)
CLS_NAMES = ["<0.10", "0.10-0.20", "0.20-0.35", "0.35-0.55", ">=0.55"]
SH_DIR = ROOT / "data/extract/ssf1deg_hour_aqua_sh"
SEP = 0.9                                   # decades between G45's window centres (scripts/southern_shift/g45_joint_budget.py: SEP)
jd = g.jd
_W = {}                                     # worker globals


# ------------------------------------------------------------------------------------------------ terciles (G48's rule, copied from g48.run)
def terciles():
    reg, la, lo = g.masks()
    mo = reg["ocean_30S-30N"]
    num = np.zeros(NCELL); den = np.zeros(NCELL)
    for p in g.MONTHS[:36]:
        s = g.syn_array(p)
        if s is None:
            continue
        a, ins = s
        ok = np.isfinite(a) & (ins > 0)
        num += np.where(ok, a, 0).sum(0).ravel(); den += np.where(ok, ins, 0).sum(0).ravel()
    alb = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
    edges = np.nanquantile(alb[mo & np.isfinite(alb)], [1 / 3, 2 / 3])
    tid = np.full(NCELL, -1, np.int8)
    tid[mo & (alb <= edges[0])] = 0
    tid[mo & (alb > edges[0]) & (alb <= edges[1])] = 1
    tid[mo & (alb > edges[1])] = 2
    return tid, edges


# ------------------------------------------------------------------------------------------------ one month
def month_samples_alb(p):
    """g48.month_samples with the ScaRaB `Albedo` added (column "alb"); same file order, orbit drop, month filter and
    de-duplication (checked equal to g48.month_samples on 2016-01 in verify). g48 is not changed."""
    prev_f, cur_f = g.day_files(p)
    if not cur_f:
        return None
    cols = {k: [] for k in ("lat", "lon", "t", "F", "sza", "cov", "alb")}
    for f in prev_f + cur_f:
        with xr.open_dataset(f) as d:
            if "cell" not in d.dims:
                continue
            kf = None
            if g.ORBIT_DROP:
                kf = np.array([(f.stem, int(i)) not in g.ORBIT_DROP for i in d["orbit_index"].values], bool)
            for k, v in (("lat", "lat"), ("lon", "lon"), ("F", "TOA_SW_Flux"), ("sza", "Solar_Zenith_Angle"), ("cov", "Box_percent_coverage"), ("alb", "Albedo")):
                x = d[v].values.astype(np.float64)
                cols[k].append(x if kf is None else x[kf])
            tt = d["pixel_time"].values.astype("datetime64[ns]")
            cols["t"].append(tt if kf is None else tt[kf])
    if not cols["t"]:
        return None
    s = {k: np.concatenate(v) for k, v in cols.items()}
    keep = (s["t"].astype("datetime64[M]") == np.datetime64(str(p), "M")) & ~np.isnat(s["t"])
    s = {k: v[keep] for k, v in s.items()}
    first = g.dedup_first(s["t"], s["lat"], s["lon"])
    return {k: v[first] for k, v in s.items()}


def _init(drop, tid):
    _W["masks"], _, _ = g.masks()
    _W["tid"] = tid
    g.ORBIT_DROP = drop


def read_matches(sat, day, hour, iy, ix, files_for):
    """C and insolation of the matched cell-hours: NaN where the day file is absent."""
    C = np.full(day.size, np.nan); I = np.full(day.size, np.nan)
    d0 = day.min()
    di = (day - d0).astype(int)
    for k in np.unique(di):
        d = pd.Timestamp(d0 + np.timedelta64(int(k), "D"))
        f = g50.ceres_path(sat, d)
        if not f.exists():
            continue
        idx = di == k
        with xr.open_dataset(f) as ds:
            sw = ds["all_toa_sw"].values[0]; ins = ds["toa_sw_insol"].values[0]
        C[idx] = sw[hour[idx], iy[idx], ix[idx]]; I[idx] = ins[hour[idx], iy[idx], ix[idx]]
    return C, I


def classify(a):
    out = np.full(a.shape, -1, int)
    ok = np.isfinite(a)
    out[ok] = np.digitize(a[ok], EDGES)
    return out


def sun_factor(t):
    """S0 (d0/d)^2 with S0 = 1361 W m-2 and Spencer's (1971) series, t = datetime64 array."""
    ts = pd.DatetimeIndex(t)
    gam = 2 * np.pi * (ts.dayofyear.values - 1 + (ts.hour.values - 12) / 24) / 365.0
    return 1361.0 * (1.000110 + 0.034221 * np.cos(gam) + 0.001280 * np.sin(gam) + 0.000719 * np.cos(2 * gam) + 0.000077 * np.sin(2 * gam))


def record(mk, F, C, day, w=None, w2=None):
    """w = I_F / I_C per sample (NaN where the ScaRaB albedo or either insolation is unusable): item 5 sums over the usable matches."""
    dts = np.unique(day[mk])
    r = {"n": int(mk.sum()), "sF": float(F[mk].sum()), "sC": float(C[mk].sum()), "dates": {str(d): int((day[mk] == d).sum()) for d in dts}}
    if w is not None:
        u = mk & np.isfinite(w)
        r.update({"nA": int(u.sum()), "sFA": float(F[u].sum()), "sCA": float((C * w)[u].sum())})
    if w2 is not None:
        u = mk & np.isfinite(w2)
        r.update({"nB": int(u.sum()), "sFB": float(F[u].sum()), "sCB": float((C * w2)[u].sum())})
    return r


def process(p):
    masks_, tid = _W["masks"], _W["tid"]
    s = month_samples_alb(p)
    if s is None:
        return None
    ok = np.isfinite(s["F"]) & (s["sza"] < 80) & (s["cov"] >= 50)
    s = {k: v[ok] for k, v in s.items()}
    if not ok.any():
        return None
    iy, ix = np.rint(s["lat"] + 29.5).astype(int), np.rint(s["lon"] - 0.5).astype(int)
    cell = iy * NX + ix
    day = s["t"].astype("datetime64[D]")
    hour = ((s["t"] - day) // np.timedelta64(1, "h")).astype(int)
    isoc, isld = masks_["ocean_30S-30N"][cell], masks_["land_30S-30N"][cell]
    F = s["F"]
    out = {"month": str(p), "sat": {}}
    for sat in SATS:
        C, I = read_matches(sat, day, hour, iy, ix, None)
        m = np.isfinite(C) & (C > 0)
        sets = {"ocean": m & isoc, "land": m & isld, "ocean_sza_lt40": m & isoc & (s["sza"] < 40), "ocean_sza_ge40": m & isoc & (s["sza"] >= 40)}
        good = np.isfinite(I) & (I > 0)
        aok = good & np.isfinite(s["alb"]) & (s["alb"] > 0)
        wI = np.where(aok, (F / np.where(aok, s["alb"], 1)) / np.where(good, I, 1), np.nan)      # I_F / I_C, I_F = F / Albedo
        IF2 = sun_factor(s["t"]) * np.cos(np.deg2rad(s["sza"]))           # I_F from the geometry (post-hoc variant 5b)
        wI2 = np.where(good & (IF2 > 0), IF2 / np.where(good, I, 1), np.nan)
        aC = np.where(good, C / np.where(good, I, 1), np.nan)
        aF = np.where(good, F / np.where(good, I, 1), np.nan)
        cC, cF = classify(aC), classify(aF)
        for k in range(5):
            sets[f"ocean|C{k}"] = sets["ocean"] & (cC == k)
            sets[f"ocean|F{k}"] = sets["ocean"] & (cF == k)
        sets["ocean|Cundef"] = sets["ocean"] & (cC < 0)
        sets["ocean|Fundef"] = sets["ocean"] & (cF < 0)
        tc = tid[cell]
        for j in range(3):
            sets[f"ocean|T{j}"] = sets["ocean"] & (tc == j)
        out["sat"][sat] = {"sets": {k: record(mk, F, C, day, wI, wI2) for k, mk in sets.items()}}
    return out


# ------------------------------------------------------------------------------------------------ statistics
def annual_means(sd, min_months=6):
    y = sd.dropna()
    ann = y.groupby(y.index.year).agg(["mean", "count"])
    return ann[ann["count"] >= min_months]["mean"]


def trend_of(years, vals):
    """OLS of annual values on year, T in % per decade (x 100 x 10 of the ln units), t interval on n - 2 (as g48.annual_trend)."""
    n = len(years)
    if n < 3:
        return {"n_years": n, "T": None}
    x = np.asarray(years, float); v = np.asarray(vals, float)
    xm = x - x.mean()
    b = (xm * (v - v.mean())).sum() / (xm ** 2).sum()
    res = v - v.mean() - b * xm
    se = np.sqrt((res ** 2).sum() / (n - 2) / (xm ** 2).sum())
    tc = sps.t.ppf(0.975, n - 2)
    return {"n_years": n, "T": 100 * 10 * b, "se": 100 * 10 * se, "ci95": 100 * 10 * tc * se, "lo": 100 * 10 * (b - tc * se),
            "hi": 100 * 10 * (b + tc * se), "df": n - 2, "years": [int(i) for i in years]}


def paired_diff(a, b):
    """T of the year-by-year difference a - b of two annual-mean Series on their common years (paired, t on n - 2)."""
    com = a.index.intersection(b.index)
    r = trend_of(com.values, (a[com] - b[com]).values)
    r["common_years"] = [int(i) for i in com]
    return r


def series_info(M, sats, key):
    S = g50.series(M, sats, key)
    nvm = int(S.notna().sum())
    tot = sum(g50.combine(r, sats, key)[0] for r in M.values())
    sd = g.deseason(S)
    ann = annual_means(sd)
    t = trend_of(ann.index.values, ann.values)
    info = {"matches_total": int(tot), "valid_months": nvm, "n_years": int(len(ann)), "T": t.get("T")}
    if t.get("T") is not None:
        info.update({k: t[k] for k in ("se", "ci95", "lo", "hi", "df", "years")})
        info["flag_lt7_years"] = bool(len(ann) < 7)
    else:
        info["withheld"] = f"annual means cover {len(ann)} years (< 3)"
    return info, ann


def series_alb(M, sats, name, v="A"):
    """Item 5: S^alb = ln(sum C I_F/I_C / sum F) over the usable matches of the months valid in G50's sense (all matches of the set)."""
    d = {}
    for p, r in M.items():
        if g50.month_valid(r, sats, name):
            nA = sFA = sCA = 0.0
            for sat in sats:
                x = r["sat"][sat]["sets"][name]; nA += x["n" + v]; sFA += x["sF" + v]; sCA += x["sC" + v]
            if nA > 0 and sFA > 0 and sCA > 0:
                d[p.to_timestamp()] = np.log(sCA / sFA)
    return pd.Series(d, dtype=float).reindex(MONTHS.to_timestamp())


def missing_albedo(M, sats, name):
    n = sum(g50.combine(r, sats, name)[0] for r in M.values())
    nA = sum(r["sat"][s_]["sets"][name]["nA"] for r in M.values() for s_ in sats)
    return {"matches": int(n), "usable": int(nA), "lacking_usable_albedo_or_insolation": int(n - nA), "frac_lacking": float((n - nA) / n) if n else None}


def alb_info(M, sats, name, v="A"):
    S = series_alb(M, sats, name, v)
    ann = annual_means(g.deseason(S))
    t = trend_of(ann.index.values, ann.values)
    t["valid_months"] = int(S.notna().sum()); t["missing_albedo"] = missing_albedo(M, sats, name)
    t["rule"] = g.verdict(t) if t.get("T") is not None else "no interval"
    return t


def check_if_independent(n=20, seed=20261116):
    """I_F = F / Albedo against S0 cos(SZA) (d0/d)^2 for n samples of 2016-01 (S0 = 1361 W m-2; Spencer 1971 distance factor)."""
    p = pd.Period("2016-01", "M")
    s = month_samples_alb(p)
    ok = np.isfinite(s["F"]) & (s["sza"] < 80) & (s["cov"] >= 50) & np.isfinite(s["alb"]) & (s["alb"] > 0)
    idx = np.flatnonzero(ok)
    pick = np.random.default_rng(seed).choice(idx, n, replace=False)
    out = []
    for i in pick:
        t = pd.Timestamp(s["t"][i]); doy = t.dayofyear
        gam = 2 * np.pi * (doy - 1 + (t.hour - 12) / 24) / 365.0
        d2 = 1.000110 + 0.034221 * np.cos(gam) + 0.001280 * np.sin(gam) + 0.000719 * np.cos(2 * gam) + 0.000077 * np.sin(2 * gam)   # (d0/d)^2
        iF = s["F"][i] / s["alb"][i]; ic = 1361.0 * np.cos(np.deg2rad(s["sza"][i])) * d2
        out.append({"time": str(t), "sza": float(s["sza"][i]), "F": float(s["F"][i]), "Albedo": float(s["alb"][i]), "I_F_from_F_over_albedo": float(iF), "I_F_from_S0_cos_sza": float(ic), "ratio": float(iF / ic)})
    r = np.array([o["ratio"] for o in out])
    return {"n": n, "ratio_mean": float(r.mean()), "ratio_min": float(r.min()), "ratio_max": float(r.max()), "samples": out}


def monthly_fit(sd, events=()):
    """Monthly OLS (time + one step term per event) on the valid months of the calendar grid MONTHS; see header item 7."""
    y = 100 * sd.reindex(MONTHS.to_timestamp()).values
    ok = np.isfinite(y)
    t = np.arange(len(y), dtype=float)
    cols = [np.ones(len(y)), t - t[ok].mean()]
    keep, dropped, kept_ev = [0, 1], [], []
    for ev in events:
        c = (t >= (pd.Period(ev, "M") - MONTHS[0]).n).astype(float)[ok]
        if c.min() == c.max() or any(np.array_equal(c, cols[i][ok]) for i in keep[2:]):
            dropped.append(ev)
        else:
            cols.append((t >= (pd.Period(ev, "M") - MONTHS[0]).n).astype(float)); keep.append(len(cols) - 1); kept_ev.append(ev)
    X = np.column_stack(cols)[ok]; yy = y[ok]
    n, pp = len(yy), X.shape[1]
    if n <= pp + 2:
        return {"n": int(n), "per_decade": None}
    beta, *_ = np.linalg.lstsq(X, yy, rcond=None)
    res = yy - X @ beta
    full = np.full(len(y), np.nan); full[ok] = res
    a_, b_ = full[:-1], full[1:]
    gg = np.isfinite(a_) & np.isfinite(b_)
    r_adj = float(np.corrcoef(a_[gg], b_[gg])[0, 1]) if gg.sum() > 3 else 0.0
    r_comp = float(np.corrcoef(res[:-1], res[1:])[0, 1])
    r = max(r_adj, 0.0)
    xtx11 = np.linalg.inv(X.T @ X)[1, 1]
    rss = float(res @ res)
    out = {"n": int(n), "n_pairs_adjacent": int(gg.sum()), "p": int(pp), "per_decade": float(120 * beta[1]), "r1_adjacent_months": r_adj,
           "r1_compressed_series": r_comp, "r1_used_floored": r, "residual_sd_pct": float(np.sqrt(rss / (n - pp))),
           "step_terms_pct": {ev: float(b) for ev, b in zip(kept_ev, beta[2:])}, "events_not_estimable_dropped": dropped}
    neff = n * (1 - r) / (1 + r)
    out["n_eff"] = float(neff)
    if neff > pp + 1:
        se = np.sqrt(rss / (neff - pp) * xtx11)
        out["g48_convention"] = {"ci95": float(120 * sps.t.ppf(0.975, neff - pp) * se), "df": float(neff - pp)}
    else:
        out["g48_convention"] = {"ci95": None, "withheld": "n_eff <= p + 1"}
    se = np.sqrt(rss / (n - pp) * xtx11) * np.sqrt((1 + r) / (1 - r))
    out["g42_convention"] = {"ci95": float(120 * 1.96 * se)}
    return out


# ------------------------------------------------------------------------------------------------ 40-60 S
def south(T_classes, T_classes_aqua, rng):
    lf = land_fraction_1deg().sortby("lat").sortby("lon")
    lat = np.arange(-59.5, -40, 1.0); lon = np.arange(0.5, 360, 1.0)
    lf = lf.reindex(lat=lat, lon=lon, method="nearest", tolerance=1e-6).values
    assert lf.shape == (20, 360) and np.isfinite(lf).all()
    ocean = lf < 0.1
    w = np.repeat(np.cos(np.deg2rad(lat))[:, None], 360, 1)
    files = sorted(SH_DIR.glob("*/ssf1deg_hour_aqua_sh_*.nc"))
    acc = {k: np.zeros((len(files), 5)) for k in ("wC", "C", "n", "wC_nosza", "wC_ins")}
    dates = []
    for i, f in enumerate(files):
        dates.append(f.stem[-8:])
        with xr.open_dataset(f) as ds:
            assert np.allclose(ds.lat.values, lat) and np.allclose(ds.lon.values, lon)
            C = ds["all_toa_sw"].values[0].astype(np.float64); I = ds["toa_sw_insol"].values[0].astype(np.float64); z = ds["sza_cent_footprint"].values[0].astype(np.float64)
        base = ocean[None] & np.isfinite(C) & (C > 0) & np.isfinite(I) & (I > 0)
        cl = classify(np.where(base, C / np.where(I > 0, I, 1), np.nan))
        for variant, mk in (("main", base & (z < 80)), ("nosza", base)):
            for k in range(5):
                sel = mk & (cl == k)
                if variant == "main":
                    acc["wC"][i, k] = (C * w[None])[sel].sum(); acc["C"][i, k] = C[sel].sum(); acc["n"][i, k] = sel.sum()
                    acc["wC_ins"][i, k] = (I * w[None])[sel].sum()
                else:
                    acc["wC_nosza"][i, k] = (C * w[None])[sel].sum()
    def shares(a, idx=slice(None)):
        t = a[idx].sum(0)
        return t / t.sum()
    sh = {"flux_area_weighted": shares(acc["wC"]), "flux_unweighted": shares(acc["C"]), "flux_area_weighted_no_sza_filter": shares(acc["wC_nosza"]),
          "cell_hour_count": shares(acc["n"])}
    boot = []
    for _ in range(2000):
        idx = rng.integers(0, len(files), len(files))
        boot.append(shares(acc["wC"], idx))
    boot = np.array(boot)
    out = {"n_granules": len(files), "first": dates[0] if dates else None, "last": dates[-1] if dates else None,
           "n_cell_hours_by_class": acc["n"].sum(0).astype(int).tolist(),
           "shares": {k: {CLS_NAMES[j]: float(v[j]) for j in range(5)} for k, v in sh.items()},
           "share_bootstrap_sd_over_granules": {CLS_NAMES[j]: float(boot[:, j].std()) for j in range(5)}}
    out["_shares_vec"] = sh["flux_area_weighted"]; out["_boot"] = boot
    return out


def implied(share, Tk, label):
    """Sum share_k T_k with the interval sqrt(sum (share_k ci_k)^2); a class without T is treated as stated in header item 6."""
    avail = [k for k in range(5) if Tk[k] is not None and Tk[k].get("T") is not None]
    missing = [k for k in range(5) if k not in avail]
    miss_share = float(sum(share[k] for k in missing))
    res = {"label": label, "classes_with_T": [CLS_NAMES[k] for k in avail], "classes_without_T": [CLS_NAMES[k] for k in missing], "share_without_T": miss_share}
    def comb(fill):
        tot = 0.0; var = 0.0
        for k in range(5):
            if k in avail:
                tot += share[k] * Tk[k]["T"]; var += (share[k] * Tk[k]["ci95"]) ** 2
            elif share[k] > 0:
                src = fill(k)
                if src is None:
                    return None
                tot += share[k] * src[0]; var += (share[k] * src[1]) ** 2
        return {"T": tot, "ci95": float(np.sqrt(var)), "lo": tot - float(np.sqrt(var)), "hi": tot + float(np.sqrt(var))}
    if not missing or all(share[k] <= 0.05 for k in missing):
        res["primary"] = comb(lambda k: (0.0, 0.0))                    # a missing class with share <= 5 % counts as T = 0 (its share is reported)
        res["note"] = "classes without T have share <= 5 %: counted as T = 0 (reported share_without_T)"
    else:
        def nearest(k):
            c = min(avail, key=lambda a: abs(a - k)); return (Tk[c]["T"], Tk[c]["ci95"])
        res["primary"] = None
        res["bound_missing_class_takes_nearest_class_T"] = comb(nearest)
        res["bound_missing_class_T_zero"] = comb(lambda k: (0.0, 0.0))
        res["note"] = "a class with share > 5 % has no T: two bounds, neither a registered result"
    return res


# ------------------------------------------------------------------------------------------------ verify / run
def orbit_drop():
    cache = OD / "orbit_median_lw.csv"
    if not cache.exists():
        OD.mkdir(parents=True, exist_ok=True)
        cache.write_bytes((OUT / "g50" / "orbit_median_lw.csv").read_bytes())
    df = pd.read_csv(cache)
    need = {f.stem for p in MONTHS for fs in g.day_files(p) for f in fs}
    miss = need - set(df["stem"])
    if miss:
        raise SystemExit(f"orbit cache lacks {len(miss)} day files; not extending it here")
    drop, _ = g50.orbit_drop_set([], cache)
    return drop


def verify():
    OD.mkdir(parents=True, exist_ok=True)
    v = {}
    drop = orbit_drop()
    v["orbits_dropped"] = len(drop)
    v["orbits_dropped_equals_g50"] = bool(len(drop) == json.loads((OUT / "g50/coincident.json").read_text())["definitions"]["p2_orbits_dropped"])
    tid, edges = terciles()
    ref = json.loads((OUT / "g48/scarab_ceres.json").read_text())
    def find(o):
        if isinstance(o, dict):
            for k, x in o.items():
                if k == "tercile_edges_albedo":
                    return x
                r = find(x)
                if r is not None:
                    return r
        return None
    re_ = find(ref)
    v["tercile_edges"] = edges.tolist(); v["tercile_edges_g48"] = re_
    v["tercile_edges_equal_g48"] = bool(re_ is not None and np.allclose(edges, re_, rtol=0, atol=1e-12))
    v["tercile_cells"] = [int((tid == j).sum()) for j in range(3)]
    p = pd.Period("2016-01", "M")
    _init(drop, tid)
    g.ORBIT_DROP = drop
    a2 = month_samples_alb(p); b2 = g.month_samples(p)[0]
    v["month_samples_alb_equals_g48"] = bool(all(np.array_equal(a2[k], b2[k], equal_nan=True) for k in b2))
    v["independent_insolation_check"] = check_if_independent()
    mine = process(p)
    masks_, _, _ = g.masks()
    theirs = g50.process(p, masks_, drop)
    cmp = {}
    ok = True
    for sat in SATS:
        for name in ("ocean", "land", "ocean_sza_lt40", "ocean_sza_ge40"):
            a, b = mine["sat"][sat]["sets"][name], theirs["sat"][sat]["sets"][name]
            same = bool(a["n"] == b["n"] and a["dates"] == b["dates"] and abs(a["sF"] - b["sF"]) <= 1e-9 * abs(b["sF"]) and abs(a["sC"] - b["sC"]) <= 1e-9 * abs(b["sC"]))
            cmp[f"{sat}|{name}"] = {"n_mine": a["n"], "n_g50": b["n"], "sC_rel_diff": abs(a["sC"] - b["sC"]) / b["sC"], "same": same}
            ok = ok and same
        s = mine["sat"][sat]["sets"]
        for sch, parts in (("C", [f"ocean|C{k}" for k in range(5)] + ["ocean|Cundef"]), ("F", [f"ocean|F{k}" for k in range(5)] + ["ocean|Fundef"])):
            n = sum(s[k]["n"] for k in parts); sC = sum(s[k]["sC"] for k in parts)
            cmp[f"{sat}|partition_{sch}"] = {"sum_n": n, "ocean_n": s["ocean"]["n"], "same": bool(n == s["ocean"]["n"] and abs(sC - s["ocean"]["sC"]) <= 1e-9 * s["ocean"]["sC"])}
            ok = ok and cmp[f"{sat}|partition_{sch}"]["same"]
        n = sum(s[f"ocean|T{j}"]["n"] for j in range(3))
        cmp[f"{sat}|tercile_n_le_ocean"] = {"sum_n": n, "ocean_n": s["ocean"]["n"], "undefined_tercile_n": s["ocean"]["n"] - n}
    v["month_2016-01"] = cmp
    v["class_counts_2016-01"] = {sat: {k: mine["sat"][sat]["sets"][k]["n"] for k in mine["sat"][sat]["sets"]} for sat in SATS}
    v["passed"] = bool(ok and v["month_samples_alb_equals_g48"] and v["orbits_dropped_equals_g50"] and v["tercile_edges_equal_g48"])
    (OD / "verification.json").write_text(jd(v)); print(jd(v), flush=True)
    print("VERIFY PASSED" if v["passed"] else "VERIFY FAILED", flush=True)


def run():
    vf = OD / "verification.json"
    if not (vf.exists() and json.loads(vf.read_text()).get("passed")):
        raise SystemExit("verification not stored as passed: run the verify stage first")
    drop = orbit_drop()
    tid, edges = terciles()
    M = {}
    with ProcessPoolExecutor(6, initializer=_init, initargs=(drop, tid)) as ex:
        for p, r in zip(MONTHS, ex.map(process, MONTHS)):
            if r is not None:
                M[p] = r
                print(p, "ocean matches", {s: r["sat"][s]["sets"]["ocean"]["n"] for s in SATS}, flush=True)
    g50j = json.loads((OUT / "g50/coincident.json").read_text())
    res = {"definitions": {"edges": list(EDGES), "class_names": CLS_NAMES, "tercile_edges": edges.tolist(), "months": [str(MONTHS[0]), str(MONTHS[-1])],
                           "orbits_dropped": len(drop), "note": "post-hoc (G50-P)"}}
    # --- reproduction of G50's annual T
    rep = {}
    for key, sats, name, ref in (("primary", SATS, "ocean", g50j["primary"]["annual"]), ("terra", ("terra",), "ocean", g50j["secondary"]["terra"]["annual"]),
                                 ("aqua", ("aqua",), "ocean", g50j["secondary"]["aqua"]["annual"]), ("land", SATS, "land", g50j["secondary"]["land_combined"]["annual"]),
                                 ("sza_lt40", SATS, "ocean_sza_lt40", g50j["secondary"]["ocean_sza_lt40"]["annual"]),
                                 ("sza_ge40", SATS, "ocean_sza_ge40", g50j["secondary"]["ocean_sza_ge40"]["annual"])):
        t = g.annual_trend(g.deseason(g50.series(M, sats, name)), 6)
        rep[key] = {"T": t["T"], "T_g50": ref["T"], "ci95": t["ci95"], "ci95_g50": ref["ci95"], "same": bool(abs(t["T"] - ref["T"]) < 1e-9 and abs(t["ci95"] - ref["ci95"]) < 1e-9)}
    res["reproduces_g50"] = rep
    print("reproduction of G50:", {k: v["same"] for k, v in rep.items()}, flush=True)
    if not all(v["same"] for v in rep.values()):
        (OD / "run_stopped.json").write_text(jd({"stopped_by": "this script's sums do not reproduce G50's annual T", "reproduction": rep}))
        raise SystemExit("reproduction of G50 failed")
    # --- item 1: classes
    SAT_SETS = {"combined": SATS, "terra": ("terra",), "aqua": ("aqua",)}
    ann = {}
    item1 = {}
    for scheme, keyf, labels in (("C_classes", lambda k: f"ocean|C{k}", CLS_NAMES), ("F_classes_post_hoc_sensitivity", lambda k: f"ocean|F{k}", CLS_NAMES),
                                 ("terciles", lambda j: f"ocean|T{j}", ["darkest", "middle", "brightest"])):
        item1[scheme] = {}
        for sname, sats in SAT_SETS.items():
            item1[scheme][sname] = {}
            for k, lab in enumerate(labels):
                info, a = series_info(M, sats, keyf(k))
                item1[scheme][sname][lab] = info
                ann[(scheme, sname, lab)] = a
    for sname, sats in SAT_SETS.items():
        for k in ("Cundef", "Fundef"):
            item1.setdefault("undefined_insolation_matches", {})[f"{sname}|{k}"] = int(sum(g50.combine(r, sats, f"ocean|{k}")[0] for r in M.values()))
    res["item1"] = item1
    # --- dark minus bright
    diffs = {}
    for scheme, labels in (("C_classes", CLS_NAMES), ("F_classes_post_hoc_sensitivity", CLS_NAMES), ("terciles", ["darkest", "middle", "brightest"])):
        for sname in SAT_SETS:
            dark = labels[0]
            d = {}
            for other in labels[1:]:
                d[f"{dark} minus {other}"] = paired_diff(ann[(scheme, sname, dark)], ann[(scheme, sname, other)])
            # registered pair
            bright = labels[-1]
            reg = d[f"{dark} minus {bright}"]
            used = bright
            if scheme != "terciles" and len(reg.get("common_years", [])) < 6:
                for cand in reversed(labels[1:-1]):
                    if len(d[f"{dark} minus {cand}"].get("common_years", [])) >= 6:
                        used = cand; break
                else:
                    used = None
            d["registered_pair"] = {"dark": dark, "bright_used": used, "bright_registered": bright, "result": d.get(f"{dark} minus {used}") if used else None}
            diffs[f"{scheme}|{sname}"] = d
    res["dark_minus_bright"] = diffs
    # --- item 2: ocean minus land
    ao = annual_means(g.deseason(g50.series(M, SATS, "ocean"))); al = annual_means(g.deseason(g50.series(M, SATS, "land")))
    res["item2_ocean_minus_land"] = {"ocean": trend_of(ao.index.values, ao.values), "land": trend_of(al.index.values, al.values), "difference_paired": paired_diff(ao, al),
                                     "per_year_difference_pct": {int(y): float(100 * (ao[y] - al[y])) for y in ao.index.intersection(al.index)}}
    # --- item 3: 40-60 S
    rng = np.random.default_rng(20261116)
    Tk = [item1["C_classes"]["combined"][lab] for lab in CLS_NAMES]
    Tka = [item1["C_classes"]["aqua"][lab] for lab in CLS_NAMES]
    sh = south(Tk, Tka, rng)
    share = sh.pop("_shares_vec"); boot = sh.pop("_boot")
    i3 = {"south_distribution": sh, "uniform_G50_primary": {k: g50j["primary"]["annual"][k] for k in ("T", "lo", "hi", "ci95")}}
    i3["implied"] = {"combined_class_T_area_weighted_flux_shares (primary)": implied(share, Tk, "combined class T, area-weighted flux shares")}
    for nm, vec in (("flux_unweighted", sh["shares"]["flux_unweighted"]), ("flux_area_weighted_no_sza_filter", sh["shares"]["flux_area_weighted_no_sza_filter"])):
        i3["implied"][f"combined class T, shares {nm}"] = implied([vec[c] for c in CLS_NAMES], Tk, nm)
    i3["implied"]["Aqua-only class T, area-weighted flux shares"] = implied(share, Tka, "Aqua class T")
    pr = i3["implied"]["combined_class_T_area_weighted_flux_shares (primary)"]
    pt = pr.get("primary") or pr.get("bound_missing_class_takes_nearest_class_T")
    if pt is not None:
        Tvals = np.array([(Tk[k]["T"] if Tk[k].get("T") is not None else np.nan) for k in range(5)])
        T_fill = np.where(np.isnan(Tvals), 0.0, Tvals)
        i3["share_resampling_sd_of_implied_T_available_classes_only"] = float((boot @ T_fill).std())
    # --- G45 units
    j45 = json.loads((OUT / "g45/joint_budget.json").read_text())["regions"]["40-60S"]
    alpha = j45["levels"]["alpha"]
    fac = 1000 * alpha * SEP / 100
    cal = j45["primary"]["terms_ci95"]["calibration"]; resid = j45["primary"]["residual"]; da = j45["inputs"]["dalpha"]
    units = {"alpha_40_60S": alpha, "SEP_decades": SEP, "factor_1e-3_albedo_per_pct_per_decade": fac,
             "check_minus_0.67_gives_1e-3": fac * -0.67, "g45_calibration_term_median_1e-3": 1e3 * j45["primary"]["terms_median"]["calibration"],
             "g45_calibration_term_ci95_1e-3": [1e3 * c for c in cal], "g45_residual_1e-3": [1e3 * r for r in resid],
             "g45_dalpha_1e-3": [1e3 * da[0], 1e3 * da[1]], "note": "dalpha = [mean, ci95 half-width]"}
    def conv(T):
        return None if T is None else {"T_1e-3": fac * T["T"], "lo_1e-3": fac * T["lo"], "hi_1e-3": fac * T["hi"]}
    cands = {"uniform_G50_primary": g50j["primary"]["annual"]}
    for k, v in i3["implied"].items():
        pp_ = v.get("primary")
        if pp_:
            cands[k] = pp_
        for bk in ("bound_missing_class_takes_nearest_class_T", "bound_missing_class_T_zero"):
            if v.get(bk):
                cands[f"{k} [{bk}]"] = v[bk]
    units["converted"] = {k: conv(v) for k, v in cands.items()}
    # residual if the calibration term were replaced (Gaussian approximation of G45's Monte Carlo interval; independence assumed)
    sd_res = (resid[2] - resid[0]) / 2 / 1.96 * 1e3; sd_cal = (cal[2] - cal[0]) / 2 / 1.96 * 1e3
    rep_res = {}
    for k, v in cands.items():
        c = conv(v)
        if c is None:
            continue
        sd_imp = (c["hi_1e-3"] - c["lo_1e-3"]) / 2 / 1.96
        med = 1e3 * resid[1] + 1e3 * j45["primary"]["terms_median"]["calibration"] - c["T_1e-3"]
        sd = float(np.sqrt(max(sd_res ** 2 - sd_cal ** 2, 0) + sd_imp ** 2))
        rep_res[k] = {"residual_1e-3": med, "approx_95": [med - 1.96 * sd, med + 1.96 * sd]}
    units["residual_if_calibration_term_replaced_gaussian_approx"] = rep_res
    i3["g45_units"] = units
    res["item3_south"] = i3
    # --- item 5: albedo-ratio statistic
    i5 = {"g50_registered_for_comparison": {"primary": g50j["primary"]["annual"], "verdict": g50j["verdict"]}, "combined": alb_info(M, SATS, "ocean"), "terra": alb_info(M, ("terra",), "ocean"),
          "aqua": alb_info(M, ("aqua",), "ocean"), "land": alb_info(M, SATS, "land"), "sza_lt40": alb_info(M, SATS, "ocean_sza_lt40"), "sza_ge40": alb_info(M, SATS, "ocean_sza_ge40"),
          "classes_C": {sn: {lab: alb_info(M, sats, f"ocean|C{k}") for k, lab in enumerate(CLS_NAMES)} for sn, sats in SAT_SETS.items()}}
    annA = {(sn, lab): annual_means(g.deseason(series_alb(M, sats, f"ocean|C{k}"))) for sn, sats in SAT_SETS.items() for k, lab in enumerate(CLS_NAMES)}
    i5["dark_minus_each_class_combined"] = {f"{CLS_NAMES[0]} minus {lab}": paired_diff(annA[("combined", CLS_NAMES[0])], annA[("combined", lab)]) for lab in CLS_NAMES[1:]}
    i5["ocean_minus_land_paired"] = paired_diff(annual_means(g.deseason(series_alb(M, SATS, "ocean"))), annual_means(g.deseason(series_alb(M, SATS, "land"))))
    sAlb = {"primary": g.deseason(series_alb(M, SATS, "ocean")), "terra": g.deseason(series_alb(M, ("terra",), "ocean")), "aqua": g.deseason(series_alb(M, ("aqua",), "ocean"))}
    i5["monthly_ols_corrected"] = {k: monthly_fit(v) for k, v in sAlb.items()}
    i5["variant_5b_I_F_from_geometry_S0cosSZA"] = {"combined": alb_info(M, SATS, "ocean", "B"), "terra": alb_info(M, ("terra",), "ocean", "B"), "aqua": alb_info(M, ("aqua",), "ocean", "B"),
                                                    "land": alb_info(M, SATS, "land", "B"), "sza_lt40": alb_info(M, SATS, "ocean_sza_lt40", "B"), "sza_ge40": alb_info(M, SATS, "ocean_sza_ge40", "B"),
                                                    "classes_C_combined": {lab: alb_info(M, SATS, f"ocean|C{k}", "B") for k, lab in enumerate(CLS_NAMES)}}
    i5["decision_note"] = ("combined rule 'undetermined' under the albedo statistic: the registered G50 verdict does not survive the sun-angle correction"
                           if i5["combined"].get("T") is not None and i5["combined"]["rule"] == "undetermined" else "see combined.rule")
    res["item5_albedo_ratio"] = i5
    # --- item 4: monthly and step fits
    Sd = {key: g.deseason(g50.series(M, sats, name)) for key, sats, name in (("primary", SATS, "ocean"), ("terra", ("terra",), "ocean"), ("aqua", ("aqua",), "ocean"),
                                                                           ("land", SATS, "land"), ("sza_lt40", SATS, "ocean_sza_lt40"), ("sza_ge40", SATS, "ocean_sza_ge40"))}
    cfg = {sat: g50.config_events(sat) for sat in SATS}
    ev_all = sorted(set(e for sat in SATS for e in cfg[sat]["events"]))
    i4 = {"monthly_ols": {k: monthly_fit(v) for k, v in Sd.items()},
          "with_C2_steps_primary": monthly_fit(Sd["primary"], list(g.C2_EVENTS)),
          "with_production_code_steps_combined": monthly_fit(Sd["primary"], ev_all),
          "with_production_code_steps_per_satellite": {sat: monthly_fit(Sd[sat], cfg[sat]["events"]) for sat in SATS},
          "production_code_events": {"union": ev_all, **{sat: cfg[sat]["events"] for sat in SATS}},
          "g50_reported_for_comparison": {"primary_monthly": g50j["primary"]["monthly"], "C2": g50j["C2"]["trend_with_step_terms"],
                                          "production_combined": g50j["production_code_steps"]["combined_trend_with_step_terms"]}}
    # g48.monthly_trend (reported by G50) unpacks np.polyfit as (intercept, slope); its residual_autocorr values are spurious. Not used here.
    res["item4_monthly_and_steps"] = i4
    # --- what would show the scene-dependence reading wrong
    reg = diffs["C_classes|combined"]["registered_pair"]
    rr = reg["result"]
    wrong = {"registered_pair_C_classes_combined": {"dark": reg["dark"], "bright_used": reg["bright_used"], "result": rr}}
    if rr is None or rr.get("T") is None:
        wrong["verdict"] = "not evaluable (no bright class with >= 6 common years and >= 3 for a trend)"
    else:
        wrong["verdict"] = ("scene dependence NOT shown: dark minus bright interval contains 0 -> item 3 reported as the uniform -0.63"
                            if rr["lo"] <= 0 <= rr["hi"] else "dark minus bright interval excludes 0: the reading is not contradicted")
    res["scene_dependence_check"] = wrong
    OD.mkdir(parents=True, exist_ok=True)
    (OD / "scene.json").write_text(jd(res))
    runlog.write(OD, {"inputs": ["data/extract/scarab_l2b", "data/extract/ssf1deg_hour_terra", "data/extract/ssf1deg_hour_aqua", "data/extract/ssf1deg_hour_aqua_sh",
                                 "data/extract/syn1deg_mhour", "outputs/g50/coincident.json", "outputs/g45/joint_budget.json"]})
    print("wrote", OD / "scene.json", flush=True)


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    if stage == "verify":
        verify()
    elif stage == "run":
        run()
    else:
        raise SystemExit("usage: g50p_scene.py verify | run")


if __name__ == "__main__":
    main()
