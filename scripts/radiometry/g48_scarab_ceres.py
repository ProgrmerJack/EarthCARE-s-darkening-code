"""G48: does CERES drift against an independently calibrated broadband radiometer? CERES SYN1deg-MHour Ed4B against
ScaRaB-3 (Megha-Tropiques) L2B, 30 S-30 N, 2012-2021. Pre-registered in docs/analysis_plan.md (2026-11-14, "# G48").

Inputs: data/extract/scarab_l2b (scripts/acquisition/fetch_scarab.py), data/extract/syn1deg_mhour (src/darkening/syn1deg.py),
EBAF Ed4.2.1 toa_sw_all_mon (item 5), ERA5 land-sea mask on the 1-degree grid (darkening.grids.land_fraction_1deg).
Stages: smoke | verify | run   (run refuses unless outputs/g48/verification.json is stored as passed).
  smoke   one month with both data sets (argv[2] = YYYYMM, else the first such month): matching, hour check, flux ratio
          level. Computes and prints no trend, step or T. Writes outputs/g48/smoke.json.
  verify  registered verification items 1 and 3 (hour check and ratio level, counts) on 2016-01 and 2020-07.
  run     the analysis. It first computes the injected-drift check (item 2) and the full-record counts and appends them to
          verification.json; the verdict is withheld if any gate fails.
Run as its own systemd unit with a memory cap (the run reads ~100 M ScaRaB samples month by month, < 4 GB).

Choices not fixed by the registration:
 1. Sample month and day: taken from the sample's own pixel_time (UTC), not from the day file's name; so for each month the
    last day file of the previous month is read too. "ScaRaB data on >= 20 days" = >= 20 distinct UTC dates with at least one
    valid sample in the month. A month is valid if it has >= 20 days, a SYN file, and (ocean 30 S-30 N) a positive flux sum.
 2. Valid sample: finite TOA_SW_Flux, Solar_Zenith_Angle < 80, Box_percent_coverage >= 50, finite pixel_time, and
    C_i = SYN obs_all_toa_sw > 0 (finite). Cell index from the 1-degree centre: iy = round(lat + 29.5), ix = round(lon - 0.5).
 3. Land = land fraction > 0.9 (as G43); ocean = land fraction < 0.1 (registered). Cells in between are in neither.
    Land-fraction array reindexed to the SYN grid (nearest, tolerance 1e-6) as in G43.
 4. Regions by cell centre: ocean 0-30 N = lat > 0, ocean 0-30 S = lat < 0, 20-30 N = lat >= 20, 20-30 S = lat <= -20.
 5. Hour check (amended, see 17): Pearson correlation across all valid samples of a month (land and ocean) between F_i and C at hour
    (h_i + k) mod 24, same month and cell, k = -2..2, using samples where C is finite for all five k (zero allowed for k != 0).
    "Must be maximal at k = 0" is tested per month and reported for every processed month; as amended (17) only a valid month
    stops the run, plus the pooled checks.
 6. Ratio check: mean over valid months of exp(-S_m) with the raw (not deseasonalised) ocean 30 S-30 N S_m.
 7. Annual means: mean of the deseasonalised monthly S over valid months of the year (years with >= 10 valid months);
    deseasonalising removes the calendar-month mean over the valid months of 2012-2021. T = 100 * slope(per decade) of
    ln units; interval = slope +- t(0.975, n-2) * se. The monthly `linear_trend` is applied to 100 * deseasonalised S
    (all 120 slots, missing = NaN). Lag autocorrelations: of the residuals of that monthly OLS, pairs both present.
 8. Local solar hour (amended, see 19) = floor(fractional GMT hour + lon/15) mod 24, counted for valid ocean 30 S-30 N samples per calendar year.
    Years 2012-2021 each need counts in hours 8..16 inclusive.
 9. C1 versions: one version = the triple (Rad_Cal_File_Version, A_coefficient, Level1_Version) of an orbit, assigned to the
    month of its Beginning_Acquisition_Date (orbit attributes come from the day files of that month). A "change inside
    2012-2021" = the first month a triple appears, for every triple but the earliest. Step = mean of deseasonalised monthly
    S in the 24 months after minus the 24 months before, the event month excluded from both, in % (100 x ln units), Welch t
    interval, requiring >= 12 valid months each side. T with one step term per change: monthly OLS on time + a step
    indicator (month >= event month) per change, residual-lag-1 effective n, t(n_eff - p). "Documented calibration change" =
    a change of Rad_Cal_File_Version or Level1_Version (G48 correction); a cumulative A' change > 1 % (relative) since
    the last documented change fails C1.
10. C2 events are the months 2015-07 and 2017-10 (the registered dates fall inside a month), steps as in C1.
11. Tercile edges: equal-count terciles over ocean 30 S-30 N cells of sum(obs_all)/sum(insol) over all hours (insol > 0) and
    months 2012-01..2014-12 in SYN; each tercile is then analysed like the primary region (annual-mean regression).
12. Item 4: T of ln(sum F_i / n) and ln(sum C_i / n) (ocean 30 S-30 N, same samples), deseasonalised, annual-mean regression.
13. Item 5: ocean 30 S-30 N, cos(lat)-weighted, over cells finite in both; SYN monthly mean = mean over the 24 GMT hours;
    trend of ln(SYN / EBAF) by the annual-mean regression. The EBAF-equivalent T is computed from annual means of
    S - ln(SYN/EBAF) (valid years only) with its own interval and the same decision rules; it is reported always and
    "restated" is flagged when |T5| > 0.2 % per decade.
14. Injected drift: C multiplied by exp(-r * years since 2012-01-01) at the 15th of each month (cell sums scaled), with
    r = 0.00067 per year: see "Ambiguities" below. Applied to the primary region; passes if the change of T is
    -0.67 +- 0.01 % per decade.
15. Verdict also withheld when the ratio check fails, fewer than 96 valid months or 8 valid years, C1 fails, hour check
    fails, or the injected-drift check fails; a reason list is written. The decision rules themselves are applied to the
    primary annual-mean interval only.
16. verify requires only that both verification months exist; it does not require them to have >= 20 days (the number of
    days is recorded).

Amendment "G48 amendment after the stop (2026-11-16T11:59:55Z ...)" in docs/analysis_plan.md (items 17-20; it supersedes 5
and 8 where they differ and nothing else):
17. Hour check (amendment 1): per-month argmax for all months is recorded; the run stops (outputs/g48/run_stopped_amended.json)
    if a VALID month (>= 20 days and positive ocean flux sum, `is_valid`) has argmax k != 0, or if the correlation pooled
    over the hour-check samples of the valid months of any calendar year 2012-2021, or of all valid months, has argmax k != 0.
    Pooling uses per-month sufficient statistics (n, sum F, sum F^2, sum C_k, sum C_k^2, sum F*C_k; `pooled_corr`), exact.
    Invalid months that fail are listed (results JSON "hour_check") and do not stop the run.
18. Duplicates (amendment 2): of samples sharing (pixel_time, latitude, longitude) the first in file order is kept
    (`dedup_first`, in `month_samples`, before any filter); the number removed per month is reported.
19. Local solar hour (amendment 3): fractional GMT hour (hours + minutes/60 + seconds/3600) of pixel_time; C1 coverage only.
20. Sensitivity (amendment 4): T of ocean 30 S-30 N without the valid months that fail the per-month check (under 17 none can
    exist in a completed run, so the result states that it equals the main T); reported, not used for the verdict.

Ambiguities found (reported, not resolved silently): (a) registered injection exp(-0.0067 x years) is -6.7 % per decade,
not the registered -0.67 % per decade; the 0.0067 is read as per decade. (b) "documented calibration change" has no list in
the registration. (c) Hour-check subset and per-month versus pooled stopping are not specified. (d) Fine detail of the
step and local-time conventions as above.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats as sps

from darkening.config import OUT, ROOT
from darkening.grids import land_fraction_1deg
from darkening.stats import linear_trend
from darkening import runlog

OD = OUT / "g48"
SCA = ROOT / "data/extract/scarab_l2b"
SYN = ROOT / "data/extract/syn1deg_mhour"
EBAF = ROOT / "data/raw/ceres_ebaf_ed4.2.1/CERES_EBAF_Edition4.2.1_200003-202605.nc"
NY, NX, NCELL = 60, 360, 60 * 360
LAT = np.arange(-29.5, 30, 1.0)
LON = np.arange(0.5, 360, 1.0)
KS = (-2, -1, 0, 1, 2)
MONTHS = pd.period_range("2012-01", "2021-12", freq="M")
D_REF = -0.67
INJ_RATE_PER_YEAR = 0.0067 / 10.0
VER_MONTHS = ("2016-01", "2020-07")
C2_EVENTS = ("2015-07", "2017-10")
# Post-hoc hooks (G48-P, scripts/radiometry/g48p_screen.py); all inactive by default, in which case run() is unchanged.
ORBIT_DROP = None      # set of (day-file stem, orbit_index): the orbit's cells and orbit attributes are removed before anything else
RATIO_SCREEN = None    # (lo, hi): a valid month whose ocean 30S-30N sum F / sum C is outside [lo, hi] is treated as not valid
END_MONTH = None       # pd.Period: months after it are not processed (the 120-slot month grid is kept; later months are absent)
LAST_RATIOS = {}       # filled by run(): per processed month the ocean 30S-30N ratio sum F / sum C (for G48-P reporting only)
OUT_DIR = None         # output directory of run() (default OD); the registered verification.json is always read from OD


def jd(o):
    return json.dumps(o, indent=1, default=float)


# ------------------------------------------------------------------------------------------------ masks
def masks():
    lf = land_fraction_1deg().sortby("lat").sortby("lon").reindex(lat=LAT, lon=LON, method="nearest", tolerance=1e-6).values
    assert lf.shape == (NY, NX) and np.isfinite(lf).all(), "land fraction grid does not match the SYN grid"
    la = np.repeat(LAT[:, None], NX, 1)
    oc, ld = lf < 0.1, lf > 0.9
    reg = {"ocean_30S-30N": oc, "ocean_0-30N": oc & (la > 0), "ocean_0-30S": oc & (la < 0), "ocean_20-30N": oc & (la >= 20),
           "ocean_20-30S": oc & (la <= -20), "land_30S-30N": ld}
    return {k: v.ravel() for k, v in reg.items()}, la.ravel(), np.repeat(LON[None], NY, 0).ravel()


# ------------------------------------------------------------------------------------------------ one month
def syn_array(p):
    f = SYN / f"syn1deg_mhour_{p.year:04d}{p.month:02d}.nc"
    if not f.exists():
        return None
    with xr.open_dataset(f) as d:
        a = d["obs_all_toa_sw"].values[0].astype(np.float64)
        ins = d["toa_sw_insol"].values[0].astype(np.float64)
        assert a.shape == (24, NY, NX) and np.allclose(d.lat.values, LAT) and np.allclose(d.lon.values, LON)
    return a, ins


def day_files(p):
    prev = p - 1
    fs = sorted((SCA / f"{prev.year:04d}").glob(f"scarab_{prev.year:04d}{prev.month:02d}*.nc"))[-1:]
    return fs, sorted((SCA / f"{p.year:04d}").glob(f"scarab_{p.year:04d}{p.month:02d}*.nc"))


def dedup_first(t, lat, lon):
    """Boolean keep-mask: of samples sharing (pixel_time, lat, lon) only the first in array (= file) order is kept (amendment item 2)."""
    key = pd.DataFrame({"t": t.astype("datetime64[ns]").astype(np.int64), "lat": lat, "lon": lon})
    return ~key.duplicated(keep="first").values


def month_samples(p):
    """All ScaRaB samples (before the C filter) whose pixel_time falls in month p, plus the orbit attributes of month p's files."""
    prev_f, cur_f = day_files(p)
    if not cur_f:
        return None
    cols = {k: [] for k in ("lat", "lon", "t", "F", "sza", "cov")}
    orbits = []
    for f in prev_f + cur_f:
        with xr.open_dataset(f) as d:
            if "cell" not in d.dims:
                continue
            kf = None
            if ORBIT_DROP:
                oi = d["orbit_index"].values
                kf = np.array([(f.stem, int(i)) not in ORBIT_DROP for i in oi], bool)
            for k, v in (("lat", "lat"), ("lon", "lon"), ("F", "TOA_SW_Flux"), ("sza", "Solar_Zenith_Angle"), ("cov", "Box_percent_coverage")):
                x = d[v].values.astype(np.float64)
                cols[k].append(x if kf is None else x[kf])
            tt = d["pixel_time"].values.astype("datetime64[ns]")
            cols["t"].append(tt if kf is None else tt[kf])
            if f in cur_f:
                for j, (rc, a, l1, bd) in enumerate(zip(d["Rad_Cal_File_Version"].values, d["A_coefficient"].values, d["Level1_Version"].values,
                                                        d["Beginning_Acquisition_Date"].values)):
                    if ORBIT_DROP and (f.stem, j) in ORBIT_DROP:
                        continue
                    orbits.append((str(rc).strip(), str(a).strip(), str(l1).strip(), str(bd).strip()))
    if not cols["t"]:
        return None
    s = {k: np.concatenate(v) for k, v in cols.items()}
    keep = (s["t"].astype("datetime64[M]") == np.datetime64(str(p), "M")) & ~np.isnat(s["t"])
    s = {k: v[keep] for k, v in s.items()}
    first = dedup_first(s["t"], s["lat"], s["lon"])          # amendment item 2: duplicated samples counted once
    n_dup = int((~first).sum())
    s = {k: v[first] for k, v in s.items()}
    orb = [o for o in orbits if o[3][:7] == str(p)]
    return s, orb, n_dup


def process(p, ocean_lh=None, full=True):
    """Match one month. Returns None when either data set is missing."""
    syn = syn_array(p)
    ms = month_samples(p)
    if syn is None or ms is None:
        return None
    A, ins = syn
    s, orb, n_dup = ms
    ok = np.isfinite(s["F"]) & (s["sza"] < 80) & (s["cov"] >= 50)
    s = {k: v[ok] for k, v in s.items()}
    if not ok.any():                                          # G48-P: a month whose every sample was screened out is absent
        return None
    iy, ix = np.rint(s["lat"] + 29.5).astype(int), np.rint(s["lon"] - 0.5).astype(int)
    assert iy.min() >= 0 and iy.max() < NY and ix.min() >= 0 and ix.max() < NX
    hour = ((s["t"] - s["t"].astype("datetime64[D]")) // np.timedelta64(1, "h")).astype(int)
    hfrac = (s["t"] - s["t"].astype("datetime64[D]")) / np.timedelta64(1, "s") / 3600.0      # fractional GMT hour (amendment item 3)
    # hour check (k = -2..2), valid samples (C at k = 0 > 0, as the correction specifies) with all five C finite
    # (review fix 2026-11-15: C(k=0) > 0 was not required; no executed result changed, see analysis_plan "G48 result")
    Ck = np.stack([A[(hour + k) % 24, iy, ix] for k in KS])
    ok5 = np.isfinite(Ck).all(0) & (Ck[KS.index(0)] > 0)
    F5 = s["F"][ok5]
    corr = {}
    for j, k in enumerate(KS):
        corr[str(k)] = float(np.corrcoef(F5, Ck[j][ok5])[0, 1]) if ok5.sum() > 2 else None
    hc_stats = hc_sufficient(F5, Ck[:, ok5])                  # amendment item 1: pooled correlations
    C = Ck[KS.index(0)]
    good = np.isfinite(C) & (C > 0)
    n_all = int(F5.size)
    F, C, iy, ix, hour, hfrac, lon_s, t = s["F"][good], C[good], iy[good], ix[good], hour[good], hfrac[good], s["lon"][good], s["t"][good]
    cell = iy * NX + ix
    out = {"month": str(p), "n_samples_filtered": int(ok.sum()), "n_valid": int(good.sum()), "n_hour_check": n_all,
           "days": int(np.unique(t.astype("datetime64[D]")).size), "hour_corr": corr,
           "hour_argmax_k": int(KS[int(np.argmax([corr[str(k)] for k in KS]))]) if corr["0"] is not None else None,
           "cellF": np.bincount(cell, F, NCELL), "cellC": np.bincount(cell, C, NCELL), "cellN": np.bincount(cell, minlength=NCELL).astype(float),
           "hc_stats": hc_stats, "n_duplicates_removed": n_dup,
           "orbits": orb, "C_ge_0_frac": float(good.sum() / max(ok.sum(), 1))}
    if ocean_lh is not None:                                  # local solar hour counts, ocean 30 S-30 N
        lh = np.floor(hfrac + lon_s / 15.0).astype(int) % 24
        out["lh_counts"] = np.bincount(lh[ocean_lh[cell]], minlength=24).astype(int).tolist()
    if full:
        out["syn_hourmean"] = np.nanmean(A, 0)
    return out


def region_sums(m, mask):
    return float(m["cellF"][mask].sum()), float(m["cellC"][mask].sum()), float(m["cellN"][mask].sum())


# ------------------------------------------------------------------------------------------------ statistics
def deseason(s: pd.Series) -> pd.Series:
    return s - s.groupby(s.index.month).transform("mean")


def annual_trend(s: pd.Series, min_months: int = 10):
    """s: deseasonalised monthly series (log units) indexed by month Timestamps. Returns T in % per decade and its t interval."""
    y = s.dropna()
    ann = y.groupby(y.index.year).agg(["mean", "count"])
    ann = ann[ann["count"] >= min_months]       # G48: 10 (default); G50 passes 6
    n = len(ann)
    if n < 3:
        return {"n_years": n, "T": None}
    x = ann.index.values.astype(float); v = ann["mean"].values
    xm = x - x.mean()
    b = (xm * (v - v.mean())).sum() / (xm ** 2).sum()
    res = v - v.mean() - b * xm
    se = np.sqrt((res ** 2).sum() / (n - 2) / (xm ** 2).sum())
    tc = sps.t.ppf(0.975, n - 2)
    return {"n_years": n, "T": 100 * 10 * b, "se": 100 * 10 * se, "ci95": 100 * 10 * tc * se, "lo": 100 * 10 * (b - tc * se),
            "hi": 100 * 10 * (b + tc * se), "df": n - 2, "years": [int(i) for i in ann.index]}


def monthly_trend(s: pd.Series):
    y = 100 * s.reindex(MONTHS.to_timestamp()).values
    try:
        lt = linear_trend(y, per=120.0)
    except ValueError as e:
        return {"error": str(e)}
    ok = np.isfinite(y)
    t = np.arange(y.size, dtype=float)
    b0, b1 = np.polyfit(t[ok], y[ok], 1)
    res = np.full(y.size, np.nan); res[ok] = y[ok] - (b0 + b1 * t[ok])
    ac = {}
    for lag in (1, 2, 3, 12):
        a, b = res[:-lag], res[lag:]
        g = np.isfinite(a) & np.isfinite(b)
        ac[str(lag)] = float(np.corrcoef(a[g], b[g])[0, 1]) if g.sum() > 3 else None
    return {"per_decade": lt["slope"], "ci95": lt["ci95"], "se": lt["se"], "n": lt["n"], "r1": lt["r1"], "n_eff": lt["n_eff"], "resid_autocorr": ac}


def verdict(T):
    if T is None or T.get("T") is None:
        return "no interval"
    if T["lo"] > D_REF / 2:
        return "A CERES drift of the G45 size is not supported"
    if T["lo"] <= D_REF <= T["hi"] and T["hi"] < 0:
        return "Consistent with a CERES drift of the G45 size"
    return "undetermined"


def step_est(sd: pd.Series, ev: str):
    e = pd.Period(ev, "M").to_timestamp()
    idx = sd.index
    bef = sd[(idx >= e - pd.DateOffset(months=24)) & (idx < e)].dropna()
    aft = sd[(idx > e) & (idx <= e + pd.DateOffset(months=24))].dropna()
    if len(bef) < 12 or len(aft) < 12:
        return {"event": ev, "n_before": len(bef), "n_after": len(aft), "step_pct": None}
    vb, va = bef.var(ddof=1) / len(bef), aft.var(ddof=1) / len(aft)
    se = np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(aft) - 1) + vb ** 2 / (len(bef) - 1))
    return {"event": ev, "n_before": len(bef), "n_after": len(aft), "step_pct": 100 * (aft.mean() - bef.mean()),
            "ci95_pct": 100 * sps.t.ppf(0.975, df) * se, "df": float(df)}


def trend_with_steps(sd: pd.Series, events):
    ok = sd.notna().values
    t = np.arange(len(sd), dtype=float)
    cols = [np.ones(len(sd)), t - t[ok].mean()]
    for ev in events:
        e = (pd.Period(ev, "M") - MONTHS[0]).n
        cols.append((t >= e).astype(float))
    X = np.column_stack(cols)[ok]; y = 100 * sd.values[ok]
    # bug fix 2026-11-16 (run crashed with a singular matrix): a step whose column is constant over the valid months
    # (event before the first or after the last valid month) or equal to an earlier step's column (two events with no
    # valid month between them) is not estimable; it is dropped and listed, the later duplicate being merged into the earlier.
    keep, dropped, ev_kept = [0, 1], [], []
    for j, ev in enumerate(events, start=2):
        c = X[:, j]
        if c.min() == c.max() or any(np.array_equal(c, X[:, i]) for i in keep[2:]):
            dropped.append(ev)
        else:
            keep.append(j); ev_kept.append(ev)
    X = X[:, keep]; events = ev_kept
    if len(y) <= X.shape[1] + 2:
        return None
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    r1 = np.corrcoef(res[:-1], res[1:])[0, 1]
    neff = len(y) * (1 - r1) / (1 + r1)
    if neff <= X.shape[1] + 1:
        return None
    s2 = res @ res / (neff - X.shape[1])
    se = np.sqrt(s2 * np.linalg.inv(X.T @ X)[1, 1])
    return {"per_decade": 120 * beta[1], "ci95": 120 * sps.t.ppf(0.975, neff - X.shape[1]) * se, "n": int(len(y)), "n_eff": float(neff),
            "step_terms_pct": {ev: float(b) for ev, b in zip(events, beta[2:])}, "n_events": len(events),
            "events_not_estimable_dropped": dropped}


def series_from(months, getter):
    return pd.Series({m.to_timestamp(): getter(M) for m, M in months.items()}).reindex(MONTHS.to_timestamp())


# ------------------------------------------------------------------------------------------------ hour/ratio verification items
def hour_ok(m):
    return m["hour_argmax_k"] == 0


def is_valid(r, mo):
    return r["days"] >= 20 and region_sums(r, mo)[0] > 0 and not r.get("ratio_screened_out", False)


def hc_sufficient(F, Ck):
    """Sufficient statistics of one month's hour-check sample set: F (n,), Ck (len(KS), n)."""
    F, Ck = np.asarray(F, np.float64), np.asarray(Ck, np.float64)
    return {"n": int(F.size), "sF": float(F.sum()), "sFF": float((F * F).sum()), "sC": Ck.sum(1).tolist(),
            "sCC": (Ck * Ck).sum(1).tolist(), "sFC": (Ck * F).sum(1).tolist()}


def pooled_corr(stats_list):
    """Pearson correlation of F with C_k pooled over several months from their sufficient statistics (exact)."""
    n = sum(s["n"] for s in stats_list)
    if n < 3:
        return {str(k): None for k in KS}
    sF, sFF = sum(s["sF"] for s in stats_list), sum(s["sFF"] for s in stats_list)
    out = {}
    for j, k in enumerate(KS):
        sC, sCC, sFC = (sum(s[key][j] for s in stats_list) for key in ("sC", "sCC", "sFC"))
        out[str(k)] = float((n * sFC - sF * sC) / np.sqrt((n * sFF - sF ** 2) * (n * sCC - sC ** 2)))
    return out


def argmax_k(corr):
    return int(KS[int(np.argmax([corr[str(k)] for k in KS]))]) if corr["0"] is not None else None


def ratio_of(m, mask):
    F, C, n = region_sums(m, mask)
    return F / C if C > 0 else None            # = exp(-S)


# ------------------------------------------------------------------------------------------------ stages
def smoke(arg):
    OD.mkdir(parents=True, exist_ok=True)
    reg, la, lo = masks()
    cand = [pd.Period(f"{arg[:4]}-{arg[4:6]}", "M")] if arg else []
    if not arg:
        sy = sorted(pd.Period(f.stem[-6:], "M") for f in SYN.glob("syn1deg_mhour_??????.nc"))
        cand = [p for p in sy if day_files(p)[1]]
    res = None
    for p in cand:
        res = process(p, ocean_lh=reg["ocean_30S-30N"])
        if res:
            break
    if not res:
        out = {"status": "no month with both ScaRaB (>= 1 day file) and SYN files",
               "syn_months": sorted(f.stem[-6:] for f in SYN.glob("syn1deg_mhour_??????.nc")),
               "scarab_months": sorted({f.stem[7:13] for f in SCA.glob("*/scarab_*.nc")})}
        (OD / "smoke.json").write_text(jd(out)); print(jd(out)); return
    mo = reg["ocean_30S-30N"]
    F, C, n = region_sums(res, mo)
    Fl, Cl, nl = region_sums(res, reg["land_30S-30N"])
    out = {"status": "ok", "month": res["month"], "scarab_days": res["days"], "n_samples_after_flux_sza_cov_filters": res["n_samples_filtered"],
           "n_valid_matched_C_gt_0": res["n_valid"], "frac_C_gt_0": res["C_ge_0_frac"], "n_hour_check": res["n_hour_check"],
           "hour_corr_by_k": res["hour_corr"], "hour_argmax_k": res["hour_argmax_k"], "hour_check_passed": hour_ok(res),
           "ocean_30S-30N": {"n": n, "mean_F": F / n, "mean_C": C / n, "ratio_F_over_C": F / C},
           "land_30S-30N": {"n": nl, "mean_F": Fl / nl if nl else None, "mean_C": Cl / nl if nl else None, "ratio_F_over_C": Fl / Cl if Cl else None},
           "ratio_in_0.95-1.20": bool(0.95 <= F / C <= 1.20), "local_hour_counts_ocean": res["lh_counts"], "orbit_triples_distinct": sorted({o[:3] for o in res["orbits"]})}
    (OD / "smoke.json").write_text(jd(out)); print(jd(out))


def verify():
    OD.mkdir(parents=True, exist_ok=True)
    reg, _, _ = masks()
    mo = reg["ocean_30S-30N"]
    v = {"months": {}, "missing": []}
    for ms in VER_MONTHS:
        r = process(pd.Period(ms, "M"), ocean_lh=mo)
        if r is None:
            v["missing"].append(ms); continue
        ra = ratio_of(r, mo)
        v["months"][ms] = {"days": r["days"], "n_duplicates_removed": r["n_duplicates_removed"], "n_valid": r["n_valid"], "hour_corr": r["hour_corr"], "hour_argmax_k": r["hour_argmax_k"],
                           "item1_hour_check_passed": hour_ok(r), "ratio_F_over_C_ocean": ra,
                           "item3_ratio_in_0.95-1.20": bool(ra is not None and 0.95 <= ra <= 1.20), "n_ocean": float(r["cellN"][mo].sum()),
                           "local_hour_counts_ocean": r["lh_counts"]}
    v["passed"] = bool(not v["missing"] and all(m["item1_hour_check_passed"] and m["item3_ratio_in_0.95-1.20"] for m in v["months"].values()))
    (OD / "verification.json").write_text(jd(v)); print(jd(v), flush=True)
    print("VERIFY PASSED" if v["passed"] else "VERIFY FAILED", flush=True)


def ebaf_oc(mo):
    eb = xr.open_dataset(EBAF)[["toa_sw_all_mon"]]
    eb = eb.assign_coords(lon=eb.lon % 360).sortby("lon").sortby("lat").sel(lat=slice(-30, 30)).load()
    assert np.allclose(eb.lat.values, LAT) and np.allclose(eb.lon.values, LON)
    t = pd.to_datetime(eb.time.values)
    return {pd.Period(x, "M"): eb.toa_sw_all_mon.values[i].ravel().astype(float) for i, x in enumerate(t)}


def _od():
    return OUT_DIR if OUT_DIR is not None else OD


def stop_run(msg, hour_rows, hour_pooled=None):
    """Write outputs/g48/run_stopped_amended.json (not run_stopped.json, the record of the 2026-11-15 stop) and exit."""
    _od().mkdir(parents=True, exist_ok=True)
    rec = {"stage": "run", "amendment": "G48 amendment after the stop (2026-11-16T11:59:55Z)", "exit_code": 1, "stopped_by_hour_check": msg,
           "per_month": hour_rows, "pooled": hour_pooled, "note": "no trend, step, T, C1/C2 or verdict was computed"}
    (_od() / "run_stopped_amended.json").write_text(jd(rec))
    raise SystemExit(msg)


def run():
    vf = OD / "verification.json"
    if not (vf.exists() and json.loads(vf.read_text()).get("passed")):
        raise SystemExit("verification not stored as passed: run the verify stage first")
    ver = json.loads(vf.read_text())
    reg, la, lo = masks()
    mo = reg["ocean_30S-30N"]
    w = np.cos(np.deg2rad(la))
    # terciles from SYN 2012-2014
    num = np.zeros(NCELL); den = np.zeros(NCELL)
    for p in MONTHS[:36]:
        s = syn_array(p)
        if s is None:
            continue
        a, ins = s
        ok = np.isfinite(a) & (ins > 0)
        num += np.where(ok, a, 0).sum(0).ravel(); den += np.where(ok, ins, 0).sum(0).ravel()
    alb = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
    edges = np.nanquantile(alb[mo & np.isfinite(alb)], [1 / 3, 2 / 3])
    terc = {"darkest": mo & (alb <= edges[0]), "middle": mo & (alb > edges[0]) & (alb <= edges[1]), "brightest": mo & (alb > edges[1])}
    eb = ebaf_oc(mo)
    # month loop
    M = {}
    LAST_RATIOS.clear()
    hour_rows = {}        # per-month hour-check record for every processed month (amendment item 1a)
    syn_oc, eb_oc, lhc = {}, {}, {}
    for p in MONTHS:
        if END_MONTH is not None and p > END_MONTH:
            continue
        r = process(p, ocean_lh=mo)
        if r is None:
            continue
        if RATIO_SCREEN is not None and r["days"] >= 20 and region_sums(r, mo)[0] > 0:
            ra = ratio_of(r, mo)
            if ra is None or not (RATIO_SCREEN[0] <= ra <= RATIO_SCREEN[1]):
                r["ratio_screened_out"] = True
        vm = is_valid(r, mo)
        LAST_RATIOS[str(p)] = {"ratio": ratio_of(r, mo), "days": r["days"], "valid_month": bool(vm), "n_ocean": float(r["cellN"][mo].sum())}
        hour_rows[str(p)] = {"days": r["days"], "valid_month": bool(vm), "n_hour_check": r["n_hour_check"], "hour_corr": r["hour_corr"],
                             "hour_argmax_k": r["hour_argmax_k"], "passed": bool(hour_ok(r)), "n_duplicates_removed": r["n_duplicates_removed"]}
        if vm and not hour_ok(r):                       # amendment item 1b: only valid months stop the run
            stop_run(f"hour check failed in valid month {p}: argmax k = {r['hour_argmax_k']}, corr = {r['hour_corr']}. "
                     "Run stopped (G48 amendment 1b).", hour_rows)
        sh = r.pop("syn_hourmean").ravel()
        cm = mo & np.isfinite(sh) & np.isfinite(eb[p]) if p in eb else None
        if cm is not None and cm.any():
            syn_oc[p.to_timestamp()] = float((w[cm] * sh[cm]).sum() / w[cm].sum()); eb_oc[p.to_timestamp()] = float((w[cm] * eb[p][cm]).sum() / w[cm].sum())
        M[p] = r
        print(p, "days", r["days"], "n", r["n_valid"], "k*", r["hour_argmax_k"], "valid", vm, "dup_removed", r["n_duplicates_removed"], flush=True)
    valid = {p: r for p, r in M.items() if is_valid(r, mo)}
    # amendment item 1c: pooled hour check per calendar year and over the whole record, valid months only
    hour_pooled = {"by_year": {}, "all_valid_months": None}
    for yr in range(2012, (END_MONTH.year if END_MONTH is not None else 2021) + 1):
        sl = [r["hc_stats"] for p, r in valid.items() if p.year == yr]
        if sl:
            c = pooled_corr(sl)
            hour_pooled["by_year"][str(yr)] = {"n_valid_months": len(sl), "n_hour_check": sum(x["n"] for x in sl), "hour_corr": c,
                                               "hour_argmax_k": argmax_k(c), "passed": argmax_k(c) == 0}
    call = pooled_corr([r["hc_stats"] for r in valid.values()])
    hour_pooled["all_valid_months"] = {"n_valid_months": len(valid), "n_hour_check": sum(r["hc_stats"]["n"] for r in valid.values()),
                                       "hour_corr": call, "hour_argmax_k": argmax_k(call), "passed": argmax_k(call) == 0}
    hour_check = {"per_month": hour_rows, "pooled": hour_pooled,
                  "invalid_months_failing_not_stopping": [m for m, h in hour_rows.items() if not h["valid_month"] and not h["passed"]]}
    bad = [f"year {y}" for y, h in hour_pooled["by_year"].items() if not h["passed"]] + (["all valid months"] if not hour_pooled["all_valid_months"]["passed"] else [])
    if bad:
        stop_run("pooled hour check failed (not maximal at k = 0): " + ", ".join(bad) + ". Run stopped (G48 amendment 1c).", hour_rows, hour_pooled)
    # --- series
    def S_of(mask, scale=None, months=None):
        d = {}
        for p, r in (valid if months is None else months).items():
            F, C, n = region_sums(r, mask)
            if F > 0 and C > 0:
                d[p.to_timestamp()] = np.log(C * (scale(p) if scale else 1.0) / F)
        return pd.Series(d).reindex(MONTHS.to_timestamp())
    S = S_of(mo)
    nvm, nvy = int(S.notna().sum()), int(S.dropna().groupby(S.dropna().index.year).count().ge(10).sum())
    res = {"hour_check": hour_check, "definitions": {"months": [str(MONTHS[0]), str(MONTHS[-1])], "reference_d_pct_per_decade": D_REF, "ocean_lf_lt": 0.1,
                           "tercile_edges_albedo": edges.tolist()}, "valid_months": nvm, "valid_years": nvy, "months_processed": len(M)}
    ratio = float(np.exp(-S.dropna()).mean()) if nvm else None
    res["ratio_mean_exp_minus_S"] = ratio
    # --- regions
    res["regions"] = {}
    for name, mk in reg.items():
        s = S_of(mk); sd = deseason(s)
        res["regions"][name] = {"valid_months": int(s.notna().sum()), "annual": annual_trend(sd), "monthly": monthly_trend(sd),
                                "mean_exp_minus_S": float(np.exp(-s.dropna()).mean()) if s.notna().any() else None}
    sd = deseason(S)
    prim = res["regions"]["ocean_30S-30N"]["annual"]
    # --- amendment item 4: sensitivity, T without valid months that fail the per-month check (not used for the verdict)
    failing = [str(p) for p, r in valid.items() if not hour_ok(r)]
    if failing:
        Tsens = annual_trend(deseason(S_of(mo, None, {p: r for p, r in valid.items() if hour_ok(r)})))
        res["sensitivity_without_failing_valid_months"] = {"excluded_months": failing, "annual": Tsens}
    else:
        res["sensitivity_without_failing_valid_months"] = {"excluded_months": [], "annual": prim,
                                                           "note": "no valid month fails the per-month check, so this T equals the main T"}
    # --- injected drift (verification item 2)
    def inj(p):
        yrs = ((p.to_timestamp() + pd.Timedelta(days=14)) - pd.Timestamp("2012-01-01")).days / 365.25
        return np.exp(-INJ_RATE_PER_YEAR * yrs)
    Ti = annual_trend(deseason(S_of(mo, inj)))
    dT = (Ti["T"] - prim["T"]) if (Ti.get("T") is not None and prim.get("T") is not None) else None
    item2 = {"rate_per_year": INJ_RATE_PER_YEAR, "T_injected": Ti.get("T"), "T_original": prim.get("T"), "change": dT,
             "passed": bool(dT is not None and abs(dT - (-0.67)) <= 0.01)}
    lh = np.zeros((10, 24), int)
    ny_lh = (END_MONTH.year - 2012 + 1) if END_MONTH is not None else 10
    for p, r in valid.items():
        lh[p.year - 2012] += np.array(r["lh_counts"])
    cover_ok = bool((lh[:ny_lh, 8:17] > 0).all())
    item3 = {"ratio_mean_exp_minus_S": ratio, "ratio_in_0.95-1.20": bool(ratio is not None and 0.95 <= ratio <= 1.20),
             "samples_per_month_ocean": {str(p): float(r["cellN"][mo].sum()) for p, r in M.items()},
             "days_per_month": {str(p): r["days"] for p, r in M.items()},
             "samples_per_year_and_local_hour_ocean": {str(2012 + i): lh[i].tolist() for i in range(ny_lh)}, "local_hours_8_16_all_years_nonempty": cover_ok}
    ver["run_stage"] = {"item2_injected_drift": item2, "item3_full_record": item3, "item1_valid_months_and_pooled_hour_check_passed": True}
    (_od() / "verification.json").parent.mkdir(parents=True, exist_ok=True)
    (_od() / "verification.json").write_text(jd(ver)); print(jd(item2), flush=True)
    # --- C1 / C2
    tri = {}
    for p, r in sorted(M.items()):
        for rc, a, l1, bd in r["orbits"]:
            d = tri.setdefault((rc, a, l1), {"first": str(p), "last": str(p), "n_orbits": 0}); d["last"] = str(p); d["n_orbits"] += 1
    order = sorted(tri.items(), key=lambda kv: kv[1]["first"])
    c1 = {"versions": [{"Rad_Cal_File_Version": k[0], "A_prime": k[1], "Level1_Version": k[2], **v} for k, v in order]}
    events, a_fail = [], []
    ref = order[0][0] if order else None          # A' reference: reset at each documented change (Rad_Cal or Level1)
    for (k0, v0), (k1, v1) in zip(order[:-1], order[1:]):
        events.append(v1["first"])
        if k1[0] != k0[0] or k1[2] != k0[2]:
            ref = k1
            continue
        try:
            rel = float(k1[1]) / float(ref[1]) - 1     # cumulative A' change since the last documented change
        except ValueError:
            rel = None
        if rel is not None and abs(rel) > 0.01:
            a_fail.append({"from": list(ref), "to": list(k1), "rel_change": rel})
    events = sorted(set(events))
    c1["events"] = events
    c1["steps"] = [step_est(sd, e) for e in events]
    c1["trend_with_step_terms"] = trend_with_steps(sd, events) if events else None
    c1["A_prime_changes_gt_1pct_without_documented_change"] = a_fail
    c1["local_hours_8_16_all_years_nonempty"] = cover_ok
    c1["passed"] = bool(not a_fail and cover_ok)
    c2 = {"steps": [step_est(sd, e) for e in C2_EVENTS], "trend_with_step_terms": trend_with_steps(sd, list(C2_EVENTS))}
    # --- secondary
    sec = {"item3_albedo_terciles": {k: {"annual": annual_trend(deseason(S_of(m))), "n_cells": int(m.sum())} for k, m in terc.items()}}
    mF, mC = {}, {}
    for p, r in valid.items():
        F, C, n = region_sums(r, mo)
        mF[p.to_timestamp()] = np.log(F / n); mC[p.to_timestamp()] = np.log(C / n)
    sF, sC = deseason(pd.Series(mF).reindex(MONTHS.to_timestamp())), deseason(pd.Series(mC).reindex(MONTHS.to_timestamp()))
    sec["item4_ocean_flux_trends"] = {"scarab_F": annual_trend(sF), "ceres_C_same_samples": annual_trend(sC)}
    so, se_ = pd.Series(syn_oc).reindex(MONTHS.to_timestamp()), pd.Series(eb_oc).reindex(MONTHS.to_timestamp())
    X = np.log(so / se_)
    T5 = annual_trend(deseason(X))
    ebs = deseason(S - X.reindex(S.index))
    Teb = annual_trend(ebs)
    sec["item5_syn_vs_ebaf"] = {"trend_ln_SYN_over_EBAF": T5, "restated": bool(T5.get("T") is not None and abs(T5["T"]) > 0.2),
                                "T_ebaf_equivalent": Teb, "verdict_ebaf_equivalent": verdict(Teb)}
    # --- verdict
    reasons = []
    if nvm < 96 or nvy < 8: reasons.append(f"fewer than 96 valid months or 8 valid years ({nvm}, {nvy})")
    if not item3["ratio_in_0.95-1.20"]: reasons.append("flux ratio outside 0.95-1.20")
    if not c1["passed"]: reasons.append("C1 failed")
    if not item2["passed"]: reasons.append("injected-drift check failed")
    res.update({"C1": c1, "C2": c2, "secondary": sec, "verification_run_stage": ver["run_stage"],
                "primary": prim, "verdict": None if reasons else verdict(prim), "verdict_withheld_because": reasons})
    _od().mkdir(parents=True, exist_ok=True)
    (_od() / "scarab_ceres.json").write_text(jd(res))
    runlog.write(_od(), {"inputs": ["data/extract/scarab_l2b", "data/extract/syn1deg_mhour", str(EBAF.relative_to(ROOT)), "data/raw/era5_invariant/era5_lsm.nc"]})
    t = prim.get("T")
    print(f"T = {t} [{prim.get('lo')}, {prim.get('hi')}] % per decade; verdict: {res['verdict']}; withheld: {reasons}", flush=True)
    return res


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    if stage == "smoke":
        smoke(sys.argv[2] if len(sys.argv) > 2 else None)
    elif stage == "verify":
        verify()
    elif stage == "run":
        run()
    else:
        raise SystemExit("usage: g48_scarab_ceres.py smoke [YYYYMM] | verify | run")


if __name__ == "__main__":
    main()
