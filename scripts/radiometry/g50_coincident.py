"""G50: CERES Terra FM1 and Aqua FM3 against ScaRaB-3 in coincident samples (same UTC date, UTC hour and 1-degree cell),
ocean 30 S-30 N, 2012-2020. Pre-registered in docs/analysis_plan.md ("# G50 (pre-registered 2026-11-16T12:51:32Z").

Inputs: data/extract/scarab_l2b (scripts/acquisition/fetch_scarab.py), data/extract/ssf1deg_hour_terra|aqua (scripts/acquisition/fetch_extract.py
SSF1DEG_HOUR_TERRA|AQUA; src/darkening/ssf1deg_hour.py documents the layout and the hour axis), ERA5 land-sea mask.
Stages: smoke | verify | run   (run refuses unless outputs/g50/verification.json is stored as passed).
  smoke [YYYYMM]  one month (default 201601): counts per day and satellite, valid-month status, day check (k = -2..2), hour-axis
                  check, ratio level. Computes no trend and no step. Writes outputs/g50/smoke.json.
  verify          the registered verification items that need no trend, on 2016-01 (counts, day check, hour-axis
                  check, ratio level) -> outputs/g50/verification.json.
  run             the analysis; first the injected-drift check, then everything registered. Verdict withheld if a gate fails.
Heavy: run it as its own systemd unit with a memory cap. One BLAS thread per process; pool workers are processes.

Reused from scripts/radiometry/g48_scarab_ceres.py (imported, not copied): month_samples (previous-month file + dedup of (pixel_time, lat, lon)),
masks, deseason, annual_trend (min_months = 6 here), monthly_trend, step_est, trend_with_steps, verdict,
the ORBIT_DROP hook (G48-P) and scripts/radiometry/g48p_screen.py:orbit_medians.

Implementation choices not fixed by the registration (written before any ratio trend was seen):
 1. ScaRaB sample: as G48 (finite TOA_SW_Flux, Solar_Zenith_Angle < 80, Box_percent_coverage >= 50, month and UTC date/hour from its own
    pixel_time, cell iy = round(lat + 29.5), ix = round(lon - 0.5)) after the P2 orbit screen (orbit median TOA_LW_Flux over all its cells
    outside 150-350, or NaN, dropped; screening precedes de-duplication, as in G48-P).
 2. CERES value for satellite s: all_toa_sw[date, hour, iy, ix] of the SSF1deg-Hour daily file of the sample's own UTC date; matched when
    finite and > 0. A day file that is absent gives no match for that satellite that day (listed in the results).
 3. Land = land fraction > 0.9, ocean = < 0.1 (G48 masks). The valid-month thresholds are applied to the matches of the series
    concerned: combined = matches of both satellites summed (dates = union); Terra, Aqua = own matches; land, SZA < 40, SZA >= 40
    (ScaRaB Solar_Zenith_Angle, ocean) = own matches. 36 valid months / 7 valid years are required of the primary only.
 4. Day check: for each year and each k != 0, the Pearson correlation of F with C(d + k) (same hour and cell) over the matched samples (C(d) > 0;
    land and ocean; both satellites, and each alone) of that year's valid months (valid = primary combined month valid) for which C(d + k)
    is finite, beside the correlation of F with C(d) on the SAME samples; pooled from per-month sufficient statistics (exact). "Maximal at
    k = 0" means corr(F, C(d)) > corr(F, C(d + k)) on the subset of every k != 0. The run stops if that fails for the combined samples in
    any year. Why per-k subsets and not G48's common subset of all five days: the smoke test on 2016-01 (counts only) found that the same
    hour and cell is observed by one satellite on all five days for no sample at all (n = 0), on k = +-1 for 19 % of matched samples
    and on k = +-2 for 68 %, so a common subset is empty; this is a code choice written before any ratio trend was seen.
 5. Ratio level: mean over valid months of sum F / sum C (combined, raw ocean sums). Gate 0.95-1.20.
 6. Hour-axis check on the 2016-01 granules (per satellite): the finite daytime values (all_toa_sw > 0) of 30 S-30 N; local solar time of
    the hour bin = (p + 0.5 + lon/15) mod 24 must lie in [9, 12] (Terra) or [12, 15] (Aqua) for >= 95 % of them. Also reported (not
    gating): the same with the exact GMT of the centre footprint, and the fractions when the hour axis is shifted by -1, +1 hours.
 7. Annual means need >= 6 valid months; T and the interval from g48.annual_trend(min_months=6). C2 steps at 2015-07 and 2017-10 as G48.
 8. Injected drift: ΣC of every month multiplied by exp(-0.00067 x years from 2012-01-01 to the 15th); T must change by -0.67 +- 0.01.
 10. Production-code steps (clarification item 2 of "### G50 clarification before the run"): the configuration code of each day file comes from the
    source_url in MANIFEST.json (CER_SSF1deg-Hour_<Sat>-MODIS_Edition4A_<code>.<date>). For each satellite the month's code is the one held by
    more than half of the month's days with a file; a change event is the first month whose code differs from the previous month that had a
    majority code. Welch steps (g48.step_est, +-24 months, >= 12 valid months each side) on the deseasonalised combined S at the events of
    either satellite, and on each satellite's own S at its own events; T with one step term per event (g48.trend_with_steps) for combined
    (union of events) and per satellite. Note rule: a combined step whose 95 % interval excludes 0 and |step| > 0.5 % gives the verdict the
    note "a CERES production-code step of this size is present" (combined or per-satellite: any flagged step triggers the note; decided 2026-11-16 before the run, see analysis_plan).
 9. SZA split: T(SZA < 40) - T(SZA >= 40), standard error sqrt(se1^2 + se2^2) (treated as independent), reported only.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import json, re, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g48_scarab_ceres as g
import g48p_screen as g48p
from darkening.config import OUT, ROOT
from darkening import runlog

OD = OUT / "g50"
SATS = ("terra", "aqua")
CER = {s: ROOT / f"data/extract/ssf1deg_hour_{s}" for s in SATS}
NY, NX, NCELL, KS = g.NY, g.NX, g.NCELL, g.KS
MONTHS = pd.period_range("2012-01", "2020-12", freq="M")
MIN_DATES, MIN_MATCHES, MIN_ANNUAL_MONTHS = 5, 1000, 6
MIN_VALID_MONTHS, MIN_VALID_YEARS = 36, 7
RATIO_LO, RATIO_HI = 0.95, 1.20
LST_WINDOW = {"terra": (9.0, 12.0), "aqua": (12.0, 15.0)}
D_REF = g.D_REF
INJ_RATE_PER_YEAR = g.INJ_RATE_PER_YEAR
VER_MONTHS = ("2016-01",)         # the registered verification month (hour-axis check is registered for 2016-01 only)
SETS = ("ocean", "land", "ocean_sza_lt40", "ocean_sza_ge40")
PAD = 2                                     # days of CERES read before and after a month (day check, k = -2..2)


jd = g.jd


def ceres_path(sat, d):
    return CER[sat] / f"{d.year:04d}" / f"ssf1deg_hour_{sat}_{d.year:04d}{d.month:02d}{d.day:02d}.nc"


def ceres_block(sat, p):
    """all_toa_sw for the days of month p plus PAD days either side: (n_days + 2 PAD, 24, 60, 60) float32 (NaN when absent), the
    start date, and the list of the month's own days with no file."""
    d0 = p.to_timestamp() - pd.Timedelta(days=PAD)
    d1 = (p + 1).to_timestamp() + pd.Timedelta(days=PAD - 1)
    days = pd.date_range(d0, d1)
    arr = np.full((len(days), 24, NY, NX), np.nan, np.float32)
    absent = []
    for i, d in enumerate(days):
        f = ceres_path(sat, d)
        if f.exists():
            with xr.open_dataset(f) as ds:
                assert ds["all_toa_sw"].shape == (1, 24, NY, NX) and np.allclose(ds.lat.values, g.LAT) and np.allclose(ds.lon.values, g.LON)
                arr[i] = ds["all_toa_sw"].values[0]
        elif p.start_time <= d <= p.end_time:
            absent.append(str(d.date()))
    return arr, days[0], absent


# ------------------------------------------------------------------------------------------------ orbit screen (P2)
def orbit_drop_set(files, cache=None):
    """Set of (day-file stem, orbit_index) whose median TOA_LW_Flux over all cells is outside 150-350 W m-2 (NaN counted as outside)."""
    if cache is not None and Path(cache).exists():
        df = pd.read_csv(cache)
        have = set(df["stem"])
        files = [f for f in files if f.stem not in have]
    else:
        df = pd.DataFrame(columns=["stem", "orbit_index", "median_lw", "n_cells", "n_finite"])
    if files:
        with ProcessPoolExecutor(8) as ex:
            rows = [r for part in ex.map(g48p.orbit_medians, files, chunksize=20) for r in part]
        new = pd.DataFrame(rows, columns=df.columns)
        df = new if df.empty else pd.concat([df, new], ignore_index=True)
        if cache is not None:
            Path(cache).parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(cache, index=False)
    med = df["median_lw"]
    bad = df[(med < 150) | (med > 350) | med.isna()]
    return set(zip(bad["stem"], bad["orbit_index"].astype(int))), df


def screen_files_for(months):
    fs = []
    for p in months:
        a, b = g.day_files(p)
        fs += a + b
    return sorted(set(fs))


# ------------------------------------------------------------------------------------------------ one month
def process(p, masks_, drop=None):
    """Match the ScaRaB samples of month p with each satellite. Returns None if there are no ScaRaB data in the month."""
    g.ORBIT_DROP = drop
    try:
        ms = g.month_samples(p)
    finally:
        g.ORBIT_DROP = None
    if ms is None:
        return None
    s, _orb, n_dup = ms
    ok = np.isfinite(s["F"]) & (s["sza"] < 80) & (s["cov"] >= 50)
    s = {k: v[ok] for k, v in s.items()}
    if not ok.any():
        return None
    iy, ix = np.rint(s["lat"] + 29.5).astype(int), np.rint(s["lon"] - 0.5).astype(int)
    assert iy.min() >= 0 and iy.max() < NY and ix.min() >= 0 and ix.max() < NX
    cell = iy * NX + ix
    day = s["t"].astype("datetime64[D]")
    hour = ((s["t"] - day) // np.timedelta64(1, "h")).astype(int)
    isoc, isld = masks_["ocean_30S-30N"][cell], masks_["land_30S-30N"][cell]
    out = {"month": str(p), "n_scarab_filtered": int(ok.sum()), "n_duplicates_removed": int(n_dup),
           "n_scarab_ocean": int(isoc.sum()), "sat": {}}
    for sat in SATS:
        arr, d0, absent = ceres_block(sat, p)
        di = ((day - np.datetime64(d0.date(), "D")) // np.timedelta64(1, "D")).astype(int)
        assert di.min() >= PAD and di.max() < arr.shape[0] - PAD
        Ck = np.stack([arr[di + k, hour, iy, ix] for k in KS]).astype(np.float64)
        C = Ck[KS.index(0)]
        m = np.isfinite(C) & (C > 0)
        F = s["F"]
        sets = {"ocean": m & isoc, "land": m & isld, "ocean_sza_lt40": m & isoc & (s["sza"] < 40), "ocean_sza_ge40": m & isoc & (s["sza"] >= 40)}
        rec = {"days_without_file": absent, "n_matched_all": int(m.sum()), "hc_stats": {str(k): hc_pair(F[m & np.isfinite(Ck[j])], C[m & np.isfinite(Ck[j])], Ck[j][m & np.isfinite(Ck[j])]) for j, k in enumerate(KS)}, "sets": {}}
        for name, mk in sets.items():
            dts = np.unique(day[mk])
            rec["sets"][name] = {"n": int(mk.sum()), "sF": float(F[mk].sum()), "sC": float(C[mk].sum()),
                                 "dates": {str(d): int((day[mk] == d).sum()) for d in dts}}
        out["sat"][sat] = rec
        del arr
    return out


# ------------------------------------------------------------------------------------------------ month-level quantities
def combine(r, sats, name):
    """(n, sF, sC, number of distinct dates) of set `name` over the satellites `sats` of a month record."""
    n = sF = sC = 0.0
    dates = set()
    for sat in sats:
        x = r["sat"][sat]["sets"][name]
        n += x["n"]; sF += x["sF"]; sC += x["sC"]; dates |= set(x["dates"])
    return n, sF, sC, len(dates)


def month_valid(r, sats, name):
    n, sF, sC, nd = combine(r, sats, name)
    return bool(nd >= MIN_DATES and n >= MIN_MATCHES and sF > 0 and sC > 0)


def series(M, sats, name, scale=None):
    """S = ln(sum C / sum F) over the valid months, indexed by month Timestamps (all 108 slots, NaN when not valid)."""
    d = {}
    for p, r in M.items():
        if month_valid(r, sats, name):
            n, sF, sC, nd = combine(r, sats, name)
            d[p.to_timestamp()] = np.log(sC * (scale(p) if scale else 1.0) / sF)
    return pd.Series(d, dtype=float).reindex(MONTHS.to_timestamp())


def level_series(M, sats, name, which):
    d = {}
    for p, r in M.items():
        if month_valid(r, sats, name):
            n, sF, sC, nd = combine(r, sats, name)
            d[p.to_timestamp()] = np.log((sF if which == "F" else sC) / n)
    return pd.Series(d, dtype=float).reindex(MONTHS.to_timestamp())


def trend(s):
    return g.annual_trend(g.deseason(s), MIN_ANNUAL_MONTHS)


def hc_pair(F, C0, Ck):
    """Sufficient statistics of one month, one k: F, C(d), C(d + k) on the samples where all are finite."""
    F, C0, Ck = (np.asarray(x, np.float64) for x in (F, C0, Ck))
    return {"n": int(F.size), "sF": float(F.sum()), "sFF": float((F * F).sum()), "s0": float(C0.sum()), "s00": float((C0 * C0).sum()),
            "sF0": float((F * C0).sum()), "sk": float(Ck.sum()), "skk": float((Ck * Ck).sum()), "sFk": float((F * Ck).sum())}


def _corr(n, sx, sxx, sy, syy, sxy):
    d = (n * sxx - sx ** 2) * (n * syy - sy ** 2)
    return float((n * sxy - sx * sy) / np.sqrt(d)) if n > 2 and d > 0 else None


def day_check_pooled(recs, sats):
    """Per k: the pooled correlation of F with C(d + k) and with C(d) on the same samples, from the sufficient statistics (exact).
    passed = for every k != 0, corr(F, C(d)) > corr(F, C(d + k)) on that k's subset (and every correlation defined)."""
    out, ok = {}, True
    for k in KS:
        st = [r["sat"][sat]["hc_stats"][str(k)] for r in recs for sat in sats]
        n = sum(x["n"] for x in st)
        t = {key: sum(x[key] for x in st) for key in ("sF", "sFF", "s0", "s00", "sF0", "sk", "skk", "sFk")}
        ck = _corr(n, t["sF"], t["sFF"], t["sk"], t["skk"], t["sFk"])
        c0 = _corr(n, t["sF"], t["sFF"], t["s0"], t["s00"], t["sF0"])
        out[str(k)] = {"n": int(n), "corr_k": ck, "corr_k0_same_samples": c0}
        if k != 0:
            ok = ok and ck is not None and c0 is not None and c0 > ck
    return {"by_k": out, "passed": bool(ok)}


# ------------------------------------------------------------------------------------------------ hour-axis check
def config_events(sat):
    """Configuration code per day (from MANIFEST source_url), per-month majority code and the change events (first month of a new majority code)."""
    man = json.loads((CER[sat] / "MANIFEST.json").read_text())
    code = {}
    for name, rec in man.items():
        m = re.search(r"_(\d{6})\.(\d{8})$", rec["source_url"])
        d = pd.Timestamp(m.group(2))
        if "2012-01-01" <= str(d.date()) <= "2020-12-31":
            code[d] = m.group(1)
    sr = pd.Series(code).sort_index()
    per_month, events, prev = {}, [], None
    for p, grp in sr.groupby(sr.index.to_period("M")):
        vc = grp.value_counts()
        if vc.iloc[0] > len(grp) / 2:
            per_month[str(p)] = {"code": vc.index[0], "days": int(len(grp)), "days_with_code": int(vc.iloc[0]), "counts": {k: int(v) for k, v in vc.items()}}
            if prev is not None and vc.index[0] != prev:
                events.append(str(p))
            prev = vc.index[0]
        else:
            per_month[str(p)] = {"code": None, "days": int(len(grp)), "counts": {k: int(v) for k, v in vc.items()}}
    return {"events": events, "per_month": per_month, "n_days": int(len(sr)), "codes_by_year": {str(y): sorted(set(g_)) for y, g_ in sr.groupby(sr.index.year)}}


def hour_axis_check(sat, month="2016-01"):
    """Registered check 4 on the granules of `month` (see header item 6)."""
    p = pd.Period(month, "M")
    lon = g.LON[None, :] * np.ones((NY, 1))
    tot = np.zeros(3); inw = np.zeros(3); n_exact = 0; in_exact = 0.0
    lo, hi = LST_WINDOW[sat]
    per_hour = np.zeros(24, int)
    for d in pd.date_range(p.start_time, p.end_time):
        f = ceres_path(sat, d)
        if not f.exists():
            continue
        with xr.open_dataset(f) as ds:
            sw = ds["all_toa_sw"].values[0]; gm = ds["gmt_cent_footprint"].values[0]
        for h in range(24):
            day = np.isfinite(sw[h]) & (sw[h] > 0)
            per_hour[h] += int(day.sum())
            for j, sh in enumerate((0, -1, 1)):               # axis shifted by 0, -1, +1 h: the hour the flux would belong to
                lst = ((h + sh + 0.5) + lon[day] / 15.0) % 24
                tot[j] += lst.size; inw[j] += ((lst >= lo) & (lst <= hi)).sum()
            lste = (gm[h][day] + lon[day] / 15.0) % 24
            lste = lste[np.isfinite(lste)]
            n_exact += lste.size; in_exact += ((lste >= lo) & (lste <= hi)).sum()
    if tot[0] == 0:
        return {"sat": sat, "month": month, "status": "no granules"}
    fr = (inw / tot).tolist()
    return {"sat": sat, "month": month, "window_local_solar_h": [lo, hi], "n_daytime_values": int(tot[0]),
            "frac_in_window_hour_midpoint": fr[0], "frac_in_window_axis_shifted_minus1h": fr[1], "frac_in_window_axis_shifted_plus1h": fr[2],
            "frac_in_window_exact_gmt_of_centre_footprint": float(in_exact / n_exact) if n_exact else None,
            "daytime_values_per_utc_hour": per_hour.tolist(), "passed": bool(fr[0] >= 0.95)}


# ------------------------------------------------------------------------------------------------ smoke / verify
def month_report(p, masks_, drop, hour_axis=True):
    r = process(p, masks_, drop)
    if r is None:
        return None
    rep = {"month": str(p), "n_scarab_filtered": r["n_scarab_filtered"], "n_scarab_ocean": r["n_scarab_ocean"], "n_duplicates_removed": r["n_duplicates_removed"]}
    for sat in SATS:
        x = r["sat"][sat]
        rep[sat] = {"days_without_file": x["days_without_file"], "n_matched_all": x["n_matched_all"],
                    "ocean": {"n": x["sets"]["ocean"]["n"], "n_dates": len(x["sets"]["ocean"]["dates"]),
                              "matches_per_date": x["sets"]["ocean"]["dates"]},
                    "land_n": x["sets"]["land"]["n"], "n_day_check_samples_by_k": {k: v["n"] for k, v in x["hc_stats"].items()},
                    "ratio_F_over_C_ocean": (x["sets"]["ocean"]["sF"] / x["sets"]["ocean"]["sC"]) if x["sets"]["ocean"]["sC"] > 0 else None,
                    "day_check": day_check_pooled([r], [sat])}
    n, sF, sC, nd = combine(r, SATS, "ocean")
    rep["combined_ocean"] = {"n": n, "n_dates": nd, "valid_month": month_valid(r, SATS, "ocean"), "ratio_F_over_C": sF / sC if sC > 0 else None,
                             "ratio_in_0.95-1.20": bool(sC > 0 and RATIO_LO <= sF / sC <= RATIO_HI), "day_check": day_check_pooled([r], SATS)}
    if hour_axis:
        rep["hour_axis_check"] = {sat: hour_axis_check(sat, str(p)) for sat in SATS}
    return rep


def smoke(arg):
    OD.mkdir(parents=True, exist_ok=True)
    p = pd.Period(f"{(arg or '201601')[:4]}-{(arg or '201601')[4:6]}", "M")
    masks_, _, _ = g.masks()
    drop, df = orbit_drop_set(screen_files_for([p]))
    rep = month_report(p, masks_, drop)
    rep["p2_screen"] = {"orbits_in_files_read": int(len(df)), "orbits_dropped": len(drop)}
    rep["note"] = "smoke: counts, day check, hour-axis check, ratio level; no trend or step computed"
    (OD / "smoke.json").write_text(jd(rep)); print(jd(rep))


def verify():
    OD.mkdir(parents=True, exist_ok=True)
    masks_, _, _ = g.masks()
    drop, _ = orbit_drop_set(screen_files_for([pd.Period(m, "M") for m in VER_MONTHS]))
    v = {"months": {}, "missing": []}
    for ms in VER_MONTHS:
        rep = month_report(pd.Period(ms, "M"), masks_, drop)
        if rep is None or any(h.get("status") == "no granules" for h in rep["hour_axis_check"].values()):
            v["missing"].append(ms); continue
        c = rep["combined_ocean"]
        rep["passed"] = bool(c["day_check"]["passed"] and c["ratio_in_0.95-1.20"] and all(h["passed"] for h in rep["hour_axis_check"].values()))
        v["months"][ms] = rep
    v["passed"] = bool(not v["missing"] and all(m["passed"] for m in v["months"].values()))
    (OD / "verification.json").write_text(jd(v)); print(jd(v), flush=True)
    print("VERIFY PASSED" if v["passed"] else "VERIFY FAILED", flush=True)


# ------------------------------------------------------------------------------------------------ run
def stop_run(msg, extra=None):
    rec = {"stage": "run", "exit_code": 1, "stopped_by": msg, "extra": extra, "note": "no trend, step, T or verdict was computed"}
    OD.mkdir(parents=True, exist_ok=True)
    (OD / "run_stopped.json").write_text(jd(rec))
    raise SystemExit(msg)


def run():
    vf = OD / "verification.json"
    if not (vf.exists() and json.loads(vf.read_text()).get("passed")):
        raise SystemExit("verification not stored as passed: run the verify stage first")
    ver = json.loads(vf.read_text())
    masks_, _, _ = g.masks()
    drop, df = orbit_drop_set(screen_files_for(MONTHS), OD / "orbit_median_lw.csv")
    ref = OUT / "g48p" / "orbit_median_lw.csv"
    cross = None
    if ref.exists():
        a = df.set_index(["stem", "orbit_index"])["median_lw"]; b = pd.read_csv(ref).set_index(["stem", "orbit_index"])["median_lw"]
        com = a.index.intersection(b.index)
        cross = {"orbits_compared": int(len(com)), "max_abs_diff": float(np.nanmax(np.abs(a[com].values - b[com].values))) if len(com) else None,
                 "nan_pattern_equal": bool((a[com].isna().values == b[com].isna().values).all())}
    print("P2 orbits dropped:", len(drop), "cross-check against G48-P medians:", cross, flush=True)
    M, absent = {}, {}
    for p in MONTHS:
        r = process(p, masks_, drop)
        if r is None:
            continue
        M[p] = r
        absent[str(p)] = {s: r["sat"][s]["days_without_file"] for s in SATS if r["sat"][s]["days_without_file"]}
        n, sF, sC, nd = combine(r, SATS, "ocean")
        print(p, "scarab", r["n_scarab_filtered"], "ocean matches", {s: r["sat"][s]["sets"]["ocean"]["n"] for s in SATS}, "dates", nd,
              "valid", month_valid(r, SATS, "ocean"), flush=True)
    valid = {p: r for p, r in M.items() if month_valid(r, SATS, "ocean")}
    # --- check 1: day check, pooled per year of valid months (combined); per satellite reported
    dc = {"by_year": {}, "all_valid_months": None}
    for yr in range(2012, 2021):
        rr = [r for p, r in valid.items() if p.year == yr]
        if rr:
            dc["by_year"][str(yr)] = {"n_valid_months": len(rr), "combined": day_check_pooled(rr, SATS), **{s: day_check_pooled(rr, [s]) for s in SATS}}
    bad = [y for y, h in dc["by_year"].items() if not h["combined"]["passed"]]
    dc["all_valid_months"] = {"combined": day_check_pooled(list(valid.values()), SATS), **{s: day_check_pooled(list(valid.values()), [s]) for s in SATS}}
    if bad:
        stop_run("day check failed (combined correlation not maximal at k = 0) in year(s) " + ", ".join(bad), dc)
    # --- series and gates
    S = series(M, SATS, "ocean")
    nvm = int(S.notna().sum()); nvy = int(S.dropna().groupby(S.dropna().index.year).count().ge(MIN_ANNUAL_MONTHS).sum())
    ratio = float(np.exp(-S.dropna()).mean()) if nvm else None
    ha = {s: hour_axis_check(s) for s in SATS}
    res = {"definitions": {"months": [str(MONTHS[0]), str(MONTHS[-1])], "reference_d_pct_per_decade": D_REF, "min_dates": MIN_DATES, "min_matches": MIN_MATCHES,
                           "min_months_per_year": MIN_ANNUAL_MONTHS, "p2_orbits_dropped": len(drop), "p2_cross_check_vs_g48p": cross},
           "valid_months": nvm, "valid_years": nvy, "months_processed": len(M), "ratio_mean_exp_minus_S": ratio, "day_check": dc, "hour_axis_check": ha,
           "days_without_ceres_file": absent}
    # --- primary and secondary
    prim = trend(S)
    res["primary"] = {"annual": prim, "monthly": g.monthly_trend(g.deseason(S)), "verdict_rule": g.verdict(prim)}
    res["secondary"] = {}
    for key, sats, name in (("terra", ("terra",), "ocean"), ("aqua", ("aqua",), "ocean"), ("land_combined", SATS, "land"),
                            ("ocean_sza_lt40", SATS, "ocean_sza_lt40"), ("ocean_sza_ge40", SATS, "ocean_sza_ge40")):
        s_ = series(M, sats, name)
        res["secondary"][key] = {"valid_months": int(s_.notna().sum()), "annual": trend(s_), "monthly": g.monthly_trend(g.deseason(s_))}
    a, b = res["secondary"]["ocean_sza_lt40"]["annual"], res["secondary"]["ocean_sza_ge40"]["annual"]
    if a.get("T") is not None and b.get("T") is not None:
        res["secondary"]["sza_difference_T_lt40_minus_ge40"] = {"diff": a["T"] - b["T"], "se": float(np.hypot(a["se"], b["se"])), "note": "independence assumed"}
    res["secondary"]["scarab_F_alone_matched"] = trend(level_series(M, SATS, "ocean", "F"))
    res["secondary"]["ceres_C_alone_matched"] = trend(level_series(M, SATS, "ocean", "C"))
    sd = g.deseason(S)
    res["C2"] = {"steps": [g.step_est(sd, e) for e in g.C2_EVENTS], "trend_with_step_terms": g.trend_with_steps(sd, list(g.C2_EVENTS))}
    # --- production-code steps (clarification item 2)
    cfg = {sat: config_events(sat) for sat in SATS}
    ev_all = sorted(set(e for sat in SATS for e in cfg[sat]["events"]))
    def flag(st):
        return bool(st.get("step_pct") is not None and abs(st["step_pct"]) > st["ci95_pct"] and abs(st["step_pct"]) > 0.5)
    comb = [dict(g.step_est(sd, e), excludes_0_and_gt_0p5=None) for e in ev_all]
    for st in comb:
        st["excludes_0_and_gt_0p5"] = flag(st)
    persat = {}
    for sat in SATS:
        sds = g.deseason(series(M, (sat,), "ocean"))
        sts = [g.step_est(sds, e) for e in cfg[sat]["events"]]
        for st in sts:
            st["excludes_0_and_gt_0p5"] = flag(st)
        persat[sat] = {"events": cfg[sat]["events"], "steps": sts, "trend_with_step_terms": g.trend_with_steps(sds, cfg[sat]["events"]) if cfg[sat]["events"] else None}
    res["production_code_steps"] = {"events_union": ev_all, "combined_steps": comb, "combined_trend_with_step_terms": g.trend_with_steps(sd, ev_all) if ev_all else None,
                                    "per_satellite": persat, "config": cfg,
                                    "note_triggered": bool(any(st["excludes_0_and_gt_0p5"] for st in comb) or any(st["excludes_0_and_gt_0p5"] for s in persat.values() for st in s["steps"]))}
    # --- injected drift
    def inj(p):
        yrs = ((p.to_timestamp() + pd.Timedelta(days=14)) - pd.Timestamp("2012-01-01")).days / 365.25
        return np.exp(-INJ_RATE_PER_YEAR * yrs)
    Ti = trend(series(M, SATS, "ocean", inj))
    dT = (Ti["T"] - prim["T"]) if (Ti.get("T") is not None and prim.get("T") is not None) else None
    item = {"rate_per_year": INJ_RATE_PER_YEAR, "T_injected": Ti.get("T"), "T_original": prim.get("T"), "change": dT,
            "passed": bool(dT is not None and abs(dT - (-0.67)) <= 0.01)}
    # --- gates and verdict
    reasons = []
    if nvm < MIN_VALID_MONTHS or nvy < MIN_VALID_YEARS: reasons.append(f"fewer than {MIN_VALID_MONTHS} valid months or {MIN_VALID_YEARS} valid years ({nvm}, {nvy})")
    if ratio is None or not (RATIO_LO <= ratio <= RATIO_HI): reasons.append("flux ratio outside 0.95-1.20")
    if not all(h.get("passed") for h in ha.values()): reasons.append("hour-axis check failed")
    if not item["passed"]: reasons.append("injected-drift check failed")
    res["injected_drift"] = item
    res["verification_stage"] = ver
    res["verdict"] = None if reasons else g.verdict(prim)
    res["verdict_note"] = "a CERES production-code step of this size is present" if res["production_code_steps"]["note_triggered"] else None
    res["verdict_withheld_because"] = reasons
    OD.mkdir(parents=True, exist_ok=True)
    (OD / "coincident.json").write_text(jd(res))
    runlog.write(OD, {"inputs": ["data/extract/scarab_l2b", "data/extract/ssf1deg_hour_terra", "data/extract/ssf1deg_hour_aqua", "data/raw/era5_invariant/era5_lsm.nc"]})
    print(f"T = {prim.get('T')} [{prim.get('lo')}, {prim.get('hi')}] % per decade; verdict: {res['verdict']}; withheld: {reasons}", flush=True)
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
        raise SystemExit("usage: g50_coincident.py smoke [YYYYMM] | verify | run")


if __name__ == "__main__":
    main()
