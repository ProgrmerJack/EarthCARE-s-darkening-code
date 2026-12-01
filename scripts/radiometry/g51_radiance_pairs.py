"""G51: instrument or flux conversion? CERES against ScaRaB-3 at radiance level, geometry-matched footprint pairs, ocean and land
30 S-30 N, 2012-2020. Pre-registered in docs/analysis_plan.md ("# G51 (pre-registered 2026-11-16T21:04:28Z").

Inputs: data/extract/scarab_l2fp (scripts/acquisition/fetch_scarab_l2fp.py), data/extract/g51_ceres_fp/<sat> (scripts/acquisition/fetch_g51_ceres_fp.py),
data/extract/scarab_l2b (only for the G48-P P2 orbit screen), days = the 1st, 8th, 15th and 22nd of every month 2012-2020 (G51 correction).
Stages: smoke | verify | run     (run refuses unless outputs/g51/verification.json is stored as passed)
  smoke [YYYYMM]   one month (default 201601): pairs per day/satellite/class, geometry check for both RAA conventions (and both ScaRaB
                   position sets), ratio level, per-pixel time check, CERES-ScaRaB time offsets. Computes NO trend. Writes
                   outputs/g51/smoke_<YYYYMM>.json (and, for 201601, outputs/g51/convention.json = the RAA convention that maximises the
                   ocean correlation, fixed from then on).
  verify           registered verification items on 2016-01 (counts, geometry gate, ratio gate, time check) -> outputs/g51/verification.json.
  run              the analysis (first the injected-drift check). NOT to be started before verify has passed and the code was reviewed.

Implementation choices not fixed by the registration (written before any trend was computed):
 1. ScaRaB footprint position for the 15 km test: TOA coordinates (as written in the registration); the SSF product has only the surface
    coordinate. The smoke reports counts and the geometry-check correlation for both position sets; POS below is the one used.
 2. Valid footprints: ScaRaB QF_RD_SW == 0 (bit 13 land/sea contamination and bit 12 surface type are set on ~25 % of the pixels), finite
    unfiltered SW radiance and SANN_TOA_SW_Flux_(1), SZA < 70, VZA < 60. CERES: finite SW radiance > 0, SW TOA flux finite, insolation > 0,
    SZA < 70, VZA < 60 (the radiance-and-mode flags are reported in the smoke, not used). The same pairs serve S_rad and S_flux.
 3. RAA: folded to [0, 180] (the geometry is mirror symmetric); convention "same" compares CERES RAA with ScaRaB RAA, convention "flip"
    compares it with 180 - RAA_ScaRaB.
 4. Reflectance r = pi L / (S0 cos(SZA) f), S0 = 1361, f = (d0/d)^2 = 1 / (1 - 0.01672 cos(2 pi (doy - 4) / 365.25))^2 (the same f
    for both instruments of a pair, so it cancels in the ratios). Albedo for S_flux: CERES SW TOA flux / TOA insolation (SSF), ScaRaB
    SANN_TOA_SW_Flux_(1) / (S0 cos(SZA) f) (its own insolation is not in the Level-2 file).
 5. Annual pooling (correction item 3): valid year = >= 500 ocean pairs over >= 4 calendar months (land: >= 200 pairs over >= 4 months; second correction); combined = both satellites' sums.
    Injected drift is applied per day to the CERES sums (exp(-0.00067 x years since 2012-01-01)) and must change T by -0.67 +- 0.01.
 6. P2 orbit screen: orbits whose median L2B TOA_LW_Flux (all cells) is outside 150-350 or NaN are dropped, identified by the orbit
    start stamp of the file name, which is identical in the L2 and the L2B product; days without an L2B file use the median of
    the SANN LW flux of all pixels of the L2 orbit with the same thresholds (listed).
Heavy: process pool over days; one BLAS thread; run as a systemd unit with a memory cap.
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
from scipy.spatial import cKDTree

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g48_scarab_ceres as g
from darkening.config import OUT, ROOT
from darkening import runlog

OD = OUT / "g51"
SCA = ROOT / "data/extract/scarab_l2fp"
SCAB = ROOT / "data/extract/scarab_l2b"
CER = ROOT / "data/extract/g51_ceres_fp"
SATS = ("aqua", "terra")
S0 = 1361.0
R_EARTH = 6371.0
MAX_KM, MAX_DT, MAX_DVZA, MAX_DSZA, MAX_DRAA = 15.0, 900.0, 5.0, 3.0, 10.0
POS = "toa"
CONVENTION = "same"                 # G51 correction item 1
DEF_TEST_DEG = 1.0
MONTHS = pd.period_range("2012-01", "2020-12", freq="M")
MIN_VALID_YEARS = 7
MIN_YEAR_PAIRS_OCEAN, MIN_YEAR_PAIRS_LAND, MIN_YEAR_MONTHS = 500, 200, 4      # G51 second correction item 2 (was 1000 / 300 / 6)
GEOM_CORR_MIN, RATIO_LO, RATIO_HI = 0.9, 0.90, 1.15
INJ_RATE_PER_YEAR = 0.0067 / 10.0
OCEAN_GEO = 17
CLASSES = ("ocean", "land")
QUANT = ("rC", "rS", "aC", "aS", "fC", "fS")       # sums per month: CERES / ScaRaB reflectance, albedo, filtered-radiance reflectance
jd = g.jd


def dates_all():
    return [f"{y}{m:02d}{d:02d}" for y in range(2012, 2021) for m in range(1, 13) for d in (1, 8, 15, 22)]


def dist_factor(date):
    doy = pd.Timestamp(f"{date[:4]}-{date[4:6]}-{date[6:]}").dayofyear
    return 1.0 / (1.0 - 0.01672 * np.cos(2 * np.pi * (doy - 4) / 365.25)) ** 2


def unit(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1)


def fold(a):
    a = np.mod(a, 360.0)
    return np.minimum(a, 360.0 - a)


# ------------------------------------------------------------------------------------------------ P2 orbit screen
def stamp_of(name):
    return re.search(r"(\d{4}-\d\d-\d\dT\d\d-\d\d-\d\d)", name).group(1)


def p2_dropped(date):
    """Set of orbit start stamps (of the L2 file names) of this ScaRaB day that the P2 rule drops; and the source used."""
    f = SCAB / date[:4] / f"scarab_{date}.nc"
    out = set()
    if f.exists():
        with xr.open_dataset(f) as d:
            if "cell" not in d.dims:
                return out, "l2b"
            oi, lw, src = d["orbit_index"].values, d["TOA_LW_Flux"].values.astype(np.float64), d["source_file"].values
            for i in np.unique(oi):
                x = lw[oi == i]; x = x[np.isfinite(x)]
                med = float(np.median(x)) if x.size else np.nan
                if not (150 <= med <= 350):
                    out.add(stamp_of(str(src[i])))
        return out, "l2b"
    sf = SCA / date[:4] / f"scarab_l2fp_{date}.nc"
    with xr.open_dataset(sf) as s:
        for fn, med in zip(s["source_file"].values, s["lw_median_all"].values):
            if not (150 <= med <= 350):
                out.add(stamp_of(str(fn)))
    return out, "l2_fallback"


# ------------------------------------------------------------------------------------------------ pairing
def load_scarab(date):
    f = SCA / date[:4] / f"scarab_l2fp_{date}.nc"
    if not f.exists():
        return None
    with xr.open_dataset(f) as s:
        d = {v: s[v].values for v in s.data_vars if "fp" in s[v].dims}
        d["_orbit_stamps"] = [stamp_of(str(x)) for x in s["source_file"].values]
    drop, src = p2_dropped(date)
    d["_p2_src"] = src
    bad_orbits = [i for i, st in enumerate(d["_orbit_stamps"]) if st in drop]
    d["_n_orbits"] = len(d["_orbit_stamps"]); d["_n_orbits_dropped"] = len(bad_orbits)
    # QF_RD_SW bits 13 (land/sea contamination) and 12 (surface type) are set on 98 % of land pixels and < 1 % of Geotype-17 pixels in
    # 2016-01-01 (G51 second correction item 1): they are ignored for land footprints, all bits must be 0 for ocean footprints.
    qf_ok = np.where(d["geotype"] == OCEAN_GEO, d["qf_sw"] == 0, (d["qf_sw"] & ~0x3000) == 0)
    ok = (qf_ok & np.isfinite(d["rad_sw"]) & np.isfinite(d["sann_flux1"]) & (d["sza"] < 70) & (d["vza"] < 60)
          & ~np.isin(d["orbit_index"], bad_orbits) & (d["rad_sw"] > 0))
    d["_ok"] = ok
    return d


def load_ceres(sat, date):
    f = CER / sat / f"{date}.nc"
    if not f.exists():
        return None
    with xr.open_dataset(f) as c:
        if "fp" not in c.dims:
            return {"_n": 0}
        d = {v: c[v].values for v in c.data_vars if c[v].dims == ("fp",)}
        idx, pct = c["surf_idx"].values.astype(np.int32), c["surf_pct"].values.astype(np.int32)
    # water/land coverage recomputed from the stored surface-type slots: unused slots hold the fill 32767 (index and percent), which the
    # extractor summed into land_pct (defect found 2026-11-17, G51 second correction item 1); valid slot = index 1-20, percent 0-100.
    vs = (idx >= 1) & (idx <= 20) & (pct >= 0) & (pct <= 100)
    d["water_pct"] = np.where(vs & (idx == 17), pct, 0).sum(1)
    d["land_pct"] = np.where(vs & (idx != 17), pct, 0).sum(1)
    ok = (np.isfinite(d["sw_rad"]) & (d["sw_rad"] > 0) & np.isfinite(d["sw_flux"]) & (d["insol"] > 0) & (d["sza"] < 70) & (d["vza"] < 60)
          & np.isfinite(d["sza"]) & np.isfinite(d["vza"]) & np.isfinite(d["raa"]))
    d["_ok"] = ok; d["_n"] = int(ok.sum())
    return d


def pair_day(sc, ce, date, conv="same", pos="toa", k=32):
    """One pair per ScaRaB footprint: the nearest qualifying CERES footprint. Returns dict of equal-length arrays or None."""
    if sc is None or ce is None or ce.get("_n", 0) == 0:
        return None
    si = np.nonzero(sc["_ok"])[0]; ci = np.nonzero(ce["_ok"])[0]
    if si.size == 0 or ci.size == 0:
        return None
    la, lo = (sc["lat_toa"], sc["lon_toa"]) if pos == "toa" else (sc["lat_sfc"], sc["lon_sfc"])
    fin = np.isfinite(la[si]) & np.isfinite(lo[si])
    si = si[fin]
    tree = cKDTree(unit(ce["lat"][ci], ce["lon"][ci]))
    chord = 2 * np.sin(MAX_KM / R_EARTH / 2)
    dist, nb = tree.query(unit(la[si], lo[si]), k=min(k, ci.size), distance_upper_bound=chord)
    if dist.ndim == 1:
        dist, nb = dist[:, None], nb[:, None]
    valid = np.isfinite(dist)
    nb = np.where(valid, nb, 0)
    cj = ci[nb]                                                   # (n, k) CERES indices
    sraa = fold(sc["raa"][si])[:, None]
    craa = fold(ce["raa"][cj])
    draa = np.abs(craa - sraa) if conv == "same" else np.abs(craa - (180.0 - sraa))
    geo = sc["geotype"][si][:, None]
    ocean = (geo == OCEAN_GEO) & (ce["water_pct"][cj] >= 99)
    land = (geo != OCEAN_GEO) & (ce["water_pct"][cj] == 0) & (ce["land_pct"][cj] >= 99)
    ok = (valid & (np.abs(ce["time"][cj] - sc["t_pix"][si][:, None]) <= MAX_DT) & (np.abs(ce["vza"][cj] - sc["vza"][si][:, None]) <= MAX_DVZA)
          & (np.abs(ce["sza"][cj] - sc["sza"][si][:, None]) <= MAX_DSZA) & (draa <= MAX_DRAA) & (ocean | land))
    dd = np.where(ok, dist, np.inf)
    j = np.argmin(dd, axis=1)
    has = np.isfinite(dd[np.arange(si.size), j])
    if not has.any():
        return None
    r = np.nonzero(has)[0]
    a, b = si[r], cj[r, j[r]]                                      # ScaRaB index, CERES index of each pair
    f = dist_factor(date)
    cs_s, cs_c = np.cos(np.radians(sc["sza"][a])), np.cos(np.radians(ce["sza"][b]))
    ins_s, ins_c = S0 * cs_s * f, S0 * cs_c * f
    out = {
        "cls": np.where(ocean[r, j[r]], 1, 2).astype(np.int8),         # 1 ocean, 2 land
        "rS": np.pi * sc["rad_sw"][a] / ins_s, "rC": np.pi * ce["sw_rad"][b] / ins_c,
        "fS": np.pi * sc["rad_solar_filt"][a] / ins_s, "fC": np.pi * ce["sw_filt"][b] / ins_c,
        "aS": sc["sann_flux1"][a] / ins_s, "aC": ce["sw_flux"][b] / ce["insol"][b],
        "dt": ce["time"][b] - sc["t_pix"][a], "km": 2 * np.arcsin(dist[r, j[r]] / 2) * R_EARTH,
        "dvza": ce["vza"][b] - sc["vza"][a], "dsza": ce["sza"][b] - sc["sza"][a], "draa": draa[r, j[r]],
        "sza": sc["sza"][a], "pix": sc["pix"][a], "geotype": sc["geotype"][a], "water": ce["water_pct"][b], "lat": la[a],
        "orbit": sc["orbit_index"][a], "ceres_idx": b,
    }
    return out


def day_sums(p, nonfinite_ok=False):
    """Per-class sums of one day's pairs (dict class -> {n, rC, rS, ...})."""
    res = {}
    for name, c in (("ocean", 1), ("land", 2)):
        m = (p["cls"] == c) if p is not None else np.zeros(0, bool)
        s = {"n": int(m.sum())}
        for q in QUANT:
            s[q] = float(np.sum(p[q][m])) if p is not None and m.any() else 0.0
        res[name] = s
    return res


def _day_job(args):
    sat, date, conv, pos = args
    sc, ce = load_scarab(date), load_ceres(sat, date)
    p = pair_day(sc, ce, date, conv, pos)
    out = {"sat": sat, "date": date, "sums": day_sums(p), "have_scarab": sc is not None, "have_ceres": ce is not None,
           "n_scarab_ok": 0 if sc is None else int(sc["_ok"].sum()), "n_ceres_ok": 0 if ce is None else int(ce.get("_n", 0)),
           "orbits": None if sc is None else [sc["_n_orbits"], sc["_n_orbits_dropped"], sc["_p2_src"]]}
    return out


# ------------------------------------------------------------------------------------------------ smoke / verify
def month_dates(ym):
    return [d for d in dates_all() if d.startswith(ym)]


def smoke(ym="201601"):
    OD.mkdir(parents=True, exist_ok=True)
    dates = month_dates(ym)
    res = {"month": ym, "dates": dates, "pos_used_for_trend": POS, "pairs": {}, "geometry": {}, "time_check": {}, "levels": {}}
    cache = {}
    for sat in SATS:
        for date in dates:
            cache[(sat, date)] = (load_scarab(date), load_ceres(sat, date))
    # counts and geometry for every (convention, position) combination
    for conv in ("same", "flip"):
        for pos in ("toa", "sfc"):
            allp = {s: [] for s in SATS}
            counts = {}
            for sat in SATS:
                for date in dates:
                    sc, ce = cache[(sat, date)]
                    p = pair_day(sc, ce, date, conv, pos)
                    counts[f"{sat}_{date}"] = {c: int((p["cls"] == i).sum()) if p is not None else 0 for c, i in (("ocean", 1), ("land", 2))} | {
                        "n_scarab_ok": 0 if sc is None else int(sc["_ok"].sum()), "n_ceres_ok": 0 if ce is None else int(ce.get("_n", 0))}
                    if p is not None:
                        allp[sat].append(p)
            key = f"{conv}_{pos}"
            res["pairs"][key] = counts
            geo = {}
            for sat in SATS + ("both",):
                ps = allp["aqua"] + allp["terra"] if sat == "both" else allp[sat]
                for cl, ci in (("ocean", 1), ("land", 2)):
                    if not ps:
                        geo[f"{sat}_{cl}"] = None; continue
                    m = np.concatenate([p["cls"] == ci for p in ps])
                    rC = np.concatenate([p["rC"] for p in ps])[m]; rS = np.concatenate([p["rS"] for p in ps])[m]
                    geo[f"{sat}_{cl}"] = {"n": int(m.sum()), "corr_r": float(np.corrcoef(rC, rS)[0, 1]) if m.sum() > 2 else None,
                                          "sum_rS_over_sum_rC": float(rS.sum() / rC.sum()) if m.sum() else None,
                                          "mean_rS_over_rC": float(np.mean(rS / rC)) if m.sum() else None}
            res["geometry"][key] = geo
            if conv == "same" and pos == POS or (conv, pos) == ("same", POS):
                pass
    # time and level diagnostics for each (conv, pos) pairing, pooled
    for conv in ("same", "flip"):
        ps = []
        for sat in SATS:
            for date in dates:
                sc, ce = cache[(sat, date)]
                p = pair_day(sc, ce, date, conv, POS)
                if p is not None:
                    p["_sat"] = np.full(p["cls"].size, 0 if sat == "aqua" else 1)
                    ps.append(p)
        if ps:
            cat = {k: np.concatenate([p[k] for p in ps]) for k in ps[0]}
            res["time_check"][conv] = {
                "n": int(cat["cls"].size), "dt_mean_s": float(cat["dt"].mean()), "dt_abs_mean_s": float(np.abs(cat["dt"]).mean()),
                "dt_pctl_abs_s_50_95_100": [float(np.percentile(np.abs(cat["dt"]), q)) for q in (50, 95, 100)],
                "km_mean": float(cat["km"].mean()), "dvza_mean": float(cat["dvza"].mean()), "dsza_mean": float(cat["dsza"].mean()),
                "draa_mean": float(cat["draa"].mean()),
                "dt_mean_by_pixel_index_quintile_s": [float(cat["dt"][(cat["pix"] >= lo) & (cat["pix"] < hi)].mean())
                                                      for lo, hi in ((0, 10), (10, 20), (20, 30), (30, 41), (41, 51))],
                "dt_mean_by_sat_s": {s: float(cat["dt"][cat["_sat"] == i].mean()) for i, s in enumerate(SATS) if (cat["_sat"] == i).any()}}
    # CERES flags and ScaRaB flag/geotype context (counts only)
    fl = {}
    for sat in SATS:
        vals = []
        for date in dates:
            ce = cache[(sat, date)][1]
            if ce is not None and ce.get("_n", 0):
                vals.append(ce["rad_flags"][ce["_ok"]])
        if vals:
            u, c = np.unique(np.concatenate(vals), return_counts=True)
            fl[sat] = {int(a): int(b) for a, b in sorted(zip(u, c), key=lambda x: -x[1])[:8]}
    res["ceres_rad_flags_top8_among_valid_footprints"] = fl
    res["scarab_orbits_dropped_by_P2"] = {d: cache[("aqua", d)][0]["_n_orbits_dropped"] if cache[("aqua", d)][0] else None for d in dates}
    # per-pixel time rule vs the Level-1A2 file of the probe orbit (first-pixel time per scan; no per-pixel times exist in L1A2)
    res["pixel_time_rule"] = pixel_time_check()
    res["raa_physical_check"] = raa_physical_check(cache, dates)
    # insolation factor check: S0 cos(sza) f against the CERES insolation of the paired footprints
    p_chk = []
    for sat in SATS:
        for date in dates:
            ce = cache[(sat, date)][1]
            if ce is not None and ce.get("_n", 0):
                m = ce["_ok"]
                p_chk.append(ce["insol"][m] / (S0 * np.cos(np.radians(ce["sza"][m])) * dist_factor(date)))
    if p_chk:
        x = np.concatenate(p_chk)
        res["ceres_insol_over_S0_cos_f"] = {"mean": float(x.mean()), "p1_p99": [float(np.percentile(x, 1)), float(np.percentile(x, 99))]}
    if ym == "201601":
        chk = res["raa_physical_check"]
        conv = {"convention": CONVENTION, "position": POS,
                "corr_ocean_both_reported": {cv: res["geometry"][f"{cv}_{POS}"]["both_ocean"]["corr_r"] for cv in ("same", "flip")},
                "definitional_test_median_fold_mismatch_deg": {k: v["median_abs_180minusRAA_minus_phys"] for k, v in chk.items()},
                "definitional_test_passed": bool(all(v["median_abs_180minusRAA_minus_phys"] < DEF_TEST_DEG for v in chk.values())),
                "rule": "G51 correction item 1: convention fixed to 'same'; supported by the definitional test fold(RAA) = 180 - fold(VAA - solar azimuth) "
                        "(median mismatch < 1 deg for each instrument); the correlations of both conventions are reported only"}
        (OD / "convention.json").write_text(jd(conv))
        res["convention"] = conv
    (OD / f"smoke_{ym}.json").write_text(jd(res))
    print(jd(res), flush=True)
    return res


def pixel_time_check():
    """The Level-1A2 file holds one acquisition time per scan (first pixel), not per pixel; the check available is the offset of
    POSIX_Date_Scan of the Level-2 file from it (mean 0.795 s, range 0.782-0.808 s on the probe orbit, 2026-11-17)."""
    probe = Path("/tmp/darkening/g51_probe")
    l1 = list((probe / "dl_l1a2").glob("*.h5")); l2 = list((probe / "dl_l2").glob("*.hdf"))
    if not l1 or not l2:
        return {"available": False}
    import datetime, h5py
    from pyhdf.SD import SD
    f = h5py.File(l1[0], "r")
    t = f["ScienceData/Scan_FirstPixelAcq_Time"][0]

    def p(x):
        s = x.decode("latin1")[:21]
        return datetime.datetime.strptime(s[:15], "%Y%m%d %H%M%S").replace(tzinfo=datetime.timezone.utc).timestamp() + int(s[15:21]) * 1e-6
    tt = np.array([p(x) for x in t])
    po = SD(str(l2[0])).select("POSIX_Date_Scan")[:].astype(np.float64)
    d = tt - po
    return {"available": True, "l1a2_first_pixel_minus_posix_s": {"mean": float(d.mean()), "min": float(d.min()), "max": float(d.max())},
            "scan_period_s": [float(np.diff(tt).min()), float(np.diff(tt).max())], "n_scans": int(tt.size),
            "pixel_interval_assumed_s": 0.0625, "span_of_51_pixels_s": 50 * 0.0625,
            "note": "L1A2 has no per-pixel times; the per-pixel interval is assumed, its error (< 3.2 s) is negligible against the 15 min window"}


def sun_az_zen(t, lat, lon):
    """Solar azimuth (deg from north, clockwise) and zenith (deg) at unix time t (s), NOAA low-precision formulas (~0.1 deg)."""
    n = t / 86400 + 2440587.5 - 2451545.0
    L = np.radians((280.460 + 0.9856474 * n) % 360); gm = np.radians((357.528 + 0.9856003 * n) % 360)
    lam = L + np.radians(1.915) * np.sin(gm) + np.radians(0.020) * np.sin(2 * gm)
    eps = np.radians(23.439 - 0.0000004 * n)
    dec = np.arcsin(np.sin(eps) * np.sin(lam)); ra = np.arctan2(np.cos(eps) * np.sin(lam), np.cos(lam))
    ha = np.radians((280.46061837 + 360.98564736629 * n) % 360) + np.radians(lon) - ra
    la = np.radians(lat)
    sz = np.arccos(np.sin(la) * np.sin(dec) + np.cos(la) * np.cos(dec) * np.cos(ha))
    az = np.arctan2(-np.sin(ha) * np.cos(dec), np.cos(la) * np.sin(dec) - np.sin(la) * np.cos(dec) * np.cos(ha))
    return np.degrees(az) % 360, np.degrees(sz)


def raa_physical_check(cache, dates, n=5000):
    """Diagnostic (not the registered rule): which relation does each product's RAA have to the physical angle fold(VAA - solar azimuth)?
    Median |RAA - phys| and |180 - RAA - phys| per instrument; equal relations mean both products share one RAA definition."""
    rng = np.random.default_rng(0)
    out = {}
    for who in ("scarab", "aqua", "terra"):
        a = []
        for date in dates:
            if who == "scarab":
                d = cache[("aqua", date)][0]
                if d is None: continue
                i = np.nonzero(d["_ok"])[0]
                t, la, lo, vaa, raa = d["t_pix"][i], d["lat_sfc"][i], d["lon_sfc"][i], d["vaa"][i], d["raa"][i]
            else:
                d = cache[(who, date)][1]
                if d is None or not d.get("_n"): continue
                i = np.nonzero(d["_ok"])[0]
                t, la, lo, vaa, raa = d["time"][i], d["lat"][i], d["lon"][i], d["vaa"][i], d["raa"][i]
            k = rng.choice(i.size, min(n, i.size), replace=False)
            az, _ = sun_az_zen(t[k], la[k], lo[k])
            phys = fold(vaa[k] - az)
            a.append((np.abs(fold(raa[k]) - phys), np.abs(180 - fold(raa[k]) - phys)))
        if a:
            x = np.concatenate([u for u, v in a]); y = np.concatenate([v for u, v in a])
            out[who] = {"n": int(x.size), "median_abs_RAA_minus_phys": float(np.nanmedian(x)), "median_abs_180minusRAA_minus_phys": float(np.nanmedian(y)), "n_nan": int(np.isnan(x).sum())}
    return out


def completeness(conv):
    """Counts only (no sums enter any statistic): days with files and pairs per satellite, class and year; pairs per calendar month."""
    dates = dates_all()
    with ProcessPoolExecutor(4) as ex:
        days = list(ex.map(_day_job, [(s_, d, conv, POS) for d in dates for s_ in SATS], chunksize=4))
    out = {"days_total_listed": len(dates), "per_sat": {}, "pairs_per_year": {}, "pairs_per_calendar_month": {}}
    for sat in SATS:
        r = [x for x in days if x["sat"] == sat]
        out["per_sat"][sat] = {"days_with_scarab": sum(x["have_scarab"] for x in r), "days_with_ceres": sum(x["have_ceres"] for x in r),
                               "days_with_ocean_pairs": sum(x["sums"]["ocean"]["n"] > 0 for x in r),
                               "days_with_land_pairs": sum(x["sums"]["land"]["n"] > 0 for x in r)}
        for cl in CLASSES:
            for key, f in (("pairs_per_year", lambda d: d[:4]), ("pairs_per_calendar_month", lambda d: d[4:6])):
                dd = out[key].setdefault(f"{sat}_{cl}", {})
                for x in r:
                    dd[f(x["date"])] = dd.get(f(x["date"]), 0) + x["sums"][cl]["n"]
    out["days_missing_ceres"] = sorted({f"{x['sat']}_{x['date']}" for x in days if x["have_scarab"] and not x["have_ceres"]})
    return out


def verify():
    OD.mkdir(parents=True, exist_ok=True)
    sm = json.loads((OD / "smoke_201601.json").read_text())
    conv = CONVENTION
    cj = json.loads((OD / "convention.json").read_text())
    geo = sm["geometry"][f"{conv}_{POS}"]
    corr = geo["both_ocean"]["corr_r"]
    ratio = geo["both_ocean"]["sum_rS_over_sum_rC"]
    n_oc = {sat: sum(sm["pairs"][f"{conv}_{POS}"][f"{sat}_{d}"]["ocean"] for d in sm["dates"]) for sat in SATS}
    v = {"convention": conv, "position": POS,
         "geometry_corr_ocean": corr, "geometry_ok": bool(corr >= GEOM_CORR_MIN),
         "corr_both_conventions_reported": cj["corr_ocean_both_reported"],
         "definitional_test_median_fold_mismatch_deg": cj["definitional_test_median_fold_mismatch_deg"],
         "definitional_test_ok": bool(cj["definitional_test_passed"]),
         "ratio_rS_over_rC_ocean": ratio, "ratio_ok": bool(RATIO_LO <= ratio <= RATIO_HI),
         "ocean_pairs_2016_01": n_oc, "counts_ok": bool(all(n > 0 for n in n_oc.values())),
         "time_check": sm["time_check"][conv]}
    v["completeness"] = completeness(conv)
    v["passed"] = bool(v["geometry_ok"] and v["ratio_ok"] and v["counts_ok"] and v["definitional_test_ok"])
    (OD / "verification.json").write_text(jd(v)); print(jd(v), flush=True)
    return v


# ------------------------------------------------------------------------------------------------ run
def year_table(days, sats, cls, inj=0.0):
    """Annual sums (G51 correction item 3) for the given satellites and class: {year: {n, months: {calendar month: pairs}, rC, ...}}.
    inj multiplies each day's CERES sums by exp(-INJ_RATE_PER_YEAR x years since 2012-01-01) (injected drift on the same pooling)."""
    tab = {}
    for r in days:
        if r["sat"] not in sats or not r["have_scarab"] or not r["have_ceres"]:
            continue
        s = r["sums"][cls]
        if s["n"] == 0:
            continue
        y = int(r["date"][:4]); mo = int(r["date"][4:6])
        t = tab.setdefault(y, {"n": 0, "months": {}, "dates": set(), **{q: 0.0 for q in QUANT}})
        t["n"] += s["n"]; t["months"][mo] = t["months"].get(mo, 0) + s["n"]; t["dates"].add(r["date"])
        yrs = (pd.Timestamp(r["date"]) - pd.Timestamp("2012-01-01")).days / 365.25
        for q in QUANT:
            t[q] += s[q] * (np.exp(-INJ_RATE_PER_YEAR * yrs * inj) if q in ("rC", "aC", "fC") else 1.0)
    return tab


def year_valid(t, cls):
    return t["n"] >= (MIN_YEAR_PAIRS_OCEAN if cls == "ocean" else MIN_YEAR_PAIRS_LAND) and len(t["months"]) >= MIN_YEAR_MONTHS


def series_y(tab, num, den, cls):
    """S_y = ln(sum num / sum den) of the valid years (G51 correction item 3); {year: S}."""
    return {y: float(np.log(t[num] / t[den])) for y, t in tab.items() if year_valid(t, cls) and t[num] > 0 and t[den] > 0}


def trend_y(sy):
    """T = 100 x OLS slope per decade of the annual values, t interval on n - 2 (no deseasonalising)."""
    from scipy import stats as sps
    ys = sorted(sy)
    n = len(ys)
    if n < 3:
        return {"n_years": n, "T": None}
    x = np.array(ys, float); v = np.array([sy[y] for y in ys])
    xm = x - x.mean()
    b = (xm * (v - v.mean())).sum() / (xm ** 2).sum()
    res = v - v.mean() - b * xm
    se = np.sqrt((res ** 2).sum() / (n - 2) / (xm ** 2).sum())
    tc = sps.t.ppf(0.975, n - 2)
    return {"n_years": n, "T": 100 * 10 * b, "se": 100 * 10 * se, "ci95": 100 * 10 * tc * se, "lo": 100 * 10 * (b - tc * se),
            "hi": 100 * 10 * (b + tc * se), "df": n - 2, "years": ys}


def decision(Trad, D, Tflux):
    if Trad.get("T") is None or D.get("T") is None:
        return "undetermined (no interval)"
    rad_neg = Trad["hi"] < 0
    rad_zero = Trad["lo"] <= 0 <= Trad["hi"]
    d_zero = D["lo"] <= 0 <= D["hi"]
    d_neg = D["hi"] < 0
    if rad_neg and d_zero:
        return "The ocean drift is in the radiances (instrument)"
    if rad_zero and d_neg and Tflux["T"] < 0:
        return "The ocean drift is in the flux conversion"
    if rad_neg and d_neg:
        return "Both"
    return "undetermined"


def run():
    vf = OD / "verification.json"
    if not vf.exists() or not json.loads(vf.read_text()).get("passed"):
        raise SystemExit("verification.json missing or not passed: run smoke 201601 and verify first")
    conv = json.loads(vf.read_text())["convention"]
    dates = dates_all()
    jobs = [(s_, d, conv, POS) for d in dates for s_ in SATS]
    with ProcessPoolExecutor(6) as ex:
        days = list(ex.map(_day_job, jobs, chunksize=4))
    res = {"convention": conv, "position": POS, "pooling": "annual (G51 correction item 3)",
           "days_missing_scarab": sorted({r["date"] for r in days if not r["have_scarab"]}),
           "days_missing_ceres": sorted({f"{r['sat']}_{r['date']}" for r in days if r["have_scarab"] and not r["have_ceres"]})}
    sets = {"aqua_ocean": (("aqua",), "ocean"), "terra_ocean": (("terra",), "ocean"), "both_ocean": (SATS, "ocean"),
            "aqua_land": (("aqua",), "land"), "terra_land": (("terra",), "land"), "both_land": (SATS, "land")}
    tabs = {k: year_table(days, s_, c) for k, (s_, c) in sets.items()}
    tabs_inj = {k: year_table(days, s_, c, inj=1.0) for k, (s_, c) in sets.items()}
    base = trend_y(series_y(tabs["aqua_ocean"], "rC", "rS", "ocean"))
    inj = trend_y(series_y(tabs_inj["aqua_ocean"], "rC", "rS", "ocean"))
    ok_inj = base.get("T") is not None and inj.get("T") is not None and abs((inj["T"] - base["T"]) - (-0.67)) <= 0.01
    res["injected_drift"] = {"T_base": base.get("T"), "T_injected": inj.get("T"),
                             "change": (inj["T"] - base["T"]) if base.get("T") is not None and inj.get("T") is not None else None, "target": -0.67, "tol": 0.01,
                             "passed": bool(ok_inj)}
    out = {}
    for k, (s_, cls) in sets.items():
        tab = tabs[k]
        rad, fl, filt = (series_y(tab, a_, b_, cls) for a_, b_ in (("rC", "rS"), ("aC", "aS"), ("fC", "fS")))
        yrs = sorted(set(rad) & set(fl))
        D = trend_y({y: fl[y] - rad[y] for y in yrs})
        out[k] = {"T_rad": trend_y(rad), "T_flux": trend_y(fl), "T_filtered_rad": trend_y(filt), "D_flux_minus_rad": D,
                  "n_valid_years": len(rad), "pairs": int(sum(t["n"] for t in tab.values())),
                  "pairs_per_year": {y: t["n"] for y, t in sorted(tab.items())},
                  "pairs_per_calendar_month": {m: sum(t["months"].get(m, 0) for t in tab.values()) for m in range(1, 13)},
                  "S_rad_pct_per_year": {y: 100 * v for y, v in rad.items()}, "S_flux_pct_per_year": {y: 100 * v for y, v in fl.items()},
                  "note_steps": "C2-type steps (2015-07, 2017-10) are not estimated under annual pooling; S_rad per year is listed"}
    res["series"] = out
    P = out["aqua_ocean"]
    res["decision"] = decision(P["T_rad"], P["D_flux_minus_rad"], P["T_flux"])
    gates = {"T_flux_sign_ok": not (P["T_flux"].get("T") is not None and P["T_flux"]["T"] >= 0 and P["T_flux"]["lo"] > 0),
             "valid_years_ok": (P["T_rad"].get("n_years") or 0) >= MIN_VALID_YEARS, "injected_drift_ok": bool(ok_inj)}
    res["gates"] = gates
    if not all(gates.values()):
        res["decision_registered"] = "withheld"; res["decision_if_gates_ignored"] = res.pop("decision")
    OD.mkdir(parents=True, exist_ok=True)
    (OD / "radiance_pairs.json").write_text(jd(res))
    runlog.write(OD, {"inputs": ["data/extract/scarab_l2fp", "data/extract/g51_ceres_fp", "data/extract/scarab_l2b"]})
    print(jd({k: res[k] for k in ("injected_drift", "gates")} | {"decision": res.get("decision", "withheld")}), flush=True)


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else "smoke"
    if stage == "smoke":
        smoke(sys.argv[2] if len(sys.argv) > 2 else "201601")
    elif stage == "verify":
        verify()
    elif stage == "run":
        run()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
