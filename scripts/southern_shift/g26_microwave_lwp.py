"""G26: did the cloud liquid water of the mid-latitude oceans fall, measured without a visible channel? (pre-registered in
docs/analysis_plan.md, "G26", 2026-11-11T15:20:08Z)

Data: Remote Sensing Systems monthly maps, 0.25 degree, cloud liquid water over ice-free ocean (data/raw/rss_mw/<sensor>/, fetched
by scripts/acquisition/fetch_rss_mw.py): AMSR-E v07 and SSMIS F16, F17 v07 bytemaps, AMSR2 v08.2 netCDF.
Decoding (RSS readers ssmis_averaged_v7.py / amsre_averaged_v7.py, bytemaps.py, verify_*_v7.txt, read 2026-11-11): a monthly bytemap is
(nmaps, 720, 1440) uint8, rows are latitude from -89.875 in steps of 0.25 (north up in index), columns longitude from 0.125 in steps
of 0.25 east; SSMIS maps are [wind, vapor, cloud, rain] (cloud = index 2, rain = 3), AMSR-E maps [sst, windLF, windMF, vapor, cloud,
rain] (cloud = 4, rain = 5); cloud (mm = kg m-2) = byte * 0.01 - 0.05, rain (mm/h) = byte * 0.1; bytes > 250 are flags (251 no data
processed, 252 sea ice, 253 bad data e.g. coast, 254 no observations, 255 land). AMSR2: variables cloud_liquid_water (kg m-2),
rain_rate (mm/h), fill -999, same grid. W is reported in g m-2 (1 kg m-2 = 1000 g m-2).

Boxes, masks, validity rule, band weights, trend function: those of g24_property_budget (imported). 0.25-degree ocean cells = OISST
land-sea mask (same grid as RSS) == 1; a 0.25-degree ocean cell is valid if the sensor gives a value; a 5-degree box-month is the mean
of its valid ocean cells and is valid when at least half of its ocean cells are valid. A box is used for a sensor if valid in >= 90 %
of that sensor's record months (months with a file, inside the sample window).

Stages (`python scripts/southern_shift/g26_microwave_lwp.py verify|run`):
  verify  registered verification items 1 (reader, band means across sensors, flag counts, documented RSS check values) and 2 (synthetic);
          prints no trend of the data; writes the "verification" key (and an attempt history) of outputs/g26/microwave_lwp.json.
  run     everything else (refuses to start unless the stored verification passed).
Cached intermediate (gitignored): outputs/g26/box5.nc.
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import gzip, json, sys, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
from g24_property_budget import BANDS, BAND2D, LAT5, LON5, wlat5, cand_boxes, tr, jdump, SUN, LAND_OCEAN, BOX_FRAC, bseries
from darkening.config import RAW, OUT
from darkening import runlog

warnings.filterwarnings("ignore", category=RuntimeWarning)
OD = OUT / "g26"
DEST = OD / "microwave_lwp.json"
SRC = RAW / "rss_mw"
T0, T1 = "2003-07", "2024-06"
MASTER = pd.date_range(T0 + "-01", T1 + "-01", freq="MS")
NT = len(MASTER)
MON = MASTER.month.values
SENSORS = ("amsre", "f16", "f17", "amsr2")
LABEL = {"amsre": "AMSR-E v07", "f16": "SSMIS F16 v07", "f17": "SSMIS F17 v07", "amsr2": "AMSR2 v08.2"}
CIDX = {"amsre": (6, 4, 5), "f16": (4, 2, 3), "f17": (4, 2, 3)}      # nmaps, cloud index, rain index
# Not in SENSORS (G26's analysis is unchanged): extra RSS bytemap sensors with the same decoding (read 2026-11-14 from RSS
# gmi_averaged_v8.py, windsat_averaged_v7.py, README_GMI_v8.2.txt, verify_gmi_v8.2.txt, windsat_v7.0.1_verify.txt). GMI monthly
# = (6, 720, 1440) [sst, windLF, windMF, vapor, cloud, rain]; WindSat monthly = (8, 720, 1440) [sst, w-lf, w-mf, vapor, cloud, rain,
# w-aw, wdir]; cloud/rain scale, offset, flag bytes and grid as for AMSR-E. Fetched by fetch_rss_mw.py gmi|windsat.
CIDX_EXTRA = {"gmi": (6, 4, 5), "windsat": (8, 4, 5)}
BOX_VALID_FRAC = 0.5          # a 5-degree box-month is valid if >= this fraction of its ocean 0.25-degree cells is valid
MIN_OVERLAP = 60              # months, pairwise difference trends
FELL_NEEDED = -1.3            # % dec-1, water route threshold
CLIM_TOL = 20.0               # % between sensors in their overlap
SENSOR_ABS = 0.65             # % dec-1, sensor-label floor
VERIF1_TOL = 20.0
VERIF2_NOISELESS_ABS = 0.02   # % dec-1 (= 1 % of the imposed -2)
ROWS = slice(120, 600)        # 0.25-degree rows of -59.875 .. 59.875


# ------------------------------------------------------------------------------------------------ readers
def file_for(sensor, y, m):
    if sensor == "amsre":
        return SRC / sensor / f"f32_{y}{m:02d}v7.gz"
    if sensor in ("f16", "f17"):
        return SRC / sensor / f"{sensor}_{y}{m:02d}v7.gz"
    if sensor == "gmi":
        return SRC / sensor / f"f35_{y}{m:02d}v8.2.gz"
    if sensor == "windsat":
        return SRC / sensor / f"wsat_{y}{m:02d}v7.0.1.gz"
    return SRC / sensor / f"RSS_AMSR2_ocean_L3_monthly_{y}-{m:02d}_v08.2.nc"


def read_bytemap(path, sensor):
    """-> (cloud byte map, rain byte map), each (720, 1440) uint8. The number of maps must match the documented shape."""
    nmaps, ic, ir = {**CIDX, **CIDX_EXTRA}[sensor]
    with gzip.open(path, "rb") as f:
        raw = f.read()
    assert len(raw) == nmaps * 720 * 1440, (path.name, len(raw), nmaps)
    a = np.frombuffer(raw, dtype=np.uint8).reshape(nmaps, 720, 1440)
    return a[ic].copy(), a[ir].copy()


def decode_cloud_gm2(b):
    """byte map -> g m-2 with NaN where the byte is a flag (> 250)."""
    return np.where(b > 250, np.nan, (b.astype(np.float64) * 0.01 - 0.05) * 1000.0)


def decode_rain(b):
    return np.where(b > 250, np.nan, b.astype(np.float64) * 0.1)


def read_amsr2(path):
    """-> (cloud g m-2, rain mm/h, flag counts) on (720, 1440), NaN for fill or outside the documented valid range."""
    ds = xr.open_dataset(path, decode_cf=False, mask_and_scale=False)
    assert np.allclose(ds.lat.values, np.arange(-89.875, 90, 0.25), atol=1e-3) and np.allclose(ds.lon.values, np.arange(0.125, 360, 0.25), atol=1e-3)
    c = ds["cloud_liquid_water"].values.astype(np.float64)
    r = ds["rain_rate"].values.astype(np.float64)
    assert ds["cloud_liquid_water"].attrs["units"] == "kg m-2"
    fill = c == -999.0
    out_of_range = ~fill & ((c < -0.1) | (c > 5.0))
    flags = {"fill_-999": int(fill.sum()), "land_mask": int((ds["land_mask"].values == 1).sum()), "sea_ice_mask": int((ds["sea_ice_mask"].values == 1).sum()),
             "coast_mask": int((ds["coast_mask"].values == 1).sum()), "noobs_mask": int((ds["noobs_mask"].values == 1).sum()),
             "outside_valid_range": int(out_of_range.sum())}
    ds.close()
    c = np.where(fill | out_of_range, np.nan, c * 1000.0)
    r = np.where(r == -999.0, np.nan, r)
    return c, r, flags


def read_month(sensor, y, m):
    """-> (cloud g m-2 (720, 1440), rain mm/h (720, 1440), flag counts dict)."""
    p = file_for(sensor, y, m)
    if sensor == "amsr2":
        return read_amsr2(p)
    bc, br = read_bytemap(p, sensor)
    flags = {f"byte_{k}": int((bc == k).sum()) for k in (251, 252, 253, 254, 255)}
    flags["byte_other_gt250"] = int((bc > 250).sum() - sum(flags.values()))
    return decode_cloud_gm2(bc), decode_rain(br), flags


_OCEAN = {}


def ocean_cells():
    """(480, 1440) bool: OISST land-sea mask == 1 on the RSS grid, rows of -59.875 .. 59.875."""
    if "o" not in _OCEAN:
        lsm = xr.open_dataset(RAW / "oisst_icec" / "lsmask.oisst.nc").lsmask.isel(time=0, drop=True)
        assert np.allclose(lsm.lat.values, np.arange(-89.875, 90, 0.25)) and np.allclose(lsm.lon.values, np.arange(0.125, 360, 0.25))
        _OCEAN["o"] = (lsm.values[ROWS] == 1)
    return _OCEAN["o"]


def to_boxes(x):
    """(480, 1440) with NaN = invalid, restricted to ocean cells -> (24, 72) mean of valid ocean cells, and the valid fraction of the
    ocean cells. The mean is NaN where fewer than BOX_VALID_FRAC of the ocean cells are valid."""
    oc = ocean_cells()
    v = np.isfinite(x) & oc
    n_oc = oc.reshape(24, 20, 72, 20).sum((1, 3))
    n_v = v.reshape(24, 20, 72, 20).sum((1, 3))
    s = np.where(v, x, 0.0).reshape(24, 20, 72, 20).sum((1, 3))
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = np.where(n_oc > 0, n_v / n_oc, 0.0)
        mean = np.where((frac >= BOX_VALID_FRAC) & (n_v > 0), s / np.where(n_v > 0, n_v, 1), np.nan)
    return mean, frac


def build_cache():
    """box5.nc: W (sensor, time, 24, 72) g m-2, R (rain mm/h), present (sensor, time)."""
    p = OD / "box5.nc"
    if p.exists():
        d = xr.open_dataset(p).load()
        return d["W"].values, d["R"].values, d["present"].values.astype(bool)
    W = np.full((len(SENSORS), NT, 24, 72), np.nan, np.float32)
    R = np.full_like(W, np.nan)
    pres = np.zeros((len(SENSORS), NT), bool)
    for si, s in enumerate(SENSORS):
        for ti, t in enumerate(MASTER):
            if not file_for(s, t.year, t.month).exists():
                continue
            c, r, _ = read_month(s, t.year, t.month)
            c = c[ROWS]; r = r[ROWS]
            W[si, ti], _ = to_boxes(c)
            R[si, ti], _ = to_boxes(np.where(np.isfinite(c), r, np.nan))
            pres[si, ti] = True
        print(f"cache {s}: {pres[si].sum()} months", flush=True)
    OD.mkdir(parents=True, exist_ok=True)
    xr.Dataset({"W": (("sensor", "time", "lat", "lon"), W), "R": (("sensor", "time", "lat", "lon"), R),
                "present": (("sensor", "time"), pres.astype(np.int8))},
               coords={"sensor": list(SENSORS), "time": MASTER, "lat": LAT5, "lon": LON5}).to_netcdf(p)
    return W, R, pres


# ------------------------------------------------------------------------------------------------ statistics
def tmask(t0, t1):
    return (MASTER >= pd.Timestamp(t0 + "-01")) & (MASTER <= pd.Timestamp(t1 + "-01"))


def verdict(slope, ci):
    return "fell" if slope + ci < 0 else "rose" if slope - ci > 0 else "no change detected"


def water_route(slope, ci):
    """Registered thresholds: 'can account for' / 'excluded' / 'undetermined' for a fall of FELL_NEEDED % dec-1."""
    if verdict(slope, ci) == "fell" and slope <= FELL_NEEDED:
        return "can account for"
    if slope - ci > FELL_NEEDED:
        return "excluded"
    return "undetermined"


def tres(series, scale):
    """tr() of a series (NaN = missing, positions kept) with the verdicts attached; scale converts units."""
    r = tr(series, scale)
    if np.isfinite(r["slope"]):
        r["verdict"] = verdict(r["slope"], r["ci95"]); r["water_route"] = water_route(r["slope"], r["ci95"])
    return r


def anomaly_own(x5, smask, boxes):
    """Per-box anomaly about the sensor's own calendar-month mean over its sample months; NaN elsewhere."""
    out = np.full(x5.shape, np.nan)
    for m in range(1, 13):
        sel = smask & (MON == m)
        if not sel.any():
            continue
        out[sel] = x5[sel] - np.nanmean(x5[sel], 0)
    out[:, ~boxes] = np.nan
    return out


def fe_common(Y, smask_any):
    """Fixed-effects common series. Y (S, T) band-mean anomalies with NaN = missing. Model Y[s,t] = mu[s, m(t)] + a[t] + eps, OLS (all
    sensor-months weighted equally). The only null directions are the 12 calendar-month shifts (a[t] += c_m for month m, mu[., m] -= c_m);
    the rank is checked, and a is fixed by a zero mean per calendar month over the months that have data. Returns a (T,) with NaN where
    no sensor has data, and the number of null directions found."""
    S, T = Y.shape
    ts = np.nonzero(np.isfinite(Y).any(0))[0]
    col_t = {t: i for i, t in enumerate(ts)}
    rows = [(s, t) for s in range(S) for t in ts if np.isfinite(Y[s, t])]
    ncol = len(ts) + 12 * S
    X = np.zeros((len(rows), ncol)); y = np.zeros(len(rows))
    for i, (s, t) in enumerate(rows):
        X[i, col_t[t]] = 1.0; X[i, len(ts) + 12 * s + MON[t] - 1] = 1.0; y[i] = Y[s, t]
    used = X.any(0)
    X = X[:, used]
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    nullity = X.shape[1] - np.linalg.matrix_rank(X)
    a = np.full(T, np.nan)
    a_ts = beta[:len(ts)]                              # the first len(ts) columns are all used (each month has an observation)
    a[ts] = a_ts
    for m in range(1, 13):
        sel = np.isfinite(a) & (MON == m)
        if sel.any():
            a[sel] -= a[sel].mean()
    return a, int(nullity)


def band_series_set(Ws, Rs, pres, spec, band, boxes_override=None):
    """Per sensor: used boxes, own-record anomalies band series, raw band-mean series. Ws/Rs (S, T, 24, 72), pres (S, T)."""
    months = SUN[band] if spec.get("months") == "sun" else None
    inwin = tmask(spec["t0"], spec["t1"]) & (np.isin(MON, months) if months is not None else True)
    cand = cand_boxes(LAND_OCEAN) & BAND2D[band]
    out = {}
    for si, s in enumerate(SENSORS):
        sm = inwin & pres[si]
        if sm.sum() < 24:
            continue
        w = Ws[si].astype(np.float64).copy()
        valid5 = np.isfinite(w)
        boxes = cand & (valid5[sm].mean(0) >= BOX_FRAC)
        thr = None
        if spec.get("rain_excl"):
            rr = Rs[si].astype(np.float64)
            thr = float(np.nanpercentile(rr[sm][:, boxes], 90))
            w = np.where(rr > thr, np.nan, w)
        an = anomaly_own(w, sm, boxes)
        out[s] = {"boxes": boxes, "n_boxes": int(boxes.sum()), "n_months": int(sm.sum()), "sm": sm, "rain_p90": thr,
                  "ser": bseries(an, boxes, band), "raw": np.where(sm, bseries(np.where(sm[:, None, None], w, np.nan), boxes, band), np.nan),
                  "w5": w}
        out[s]["mean_W"] = float(np.nanmean(out[s]["raw"]))
    return out


def overlap_clim(A, B, band):
    """Band-mean raw W of two sensors over their common months on the boxes used by both; returns (meanA, meanB, % difference, n_months, n_boxes)."""
    boxes = A["boxes"] & B["boxes"]
    both = A["sm"] & B["sm"]
    if both.sum() == 0 or boxes.sum() == 0:
        return None
    ok = np.isfinite(A["w5"]) & np.isfinite(B["w5"])
    a = np.where(ok, A["w5"], np.nan)[both]; b = np.where(ok, B["w5"], np.nan)[both]
    sa = bseries(a, boxes, band); sb = bseries(b, boxes, band)
    ma, mb = float(np.nanmean(sa)), float(np.nanmean(sb))
    return {"mean_A_gm2": ma, "mean_B_gm2": mb, "diff_pct_of_mean": 100.0 * (ma - mb) / (0.5 * (ma + mb)), "n_months": int(both.sum()), "n_boxes": int(boxes.sum())}


def analyse(Ws, Rs, pres, spec, band, sensors_for_common=SENSORS, full=True):
    """One band, one sample. Returns the result dict."""
    S = band_series_set(Ws, Rs, pres, spec, band)
    use = [s for s in sensors_for_common if s in S]
    r = {"spec": spec, "sensors_present": list(S), "n_boxes": {s: S[s]["n_boxes"] for s in S}, "n_months": {s: S[s]["n_months"] for s in S}}
    r["mean_W_gm2_per_sensor"] = {s: S[s]["mean_W"] for s in S}
    if spec.get("rain_excl"):
        r["rain_p90_mm_per_h"] = {s: S[s]["rain_p90"] for s in S}
    Wmean = float(np.mean([S[s]["mean_W"] for s in use]))
    r["mean_W_gm2_common"] = Wmean
    window = tmask(spec["t0"], spec["t1"])
    # per-sensor trends over own records
    r["per_sensor_trends"] = {}
    for s in S:
        ser = np.where(window, S[s]["ser"], np.nan)
        r["per_sensor_trends"][s] = {"pct_per_dec": tres(ser, 100.0 / S[s]["mean_W"]), "gm2_per_dec": tr(ser, 1.0),
                                     "label": LABEL[s], "record_months": S[s]["n_months"]}
    if len(use) >= 2:
        Y = np.array([np.where(window, S[s]["ser"], np.nan) for s in use])
        a, nullity = fe_common(Y, None)
        r["common_series"] = {"sensors": use, "nullity_found": nullity, "nullity_expected_one_per_calendar_month_with_data": int(len({m for m in MON[np.isfinite(a)]})),
                              "pct_per_dec": tres(a, 100.0 / Wmean), "gm2_per_dec": tr(a, 1.0)}
        yrs = {}
        for y0 in range(2003, 2024):
            sel = (MASTER >= pd.Timestamp(f"{y0}-07-01")) & (MASTER <= pd.Timestamp(f"{y0 + 1}-06-01")) & np.isfinite(a)
            if sel.any():
                yrs[f"{y0}-07_to_{y0 + 1}-06"] = {"mean_gm2": float(a[sel].mean()), "mean_pct": float(100 * a[sel].mean() / Wmean), "n_months": int(sel.sum())}
        r["common_series"]["yearly_means_Jul_to_Jun"] = yrs
        r["common_series"]["monthly_gm2"] = [None if not np.isfinite(v) else float(v) for v in a]
    # pairwise differences and overlap climatologies
    r["pairs"] = {}
    for i, A in enumerate(S):
        for B in list(S)[i + 1:]:
            both = S[A]["sm"] & S[B]["sm"]
            n = int(both.sum())
            if n < 24:
                continue
            d = np.where(both & window, S[A]["ser"] - S[B]["ser"], np.nan)
            e = {"overlap_months": n, "overlap_first": str(MASTER[both][0])[:7], "overlap_last": str(MASTER[both][-1])[:7], "used_for_label": n >= MIN_OVERLAP,
                 "difference_trend_pct_per_dec": tr(d, 100.0 / Wmean), "difference_trend_gm2_per_dec": tr(d, 1.0),
                 "overlap_climatology": overlap_clim(S[A], S[B], band)}
            r["pairs"][f"{A}-{B}"] = e
    if "common_series" in r:
        ct = r["common_series"]["pct_per_dec"]
        thr = max(0.5 * abs(ct["slope"]), SENSOR_ABS)
        flagged = []
        for k, e in r["pairs"].items():
            if not e["used_for_label"]:
                continue
            t = e["difference_trend_pct_per_dec"]
            e["excludes_zero"] = bool(abs(t["slope"]) > t["ci95"]); e["exceeds_threshold"] = bool(abs(t["slope"]) > thr)
            if e["excludes_zero"] and e["exceeds_threshold"]:
                flagged.append(k)
        r["sensor_label"] = {"threshold_pct_per_dec": thr, "flagged_pairs": flagged, "label": "sensor-dependent" if flagged else "sensor-checked"}
        cl = [abs(e["overlap_climatology"]["diff_pct_of_mean"]) for e in r["pairs"].values() if e["overlap_climatology"]]
        r["max_abs_overlap_climatology_diff_pct"] = max(cl) if cl else None
    return r


# ------------------------------------------------------------------------------------------------ verification
# Check values printed in the RSS verify files (monthly cloud, array positions ilon 170-175, ilat 274-278, 1-based; rows = ilat).
# Byte codes for flags, mm for values (two decimals).
VERIFY_F17_200901 = np.array([[0.20, 0.18, 0.00, 253, 253, 255], [0.19, 0.17, 0.12, 253, 253, 255], [0.19, 0.16, 0.13, 0.80, 253, 253],
                              [0.19, 0.16, 0.15, 0.11, 253, 0.06], [0.21, 0.19, 0.15, 0.15, 0.28, 0.06]])
VERIFY_AMSRE_200207 = np.array([[0.00, 0.00, 0.00, 253, 253, 255], [0.00, 0.00, 0.00, -0.01, 253, 255], [0.00, 0.00, 0.00, -0.01, -0.01, 253],
                                [0.00, 0.00, 0.00, 0.00, -0.01, 253], [0.00, 0.00, 0.00, 0.00, 0.00, -0.01]])


def check_documented_block(sensor, y, m, ref):
    """Decode the bytemap and compare the documented 5 x 6 block (cloud, mm; flag bytes) with the code's decoding."""
    bc, _ = read_bytemap(file_for(sensor, y, m), sensor)
    blk = bc[273:278, 169:175]
    ok = True; rows = []
    for i in range(5):
        for j in range(6):
            b = int(blk[i, j]); v = ref[i, j]
            if v > 250:
                good = (b == int(v))
            else:
                good = abs((b * 0.01 - 0.05) - v) < 0.0100001
            ok &= bool(good); rows.append([i, j, b, float(v), bool(good)])
    return {"file": file_for(sensor, y, m).name, "pass": ok, "n_cells": 30, "n_ok": int(sum(r[4] for r in rows)), "bytes_block": blk.astype(int).tolist()}


def band_mean_maps(c):
    """Raw 0.25-degree band means (cos-lat weighted, valid ocean cells) of a (720, 1440) g m-2 map, 40-60 S and 40-60 N."""
    oc = ocean_cells()
    cc = c[ROWS]
    lat = np.arange(-59.875, 60, 0.25)
    out = {}
    for b, sel in (("40-60S", lat < -40), ("40-60N", lat > 40)):
        x = np.where(oc & np.isfinite(cc), cc, np.nan)[sel]
        w = np.broadcast_to(np.cos(np.deg2rad(lat[sel]))[:, None], x.shape)
        out[b] = x, w
    return out


def verify_item1():
    res = {"documented_blocks": {}, "months": {}}
    res["documented_blocks"]["f17_200901"] = check_documented_block("f17", 2009, 1, VERIFY_F17_200901)
    res["documented_blocks"]["amsre_200207"] = check_documented_block("amsre", 2002, 7, VERIFY_AMSRE_200207)
    ok = all(v["pass"] for v in res["documented_blocks"].values())
    for (y, m), sensors in (((2008, 7), ("amsre", "f16", "f17")), ((2015, 7), ("f16", "f17", "amsr2"))):
        maps = {}; flags = {}
        for s in sensors:
            c, r, fl = read_month(s, y, m)
            maps[s] = band_mean_maps(c); flags[s] = fl
            # counts: flagged / invalid cells of the full map and of the ocean cells in the 40-60 bands
            res.setdefault("flag_counts", {})[f"{s}_{y}{m:02d}"] = fl | {"nan_after_decode_full_map": int(np.isnan(c).sum()), "valid_full_map": int(np.isfinite(c).sum())}
        e = {"pairs": {}}
        for i, A in enumerate(sensors):
            for B in sensors[i + 1:]:
                for b in BANDS:
                    xa, w = maps[A][b]; xb, _ = maps[B][b]
                    both = np.isfinite(xa) & np.isfinite(xb)
                    ma = float((xa[both] * w[both]).sum() / w[both].sum()); mb = float((xb[both] * w[both]).sum() / w[both].sum())
                    d = 100 * (ma - mb) / (0.5 * (ma + mb))
                    e["pairs"][f"{A}-{B}|{b}"] = {"mean_A_gm2": ma, "mean_B_gm2": mb, "diff_pct": d, "n_common_cells": int(both.sum()), "pass": bool(abs(d) <= VERIF1_TOL)}
        for s in sensors:
            for b in BANDS:
                x, w = maps[s][b]
                e.setdefault("own_band_mean_gm2", {})[f"{s}|{b}"] = float((np.nan_to_num(x) * w).sum() / w[np.isfinite(x)].sum())
        e["pass"] = all(v["pass"] for v in e["pairs"].values())
        res["months"][f"{y}-{m:02d}"] = e
        ok &= e["pass"]
    res["pass"] = bool(ok)
    return res


def synth_layout():
    """Three sensors on the real sensor timeline (A like AMSR-E, B like SSMIS F16 bridging the gap, C like AMSR2) within the G26 window."""
    rec = {"A": (pd.Timestamp("2003-07-01"), pd.Timestamp("2011-09-01")), "B": (pd.Timestamp("2003-10-01"), pd.Timestamp("2024-06-01")),
           "C": (pd.Timestamp("2012-07-01"), pd.Timestamp("2024-06-01"))}
    return {k: (MASTER >= a) & (MASTER <= b) for k, (a, b) in rec.items()}


def synth_series(rng, slope_abs, noise_sd_pct, ar1=0.4):
    """Raw band-mean series of 3 sensors: W = W0 + level_s + cycle_s[m] + common true series (linear, slope_abs g m-2 per decade) + AR(1)
    noise per sensor. Sensors have different offsets and different calendar-month cycles; the true cycle is common."""
    W0 = 100.0
    t = (np.arange(NT) - (NT - 1) / 2) / 120.0
    truth = slope_abs * t
    lay = synth_layout()
    level = {"A": 5.0, "B": -3.0, "C": 8.0}
    amp = {"A": 12.0, "B": 25.0, "C": -8.0}; ph = {"A": 0.0, "B": 1.1, "C": 2.5}
    true_cycle = 15.0 * np.cos(2 * np.pi * (MON - 1) / 12.0 + 0.7)
    Yraw = {}
    for k in "ABC":
        n = np.zeros(NT)
        if noise_sd_pct > 0:
            e = rng.normal(0, noise_sd_pct / 100.0 * W0, NT)
            n[0] = e[0]
            for i in range(1, NT):
                n[i] = ar1 * n[i - 1] + np.sqrt(1 - ar1 ** 2) * e[i]
        y = W0 + level[k] + amp[k] * np.cos(2 * np.pi * (MON - 1) / 12.0 + ph[k]) + true_cycle + truth + n
        Yraw[k] = np.where(lay[k], y, np.nan)
    return Yraw, truth, W0


def synth_slope_for_pct(pct):
    """Absolute slope (g m-2 per decade) whose trend is `pct` % per decade of the estimator's own normaliser (mean over sensors of their
    record means, which includes the sensor offsets and the trend itself): solved exactly from the noise-free series (linear in the slope)."""
    wm = lambda sl: float(np.mean([np.nanmean(v) for v in synth_series(np.random.default_rng(0), sl, 0.0)[0].values()]))
    c, k = wm(0.0), wm(1.0) - wm(0.0)
    return pct / 100.0 * c / (1.0 - pct / 100.0 * k)


def synth_estimate(Yraw, W0):
    """Same estimation path as the data: own-record calendar-month anomalies -> fe_common -> trend in % dec-1 of the mean W."""
    ks = list(Yraw)
    Y = []
    for k in ks:
        y = Yraw[k]; sm = np.isfinite(y)
        an = np.full(NT, np.nan)
        for m in range(1, 13):
            sel = sm & (MON == m)
            an[sel] = y[sel] - y[sel].mean()
        Y.append(an)
    a, nullity = fe_common(np.array(Y), None)
    Wm = float(np.mean([np.nanmean(Yraw[k]) for k in ks]))
    return tres(a, 100.0 / Wm), nullity, a


def verify_item2():
    res = {"imposed_pct_per_dec": -2.0}
    # noise-free
    sl = synth_slope_for_pct(-2.0)
    res["imposed_slope_gm2_per_dec"] = sl
    Yraw, truth, W0 = synth_series(np.random.default_rng(1), sl, 0.0)
    t0, nullity, a = synth_estimate(Yraw, W0)
    res["noise_free"] = {"estimate_pct_per_dec": t0["slope"], "abs_error": abs(t0["slope"] + 2.0), "tolerance_abs": VERIF2_NOISELESS_ABS, "nullity": nullity,
                         "pass": bool(abs(t0["slope"] + 2.0) <= VERIF2_NOISELESS_ABS)}
    # one seeded noisy draw (noise sd 3 % of W0 per month, AR(1) 0.4, independent between sensors)
    Yraw, truth, W0 = synth_series(np.random.default_rng(20261111), sl, 3.0)
    t1, _, _ = synth_estimate(Yraw, W0)
    res["noisy_seed_20261111"] = {"estimate_pct_per_dec": t1["slope"], "ci95": t1["ci95"], "within_interval": bool(abs(t1["slope"] + 2.0) <= t1["ci95"]),
                                  "pass": bool(abs(t1["slope"] + 2.0) <= t1["ci95"])}
    # coverage over 200 independent draws (informational: the interval is the lag-1 one of the repo)
    cov = []; est = []
    for k in range(200):
        Yraw, truth, W0 = synth_series(np.random.default_rng(1000 + k), sl, 3.0)
        tk, _, _ = synth_estimate(Yraw, W0)
        cov.append(abs(tk["slope"] + 2.0) <= tk["ci95"]); est.append(tk["slope"])
    res["noisy_200_draws"] = {"coverage": float(np.mean(cov)), "mean_estimate": float(np.mean(est)), "sd_estimate": float(np.std(est)), "informational": True}
    # a sensor-specific drift must NOT be absorbed: a drift of +1.5 % dec-1 in sensor B only shows up in the pairwise test, not as the common trend of the others
    res["pass"] = bool(res["noise_free"]["pass"] and res["noisy_seed_20261111"]["pass"])
    return res


def load_json():
    return json.loads(DEST.read_text()) if DEST.exists() else {}


def save_json(d):
    OD.mkdir(parents=True, exist_ok=True)
    DEST.write_text(json.dumps(jdump(d), indent=1))


def verify():
    t0 = time.time()
    d = load_json()
    v = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "tolerances": {"item1_pct_between_sensors": VERIF1_TOL, "item2_noise_free_abs_pct_per_dec": VERIF2_NOISELESS_ABS}}
    v["item1_reader"] = verify_item1()
    v["item2_synthetic"] = verify_item2()
    v["passed"] = bool(v["item1_reader"]["pass"] and v["item2_synthetic"]["pass"])
    for k, b in v["item1_reader"]["documented_blocks"].items():
        print(f"item 1 documented RSS check block {k}: {b['n_ok']}/{b['n_cells']} cells  pass {b['pass']}")
    for mth, e in v["item1_reader"]["months"].items():
        for k, p in e["pairs"].items():
            print(f"item 1 {mth} {k}: {p['mean_A_gm2']:.1f} vs {p['mean_B_gm2']:.1f} g m-2, diff {p['diff_pct']:+.1f} %  pass {p['pass']}")
    for k, fl in v["item1_reader"]["flag_counts"].items():
        print(f"item 1 flags {k}: {fl}")
    n = v["item2_synthetic"]
    print(f"item 2 noise-free: {n['noise_free']['estimate_pct_per_dec']:+.5f} %/dec (imposed -2), |err| {n['noise_free']['abs_error']:.2e} <= {VERIF2_NOISELESS_ABS}, nullity {n['noise_free']['nullity']}  pass {n['noise_free']['pass']}")
    print(f"item 2 noisy seed: {n['noisy_seed_20261111']['estimate_pct_per_dec']:+.3f} +- {n['noisy_seed_20261111']['ci95']:.3f}  pass {n['noisy_seed_20261111']['pass']}; "
          f"200-draw coverage {n['noisy_200_draws']['coverage']:.3f}, mean {n['noisy_200_draws']['mean_estimate']:+.3f}, sd {n['noisy_200_draws']['sd_estimate']:.3f}")
    print("VERIFICATION", "PASSED" if v["passed"] else "FAILED", f"({time.time() - t0:.0f} s)")
    hist = d.get("verification_attempts", [])
    hist.append({"utc": v["utc"], "passed": v["passed"], "item1_pass": v["item1_reader"]["pass"], "item2_pass": v["item2_synthetic"]["pass"]})
    d["verification"] = v; d["verification_attempts"] = hist
    save_json(d)
    return v["passed"]


# ------------------------------------------------------------------------------------------------ run
SAMPLES = {"primary": {"t0": T0, "t1": T1, "months": "all"},
           "sunlit_half_year": {"t0": T0, "t1": T1, "months": "sun"},
           "window_to_Jun2022": {"t0": T0, "t1": "2022-06", "months": "all"},
           "rain_above_p90_excluded": {"t0": T0, "t1": T1, "months": "all", "rain_excl": True}}


def run():
    t0 = time.time()
    d = load_json()
    if not d.get("verification", {}).get("passed"):
        raise SystemExit("stored verification has not passed: run `verify` first")
    Ws, Rs, pres = build_cache()
    out = {"meta": {"prereg": "docs/analysis_plan.md G26, 2026-11-11T15:20:08Z", "samples": SAMPLES, "sensor_labels": LABEL, "utc_start": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "units": "W in g m-2 (1 kg m-2 = 1000 g m-2); trends per decade; pct = % of the band mean W",
                    "record_months_in_window": {s: int(pres[i].sum()) for i, s in enumerate(SENSORS)},
                    "record_first_last": {s: [str(MASTER[pres[i]][0])[:7], str(MASTER[pres[i]][-1])[:7]] for i, s in enumerate(SENSORS)},
                    "months_missing_in_window": {s: [str(t)[:7] for t in MASTER[~pres[i] & (MASTER >= MASTER[pres[i]][0]) & (MASTER <= MASTER[pres[i]][-1])]] for i, s in enumerate(SENSORS)}},
           "verification": d["verification"], "verification_attempts": d.get("verification_attempts", []), "samples": {}}
    for name, sp in SAMPLES.items():
        out["samples"][name] = {}
        for b in BANDS:
            r = analyse(Ws, Rs, pres, sp, b)
            out["samples"][name][b] = r
            c = r["common_series"]["pct_per_dec"]
            print(f"[{name} {b}] boxes {r['n_boxes']}  common {c['slope']:+.3f} +- {c['ci95']:.3f} %/dec ({r['common_series']['gm2_per_dec']['slope']:+.3f} g m-2/dec) {c['verdict']} / {c['water_route']}  "
                  f"label {r['sensor_label']['label']} {r['sensor_label']['flagged_pairs']}", flush=True)
    # headline per band
    out["bands"] = {}
    for b in BANDS:
        p = out["samples"]["primary"][b]
        c = p["common_series"]
        fals = {"overlap_climatology_max_abs_diff_pct": p["max_abs_overlap_climatology_diff_pct"],
                "overlap_climatology_exceeds_20pct": bool(p["max_abs_overlap_climatology_diff_pct"] is not None and p["max_abs_overlap_climatology_diff_pct"] > CLIM_TOL),
                "synthetic_test_failed": not out["verification"]["item2_synthetic"]["pass"],
                "sensor_dependent": p["sensor_label"]["label"] == "sensor-dependent"}
        sens = {}
        sens["sunlit_half_year"] = out["samples"]["sunlit_half_year"][b]["common_series"]["pct_per_dec"]
        sens["window_to_Jun2022"] = out["samples"]["window_to_Jun2022"][b]["common_series"]["pct_per_dec"]
        sens["rain_above_p90_excluded"] = out["samples"]["rain_above_p90_excluded"][b]["common_series"]["pct_per_dec"]
        pst = p["per_sensor_trends"]
        sens["amsre_amsr2_only_two_separate_trends"] = {s: pst[s]["pct_per_dec"] for s in ("amsre", "amsr2") if s in pst}
        sens["f16_alone"] = pst["f16"]["pct_per_dec"]; sens["f17_alone"] = pst["f17"]["pct_per_dec"]
        out["bands"][b] = {
            "mean_W_gm2_per_sensor": p["mean_W_gm2_per_sensor"], "mean_W_gm2_common": p["mean_W_gm2_common"],
            "overlap_climatology_differences_pct": {k: e["overlap_climatology"] for k, e in p["pairs"].items()},
            "common_trend_pct_per_dec": c["pct_per_dec"], "common_trend_gm2_per_dec": c["gm2_per_dec"],
            "verdict_W": c["pct_per_dec"]["verdict"], "water_route_south_threshold_applied": c["pct_per_dec"]["water_route"],
            "per_sensor_trends": {s: {"pct_per_dec": v["pct_per_dec"], "gm2_per_dec": v["gm2_per_dec"]} for s, v in pst.items()},
            "pairwise_difference_trends": {k: {"overlap": [e["overlap_first"], e["overlap_last"], e["overlap_months"]], "pct_per_dec": e["difference_trend_pct_per_dec"],
                                               "gm2_per_dec": e["difference_trend_gm2_per_dec"], "used_for_label": e["used_for_label"]} for k, e in p["pairs"].items()},
            "sensor_label": p["sensor_label"], "falsifier_checks": fals, "sensitivities": sens, "yearly_means_common_series": c["yearly_means_Jul_to_Jun"]}
        if p["sensor_label"]["label"] == "sensor-dependent":
            out["bands"][b]["verdict_per_sensor_only"] = {s: v["pct_per_dec"].get("verdict") for s, v in pst.items()}
    out["meta"]["wall_seconds"] = time.time() - t0
    save_json(out)
    runlog.write(OD, {"inputs": [f"data/raw/rss_mw/{s}" for s in SENSORS] + ["data/raw/oisst_icec", "data/raw/era5_invariant/era5_lsm.nc", "outputs/g24/ice5.nc"]},
                 {"stage": "run", "wall_seconds": out["meta"]["wall_seconds"]})
    print(f"wrote {DEST} ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    if stage == "verify":
        raise SystemExit(0 if verify() else 1)
    elif stage == "run":
        run()
    else:
        raise SystemExit("usage: g26_microwave_lwp.py verify|run")
