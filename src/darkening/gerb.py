"""GERB L2 ARG shortwave values collocated with the stored CERES SSF footprints (roadmap G1c: same-scene GERB/CERES).

For every SSF footprint in data/extract/ssf_* on a GERB day, the nearest ARG pixel (great-circle distance) and the
ARG file whose integration time for that pixel's column is closest are recorded, with the time and distance
offsets; no match criterion used by the test is applied here beyond a generous search window.

Product layout checked 2026-10-30 on G1_SEV2_L20_ARG_SOL_20100715_120017_ED01.hdf and the GERB-1/GERB-2 ARG_GEO
files (HDF5): 256 x 256 rectified grid; int16 fill -32767, uint8 fill 255; Solar Radiance x 0.05 W m-2 sr-1,
Solar Flux and Incoming Solar Flux x 0.25 W m-2, Shortwave Ratio x 0.005 + 1, Cloud Cover / Phase x 0.01 (%),
log cloud optical depth x 0.00025; per-column integration start/end times as 'YYYYMMDD HH:MM:SS.sss'.
Sources: GERB-2 and GERB-1 Edition 1 at CEDA (token), GERB-4 V100 at RMIB (public, gzipped).
"""
from datetime import datetime, timezone

import h5py
import numpy as np
import xarray as xr

FIELDS = {  # output name: (HDF5 path, scale, offset, fill)
    "rad": ("Radiometry/Solar Radiance", 0.05, 0.0, -32767),
    "flux": ("Radiometry/Solar Flux", 0.25, 0.0, -32767),
    "insol": ("Angles/Incoming Solar Flux", 0.25, 0.0, -32767),
    "sw_ratio": ("Radiometry/Shortwave Ratio", 0.005, 1.0, -32767),
    "sw_corr": ("Radiometry/Shortwave Correction", 0.005, 1.0, -32767),
    "cld_cover": ("Scene Identification/Cloud Cover", 0.01, 0.0, 255),
    "cld_phase": ("Scene Identification/Cloud Phase", 0.01, 0.0, 255),
    "log_cod": ("Scene Identification/Cloud Optical Depth (logarithm)", 0.00025, 0.0, -32767),
    "surf_type": ("Scene Identification/Surface Type", 1.0, 0.0, None),
}
GRID_KEYS = ("Lap", "Lop", "Nr", "Nx", "Ny", "Xp", "Yp", "dx", "dy", "Grid Orientation")
MAX_DT_S = 20 * 60            # search window; ARG files are ~17 min apart
MAX_DIST_KM = 60.0
R_EARTH = 6371.0


def grid_key(h5):
    a = h5["Geolocation/Rectified Grid"].attrs
    return tuple(round(float(a[k]), 6) for k in GRID_KEYS)


def read_geo(path):
    """lat, lon, gerb_vza (deg; NaN off-disk) and the rectified-grid key of an ARG_GEO file."""
    with h5py.File(path, "r") as g:
        q = lambda p, s: np.where(g[p][()] == -32767, np.nan, g[p][()] * s)
        return {"lat": q("Geolocation/Latitude", 0.0078125), "lon": q("Geolocation/Longitude", 0.0078125),
                "vza": q("Angles/Viewing Zenith", 0.1), "key": grid_key(g)}


def column_axis(geo):
    """Axis along which longitude varies (GERB integrates one column of constant x at a time)."""
    lon = geo["lon"]
    d0, d1 = np.nanmedian(np.abs(np.diff(lon, axis=0))), np.nanmedian(np.abs(np.diff(lon, axis=1)))
    return 1 if d1 > d0 else 0


def _t(s):
    s = (s.decode() if isinstance(s, bytes) else str(s)).strip()
    if s.startswith("INVALID"):                      # columns without data carry 'INVALID_UTC_TIME'
        return np.nan
    return datetime.strptime(s, "%Y%m%d %H:%M:%S.%f").replace(tzinfo=timezone.utc).timestamp()


def read_sol(path):
    """Raw int arrays of FIELDS, column mid-times (unix s), grid key, quality attributes."""
    with h5py.File(path, "r") as f:
        raw = {k: f[p][()] for k, (p, *_ ) in FIELDS.items()}
        st = np.array([_t(s) for s in f["Times/Start of Integration (per column)"][()]])
        en = np.array([_t(s) for s in f["Times/End of Integration (per column)"][()]])
        q = f["Extra Solar Product Confidence Information"].attrs
        meta = {"key": grid_key(f), "data_quality": int(q.get("Data Quality", -1)),
                "l15_anomaly": int(q.get("Level 1.5 Anomaly Flags", -1)), "l2_anomaly": int(q.get("Level 2 Anomaly Flags", -1)),
                "geo_file": f["Geolocation"].attrs.get("Geolocation File Name", b"").decode() if isinstance(
                    f["Geolocation"].attrs.get("Geolocation File Name", b""), bytes) else str(f["Geolocation"].attrs.get("Geolocation File Name", ""))}
    return raw, (st + en) / 2, meta


def _xyz(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)


def collocate(fp, files, geos):
    """fp: dict of 1-D arrays t_unix, lat, lon (+ id columns). files: list of (raw, tmid, meta). geos: list of read_geo().
    Returns a Dataset with one row per matched footprint."""
    from scipy.spatial import cKDTree
    if not files:
        return None
    key = files[0][2]["key"]
    geo = next((g for g in geos if g["key"] == key), None)
    if geo is None:
        raise ValueError(f"no ARG_GEO file with grid parameters {key}")
    if any(m["key"] != key for _, _, m in files):
        raise ValueError("ARG files of one day have different grid parameters")
    ok = np.isfinite(geo["lat"]) & np.isfinite(geo["lon"])
    ii, jj = np.nonzero(ok)
    tree = cKDTree(_xyz(geo["lat"][ok], geo["lon"][ok]))
    chord, k = tree.query(_xyz(fp["lat"], fp["lon"]))
    dist = 2 * R_EARTH * np.arcsin(np.clip(chord / 2, 0, 1))
    pi, pj = ii[k], jj[k]
    col = pj if column_axis(geo) == 1 else pi
    tm = np.stack([t for _, t, _ in files])                    # files x columns
    dt = fp["t_unix"][None, :] - tm[:, col]                      # files x footprints
    adt = np.where(np.isfinite(dt), np.abs(dt), np.inf)        # a column without a valid time never matches
    best = np.argmin(adt, axis=0)
    dt_best = dt[best, np.arange(dt.shape[1])]
    keep = (dist <= MAX_DIST_KM) & np.isfinite(dt_best) & (np.abs(dt_best) <= MAX_DT_S)
    if not keep.any():
        return None
    n = np.nonzero(keep)[0]
    out = {c: ("fp", fp[c][n]) for c in fp if c not in ("t_unix", "lat", "lon")}
    out |= {"dt_s": ("fp", dt_best[n].astype(np.float32)), "dist_km": ("fp", dist[n].astype(np.float32)),
            "gerb_vza": ("fp", geo["vza"][pi[n], pj[n]].astype(np.float32)),
            "gerb_lat": ("fp", geo["lat"][pi[n], pj[n]].astype(np.float32)), "gerb_lon": ("fp", geo["lon"][pi[n], pj[n]].astype(np.float32)),
            "data_quality": ("fp", np.array([files[b][2]["data_quality"] for b in best[n]], np.int8)),
            "l2_anomaly": ("fp", np.array([files[b][2]["l2_anomaly"] for b in best[n]], np.int16))}
    for name, (_, scale, off, fill) in FIELDS.items():
        v = np.array([files[b][0][name][pi[m], pj[m]] for b, m in zip(best[n], n)])
        val = v.astype(np.float32) * scale + off
        if fill is not None:
            val[v == fill] = np.nan
        out[name] = ("fp", val.astype(np.float32))
    return xr.Dataset(out)
