"""CERES SSF1deg-Hour Edition4A (Terra-MODIS or Aqua-MODIS; one HDF4 granule per UTC day, ~51 MB, global 1-degree grid):
the observed all-sky TOA SW flux of the single instrument per UTC hour and 1-degree cell. Used by G50.

Layout checked 2026-11-16 on CER_SSF1deg-Hour_{Aqua,Terra}-MODIS_Edition4A_401404.20160115 (config 401404):
- Variables are (24, 180, 360) (hour, lat, lon). `all_toa_sw` ("CERES All-Sky TOA SW Flux", group CERES_TOA_Fluxes, W m-2,
  valid range 0-1400) is the observed flux of the cell's footprints, not a computed one. Fill 3.4028235e38 -> NaN. On Terra,
  every flux > 0 has centre-footprint SZA 15.3-87.2 and every footprint SZA >= 90 has flux exactly 0 (143 186 values), never a
  missing value (not separately checked on Aqua); cells the instrument did not observe in that hour are fill (about 82 % of all (hour, cell) values; 1400-2300
  finite values per hour in 30 S-30 N, one pass of the sun-synchronous orbit per cell and day).
- Hour axis: `gmt_hour_index` = 1..24, but array position p (0..23) holds footprints observed at GMT [p, p+1): checked in 30 S-30 N
  on every position for both satellites with `gmt_cent_footprint` (the GMT of the centre footprint, hours, float): minimum and
  maximum within [p, p+1) at all 24 positions (Aqua p = 0: 0.19-0.48, p = 12: 12.00-12.84; Terra p = 0: 0.00-0.85, p = 23:
  23.00-23.92). So index = UTC hour, floor(pixel_time hour) pairs with position p = hour. Local solar time of the footprints follows the orbit
  (nominal equator crossing Aqua 13:30, Terra 10:30): checked in scripts/g50_coincident.py (smoke).
- Grid: latitude 89.5 .. -89.5 (descending), longitude -179.5 .. 179.5 (so column 0 is 180.5 E). Footprint centre coordinates
  (`lat_cent_footprint`, `lon_cent_footprint`, 0-360 E) agree with the cell centre to within 0.5 degree in 30 S-30 N for
  lon % 360 (maximum offset 0.5), i.e. the labels are correct. Output grid: lat -29.5 .. 29.5 ascending, lon 0.5 .. 359.5
  (the ScaRaB L2B grid).
- `num_footprints` (int, fill 2147483647, valid 1-450): footprints in the cell-hour; among cells with a flux 1-51 (median 17).
  `gmt_cent_footprint` (hours) and `sza_cent_footprint` (degrees) are those of the centre footprint.
Fields kept: all_toa_sw, toa_sw_insol (W m-2), num_footprints, gmt_cent_footprint, sza_cent_footprint, dims (hour, lat, lon),
float32, plus a time dimension of length 1 (the UTC date).
"""
import numpy as np
import xarray as xr
from pyhdf.SD import SD, SDC

VARS = ("all_toa_sw", "toa_sw_insol", "num_footprints", "gmt_cent_footprint", "sza_cent_footprint")


def extract(path, date, band=(-30, 30)) -> xr.Dataset:
    """band = (south, north) latitude limits in whole degrees, default 30 S-30 N (G50); G50-P passes (-60, -40) for 40-60 S."""
    f = SD(str(path), SDC.READ)
    lat = f.select("latitude")[:].astype(float); lon = f.select("longitude")[:].astype(float)
    data = {}
    for v in VARS:
        s = f.select(v)
        a = s[:]
        fill = s.attributes()["_FillValue"]
        a = np.where(a == fill, np.nan, a).astype(np.float32) if a.dtype.kind in "iu" else np.where(a > 1e30, np.nan, a).astype(np.float32)
        assert a.shape == (24, 180, 360), (v, a.shape)
        data[v] = (("hour", "lat", "lon"), a)
    f.end()
    ds = xr.Dataset(data, coords={"hour": np.arange(24), "lat": lat, "lon": lon})
    ds = ds.assign_coords(lon=lambda d: d.lon % 360).sortby("lat").sortby("lon").sel(lat=slice(*band))
    assert ds.sizes["lat"] == band[1] - band[0] and ds.sizes["lon"] == 360 and ds.sizes["hour"] == 24
    assert abs(float(ds.lat[0]) - (band[0] + 0.5)) < 1e-6 and abs(float(ds.lon[0]) - 0.5) < 1e-6
    return ds.expand_dims(time=[np.datetime64(str(date)[:10], "ns")])


def extract_sh(path, date) -> xr.Dataset:
    """40-60 S extract (G50-P item 3): same fields and hour axis, latitudes -59.5 .. -40.5."""
    return extract(path, date, band=(-60, -40))


def extract_lw(path, date) -> xr.Dataset:
    """G101b: per 1-degree cell and UTC day, 60 S-60 N, the mean observed all-sky TOA LW over the single instrument's sunlit
    hours (centre-footprint SZA < 90) and over its night hours (SZA >= 90), the sunlit-hour mean all-sky SW, and the hour counts.
    all_toa_lw is null in ~82 % of (hour, cell) values (checked 2026-11-27 on Aqua 20120101): observed values only."""
    f = SD(str(path), SDC.READ)
    lat = f.select("latitude")[:].astype(float); lon = f.select("longitude")[:].astype(float)
    get = lambda v: (lambda a: np.where(a > 1e30, np.nan, a).astype(np.float32))(f.select(v)[:])
    lw, sw, sza = get("all_toa_lw"), get("all_toa_sw"), get("sza_cent_footprint")
    f.end()
    assert lw.shape == (24, 180, 360)
    if np.any(np.isfinite(lw) & ~np.isfinite(sza)):
        raise ValueError("LW present where SZA is missing")
    bad = np.isfinite(lw) & ((lw < 50) | (lw > 450))           # v1 as corrected twice 2026-11-27 (anvils ~75; hot deserts ~412)
    if bad.any():
        raise ValueError(f"{int(bad.sum())} LW values outside 50-450 W m-2")
    day, night = np.isfinite(lw) & (sza < 90), np.isfinite(lw) & (sza >= 90)
    with np.errstate(invalid="ignore"):
        out = {"lw_day": np.where(day, lw, 0).sum(0) / day.sum(0), "lw_night": np.where(night, lw, 0).sum(0) / night.sum(0),
               "sw_day": np.where(day & np.isfinite(sw), sw, 0).sum(0) / (day & np.isfinite(sw)).sum(0),
               "n_day": day.sum(0).astype(np.float32), "n_night": night.sum(0).astype(np.float32)}
    ds = xr.Dataset({k: (("lat", "lon"), v.astype(np.float32)) for k, v in out.items()}, coords={"lat": lat, "lon": lon})
    ds = ds.assign_coords(lon=lambda d: d.lon % 360).sortby("lat").sortby("lon").sel(lat=slice(-60, 60))
    assert ds.sizes["lat"] == 120 and ds.sizes["lon"] == 360
    return ds.expand_dims(time=[np.datetime64(str(date)[:10], "ns")])


def extract_lw_wn(path, date) -> xr.Dataset:
    """G101c: per 1-degree cell and UTC day, 60 S-60 N, sunlit (SZA < 90) and night (SZA >= 90) means over hours where both observed
    all-sky TOA LW and WN are present, of all_toa_lw (W m-2), all_toa_wn_filt_rad (filtered WN radiance) and all_toa_wn (unfiltered
    WN flux, W m-2); the LW bounds are G101b's corrected v1 (50-450 W m-2)."""
    f = SD(str(path), SDC.READ)
    lat = f.select("latitude")[:].astype(float); lon = f.select("longitude")[:].astype(float)
    get = lambda v: (lambda a: np.where(a > 1e30, np.nan, a).astype(np.float32))(f.select(v)[:])
    lw, wr, wf, sza = get("all_toa_lw"), get("all_toa_wn_filt_rad"), get("all_toa_wn"), get("sza_cent_footprint")
    f.end()
    ok = np.isfinite(lw) & np.isfinite(wr) & np.isfinite(wf)
    dom = (np.abs(lat) < 60)[None, :, None]                 # v1 checked within the analysis domain (G101c correction, 2026-11-27)
    ok = ok & dom
    if np.any(ok & ~np.isfinite(sza)):
        raise ValueError("LW/WN present where SZA is missing")
    if np.any(ok & ((lw < 50) | (lw > 450))) or np.any(ok & ((wr <= 0) | (wf <= 0))):
        raise ValueError("LW outside 50-450 W m-2 or non-positive WN")
    day, night = ok & (sza < 90), ok & (sza >= 90)
    out = {}
    with np.errstate(invalid="ignore"):
        for name, a in (("lw", lw), ("wnr", wr), ("wnf", wf)):
            out[f"{name}_day"] = np.where(day, a, 0).sum(0) / day.sum(0)
            out[f"{name}_night"] = np.where(night, a, 0).sum(0) / night.sum(0)
    ds = xr.Dataset({k: (("lat", "lon"), v.astype(np.float32)) for k, v in out.items()}, coords={"lat": lat, "lon": lon})
    ds = ds.assign_coords(lon=lambda d: d.lon % 360).sortby("lat").sortby("lon").sel(lat=slice(-60, 60))
    assert ds.sizes["lat"] == 120 and ds.sizes["lon"] == 360
    return ds.expand_dims(time=[np.datetime64(str(date)[:10], "ns")])
