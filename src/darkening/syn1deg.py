"""CERES SYN1deg-MHour (Terra-Aqua-NOAA20, Edition4B; HDF4): monthly means for each GMT hour, 30 S-30 N.

Fields kept (W m-2): obs_all_toa_sw, obs_clr_toa_sw, toa_sw_insol, dims (hour, lat, lon). Array position p of the
gmt_hr_index axis (values 1..24) is the GMT hour [p, p+1): checked 2026-11-15 on 201601, insolation at 0.5 E is
symmetric about position 11|12 (1289, 1300 W m-2). Fill values (3.4e38) -> NaN. Grid: lat ascending -29.5..29.5,
lon 0.5..359.5 (the ScaRaB L2B grid).
"""
import numpy as np
import xarray as xr
from pyhdf.SD import SD, SDC

VARS = ("obs_all_toa_sw", "obs_clr_toa_sw", "toa_sw_insol")


def extract(path, time) -> xr.Dataset:
    f = SD(str(path), SDC.READ)
    lat = f.select("latitude")[:].astype(float); lon = f.select("longitude")[:].astype(float)
    data = {}
    for v in VARS:
        s = f.select(v)
        a = s[:].astype(np.float32)
        a = np.where(a > 1e30, np.nan, a)
        data[v] = (("hour", "lat", "lon"), a)
    f.end()
    ds = xr.Dataset(data, coords={"hour": np.arange(24), "lat": lat, "lon": lon})
    ds = ds.assign_coords(lon=lambda d: d.lon % 360).sortby("lat").sortby("lon").sel(lat=slice(-30, 30))
    assert ds.sizes["lat"] == 60 and ds.sizes["lon"] == 360 and ds.sizes["hour"] == 24
    return ds.expand_dims(time=[np.datetime64(time, "ns")])


VARS_LW = ("obs_all_toa_lw", "obs_all_toa_sw", "toa_sw_insol")


def extract_lw(path, time) -> xr.Dataset:
    """G101: observed all-sky TOA LW (and SW, insolation) for each GMT hour, 60 S-60 N; lists the file's datasets if a name is absent."""
    f = SD(str(path), SDC.READ)
    names = list(f.datasets())
    missing = [v for v in VARS_LW if v not in names]
    if missing:
        f.end(); raise KeyError(f"{missing} not in {sorted(n for n in names if 'toa' in n)}")
    lat = f.select("latitude")[:].astype(float); lon = f.select("longitude")[:].astype(float)
    data = {}
    for v in VARS_LW:
        a = f.select(v)[:].astype(np.float32)
        data[v] = (("hour", "lat", "lon"), np.where(a > 1e30, np.nan, a))
    f.end()
    ds = xr.Dataset(data, coords={"hour": np.arange(24), "lat": lat, "lon": lon})
    ds = ds.assign_coords(lon=lambda d: d.lon % 360).sortby("lat").sortby("lon").sel(lat=slice(-60, 60))
    assert ds.sizes["lat"] == 120 and ds.sizes["lon"] == 360 and ds.sizes["hour"] == 24
    return ds.expand_dims(time=[np.datetime64(time, "ns")])
