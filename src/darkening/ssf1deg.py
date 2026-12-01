"""CERES SSF1deg-Month (Terra-only or Aqua-only, Edition4A; HDF4) monthly regional fields, 60 S-60 N.

Fields kept (W m-2, monthly means on the 1-degree grid): all_toa_sw_reg, clr_toa_sw_reg, toa_sw_insol_reg (+ number of SW obs
and clear obs). Fill values (3.4e38) -> NaN. Grid: lat ascending -59.5..59.5, lon 0.5..359.5.
"""
import numpy as np
import xarray as xr
from pyhdf.SD import SD, SDC

VARS = ("all_toa_sw_reg", "clr_toa_sw_reg", "toa_sw_insol_reg", "num_sw_obs_reg", "num_clr_sw_obs_reg")


def extract(path, time) -> xr.Dataset:
    f = SD(str(path), SDC.READ)
    lat = f.select("latitude")[:].astype(float); lon = f.select("longitude")[:].astype(float)
    data = {}
    for v in VARS:
        s = f.select(v)
        a = s[:].astype(np.float32)
        fv = s.attributes().get("_FillValue")
        if fv is not None:
            a = np.where(a >= np.float32(fv) * 0.99, np.nan, a) if fv > 1e30 else np.where(a == np.float32(fv), np.nan, a)
        data[v] = (("lat", "lon"), a)
    f.end()
    ds = xr.Dataset(data, coords={"lat": lat, "lon": lon})
    ds = ds.assign_coords(lon=lambda d: d.lon % 360).sortby("lat").sortby("lon").sel(lat=slice(-60, 60))
    assert ds.sizes["lat"] == 120 and ds.sizes["lon"] == 360
    return ds.expand_dims(time=[np.datetime64(time, "ns")])
