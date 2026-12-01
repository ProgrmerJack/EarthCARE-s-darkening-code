"""AIRS v7 and CLIMCAPS v2 monthly L3 extracts: lower-tropospheric temperature for the EIS ensemble of Ceppi et al. 2026
(roadmap G5; their AIRS and CLIMCAPS members combine T700 from these products with ERA5 surface fields).

Names and levels checked 2026-10-30 on AIRS.2010.07.01.L3.RetStd_IR031.v7.0.3.0 (AIRS3STM 7.0: 24 standard levels,
index 3 = 700 hPa; fill -9999; Latitude 89.5 -> -89.5) and SNDR.AQUA.AIRS.20100701.M01.L3_CLIMCAPS_QCC.std.v02_38
(SNDRAQIL3CMCCP 2: 100 levels in Pa, 683.7 and 706.6 hPa bracket 700; orbit_pass 13.5 / 1.5 local hour).
"""
import numpy as np
import xarray as xr

AIRS_LEVELS = slice(0, 4)                 # 1000, 925, 850, 700 hPa
AIRS_VARS = ["Temperature_A", "Temperature_D", "Temperature_A_ct", "Temperature_D_ct",
             "SurfAirTemp_A", "SurfAirTemp_D", "SurfSkinTemp_A", "SurfSkinTemp_D"]
CLIMCAPS_PMIN, CLIMCAPS_PMAX = 655e2, 960e2    # keep the levels around 700 hPa (Pa)
LATMAX = 60.0                                   # analysis domain 60S-60N


def extract_airs(path, time) -> xr.Dataset:
    from pyhdf.SD import SD, SDC
    f = SD(str(path), SDC.READ)
    lat = f.select("Latitude")[:][:, 0].astype(np.float32); lon = f.select("Longitude")[:][0, :].astype(np.float32)
    plev = f.select("StdPressureLev:ascending")[:][AIRS_LEVELS].astype(np.float32)
    out = {}
    for v in AIRS_VARS:
        a = f.select(v)[:].astype(np.float32)
        if not v.endswith("_ct"):
            a[a == -9999.0] = np.nan
        out[v] = (("plev", "lat", "lon"), a[AIRS_LEVELS]) if a.ndim == 3 else (("lat", "lon"), a)
    f.end()
    if not np.isclose(plev[3], 700.0):
        raise ValueError(f"AIRS level 3 is {plev[3]} hPa, expected 700")
    ds = xr.Dataset(out, coords={"plev": plev, "lat": lat, "lon": lon})
    return ds.where(np.abs(ds.lat) <= LATMAX, drop=True).expand_dims(time=[np.datetime64(time, "ns")])


def extract_climcaps(path, time) -> xr.Dataset:
    import netCDF4
    with netCDF4.Dataset(str(path)) as f:
        p = f["air_pres"][:].astype(np.float64)
        k = np.where((p >= CLIMCAPS_PMIN) & (p <= CLIMCAPS_PMAX))[0]
        g = lambda v, *idx: np.ma.filled(f[v][idx] if idx else f[v][:], np.nan).astype(np.float32)
        out = {"air_temp": (("orbit_pass", "plev", "lat", "lon"), g("air_temp", slice(None), k)),
               "air_temp_nobs": (("orbit_pass", "plev", "lat", "lon"), np.ma.filled(f["nobs/air_temp_nobs"][:, k], 0).astype(np.int16)),
               "surf_air_temp": (("orbit_pass", "lat", "lon"), g("surf_air_temp")),
               "surf_temp": (("orbit_pass", "lat", "lon"), g("surf_temp"))}
        coords = {"orbit_pass": f["orbit_pass"][:].astype(np.float32), "plev": (p[k] / 100).astype(np.float32),
                  "lat": f["lat"][:].astype(np.float32), "lon": f["lon"][:].astype(np.float32)}
    if not (coords["plev"].min() < 700 < coords["plev"].max()):
        raise ValueError("CLIMCAPS levels kept do not bracket 700 hPa")
    ds = xr.Dataset(out, coords=coords)
    return ds.sel(lat=ds.lat[np.abs(ds.lat) <= LATMAX]).expand_dims(time=[np.datetime64(time, "ns")])
