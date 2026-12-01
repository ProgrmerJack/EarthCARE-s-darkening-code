"""MERRA-2 monthly 2-D aerosol diagnostics (M2TMNXAER) extraction."""
import numpy as np
import xarray as xr

# Names checked against MERRA2_300.tavgM_2d_aer_Nx.201001.nc4 (2026-10-29).
VARS = ["SUEXTTAU", "TOTEXTTAU", "TOTANGSTR", "SO4SMASS", "SSEXTTAU", "OCEXTTAU", "BCEXTTAU", "DUEXTTAU"]


def extract(nc_path, time) -> xr.Dataset:
    """Keep VARS at native 0.5 x 0.625 deg; lon converted to 0..360 ascending."""
    with xr.open_dataset(nc_path, engine="netcdf4") as ds:
        out = ds[VARS].load()
    out = out.isel(time=0, drop=True) if "time" in out.dims else out
    out = out.assign_coords(lon=(out.lon % 360).round(4) % 360).sortby("lon").sortby("lat")
    return out.expand_dims(time=[np.datetime64(time, "ns")])


# Meteorology for CCFs (names checked on MERRA2_300.*.201001.nc4, 2026-10-29).
SLV_VARS = ["T2M", "SLP", "U10M", "V10M", "TS", "TQV", "T850", "Q850"]
ASM_VARS = ["T", "RH", "OMEGA", "H"]
ASM_LEVELS = [1000.0, 850.0, 700.0]


def _tidy(out, time):
    out = out.isel(time=0, drop=True) if "time" in out.dims else out
    out = out.assign_coords(lon=(out.lon % 360).round(4) % 360).sortby("lon").sortby("lat")
    return out.expand_dims(time=[np.datetime64(time, "ns")])


def extract_slv(nc_path, time) -> xr.Dataset:
    with xr.open_dataset(nc_path, engine="netcdf4") as ds:
        return _tidy(ds[SLV_VARS].load(), time)


def extract_asm(nc_path, time) -> xr.Dataset:
    with xr.open_dataset(nc_path, engine="netcdf4") as ds:
        return _tidy(ds[ASM_VARS].sel(lev=ASM_LEVELS).load(), time)
