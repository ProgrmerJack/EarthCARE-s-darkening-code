"""Grid helpers shared across analyses."""
import numpy as np
import xarray as xr

from .config import RAW


def land_fraction_1deg() -> xr.DataArray:
    """ERA5 land-sea mask averaged onto the CERES 1-degree grid (cell centres at x.5).

    Each 1-degree cell [i, i+1) averages the 4x4 ERA5 0.25-degree points with i <= x < i+1.
    """
    lsm = xr.open_dataset(RAW / "era5_invariant" / "era5_lsm.nc")["lsm"].isel(valid_time=0, drop=True)
    lsm = lsm.drop_vars([c for c in lsm.coords if c not in ("latitude", "longitude")])
    lsm = lsm.sel(latitude=slice(89.75, -90.0)).sortby("latitude")       # 720 rows, -89.75..89.75 -> drop -90
    lsm = lsm.isel(latitude=slice(1, None)) if lsm.latitude.size == 720 and lsm.latitude[0] == -90 else lsm
    lat_bin = np.floor(lsm.latitude.values) + 0.5
    lon_bin = np.floor(lsm.longitude.values) + 0.5
    frac = lsm.assign_coords(lat=("latitude", lat_bin), lon=("longitude", lon_bin)) \
              .groupby("lat").mean("latitude").groupby("lon").mean("longitude")
    return frac.rename("land_fraction")
