"""Fetch the ERA5 land-sea mask (time-invariant) at 0.25 deg. Output: data/raw/era5_invariant/era5_lsm.nc"""
import cdsapi
from darkening.config import RAW, secret

out = RAW / "era5_invariant" / "era5_lsm.nc"
out.parent.mkdir(parents=True, exist_ok=True)
c = cdsapi.Client(url="https://cds.climate.copernicus.eu/api", key=secret("CDSAPI_KEY"), quiet=True)
c.retrieve("reanalysis-era5-single-levels",
           {"product_type": ["reanalysis"], "variable": ["land_sea_mask"], "year": ["2020"], "month": ["01"],
            "day": ["01"], "time": ["00:00"], "data_format": "netcdf", "download_format": "unarchived"},
           str(out))
out.chmod(0o444)
print(out)
