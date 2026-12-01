"""NASA MODIS-VIIRS continuity cloud product CLDPROP_M3 (v1.1, netCDF-4) -> MYD08-style monthly 1-degree fields.

Checked on CLDPROP_M3_VIIRS_SNPP.A2015182.011.2019253125112.nc (2026-10-29): one group per field with a 'Mean'
variable on (longitude, latitude), lon -179.5..179.5, lat -89.5..89.5, fill -9999. Output uses the MYD08 extract
names and grid (lat ascending, lon 0.5..359.5) so darkening.modis.droplet_number and the Stage 0b code apply as is.
Standard retrieval = MODIS 2.1 um / VIIRS 2.25 um; '_16' and '_37' = 1.6 and 3.7 um retrievals.
"""
import numpy as np
import xarray as xr

FIELDS = {"Cloud_Optical_Thickness_Liquid": "Cloud_Optical_Thickness_Liquid_Mean_Mean",
          "Cloud_Effective_Radius_Liquid": "Cloud_Effective_Radius_Liquid_Mean_Mean",
          "Cloud_Optical_Thickness_37_Liquid": "Cloud_Optical_Thickness_37_Liquid_Mean_Mean",
          "Cloud_Effective_Radius_37_Liquid": "Cloud_Effective_Radius_37_Liquid_Mean_Mean",
          "Cloud_Optical_Thickness_16_Liquid": "Cloud_Optical_Thickness_16_Liquid_Mean_Mean",
          "Cloud_Effective_Radius_16_Liquid": "Cloud_Effective_Radius_16_Liquid_Mean_Mean"}

# Ice set for G79's VIIRS cross-check (added 2026-11-24; group names checked on one granule before the full fetch).
FIELDS_I = {"Cloud_Optical_Thickness_Ice": "Cloud_Optical_Thickness_Ice_Mean_Mean",
            "Cloud_Effective_Radius_Ice": "Cloud_Effective_Radius_Ice_Mean_Mean",
            "Cloud_Water_Path_Ice": "Cloud_Water_Path_Ice_Mean_Mean",
            "Cloud_Retrieval_Fraction_Ice": "Cloud_Retrieval_Fraction_Ice_FMean"}


def extract_ice(nc_path, time) -> xr.Dataset:
    return extract(nc_path, time, FIELDS_I)


def extract(nc_path, time, fields=None) -> xr.Dataset:
    import netCDF4
    with netCDF4.Dataset(str(nc_path)) as f:
        lat = f["latitude"][:].astype(float); lon = f["longitude"][:].astype(float)
        out = {}
        for grp, name in (fields or FIELDS).items():
            g = f[grp]
            v = g["Mean"] if "Mean" in g.variables else g[list(g.variables)[0]]
            a = np.ma.filled(v[:].astype(np.float64), np.nan)
            a[a == -9999.0] = np.nan
            if v.dimensions == ("longitude", "latitude"):
                a = a.T
            out[name] = (("lat", "lon"), a.astype(np.float32))
    ds = xr.Dataset(out, coords={"lat": lat, "lon": lon}).sortby("lat")
    ds = ds.assign_coords(lon=(ds.lon % 360)).sortby("lon")
    return ds.expand_dims(time=[np.datetime64(time, "ns")])
