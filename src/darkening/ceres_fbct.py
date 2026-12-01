"""CERES FluxByCldTyp (FBCT) monthly extraction: the fields needed for low-cloud SW CRE (Ceppi et al. 2026 App. A2)."""
import netCDF4
import numpy as np
import xarray as xr

LOW = slice(0, 2)      # press_layer bins 1000-800 and 800-680 hPa (cloud-top pressure > 680 hPa)
NONLOW = slice(2, 7)


def _get(f, path):
    return np.ma.filled(f[path][:].astype(np.float64), np.nan)


def extract(nc_path, time) -> xr.Dataset:
    """Return low-cloud histograms and fluxes on the CERES grid (lat ascending, lon 0.5..359.5).

    Fields: L (od_bin x low press bins, fraction 0-1), Rcld_sw (W m-2, same bins), U (non-low cloud fraction),
    clr_sw, all_sw, insol (W m-2).
    """
    with netCDF4.Dataset(nc_path) as f:
        amt = _get(f, "Cloud_Properties_for_42_Cloud_Types/fbct_cld_amount") / 100.0
        sw = _get(f, "Fluxes_for_42_Cloud_Types/fbct_toa_sw")
        clr = _get(f, "FluxByCldTyp_Total_TOA_Fluxes/clr_toa_sw")
        allsw = _get(f, "FluxByCldTyp_Total_TOA_Fluxes/all_toa_sw")
        ins = _get(f, "FluxByCldTyp_Total_TOA_Fluxes/toa_sw_insol")
        lat = f["latitude"][:].astype(float); lon = f["longitude"][:].astype(float)
        cfg = f.ceres_configuration_code
    od = np.arange(6); pl = np.arange(2)
    ds = xr.Dataset(
        {"L": (("od_bin", "low_bin", "lat", "lon"), amt[:, LOW].astype(np.float32)),
         "Rcld_sw": (("od_bin", "low_bin", "lat", "lon"), sw[:, LOW].astype(np.float32)),
         "U": (("lat", "lon"), np.nansum(amt[:, NONLOW], axis=(0, 1), where=np.isfinite(amt[:, NONLOW])).astype(np.float32)
                * np.where(np.all(np.isnan(amt), axis=(0, 1)), np.nan, 1).astype(np.float32)),
         "clr_sw": (("lat", "lon"), clr.astype(np.float32)), "all_sw": (("lat", "lon"), allsw.astype(np.float32)),
         "insol": (("lat", "lon"), ins.astype(np.float32))},
        coords={"od_bin": od, "low_bin": pl, "lat": lat, "lon": lon})
    ds = ds.sortby("lat").assign_coords(lon=lambda d: d.lon % 360).sortby("lon")
    ds.attrs["ceres_configuration_code"] = cfg
    return ds.expand_dims(time=[np.datetime64(time, "ns")])


FULL_VARS = {  # name in output: FBCT group/variable (all 6 od bins x 7 pressure layers)
    "amount": "Cloud_Properties_for_42_Cloud_Types/fbct_cld_amount",
    "amount_liq": "Cloud_Properties_for_42_Cloud_Types/fbct_cld_amount_liq",
    "sw": "Fluxes_for_42_Cloud_Types/fbct_toa_sw",
    "od": "Cloud_Properties_for_42_Cloud_Types/fbct_cld_od",
    "lwp": "Cloud_Properties_for_42_Cloud_Types/fbct_cld_lwp",
    "re_liq": "Cloud_Properties_for_42_Cloud_Types/fbct_cld_liq_radius",
}


def extract_full(nc_path, time) -> xr.Dataset:
    """All 42 cloud types (amount in %, SW flux, mean optical depth, LWP, liquid radius) plus totals."""
    with netCDF4.Dataset(nc_path) as f:
        d = {k: (("od_bin", "press_layer", "lat", "lon"), _get(f, p).astype(np.float32)) for k, p in FULL_VARS.items()}
        for k, p in [("clr_sw", "FluxByCldTyp_Total_TOA_Fluxes/clr_toa_sw"), ("all_sw", "FluxByCldTyp_Total_TOA_Fluxes/all_toa_sw"),
                     ("insol", "FluxByCldTyp_Total_TOA_Fluxes/toa_sw_insol"), ("cldtot", "FluxByCldTyp_Total_Cloud_Properties/cldtot_amount"),
                     ("sza", "Regional_Information/sza")]:
            d[k] = (("lat", "lon"), _get(f, p).astype(np.float32))
        lat = f["latitude"][:].astype(float); lon = f["longitude"][:].astype(float)
        pl = f["press_layer"][:].astype(float); cfg = f.ceres_configuration_code
    ds = xr.Dataset(d, coords={"od_bin": np.arange(6), "press_layer": pl, "lat": lat, "lon": lon})
    ds = ds.sortby("lat").assign_coords(lon=lambda x: x.lon % 360).sortby("lon")
    ds.attrs["ceres_configuration_code"] = cfg
    return ds.expand_dims(time=[np.datetime64(time, "ns")])
