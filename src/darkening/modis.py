"""MODIS C6.1 L3 monthly (MxD08_M3) extraction and droplet-number retrieval."""
import numpy as np
import xarray as xr

# Variables kept from each MxD08_M3 granule (2.1-um retrievals unless noted).
VARS = [
    "Cloud_Optical_Thickness_Liquid_Mean_Mean", "Cloud_Effective_Radius_Liquid_Mean_Mean",
    "Cloud_Effective_Radius_37_Liquid_Mean_Mean", "Cloud_Optical_Thickness_37_Liquid_Mean_Mean",
    "Cloud_Water_Path_Liquid_Mean_Mean", "Cloud_Retrieval_Fraction_Liquid_FMean",
    "Cloud_Retrieval_Fraction_Liquid_Pixel_Counts", "Cloud_Fraction_Mean_Mean", "Cloud_Fraction_Day_Mean_Mean",
    "Aerosol_Optical_Depth_Land_Ocean_Mean_Mean", "AOD_550_Dark_Target_Deep_Blue_Combined_Mean_Mean",
]
# Extended set for cloud-inhomogeneity tests (names/scaling checked on MYD08_M3.A2010001, 2026-10-29).
# Log_Mean is the mean of daily log10(tau) means (stored with add_offset 2000, scale 0.001).
VARS_X = VARS + [
    "Cloud_Optical_Thickness_Liquid_Log_Mean_Mean", "Cloud_Optical_Thickness_Liquid_Std_Deviation_Mean",
    "Cloud_Optical_Thickness_37_Liquid_Std_Deviation_Mean", "Cloud_Effective_Radius_37_Liquid_Std_Deviation_Mean",
    "Cloud_Water_Path_Liquid_Std_Deviation_Mean",
]

# Ice and phase set for G79-Ice (added 2026-11-24; names checked on a 2010 granule before the full fetch).
VARS_I = [
    "Cloud_Optical_Thickness_Ice_Mean_Mean", "Cloud_Effective_Radius_Ice_Mean_Mean", "Cloud_Water_Path_Ice_Mean_Mean",
    "Cloud_Retrieval_Fraction_Ice_FMean", "Cloud_Retrieval_Fraction_Liquid_FMean", "Cloud_Retrieval_Fraction_Undetermined_FMean",
    "Cloud_Optical_Thickness_Ice_Log_Mean_Mean", "Cloud_Fraction_Day_Mean_Mean", "Cloud_Top_Pressure_Day_Mean_Mean",
]


def extract(hdf_path, time, variables=None) -> xr.Dataset:
    """Read VARS from an MxD08_M3 HDF4 file, apply scale/offset/fill, return on CERES grid
    (lat ascending -89.5..89.5, lon 0.5..359.5)."""
    from pyhdf.SD import SD, SDC
    f = SD(str(hdf_path), SDC.READ)
    lat = f.select("YDim")[:].astype(float)
    lon = f.select("XDim")[:].astype(float)
    out = {}
    for v in (variables or VARS):
        s = f.select(v); a = s.attributes(); raw = s[:].astype(float)
        bad = (raw == a["_FillValue"])
        if "valid_range" in a:
            lo, hi = a["valid_range"]; bad |= (raw < lo) | (raw > hi)
        val = a.get("scale_factor", 1.0) * (raw - a.get("add_offset", 0.0))
        val[bad] = np.nan
        out[v] = (("lat", "lon"), val.astype(np.float32))
    f.end()
    ds = xr.Dataset(out, coords={"lat": lat, "lon": lon}).sortby("lat")
    ds = ds.assign_coords(lon=(ds.lon % 360)).sortby("lon")
    return ds.expand_dims(time=[np.datetime64(time, "ns")])


def _gamma_m(T, P):
    """Saturated (moist) adiabatic lapse rate, K/m, standard form with Bolton (1980) e_s."""
    g, cp, Rd, eps, Lv = 9.81, 1004.0, 287.04, 0.622, 2.501e6
    es = 611.2 * np.exp(17.67 * (T - 273.15) / (T - 29.65))
    rs = eps * es / (P - es)
    return g * (1 + Lv * rs / (Rd * T)) / (cp + Lv**2 * rs * eps / (Rd * T**2))


def condensation_rate(T=283.0, P=85000.0):
    """c_w (kg m-4), Grosvenor et al. 2018 eq. 14: rho_a * cp/Lv * (Gamma_m - Gamma_d), magnitude."""
    cp, Lv, g, Rd = 1004.0, 2.501e6, 9.81, 287.04
    rho_a = P / (Rd * T)
    return rho_a * cp / Lv * (g / cp - _gamma_m(T, P))


def droplet_number(tau, re_um, k=0.8, f_ad=1.0, T=283.0, P=85000.0, q_ext=2.0, rho_w=1000.0):
    """N_d in cm-3 from Grosvenor et al. 2018 (Rev. Geophys. 56:409) eq. 11.

    Defaults follow that paper's stated choices (k = 0.8, f_ad = 1, c_w at T = 283 K, P = 850 hPa; Q_ext = 2).
    """
    re = re_um * 1e-6
    cw = condensation_rate(T, P)
    nd = np.sqrt(5) / (2 * np.pi * k) * (f_ad * cw * tau / (q_ext * rho_w * re**5)) ** 0.5
    return nd * 1e-6
