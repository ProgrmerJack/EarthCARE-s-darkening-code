"""CERES SSF Level-2 Edition 4A footprint selection for the P1-E measurement-system test (docs/analysis_plan.md).

Variable names and codings checked on CER_SSF_Aqua-FM3-MODIS_Edition4A_400403.2010011500 (2026-10-29):
imager channels 0.469/0.645/0.858 um ('Mean imager radiances over full CERES FOV'), additional 0.555/1.24/2.13 um;
'Clear/layer/overlap percent coverages' = [clear, layer 1, layer 2, overlap]; phase 1 = liquid, 2 = ice;
surface type IGBP 17 = water; time in Julian days.
"""
import numpy as np
import xarray as xr

FILL = 3.0e38
VARS = {
    "time": "Time of observation", "colat": "Colatitude of CERES FOV at surface", "lon": "Longitude of CERES FOV at surface",
    "sza": "CERES solar zenith at surface", "vza": "CERES viewing zenith at surface", "raa": "CERES relative azimuth at surface",
    "sw_rad": "CERES SW radiance - upwards", "sw_flux": "CERES SW TOA flux - upwards", "insol": "TOA Incoming Solar Radiation",
    "overcast": "All subpixel overcast cloud area percent coverage", "pw": "Precipitable water",
}
LAYER_VARS = {"tau": "Mean visible optical depth for cloud layer", "logtau": "Mean logarithm of visible optical depth for cloud layer",
              "re37": "Mean water particle radius for cloud layer (3.7)", "re21": "Mean water particle radius for cloud layer (2.1)",
              "lwp": "Mean liquid water path for cloud layer (3.7)", "ctp": "Mean cloud top pressure for cloud layer",
              "ctt": "Mean cloud top temperature for cloud layer", "phase": "Mean cloud particle phase for cloud layer (3.7)"}
IMG = "Mean imager radiances over full CERES FOV"          # channels 0.469, 0.645, 0.858 um
IMG_ADD = "Additional mean imager radiances over full CERES FOV"   # 0.555, 1.24, 2.13 um (+ 4 more columns)


def _r(f, name):
    s = f.select(name); v = s[:].astype(np.float64); a = s.attributes()
    fv = a.get("_FillValue")
    if fv is not None:
        v[v == fv] = np.nan
    v[np.abs(v) > FILL] = np.nan
    return v


def select(hdf_path) -> xr.Dataset | None:
    from pyhdf.SD import SD, SDC
    f = SD(str(hdf_path), SDC.READ)
    d = {k: _r(f, v) for k, v in VARS.items()}
    lay = {k: _r(f, v)[:, 0] for k, v in LAYER_VARS.items()}
    clo = _r(f, "Clear/layer/overlap percent coverages")
    sidx = f.select("Surface type index")[:]; spct = f.select("Surface type percent coverage")[:].astype(float)
    img = _r(f, IMG); add = _r(f, IMG_ADD)
    f.end()
    ocean = ((sidx == 17) * np.where(spct <= 100, spct, 0)).sum(1) >= 99
    lat = 90.0 - d["colat"]
    geom = (d["sza"] < 70) & (d["vza"] < 50) & (d["insol"] > 0) & np.isfinite(d["sw_rad"]) & (d["sw_rad"] > 0) & np.isfinite(img[:, 1])
    single = (clo[:, 1] >= 99) & (np.nan_to_num(clo[:, 2]) == 0) & (np.nan_to_num(clo[:, 3]) == 0)
    low = geom & ocean & (d["overcast"] >= 99) & single & (lay["phase"] <= 1.1) & (lay["ctp"] > 680) & np.isfinite(lay["tau"])
    dcc = geom & (np.abs(lat) <= 30) & (d["overcast"] >= 99) & (lay["ctt"] < 210) & (lay["tau"] > 40)
    keep = low | dcc
    if not keep.any():
        return None
    out = {k: ("fp", v[keep].astype(np.float32 if k != "time" else np.float64)) for k, v in d.items() if k != "colat"}
    out["lat"] = ("fp", lat[keep].astype(np.float32))
    out.update({k: ("fp", v[keep].astype(np.float32)) for k, v in lay.items()})
    for i, nm in enumerate(["img_0469", "img_0645", "img_0858"]):
        out[nm] = ("fp", img[keep, i].astype(np.float32))
    for i, nm in enumerate(["img_0555", "img_1240", "img_2130"]):
        out[nm] = ("fp", add[keep, i].astype(np.float32))
    out["cls"] = ("fp", np.where(low[keep], 1, 2).astype(np.int8))      # 1 = low liquid overcast, 2 = DCC
    return xr.Dataset(out)


# --- NOAA-20 FM6 + VIIRS (CER_SSF_NOAA20-FM6-VIIRS Edition1C, netCDF-4) -------------------------------------------
# Variable names and channel layout checked on CER_SSF_NOAA20-FM6-VIIRS_Edition1C_100103.2020071512 (2026-10-29).
# The imager channel set differs between day and night footprints, so channels are picked by central wavelength per
# footprint. Daytime: 0.488/0.64/0.865 um (imager channels) and 0.555/1.24/1.61 um (additional); no 2.13 um channel.
VIIRS_CH = {"img_0488": 0.488, "img_0640": 0.64, "img_0865": 0.865}
VIIRS_ADD = {"img_0555": 0.555, "img_1240": 1.24, "img_1610": 1.61}


def _pick(rad, wl, target):
    """Per-footprint radiance of the channel whose central wavelength is within 0.01 um of target (else NaN)."""
    hit = np.abs(wl - target) < 0.01
    out = np.where(hit, rad, np.nan)
    return np.nanmax(np.where(hit.any(1, keepdims=True), out, np.nan), axis=1) if out.size else out[:, 0]


def select_viirs(nc_path) -> xr.Dataset | None:
    import netCDF4, warnings
    with netCDF4.Dataset(str(nc_path)) as f:
        g = lambda p: np.ma.filled(f[p][:].astype(np.float64), np.nan)
        d = {"time": g("Time_and_Position/julian_observation_time"), "lat": g("Time_and_Position/instrument_fov_latitude"),
             "lon": g("Time_and_Position/instrument_fov_longitude"), "sza": g("Viewing_Angles/solar_zenith_angle"),
             "vza": g("Viewing_Angles/view_zenith_angle"), "raa": g("Viewing_Angles/relative_azimuth_angle"),
             "sw_rad": g("Unfiltered_Radiances/shortwave_radiance"), "sw_flux": g("TOA_and_Surface_Fluxes/toa_shortwave_flux"),
             "insol": g("TOA_and_Surface_Fluxes/toa_incoming_solar_radiation"),
             "overcast": g("Footprint_Imager_Radiance_Statistics/imager_overcast_coverage"),
             "pw": g("Full_Footprint_Area/precipitable_water")}
        c = "Cloudy_Footprint_Area/"
        lay = {"tau": g(c + "cloud_optical_depth_mean")[:, 0], "logtau": g(c + "cloud_optical_depth_log_mean")[:, 0],
               "re37": g(c + "cloud_water_particle_radius_37um_mean")[:, 0], "re21": g(c + "cloud_water_particle_radius_21um_mean")[:, 0],
               "lwp": g(c + "cloud_liquid_water_path_37um_mean")[:, 0], "ctp": g(c + "cloud_top_pressure_mean")[:, 0],
               "ctt": g(c + "cloud_top_temperature_mean")[:, 0], "phase": g(c + "cloud_particle_phase_37um_mean")[:, 0]}
        clo = g(c + "layers_coverages")
        sidx = np.ma.filled(f["Surface_Map/surface_igbp_type"][:], -1); spct = g("Surface_Map/surface_igbp_type_coverage")
        s, a = "Footprint_Imager_Radiance_Statistics/", "Additional_Footprint_Imager_Radiance_Statistics/"
        rad, wl = g(s + "imager_full_fov_radiance_mean"), g(s + "imager_central_wavelength")
        arad, awl = g(a + "imager_addl_full_fov_radiance_mean"), g(a + "imager_addl_central_wavelength")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # all-NaN rows (night footprints) give NaN by design
        img = {k: _pick(rad, wl, v) for k, v in VIIRS_CH.items()} | {k: _pick(arad, awl, v) for k, v in VIIRS_ADD.items()}
    ocean = ((sidx == 17) * np.where(spct <= 100, np.nan_to_num(spct), 0)).sum(1) >= 99
    geom = (d["sza"] < 70) & (d["vza"] < 50) & (d["insol"] > 0) & np.isfinite(d["sw_rad"]) & (d["sw_rad"] > 0) & np.isfinite(img["img_0640"])
    single = (clo[:, 1] >= 99) & (np.nan_to_num(clo[:, 2]) == 0) & (np.nan_to_num(clo[:, 3]) == 0)
    low = geom & ocean & (d["overcast"] >= 99) & single & (lay["phase"] <= 1.1) & (lay["ctp"] > 680) & np.isfinite(lay["tau"])
    dcc = geom & (np.abs(d["lat"]) <= 30) & (d["overcast"] >= 99) & (lay["ctt"] < 210) & (lay["tau"] > 40)
    keep = low | dcc
    if not keep.any():
        return None
    out = {k: ("fp", v[keep].astype(np.float32 if k != "time" else np.float64)) for k, v in (d | lay | img).items()}
    out["cls"] = ("fp", np.where(low[keep], 1, 2).astype(np.int8))      # 1 = low liquid overcast, 2 = DCC
    return xr.Dataset(out)


def select_clear(hdf_path) -> xr.Dataset | None:
    """P1-F clear-ocean footprints (Terra/Aqua Ed4A): ocean >= 99 %, clear >= 99 %, SZA < 70, VZA < 50, 60S-60N,
    sun-glint angle > 40 deg. Glint angle: cos g = cos(sza) cos(vza) + sin(sza) sin(vza) cos(raa), with the SSF
    relative azimuth as given (checked 2026-10-29 on Aqua 2010011509: footprints with g < 20 are 2.6x brighter than
    g > 40, versus 1.5x for the 180 - raa convention)."""
    from pyhdf.SD import SD, SDC
    f = SD(str(hdf_path), SDC.READ)
    d = {k: _r(f, v) for k, v in VARS.items() if k != "overcast"}
    clo = _r(f, "Clear/layer/overlap percent coverages")
    sidx = f.select("Surface type index")[:]; spct = f.select("Surface type percent coverage")[:].astype(float)
    img = _r(f, IMG)
    f.end()
    ocean = ((sidx == 17) * np.where(spct <= 100, spct, 0)).sum(1) >= 99
    lat = 90.0 - d["colat"]
    s0, s, ph = np.radians(d["sza"]), np.radians(d["vza"]), np.radians(d["raa"])
    glint = np.degrees(np.arccos(np.clip(np.cos(s0) * np.cos(s) + np.sin(s0) * np.sin(s) * np.cos(ph), -1, 1)))
    keep = (ocean & (clo[:, 0] >= 99) & (d["sza"] < 70) & (d["vza"] < 50) & (np.abs(lat) <= 60) & (glint > 40)
            & (d["insol"] > 0) & np.isfinite(d["sw_rad"]) & (d["sw_rad"] > 0) & np.isfinite(img[:, 0]))
    if not keep.any():
        return None
    out = {k: ("fp", v[keep].astype(np.float32 if k != "time" else np.float64)) for k, v in d.items() if k != "colat"}
    out["lat"] = ("fp", lat[keep].astype(np.float32)); out["glint"] = ("fp", glint[keep].astype(np.float32))
    for i, nm in enumerate(["img_0469", "img_0645", "img_0858"]):
        out[nm] = ("fp", img[keep, i].astype(np.float32))
    out["cls"] = ("fp", np.full(keep.sum(), 3, np.int8))                 # 3 = clear ocean
    return xr.Dataset(out)


# --- G55: all daytime ocean footprints in three latitude bands, with all six MODIS radiances -----------------------
# Daytime imager channel layout (checked 2026-11-17 on Terra 2010030803 and Aqua 2010030803, SZA < 80 rows):
# imager 0.469/0.645/0.858 um; additional 0.555/1.24/then 1.64 um (Terra) or 2.13 um (Aqua). The sixth channel is
# stored as img_swir; the Terra value is 1.64 um, not the 2.13 um named in the G55 registration (SSF Terra does not carry it).
ALLFP_BANDS = ((-60.0, -40.0), (-20.0, 20.0), (40.0, 60.0))


def select_allfp(hdf_path) -> xr.Dataset | None:
    """G55 footprints: ocean (water >= 99 %), SZA < 80, VZA < 60, insolation > 0, SW radiance and all six MODIS radiances
    finite and > 0, latitude within ALLFP_BANDS. No cloud-type selection. Returns None if nothing is kept."""
    from pyhdf.SD import SD, SDC
    f = SD(str(hdf_path), SDC.READ)
    d = {k: _r(f, v) for k, v in VARS.items() if k not in ("overcast", "pw")}
    lat = 90.0 - d["colat"]
    # cheap early exit on the geometry before the big arrays are read
    pre = (d["sza"] < 80) & (d["vza"] < 60) & (d["insol"] > 0) & np.isfinite(d["sw_rad"]) & (d["sw_rad"] > 0)
    inband = np.zeros(lat.shape, bool)
    for lo, hi in ALLFP_BANDS:
        inband |= (lat >= lo) & (lat <= hi)
    pre &= inband
    if not pre.any():
        f.end(); return None
    over = _r(f, "All subpixel overcast cloud area percent coverage"); clear = _r(f, "All subpixel clear area percent coverage")
    clo = _r(f, "Clear/layer/overlap percent coverages")
    sidx = f.select("Surface type index")[:]; spct = f.select("Surface type percent coverage")[:].astype(float)
    img = _r(f, IMG); add = _r(f, IMG_ADD)
    wl = _r(f, "Imager channel central wavelength"); wla = _r(f, "Additional imager channel central wavelength")
    f.end()
    ocean = ((sidx == 17) * np.where(spct <= 100, spct, 0)).sum(1) >= 99
    chans = np.column_stack([img[:, 0], add[:, 0], img[:, 1], img[:, 2], add[:, 1], add[:, 2]])
    keep = pre & ocean & np.isfinite(chans).all(1) & (chans > 0).all(1)
    if not keep.any():
        return None
    ref = np.array([0.469, 0.555, 0.645, 0.858, 1.24, np.nan]); got = np.column_stack([wl[:, 0], wla[:, 0], wl[:, 1], wl[:, 2], wla[:, 1], wla[:, 2]])[keep]
    assert np.nanmax(np.abs(got[:, :5] - ref[:5]), axis=0).max() < 0.012, "unexpected imager channel layout"
    swir = np.unique(np.round(got[:, 5], 2)); assert len(swir) == 1 and swir[0] in (1.64, 2.13), swir
    out = {k: ("fp", v[keep].astype(np.float32 if k != "time" else np.float64)) for k, v in d.items() if k != "colat"}
    out["lat"] = ("fp", lat[keep].astype(np.float32))
    for i, nm in enumerate(["img_0469", "img_0555", "img_0645", "img_0858", "img_1240", "img_swir"]):
        out[nm] = ("fp", chans[keep, i].astype(np.float32))
    out["overcast"] = ("fp", over[keep].astype(np.float32)); out["clear"] = ("fp", clear[keep].astype(np.float32))
    out["clear_layers"] = ("fp", clo[keep, 0].astype(np.float32))
    return xr.Dataset(out, attrs={"swir_um": float(swir[0])})
