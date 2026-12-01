"""Cloud-controlling factors (CCFs) from ERA5 monthly means + MERRA-2 aerosol, and local multilinear regression.

EIS and temperature advection use the published functions of Zelinka et al. 2026 (code archive, Zenodo
18896195, BSD-3 licence; data/raw/zelinka_ccf), which follow Wood & Bretherton 2006 for EIS.
CCF set (Zelinka et al. 2026): SST, EIS, T_adv (10-m wind on skin-temperature gradient), RH700, omega700,
10-m wind speed, ln(sulfate AOD).
"""
import importlib.util
import numpy as np
import pandas as pd
import xarray as xr

from .config import ROOT, RAW

_ZC = ROOT / "data" / "raw" / "zelinka_ccf" / "unzipped" / "mzelinka-CCF_analysis-1a0cddc" / "code"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, _ZC / f"{name}.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def _mid_month(t):
    t = pd.to_datetime(np.asarray(t))
    return np.array([np.datetime64(f"{x.year:04d}-{x.month:02d}-15", "ns") for x in t])


def load_era5(t0, t1):
    """ERA5 monthly single + pressure levels on the CERES 1-degree grid, lat ascending, mid-month stamps."""
    out = {}
    for kind in ("sl", "pl"):
        files = sorted((RAW / "era5_monthly").glob(f"era5_{kind}_????-????.nc"))
        if not files:
            raise FileNotFoundError(f"no ERA5 {kind} block files yet")
        ds = xr.open_mfdataset(files, combine="by_coords").rename(valid_time="time", latitude="lat", longitude="lon")
        ds = ds.drop_vars([v for v in ("expver", "number") if v in ds.coords or v in ds])
        ds = ds.assign_coords(time=_mid_month(ds.time.values)).sortby("lat")
        out[kind] = ds.sel(time=slice(t0, t1))
    return out["sl"], out["pl"]


def interp_periodic(x, grid):
    """Interpolate a lat/lon field to grid.lat/grid.lon with periodic longitude (MERRA-2 lon ends at 359.375)."""
    x = x.sortby("lon")
    wrap = x.isel(lon=0).assign_coords(lon=float(x.lon[0]) + 360.0)
    return xr.concat([x, wrap], dim="lon").interp(lat=grid.lat, lon=grid.lon)


def load_merra2_met(t0, t1, grid):
    """MERRA-2 monthly meteorology (M2TMNXSLV + M2IMNPASM extracts) interpolated to the CERES 1-degree grid."""
    ex = ROOT / "data" / "extract"
    slv = xr.open_mfdataset(sorted((ex / "m2tmnxslv").glob("*.nc")), combine="by_coords").sel(time=slice(t0, t1))
    asm = xr.open_mfdataset(sorted((ex / "m2imnpasm").glob("*.nc")), combine="by_coords").sel(time=slice(t0, t1))
    slv = interp_periodic(slv.assign_coords(time=_mid_month(slv.time.values)), grid)
    asm = interp_periodic(asm.assign_coords(time=_mid_month(asm.time.values)), grid)
    sl = xr.Dataset({"t2m": slv.T2M, "msl": slv.SLP, "u10": slv.U10M, "v10": slv.V10M, "skt": slv.TS, "sst": slv.TS,
                     "si10": np.hypot(slv.U10M, slv.V10M)})
    pl = xr.Dataset({"t": asm.T, "r": asm.RH * 100.0, "w": asm.OMEGA, "z": asm.H * 9.80665}).rename(lev="pressure_level")
    return sl, pl


def compute_ccfs(t0, t1, merra2_dir, met="era5", grid=None) -> xr.Dataset:
    """met = 'era5' (pre-registered) or 'merra2' (labelled deviation when ERA5 is unavailable)."""
    sl, pl = load_era5(t0, t1) if met == "era5" else load_merra2_met(t0, t1, grid)
    eis_mod, adv_mod = _load("calc_EIS"), _load("calc_adv")
    T700 = pl.t.sel(pressure_level=700); z700 = pl.z.sel(pressure_level=700) / 9.80665
    eis, _ = eis_mod.calc_EIS(sl.t2m, sl.msl, T700, z700)
    skt = sl.skt.load()
    _, _, tadv = adv_mod.calc_adv(sl.u10.values, sl.v10.values, skt.values, sl.lat.values, sl.lon.values)
    tadv = xr.DataArray(tadv * 86400.0, coords=skt.coords, dims=skt.dims)          # K/day
    m2 = xr.open_mfdataset(sorted(merra2_dir.glob("*.nc")), combine="by_coords").sel(time=slice(t0, t1))
    m2 = m2.assign_coords(time=_mid_month(m2.time.values))
    lnsu = interp_periodic(np.log(m2.SUEXTTAU.clip(min=1e-4)), sl)
    lnai = interp_periodic(np.log((m2.TOTEXTTAU * m2.TOTANGSTR).clip(min=1e-4)), sl)
    ccf = xr.Dataset({"SST": sl.sst, "EIS": eis, "Tadv": tadv, "RH700": pl.r.sel(pressure_level=700, drop=True),
                      "omega700": pl.w.sel(pressure_level=700, drop=True), "WS": sl.si10, "lnSAOD": lnsu, "lnAI": lnai})
    return ccf.drop_vars([c for c in ccf.coords if c not in ("time", "lat", "lon")])


def to5deg(x):
    return x.coarsen(lat=5, lon=5, boundary="trim").mean()


def anom_detrend(x):
    """Calendar-month anomalies, then linear detrend (per grid point)."""
    a = (x.groupby("time.month") - x.groupby("time.month").mean("time")).drop_vars("month")
    t = xr.DataArray(np.arange(a.time.size, dtype=float), dims="time", coords={"time": a.time})
    ok = a.notnull(); tm = t - t.where(ok).mean("time")
    s = ((a - a.mean("time")) * tm).where(ok).sum("time") / (tm ** 2).where(ok).sum("time")
    return a - a.mean("time") - s * tm, a


def local_ols(y, X):
    """Per-box OLS of y[time] on X[ccf, time] (detrended anomalies). Returns coefficients [ccf] (NaN if < 75% valid)."""
    ok = y.notnull() & X.notnull().all("ccf")
    def fit(yv, Xv, okv):
        if okv.sum() < 0.75 * okv.size:
            return np.full(Xv.shape[0], np.nan)
        A = np.column_stack([np.ones(okv.sum()), Xv[:, okv].T])
        return np.linalg.lstsq(A, yv[okv], rcond=None)[0][1:]
    return xr.apply_ufunc(fit, y, X, ok, input_core_dims=[["time"], ["ccf", "time"], ["time"]], output_core_dims=[["ccf"]],
                          vectorize=True)
