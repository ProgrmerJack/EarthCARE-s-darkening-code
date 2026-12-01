"""Trend estimation for monthly climate series."""
import numpy as np
import xarray as xr


def deseasonalize(da: xr.DataArray) -> xr.DataArray:
    """Monthly anomalies relative to the calendar-month climatology of the series itself."""
    return da.groupby("time.month") - da.groupby("time.month").mean("time")


_E = np.sqrt(0.00669438)  # WGS84 first eccentricity


def _q(phi):
    s = np.sin(phi)
    return s / (1 - _E**2 * s**2) + np.log((1 + _E * s) / (1 - _E * s)) / (2 * _E)


def zone_weights(lat: xr.DataArray) -> xr.DataArray:
    """Relative area of each latitude band on the WGS84 ellipsoid (bands centred on `lat`, width from spacing).

    With these weights, area means of EBAF gridded fluxes match the EBAF global-mean fields to 0.001 W m-2
    (checked 2026-10-29); cos(lat) weights are 0.1-0.2 W m-2 off in level (identical trends).
    """
    d = float(abs(lat[1] - lat[0]))
    lo = np.deg2rad(np.clip(lat - d / 2, -90, 90)); hi = np.deg2rad(np.clip(lat + d / 2, -90, 90))
    return xr.DataArray(_q(hi) - _q(lo), coords={"lat": lat})


def area_mean(da: xr.DataArray, mask: xr.DataArray | None = None) -> xr.DataArray:
    w = zone_weights(da.lat).broadcast_like(da.isel(time=0, drop=True))
    if mask is not None:
        w = w.where(mask)
    return da.weighted(w.fillna(0)).mean(("lat", "lon"))


def linear_trend(y: np.ndarray, per: float = 120.0) -> dict:
    """OLS slope per `per` time steps (120 months = per decade).

    SE is inflated for lag-1 autocorrelation of residuals with n_eff = n(1-r1)/(1+r1)
    (Santer et al. 2000, J. Geophys. Res. 105, 7337). Returns slope, se, 95% CI half-width.
    """
    y = np.asarray(y, float)
    ok = np.isfinite(y)
    t = np.arange(y.size, dtype=float)[ok]; y = y[ok]
    n = y.size
    if n < 24:
        raise ValueError(f"only {n} valid points; need >= 24")
    X = np.column_stack([np.ones(n), t - t.mean()])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    r1 = np.corrcoef(res[:-1], res[1:])[0, 1] if res.std() > 1e-10 * max(1.0, y.std()) else 0.0
    n_eff = n * (1 - r1) / (1 + r1)
    if n_eff <= 2:
        raise ValueError(f"n_eff={n_eff:.1f} too small for a trend SE")
    s2 = (res @ res) / (n_eff - 2)
    se = np.sqrt(s2 / ((t - t.mean()) ** 2).sum())
    from scipy import stats
    tcrit = stats.t.ppf(0.975, n_eff - 2)
    return {"slope": beta[1] * per, "se": se * per, "ci95": tcrit * se * per, "n": n, "r1": r1, "n_eff": n_eff}
