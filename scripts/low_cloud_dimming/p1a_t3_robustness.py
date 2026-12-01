"""P1-A T3 robustness — POST-HOC (added after seeing the T3 result; labelled as such per protocol).

(a) Within-cell temporal sensitivity: for each cell and low-cloud bin, regress deseasonalised and detrended
    per-type flux anomalies on in-bin tau and r_e anomalies (+ cos SZA anomaly). This removes the geographic
    confounding a cross-sectional fit can carry. Coefficients are pooled into a bin x calendar-season median and
    applied to the r_e anomalies as in T3.
(b) Instrument independence of the r_e increase: amount-weighted in-bin r_e trend of low liquid clouds,
    Terra+Aqua (MODIS) vs NOAA-20 (VIIRS) over the common months May 2018 - Apr 2022, plus NOAA-20 alone 2018-2024.
Output: outputs/p1a/t3_robustness.json
"""
import json
import numpy as np
import xarray as xr

from darkening.config import ROOT, OUT
from darkening.stats import area_mean, deseasonalize, linear_trend, zone_weights
from darkening import runlog


def load(name, t0, t1):
    ds = xr.open_mfdataset(sorted((ROOT / "data" / "extract" / name).glob("*.nc")), combine="by_coords")
    return ds.sel(time=slice(t0, t1), lat=slice(-60, 60))


def detrended_anom(x):
    a = (x.groupby("time.month") - x.groupby("time.month").mean("time")).drop_vars("month")
    t = xr.DataArray(np.arange(a.time.size, dtype=float), dims="time", coords={"time": a.time})
    tm = t - t.mean()
    slope = (a.fillna(0) * tm).sum("time") / (tm**2).where(a.notnull()).sum("time")
    return a - slope * tm - a.mean("time")


def within_cell(ds):
    low = ds.sel(press_layer=ds.press_layer[:2])
    R, tau, re = low.sw.load(), low.od.load(), low.re_liq.load()
    mu = np.cos(np.deg2rad(ds.sza)).load()
    dR, dtau, dre, dmu = detrended_anom(R), detrended_anom(tau), detrended_anom(re), detrended_anom(mu)
    ok = dR.notnull() & dtau.notnull() & dre.notnull() & dmu.notnull()
    n = ok.sum("time")
    # closed-form 3-predictor OLS per cell/bin via normal equations
    X = [dtau.where(ok, 0), dre.where(ok, 0), dmu.broadcast_like(dR).where(ok, 0)]
    y = dR.where(ok, 0)
    G = np.empty(dR.isel(time=0).shape + (3, 3)); b = np.empty(dR.isel(time=0).shape + (3,))
    for i in range(3):
        b[..., i] = (X[i] * y).sum("time").values
        for j in range(3):
            G[..., i, j] = (X[i] * X[j]).sum("time").values
    good = (n.values >= 60) & (np.linalg.cond(G) < 1e8)
    coef = np.full(b.shape, np.nan)
    coef[good] = np.linalg.solve(G[good], b[good][..., None])[..., 0]
    c_re = xr.DataArray(coef[..., 1], dims=dR.isel(time=0).dims, coords=dR.isel(time=0).coords)
    return c_re, re


def main():
    res = {"label": "post-hoc robustness of pre-registered T3"}
    ds = load("fbct42_ta_4a", "2003-07", "2022-04")
    c_re, re = within_cell(ds)
    res["within_cell_dR_dre_median_W_m2_per_um"] = float(c_re.median())
    res["within_cell_frac_negative"] = float((c_re < 0).sum() / c_re.notnull().sum())
    c_med = c_re.median(("lat", "lon"))                                # per od_bin x press_layer
    L = (ds.amount.sel(press_layer=ds.press_layer[:2]) / 100).fillna(0)
    Lc = L.groupby("time.month").mean("time").sel(month=ds["time.month"]).drop_vars("month")
    dre = (re.groupby("time.month") - re.groupby("time.month").mean("time")).drop_vars("month")
    for name, c in {"pooled_bin_median": c_med, "cellwise": c_re}.items():
        pred = -(Lc * c * dre.fillna(0)).sum(("od_bin", "press_layer")).where(ds.clr_sw.notnull())
        full_lat = xr.open_dataset(sorted((ROOT / "data" / "extract" / "fbct42_ta_4a").glob("*.nc"))[0]).lat
        w = zone_weights(full_lat); frac = float(w.where(abs(full_lat) <= 60).sum() / w.sum())
        s = (area_mean(pred) * frac).compute()
        tr = linear_trend(deseasonalize(s).values)
        res[f"predicted_from_re_{name}"] = {"slope": tr["slope"], "ci95": tr["ci95"]}
        print(f"(a) predicted brightness from r_e, within-cell sensitivity [{name}]: {tr['slope']:+.4f} +- {tr['ci95']:.4f} W m-2/dec")
    print(f"(a) within-cell dR/dre median {res['within_cell_dR_dre_median_W_m2_per_um']:+.3f} W m-2/um, "
          f"{100*res['within_cell_frac_negative']:.0f}% negative")
    for key, (name, t0, t1) in {"ta_common": ("fbct42_ta_4a", "2018-05", "2022-04"), "n20_common": ("fbct42_n20_1b", "2018-05", "2022-04"),
                                "n20_full": ("fbct42_n20_1b", "2018-05", "2024-07"), "ta_full": ("fbct42_ta_4a", "2003-07", "2022-04")}.items():
        d = load(name, t0, t1)
        low = d.sel(press_layer=d.press_layer[:2]); Lw = (low.amount_liq / 100).where(low.re_liq.notnull())
        re_low = (low.re_liq * Lw).sum(("od_bin", "press_layer"), min_count=1) / Lw.sum(("od_bin", "press_layer"), min_count=1)
        s = area_mean(re_low).compute()
        tr = linear_trend(deseasonalize(s).values)
        res[f"re_trend_{key}"] = {"slope_um_per_dec": tr["slope"], "ci95": tr["ci95"], "mean_um": float(s.mean())}
        print(f"(b) in-bin low liquid r_e trend {key:10s}: {tr['slope']:+.3f} +- {tr['ci95']:.3f} um/dec (mean {float(s.mean()):.2f})")
    out = OUT / "p1a"; out.mkdir(parents=True, exist_ok=True)
    (out / "t3_robustness.json").write_text(json.dumps(res, indent=1, default=float))
    runlog.write(out / "t3_robustness_log", {"fbct": ["data/extract/fbct42_ta_4a", "data/extract/fbct42_n20_1b"]})


if __name__ == "__main__":
    main()
