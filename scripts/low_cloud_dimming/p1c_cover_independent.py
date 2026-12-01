"""P1-C robustness (post-hoc, labelled): cover-driven share of the SW CRE trend from an independent cloud product.

Cloud fraction: Aqua MODIS C6.1 MYD08_M3 day-time cloud fraction (MOD35/MOD06 chain, independent of the
CERES-MODIS Edition-4 cloud algorithm used by FBCT). Radiation: CERES EBAF Ed4.2.1 all-sky minus clear-sky
SW (toa_cre_sw_mon, negative = cooling; its increase is more absorbed SW, so it is used as is).
Per 1-degree cell: interannual sensitivity k = d(SW CRE)/d(CF) from OLS of detrended monthly anomalies;
cover-driven trend = k * trend(CF). Area mean 60S-60N, global-scaled; Jul 2003 - Apr 2022.
If cloud cover explained most of the SW CRE trend, cover-driven / observed would be near 1.
Caveat: k estimated from interannual co-variability includes any co-varying brightness change, so this
cover-driven estimate is an upper bound on the pure cover contribution.
Output: outputs/p1c/cover_independent.json
"""
import json
import numpy as np
import xarray as xr

from darkening.config import ROOT, RAW, OUT
from darkening.ccf import anom_detrend
from darkening.stats import area_mean, deseasonalize, linear_trend, zone_weights
from darkening import runlog

T0, T1 = "2003-07", "2022-04"


def main():
    md = xr.open_mfdataset(sorted((ROOT / "data" / "extract" / "myd08_m3x").glob("*.nc")), combine="by_coords").sel(time=slice(T0, T1))
    eb = xr.open_dataset(RAW / "ceres_ebaf_ed4.2.1" / "CERES_EBAF_Edition4.2.1_200003-202605.nc").sel(time=slice(T0, T1))
    cf = md.Cloud_Fraction_Day_Mean_Mean.assign_coords(time=eb.time).compute()
    cre = eb.toa_cre_sw_mon.compute()                # EBAF SW CRE < 0 (cooling); an increase toward 0 = more absorbed SW
    cf_dt, cf_a = anom_detrend(cf); cre_dt, cre_a = anom_detrend(cre)
    ok = cf_dt.notnull() & cre_dt.notnull()
    k = (cf_dt * cre_dt).where(ok).sum("time") / (cf_dt ** 2).where(ok).sum("time")
    t = xr.DataArray(np.arange(cf_a.time.size) / 120.0, dims="time", coords={"time": cf_a.time}); tm = t - t.mean()
    cf_tr = ((cf_a - cf_a.mean("time")) * tm).sum("time") / (tm ** 2).sum()
    cover = (k * cf_tr)
    m = (abs(eb.lat) <= 60).broadcast_like(eb.toa_cre_sw_mon.isel(time=0, drop=True))
    w = zone_weights(eb.lat); frac = float(w.where(abs(eb.lat) <= 60).sum() / w.sum())
    cover_mean = float(area_mean(cover.expand_dims(time=[0]).where(m), m).squeeze()) * frac
    s = (area_mean(cre.where(m), m) * frac)
    obs = linear_trend(deseasonalize(s).values)
    scf = area_mean(cf.where(m), m)
    cft = linear_trend(deseasonalize(scf).values)
    res = {"observed_swcre_trend_absorbed_sign": obs["slope"], "ci95": obs["ci95"], "cover_driven_trend": cover_mean,
           "cover_share": cover_mean / obs["slope"], "cloud_fraction_trend_per_dec": cft["slope"], "cf_ci95": cft["ci95"],
           "note": "cover-driven estimate is an upper bound (interannual k absorbs co-varying brightness)"}
    print(f"EBAF SW CRE trend (absorbed sign) {obs['slope']:+.3f} +- {obs['ci95']:.3f}; MODIS-CF-driven {cover_mean:+.3f} "
          f"-> cover share {res['cover_share']:.2f}; CF trend {100*cft['slope']:+.2f} +- {100*cft['ci95']:.2f} %/dec")
    out = OUT / "p1c"; out.mkdir(parents=True, exist_ok=True)
    (out / "cover_independent.json").write_text(json.dumps(res, indent=1, default=float))
    runlog.write(out / "cover_independent_log", {"modis": "data/extract/myd08_m3x", "ebaf": "data/raw/ceres_ebaf_ed4.2.1"})


if __name__ == "__main__":
    main()
