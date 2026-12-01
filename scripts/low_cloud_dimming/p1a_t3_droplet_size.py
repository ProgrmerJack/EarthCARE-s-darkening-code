"""P1-A T3: how much of the low-cloud fixed-tau darkening can larger droplets explain?

Pre-registered (docs/analysis_plan.md P1-A): estimate dR_b/dr_e at fixed bin by cross-sectional regression
across cells within each (bin, calendar month), holding in-bin tau at its observed value, then apply it to
the observed in-bin r_e change. Specification detail added at implementation (labelled, not post-hoc w.r.t.
outcomes): cos(solar zenith angle) is a covariate, because per-type flux depends strongly on insolation
geometry across cells. Regression: R_b = a + c1*tau_b + c2*r_e,b + c3*cos(sza), pooled over 60S-60N cells
and years, Jul 2003 - Apr 2022, Terra+Aqua FBCT Ed4A, liquid low clouds (amount_liq > 0).
Predicted brightness contribution (CRE positive down): -sum_b L_clim,b * c2(b, month) * d r_e,b (anomaly).
Output: outputs/p1a/t3_droplet_size.json
"""
import json
import numpy as np
import xarray as xr

from darkening.config import ROOT, OUT
from darkening.stats import area_mean, deseasonalize, linear_trend, zone_weights
from darkening import runlog

T0, T1 = "2003-07", "2022-04"


def main():
    ds = xr.open_mfdataset(sorted((ROOT / "data" / "extract" / "fbct42_ta_4a").glob("*.nc")), combine="by_coords")
    ds = ds.sel(time=slice(T0, T1), lat=slice(-60, 60))
    low = ds.sel(press_layer=ds.press_layer[:2])
    R = low.sw.load(); tau = low.od.load(); re = low.re_liq.load(); amt = (low.amount_liq / 100).load()
    L = (low.amount / 100).fillna(0).load()
    mu = np.cos(np.deg2rad(ds.sza)).load()
    month = ds["time.month"].values
    c2 = xr.full_like(R.isel(time=slice(0, 12), lat=0, lon=0, drop=True).rename(time="month"), np.nan).assign_coords(month=np.arange(1, 13))
    stats = []
    for m in range(1, 13):
        sel = month == m
        for ib in range(R.od_bin.size):
            for ip in range(R.press_layer.size):
                y = R.isel(time=sel, od_bin=ib, press_layer=ip).values.ravel()
                x1 = tau.isel(time=sel, od_bin=ib, press_layer=ip).values.ravel()
                x2 = re.isel(time=sel, od_bin=ib, press_layer=ip).values.ravel()
                x3 = np.broadcast_to(mu.isel(time=sel).values, R.isel(time=sel, od_bin=ib, press_layer=ip).shape).ravel()
                a = amt.isel(time=sel, od_bin=ib, press_layer=ip).values.ravel()
                ok = np.isfinite(y) & np.isfinite(x1) & np.isfinite(x2) & np.isfinite(x3) & (a > 0)
                if ok.sum() < 200:
                    continue
                X = np.column_stack([np.ones(ok.sum()), x1[ok], x2[ok], x3[ok]])
                beta, *_ = np.linalg.lstsq(X, y[ok], rcond=None)
                c2[m - 1, ib, ip] = beta[2]
                stats.append({"month": m, "od_bin": ib, "press_layer": float(R.press_layer[ip]), "n": int(ok.sum()),
                              "dR_dre_W_m2_per_um": float(beta[2])})
    c2_t = c2.sel(month=ds["time.month"]).drop_vars("month")
    dre = (re.groupby("time.month") - re.groupby("time.month").mean("time")).drop_vars("month")
    Lc = (L.groupby("time.month").mean("time")).sel(month=ds["time.month"]).drop_vars("month")
    pred = -(Lc * c2_t * dre.fillna(0)).sum(("od_bin", "press_layer")).where(ds.clr_sw.notnull())
    lat_ok = (abs(ds.lat) <= 60).broadcast_like(ds.clr_sw.isel(time=0, drop=True))
    full = xr.open_dataset(sorted((ROOT / "data" / "extract" / "fbct42_ta_4a").glob("*.nc"))[0])
    w = zone_weights(full.lat); frac = float(w.where(abs(full.lat) <= 60).sum() / w.sum())
    s = (area_mean(pred.where(lat_ok), lat_ok) * frac).compute()
    tr = linear_trend(deseasonalize(s).values)
    c2v = np.array([d["dR_dre_W_m2_per_um"] for d in stats])
    res = {"predicted_brightness_from_re_W_m2_dec": tr["slope"], "ci95": tr["ci95"],
           "dR_dre_median_W_m2_per_um": float(np.median(c2v)), "dR_dre_frac_negative": float((c2v < 0).mean()),
           "n_regressions": len(stats), "regressions": stats, "period": [T0, T1],
           "compare_brightness_term": 0.189}
    print(f"predicted brightness contribution from in-bin r_e change: {tr['slope']:+.4f} +- {tr['ci95']:.4f} W m-2/dec "
          f"(brightness term 0.189); median dR/dre {np.median(c2v):+.3f} W m-2/um, {100*(c2v<0).mean():.0f}% negative, {len(stats)} fits")
    out = OUT / "p1a"; out.mkdir(parents=True, exist_ok=True)
    (out / "t3_droplet_size.json").write_text(json.dumps(res, indent=1, default=float))
    runlog.write(out / "t3_log", {"fbct": "data/extract/fbct42_ta_4a"})


if __name__ == "__main__":
    main()
