"""P1-A T6 (post-hoc, pre-specified in docs/analysis_plan.md before data were examined): cloud inhomogeneity.

Hypothesis: low clouds became more horizontally heterogeneous, which lowers reflected flux at fixed mean
optical depth (plane-parallel albedo bias), producing the FBCT fixed-tau darkening.
chi = 10**<log10 tau> / <tau> for liquid clouds from Aqua MODIS C6.1 monthly L3 (MYD08_M3; the monthly
'Mean of Daily Log Mean' and 'Mean of Daily Mean' are used, so chi is a monthly-mean approximation).
Tests: (i) trend of the chi area mean, ocean 60S-60N; (ii) pattern correlation of chi-trend and FBCT
brightness-trend maps on 5-degree ocean boxes; (iii) within-cell temporal regression of the FBCT brightness
anomaly on the chi anomaly (both deseasonalised and detrended), applied to the chi anomalies, giving the
predicted brightness contribution. Decision: chi declines significantly and (iii) >= 30% of brightness term.
Period Jul 2003 - Apr 2022 (before Aqua orbit drift). Output: outputs/p1a/t6_inhomogeneity.json
"""
import json, sys
import numpy as np
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(__import__("pathlib").Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
from stage0c_diag_decomposition import decompose
from p1a_t5_fingerprints import trend_map, to5
from darkening.config import ROOT, OUT
from darkening.grids import land_fraction_1deg
from darkening.stats import area_mean, deseasonalize, linear_trend, zone_weights
from darkening import runlog

T0, T1 = "2003-07", "2022-04"
BRIGHT = 0.189


def detrend(a):
    t = xr.DataArray(np.arange(a.time.size, dtype=float), dims="time", coords={"time": a.time})
    ok = a.notnull(); tm = t - t.where(ok).mean("time")
    s = ((a - a.mean("time")) * tm).where(ok).sum("time") / (tm**2).where(ok).sum("time")
    return a - a.mean("time") - s * tm


def main():
    md = xr.open_mfdataset(sorted((ROOT / "data" / "extract" / "myd08_m3x").glob("myd08_m3x_*.nc")), combine="by_coords").sel(time=slice(T0, T1))
    chi = (10 ** md.Cloud_Optical_Thickness_Liquid_Log_Mean_Mean / md.Cloud_Optical_Thickness_Liquid_Mean_Mean).where(lambda x: (x > 0) & (x <= 1.05))
    ocean = (land_fraction_1deg() < 0.5) & (abs(md.lat) <= 60)
    fb = xr.open_mfdataset(sorted((ROOT / "data" / "extract" / "fbct42_ta_4a").glob("*.nc")), combine="by_coords").sel(time=slice(T0, T1))
    terms = decompose(fb); terms.pop("_n_flux_filled")
    bright = terms["brightness"]
    chi = chi.assign_coords(time=bright.time)                       # both monthly, same months
    res = {}
    s = area_mean(chi.where(ocean), ocean).compute()
    tr = linear_trend(deseasonalize(s).values)
    res["chi_trend_per_dec"] = {"slope": tr["slope"], "ci95": tr["ci95"], "mean": float(s.mean())}
    print(f"(i) chi trend {tr['slope']:+.4f} +- {tr['ci95']:.4f} per dec (mean {float(s.mean()):.3f})")
    cmap = to5(trend_map(chi).where(ocean)).compute()
    bmap = to5(xr.open_dataarray(OUT / "stage0" / "brightness_trend_map.nc").where(ocean)).compute()
    ok = cmap.notnull() & bmap.notnull()
    r = float(np.corrcoef(cmap.values[ok.values], bmap.values[ok.values])[0, 1])
    res["pattern_correlation_chi_trend_vs_brightness_trend"] = r
    print(f"(ii) pattern correlation chi-trend vs brightness-trend: {r:+.3f} (n={int(ok.sum())} boxes)")
    da = detrend(deseasonalize(chi)).compute(); db = detrend(deseasonalize(bright)).compute()
    okc = da.notnull() & db.notnull()
    beta = ((da * db).where(okc).sum("time") / (da**2).where(okc).sum("time")).where(okc.sum("time") >= 60)
    pred = (beta * deseasonalize(chi)).where(ocean)
    w = zone_weights(fb.lat); frac = float(w.where(abs(fb.lat) <= 60).sum() / w.sum())
    sp = (area_mean(pred, ocean) * frac).compute()
    trp = linear_trend(sp.values)
    sb = (area_mean(bright.where(ocean), ocean) * frac).compute()
    trb = linear_trend(deseasonalize(sb).values)
    res["within_cell_dB_dchi_median_W_m2"] = float(beta.median())
    res["predicted_brightness_from_chi_ocean"] = {"slope": trp["slope"], "ci95": trp["ci95"]}
    res["brightness_ocean_same_domain"] = {"slope": trb["slope"], "ci95": trb["ci95"]}
    res["share"] = trp["slope"] / trb["slope"]
    res["decision_met"] = bool((tr["slope"] + tr["ci95"] < 0) and res["share"] >= 0.30)
    print(f"(iii) predicted brightness from chi {trp['slope']:+.4f} +- {trp['ci95']:.4f} vs brightness (ocean) {trb['slope']:+.3f}; "
          f"share {res['share']:.2f}; median dB/dchi {res['within_cell_dB_dchi_median_W_m2']:+.2f}; decision met: {res['decision_met']}")
    out = OUT / "p1a"; out.mkdir(parents=True, exist_ok=True)
    (out / "t6_inhomogeneity.json").write_text(json.dumps(res, indent=1, default=float))
    runlog.write(out / "t6_log", {"modis": "data/extract/myd08_m3x", "fbct": "data/extract/fbct42_ta_4a"})


if __name__ == "__main__":
    main()
