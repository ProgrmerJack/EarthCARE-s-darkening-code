"""P1-B: CCF attribution of each low-cloud SW component (pre-registered in docs/analysis_plan.md).

Targets: low-cloud SW CRE components from stage0c_diag_decomposition.decompose() (total, amount, brightness,
clear_sky), Terra+Aqua FBCT, Jul 2003 - Apr 2022, ocean 60S-60N, averaged to 5-degree boxes.
Predictors: SST, EIS, Tadv, RH700, omega700, WS (ERA5) + aerosol variable (main: ln MERRA-2 sulfate AOD;
pre-listed variants: ln aerosol index; MODIS 3.7-um N_d).
Method (Zelinka et al. 2026 style): per-box OLS on detrended monthly anomalies; trend reconstruction =
sum_i coef_i * trend(CCF_i) per box, area-weighted; out-of-sample skill from leave-5-years-out predictions.
Decision (pre-registered): CCF out-of-sample reconstruction of the observed brightness-term trend < 50 % ->
CCF cannot explain it; flips of sign across the pre-listed variants -> not robust.
Output: outputs/p1b/ccf_components.json
"""
import json, sys
import numpy as np
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(__import__("pathlib").Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
from stage0c_diag_decomposition import decompose
from darkening.config import ROOT, OUT
from darkening.ccf import compute_ccfs, to5deg, anom_detrend, local_ols
from darkening.grids import land_fraction_1deg
from darkening.modis import droplet_number
from darkening.stats import linear_trend, zone_weights
from darkening import runlog

T0, T1 = "2003-07", "2022-04"
MET = ["SST", "EIS", "Tadv", "RH700", "omega700", "WS"]


def box_trend(a):
    """Per-box OLS slope per decade of monthly anomalies."""
    t = xr.DataArray(np.arange(a.time.size) / 120.0, dims="time", coords={"time": a.time})
    ok = a.notnull(); tm = t - t.where(ok).mean("time")
    return ((a - a.mean("time")) * tm).where(ok).sum("time") / (tm ** 2).where(ok).sum("time")


def wmean(x, frac):
    w = zone_weights(x.lat).broadcast_like(x)
    return float((x * w).sum() / w.where(x.notnull()).sum()) * frac


def run(targets, X_dt, X_a, frac, years):
    names = list(X_dt.ccf.values)
    coef_all = {k: local_ols(v[0], X_dt).compute() for k, v in targets.items()}
    res = {}
    for k, (y_dt, y_a) in targets.items():
        c = coef_all[k]
        contrib = {n: wmean((c.sel(ccf=n) * box_trend(X_a.sel(ccf=n))), frac) for n in names}
        obs = wmean(box_trend(y_a), frac)
        # out-of-sample: leave target year +-2 out, predict the target year's detrended anomalies
        pred = xr.full_like(y_dt, np.nan)
        for yr in years:
            keep = ~y_dt["time.year"].isin(range(yr - 2, yr + 3))
            cy = local_ols(y_dt.where(keep), X_dt.where(keep)).compute()
            sel = y_dt["time.year"] == yr
            pred = xr.where(sel, (cy * X_dt).sum("ccf", min_count=1), pred)
        w = zone_weights(y_dt.lat).broadcast_like(y_dt.isel(time=0, drop=True))
        so = (y_dt * w).sum(("lat", "lon")) / w.where(y_dt.isel(time=0).notnull()).sum()
        sp = (pred * w).sum(("lat", "lon")) / w.where(pred.isel(time=0).notnull()).sum()
        ok = np.isfinite(so.values) & np.isfinite(sp.values)
        r = float(np.corrcoef(so.values[ok], sp.values[ok])[0, 1])
        res[k] = {"observed_trend": obs, "reconstructed_trend": float(sum(contrib.values())),
                  "contributions": contrib, "oos_r_detrended_monthly_area_mean": r,
                  "reconstructed_fraction": float(sum(contrib.values()) / obs) if obs else None}
    return res


def main():
    fb = xr.open_mfdataset(sorted((ROOT / "data" / "extract" / "fbct42_ta_4a").glob("*.nc")), combine="by_coords").sel(time=slice(T0, T1))
    full_lat = fb.lat
    w = zone_weights(full_lat); frac = float(w.where(abs(full_lat) <= 60).sum() / w.sum())
    terms = decompose(fb); terms.pop("_n_flux_filled")
    ocean = (land_fraction_1deg() < 0.5) & (abs(fb.lat) <= 60)
    met = "merra2" if "--merra2" in sys.argv else "era5"
    ccf = compute_ccfs(T0, T1, ROOT / "data" / "extract" / "m2tmnxaer", met=met, grid=fb)
    ccf = ccf.assign_coords(time=fb.time)
    md = xr.open_mfdataset(sorted((ROOT / "data" / "extract" / "myd08_m3x").glob("*.nc")), combine="by_coords").sel(time=slice(T0, T1))
    nd = np.log(droplet_number(md.Cloud_Optical_Thickness_37_Liquid_Mean_Mean, md.Cloud_Effective_Radius_37_Liquid_Mean_Mean))
    ccf["lnNd"] = nd.assign_coords(time=fb.time)
    targets = {}
    for k in ("total", "amount", "brightness", "clear_sky"):
        y = to5deg(terms[k].where(ocean)).compute()
        y_dt, y_a = anom_detrend(y)
        targets[k] = (y_dt, y_a)
    years = sorted(set(int(y) for y in fb["time.year"].values))
    out = {}
    for variant, aer in {"main_lnSAOD": "lnSAOD", "var_lnAI": "lnAI", "var_lnNd": "lnNd"}.items():
        Xv = to5deg(ccf[MET + [aer]].where(ocean)).compute()
        X_dt = xr.concat([anom_detrend(Xv[n])[0] for n in MET + [aer]], dim="ccf").assign_coords(ccf=MET + [aer])
        X_a = xr.concat([anom_detrend(Xv[n])[1] for n in MET + [aer]], dim="ccf").assign_coords(ccf=MET + [aer])
        out[variant] = run(targets, X_dt, X_a, frac, years)
        for k, v in out[variant].items():
            top = ", ".join(f"{n} {c:+.3f}" for n, c in sorted(v["contributions"].items(), key=lambda kv: -abs(kv[1]))[:4])
            print(f"{variant:12s} {k:10s} obs {v['observed_trend']:+.3f} recon {v['reconstructed_trend']:+.3f} "
                  f"(oos r={v['oos_r_detrended_monthly_area_mean']:.2f}) | {top}", flush=True)
    b = out["main_lnSAOD"]["brightness"]
    out["decision"] = {"brightness_reconstructed_fraction": b["reconstructed_fraction"],
                       "ccf_explains_brightness": (b["reconstructed_fraction"] or 0) >= 0.5,
                       "aerosol_contribution_sign_by_variant": {v: np.sign(out[v]["brightness"]["contributions"][a])
                                                                for v, a in [("main_lnSAOD", "lnSAOD"), ("var_lnAI", "lnAI"), ("var_lnNd", "lnNd")]}}
    print(out["decision"])
    out["meteorology"] = met + ("" if met == "era5" else " (DEVIATION: ERA5 unavailable at run time; MERRA-2 used)")
    o = OUT / "p1b"; o.mkdir(parents=True, exist_ok=True)
    (o / f"ccf_components_{met}.json").write_text(json.dumps(out, indent=1, default=float))
    runlog.write(o / "log", {"fbct": "data/extract/fbct42_ta_4a", "era5": "data/raw/era5_monthly", "merra2": "data/extract/m2tmnxaer",
                             "modis": "data/extract/myd08_m3x"})


if __name__ == "__main__":
    main()
