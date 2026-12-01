"""Stage 0b-swap: locate the camp disagreement (sensitivity s vs aerosol change dX), pre-registered in
docs/analysis_plan.md (Stage 0b; implementation fixed 2026-10-29 17:55 UTC).

Camp A: low-cloud SW CRE regressed on ln sulfate AOD (with the other CCFs); camp B: on ln N_d (MODIS 3.7 um).
Both on the P1-B setup (FBCT Terra+Aqua low-cloud SW CRE total, 5-degree ocean boxes, detrended local OLS).
Common basis: k = d ln N_d / d ln SAOD (pooled detrended anomalies; per-box k as variant). Log-ratio decomposition
ln(T_B / T_A) = ln(s_B / (s_A/k)) + ln(dX_B / (k dX_A)), with area-weighted, global-scaled sums.
DEVIATION (labelled): MERRA-2 meteorology (ERA5 not yet complete), as in P1-B.
Output: outputs/stage0/swap_merra2.json
--terra: N_d from Terra MODIS (MOD08_M3) instead of Aqua (cross-check added 2026-10-29 after the Terra N_d trend
came out 3.5x smaller than Aqua's); output swap_merra2_terra_nd.json.
"""
import json, sys
import numpy as np
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(__import__("pathlib").Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
from stage0c_diag_decomposition import decompose
from p1b_ccf_components import box_trend, MET, T0, T1
from darkening.config import ROOT, OUT
from darkening.ccf import compute_ccfs, to5deg, anom_detrend, local_ols
from darkening.grids import land_fraction_1deg
from darkening.modis import droplet_number
from darkening.stats import zone_weights
from darkening import runlog


def wsum(x, frac):
    w = zone_weights(x.lat).broadcast_like(x)
    return float((x * w).sum() / w.where(x.notnull()).sum()) * frac


def main():
    fb = xr.open_mfdataset(sorted((ROOT / "data" / "extract" / "fbct42_ta_4a").glob("*.nc")), combine="by_coords").sel(time=slice(T0, T1))
    w = zone_weights(fb.lat); frac = float(w.where(abs(fb.lat) <= 60).sum() / w.sum())
    terms = decompose(fb); terms.pop("_n_flux_filled")
    ocean = (land_fraction_1deg() < 0.5) & (abs(fb.lat) <= 60)
    ccf = compute_ccfs(T0, T1, ROOT / "data" / "extract" / "m2tmnxaer", met="merra2", grid=fb).assign_coords(time=fb.time)
    nd_src = "mod08_m3" if "--terra" in sys.argv else "myd08_m3x"
    md = xr.open_mfdataset(sorted((ROOT / "data" / "extract" / nd_src).glob("*.nc")), combine="by_coords").sel(time=slice(T0, T1))
    ccf["lnNd"] = np.log(droplet_number(md.Cloud_Optical_Thickness_37_Liquid_Mean_Mean, md.Cloud_Effective_Radius_37_Liquid_Mean_Mean)).assign_coords(time=fb.time)
    y_dt, _ = anom_detrend(to5deg(terms["total"].where(ocean)).compute())
    Xv = to5deg(ccf[MET + ["lnSAOD", "lnNd"]].where(ocean)).compute()
    dt = {n: anom_detrend(Xv[n]) for n in MET + ["lnSAOD", "lnNd"]}
    out = {"meteorology": "merra2 (DEVIATION: ERA5 unavailable at run time)", "nd_source": nd_src}
    coefs = {}
    for aer in ("lnSAOD", "lnNd"):
        X = xr.concat([dt[n][0] for n in MET + [aer]], dim="ccf").assign_coords(ccf=MET + [aer])
        coefs[aer] = local_ols(y_dt, X).compute().sel(ccf=aer)
    sA, sB = coefs["lnSAOD"], coefs["lnNd"]
    dXA, dXB = box_trend(dt["lnSAOD"][1]), box_trend(dt["lnNd"][1])
    a, b = dt["lnSAOD"][0], dt["lnNd"][0]
    ok = (a.notnull() & b.notnull()).values
    k_pool = float(np.polyfit(a.values[ok], b.values[ok], 1)[0])
    am, bm = a - a.mean("time"), b - b.mean("time")
    k_box = (am * bm).sum("time") / (am ** 2).sum("time")
    for label, k in {"pooled_k": k_pool, "per_box_k": k_box}.items():
        TA, TB = wsum(sA * dXA, frac), wsum(sB * dXB, frac)
        sens_A_on_Nd = wsum(sA / k * dXB, frac)          # camp-A sensitivity applied to camp-B change
        sens_B_on_A = wsum(sB * k * dXA, frac)           # camp-B sensitivity applied to camp-A change
        out[label] = {"k": k if isinstance(k, float) else float(k.median()), "T_A": TA, "T_B": TB,
                      "sA_with_dXB": sens_A_on_Nd, "sB_with_dXA": sens_B_on_A,
                      "log_ratio_total": float(np.log(abs(TB / TA))) if TA else None,
                      "log_ratio_due_to_sensitivity": float(np.log(abs(TB / sens_A_on_Nd))) if sens_A_on_Nd else None,
                      "log_ratio_due_to_change": float(np.log(abs(sens_A_on_Nd / TA))) if TA else None}
        print(label, json.dumps({kk: round(v, 4) if isinstance(v, float) else v for kk, v in out[label].items()}), flush=True)
    (OUT / "stage0" / ("swap_merra2_terra_nd.json" if nd_src == "mod08_m3" else "swap_merra2.json")).write_text(json.dumps(out, indent=1))
    runlog.write(OUT / "stage0" / "swap_log", {"fbct": "data/extract/fbct42_ta_4a", "merra2": "data/extract/m2tmnxaer",
                                                "modis": "data/extract/myd08_m3x"})


if __name__ == "__main__":
    main()
