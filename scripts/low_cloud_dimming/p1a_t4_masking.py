"""P1-A T4: can non-cloud SW masking (water vapour, surface albedo) explain the low-cloud fixed-tau darkening?

Pre-registered (docs/analysis_plan.md P1-A): Kramer kernel decomposition (Zenodo 17825264; CloudSat kernels,
AIRS-CLIMCAPS T/q, CERES-EBAF albedo), all-sky minus clear-sky SW water-vapour and surface-albedo terms,
restricted to low-cloud-dominated cells (climatological FBCT low-cloud amount > 0.5 of total cloud amount).
For comparison the FBCT brightness term is averaged over the same cells. Both are area means over those cells
(not global-scaled), Jul 2003 - Apr 2022, so they can be compared like for like.
Sign check: Kramer files give radiative flux anomalies (W m-2); their sign convention is verified here against
the clear-sky albedo term over retreating Arctic sea ice (expected positive = more absorbed SW).
Output: outputs/p1a/t4_masking.json
"""
import json, sys
import numpy as np
import pandas as pd
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(__import__("pathlib").Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
from stage0c_diag_decomposition import decompose
from darkening.config import ROOT, RAW, OUT
from darkening.stats import area_mean, deseasonalize, linear_trend
from darkening import runlog

KR = RAW / "kramer_kernel_decomp" / "TOA_Fluxanom_{}_Results_KCloudSat_AIRSCLIMCAPS_2003to2023_forShare.nc"
T0, T1 = "2003-07", "2022-04"


def kramer(name):
    ds = xr.open_dataset(str(KR).format(name))
    t = pd.date_range("2003-01-01", periods=ds.time.size, freq="MS") + pd.Timedelta(days=14)
    return ds.assign_coords(time=t).rename(latitude="lat", longitude="lon").sortby("lat")


def main():
    fb = xr.open_mfdataset(sorted((ROOT / "data" / "extract" / "fbct42_ta_4a").glob("*.nc")), combine="by_coords").sel(time=slice(T0, T1))
    low = (fb.amount.sel(press_layer=fb.press_layer[:2]).sum(("od_bin", "press_layer")) / fb.cldtot).mean("time").compute()
    wv, al = kramer("watervapor"), kramer("albedo")
    mask_wv = ((wv.fluxanom_sw_q_trop_tot + wv.fluxanom_sw_q_strat_tot) - (wv.fluxanom_sw_q_trop_clr + wv.fluxanom_sw_q_strat_clr))
    mask_al = al.fluxanom_a_sfc_tot - al.fluxanom_a_sfc_clr
    lowdom_k = (low.interp(lat=wv.lat, lon=wv.lon, method="nearest") > 0.5) & (abs(wv.lat) <= 60)
    lowdom_f = (low > 0.5) & (abs(fb.lat) <= 60)
    res = {"n_cells_kramer_grid": int(lowdom_k.sum()), "n_cells_fbct_grid": int(lowdom_f.sum())}
    for name, da in {"wv_masking": mask_wv, "albedo_masking": mask_al}.items():
        s = area_mean(da.sel(time=slice(T0, T1)).where(lowdom_k), lowdom_k).compute()
        tr = linear_trend(s.values)            # Kramer anomalies are already deseasonalised
        res[name] = {"slope": tr["slope"], "ci95": tr["ci95"]}
    terms = decompose(fb); terms.pop("_n_flux_filled")
    s = area_mean(terms["brightness"].where(lowdom_f), lowdom_f).compute()
    tr = linear_trend(deseasonalize(s).values)
    res["fbct_brightness_same_cells"] = {"slope": tr["slope"], "ci95": tr["ci95"]}
    arctic = (wv.lat >= 70)
    s = area_mean(al.fluxanom_a_sfc_clr.sel(time=slice(T0, T1)).where(arctic), arctic).compute()
    res["sign_check_arctic_clearsky_albedo_trend"] = linear_trend(s.values)["slope"]
    share = (res["wv_masking"]["slope"] + res["albedo_masking"]["slope"]) / res["fbct_brightness_same_cells"]["slope"]
    res["masking_share_of_brightness"] = share
    for k, v in res.items():
        print(k, v)
    out = OUT / "p1a"; out.mkdir(parents=True, exist_ok=True)
    (out / "t4_masking.json").write_text(json.dumps(res, indent=1, default=float))
    runlog.write(out / "t4_log", {"kramer": "data/raw/kramer_kernel_decomp", "fbct": "data/extract/fbct42_ta_4a"})


if __name__ == "__main__":
    main()
