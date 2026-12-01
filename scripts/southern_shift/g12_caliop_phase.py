"""G12: does an independent lidar phase record (CALIOP) confirm the G9 D2 lead? (pre-registered in
docs/analysis_plan.md, 2026-11-05 20:13 UTC; text sha256 in outputs/logs/prereg_hashes.txt)

Inputs: data/extract/calipso_occ_{n,d} (scripts/acquisition/fetch_calipso.py), outputs/g9/base_residual_map.nc, FBCT42 Terra+Aqua.
LF_low = W/(W+I) over 0-3 km; SLF = W/(W+I) over 0-6 km bins with T < 273.15 K; counts summed over the 2 x 2.5 deg
cells whose centres fall in each 5-degree box (G9 region, centres 42.5-57.5 S).
T12a: pattern correlation (equal-area weights) of the per-box LF_low trend (deseasonalised OLS) with the G9 base
residual; rotation p (1000, seed 20261106); verdict rule as pre-registered. T12b: CALIOP vs FBCT42 LF trend maps
(Jul 2006 - Aug 2018). T12c: band-mean (40-60 S) LF_low and SLF trends, AR(1) 95 % CI.
Periods: primary Jul 2006 - Aug 2018; sensitivity Jul 2006 - Jun 2023. Night (primary) and day.
Output: outputs/g12/caliop_phase.json
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
from g5_ccf_ensemble import month_index
from g7_residual_aerosol import wcorr
from darkening.config import ROOT, OUT
from darkening.stats import zone_weights, linear_trend, deseasonalize
from darkening import runlog

EX = ROOT / "data" / "extract"
OD = OUT / "g12"
PERIODS = {"primary_2006-07_2018-08": ("2006-07", "2018-08"), "sensitivity_2006-07_2023-06": ("2006-07", "2023-06")}
SEED, NROT = 20261106, 1000


def to_boxes(ds, lat5, lon5):
    """Sum counts of 2 x 2.5 deg cells into the 5-degree boxes containing their centres."""
    bl = np.floor(ds.lat.values / 5) * 5 + 2.5
    bo = np.floor(ds.lon.values / 5) * 5 + 2.5
    out = ds.assign_coords(blat=("lat", bl), blon=("lon", bo)).groupby("blat").sum("lat").groupby("blon").sum("lon")
    return out.rename(blat="lat", blon="lon").reindex(lat=lat5, lon=lon5)


def full_months(x, a, b):
    """Reindex to every month a..b (missing months NaN), so trends are fitted against the date (review fix: 2016-02 is
    absent and positions would shift later months by one step)."""
    return x.sel(time=slice(a, b)).reindex(time=pd.date_range(f"{a}-01", f"{b}-01", freq="MS"))


def box_trends(frac, a, b):
    x = full_months(frac, a, b)
    x = x.groupby("time.month") - x.groupby("time.month").mean("time")
    t = np.arange(x.time.size) / 120.0
    v = x.transpose("time", "lat", "lon").values
    out = np.full(v.shape[1:], np.nan)
    for i in range(v.shape[1]):
        for j in range(v.shape[2]):
            y = v[:, i, j]; ok = np.isfinite(y)
            if ok.mean() >= 0.5:
                tt = t[ok] - t[ok].mean(); out[i, j] = np.sum(tt * (y[ok] - y[ok].mean())) / np.sum(tt ** 2)
    return out


def band_trend(W, I, a, b):
    """Equal-area band mean of the fraction over 40-60 S (1x cells), AR(1) trend."""
    sub = lambda x: full_months(x.sel(lat=slice(-60, -40)), a, b)
    frac = sub(W) / (sub(W) + sub(I))
    w = zone_weights(frac.lat).broadcast_like(frac.isel(time=0, drop=True))
    s = (frac * w).where(frac.notnull()).sum(("lat", "lon")) / w.where(frac.notnull()).sum(("lat", "lon"))
    s = s.compute()
    s = s - s.groupby("time.month").mean("time").sel(month=s["time.month"]).drop_vars("month")   # deseasonalise (NaN-safe)
    tr = linear_trend(s.values)
    return {"slope": float(tr["slope"]), "ci95": float(tr["ci95"])}


def main():
    R = xr.open_dataarray(OUT / "g9" / "base_residual_map.nc")
    rows = (R.lat >= -57.5) & (R.lat <= -42.5)
    Rr = R.where(rows)
    w = zone_weights(R.lat).broadcast_like(R).values
    shifts = np.random.default_rng(SEED).integers(1, R.lon.size, NROT)
    fb = xr.open_mfdataset(sorted((EX / "fbct42_ta_4a").glob("*.nc")), combine="by_coords").sel(time=slice("2006-01", "2018-12"))
    low = fb.isel(press_layer=slice(0, 2))
    liq = low.amount_liq.sum(("od_bin", "press_layer"), min_count=1); amt = low.amount.sum(("od_bin", "press_layer"), min_count=1)
    from g5_ccf_ensemble import to5
    lf_modis5 = to5(month_index((liq / amt.where(amt > 0)).compute())).reindex(lat=R.lat, lon=R.lon, method="nearest", tolerance=0.01)
    modis_tr = box_trends(lf_modis5, "2006-07", "2018-08")
    out = {"label": "pre-registered G12"}
    for light in ("n", "d"):
        files = sorted((EX / f"calipso_occ_{light}").glob(f"calipso_occ_{light}_????-??.nc"))
        ds = xr.open_mfdataset(files, combine="by_coords")
        ds = month_index(ds) if "time" in ds.dims else ds
        bx = to_boxes(ds[["W_low", "I_low", "W_sc", "I_sc"]].compute(), R.lat.values, R.lon.values)
        r_light = {"n_months": int(ds.time.size)}
        for pname, (a, b) in PERIODS.items():
            lf = bx.W_low / (bx.W_low + bx.I_low)
            tr = box_trends(lf, a, b)
            Tv = np.where(rows.values[:, None], tr, np.nan)
            rr = wcorr(Rr.values, Tv, w)
            null = np.array([wcorr(Rr.values, np.roll(Tv, s, axis=1), w) for s in shifts])
            p = float(np.mean(np.abs(null) >= abs(rr)))
            verdict = ("lead confirmed by CALIOP" if rr < 0 and p < 0.05 else "contradicted" if rr > 0 and p < 0.05 else "not confirmed")
            res = {"T12a_r_LFlow_trend_vs_residual": rr, "p_rotation": p, "verdict": verdict,
                   "T12c_band_LF_low": band_trend(ds.W_low.compute(), ds.I_low.compute(), a, b),
                   "T12c_band_SLF": band_trend(ds.W_sc.compute(), ds.I_sc.compute(), a, b)}
            if pname.startswith("primary"):
                Mv = np.where(rows.values[:, None], modis_tr, np.nan)
                rm = wcorr(Tv, Mv, w); nm = np.array([wcorr(Tv, np.roll(Mv, s, axis=1), w) for s in shifts])
                res["T12b_r_CALIOP_vs_MODIS_LF_trend"] = {"r": rm, "p_rotation": float(np.mean(np.abs(nm) >= abs(rm)))}
            r_light[pname] = res
            print(light, pname, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items()}, flush=True)
        out["night" if light == "n" else "day"] = r_light
    out["primary_verdict"] = out["night"]["primary_2006-07_2018-08"]["verdict"]
    OD.mkdir(parents=True, exist_ok=True)
    (OD / "caliop_phase.json").write_text(json.dumps(out, indent=1, default=float))
    runlog.write(OD / "log", {"inputs": ["data/extract/calipso_occ_n", "data/extract/calipso_occ_d", "outputs/g9/base_residual_map.nc",
                                         "data/extract/fbct42_ta_4a"]})


if __name__ == "__main__":
    main()
