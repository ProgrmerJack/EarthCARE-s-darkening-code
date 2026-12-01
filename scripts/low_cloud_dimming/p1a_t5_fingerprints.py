"""P1-A T5: spatial fingerprint regression of the low-cloud brightness-term trend (descriptive, not causal).

Pre-registered: regress the gridded brightness-term trend map (5-degree ocean boxes, 60S-60N) on trend maps of
MERRA-2 sulfate AOD, SST, in-bin low-cloud r_e and solar zenith angle; standardised coefficients with
spatial block-bootstrap CIs (blocks of 4 x 4 boxes = 20 x 20 degrees, 2000 resamples, seed 20261029).
DEVIATION (labelled): ERA5 SST was not yet available at run time (CDS queue), so NOAA OISST v2.1 monthly SST
is used; rerun with ERA5 SST when available and report both. Period Jul 2003 - Apr 2022.
Output: outputs/p1a/t5_fingerprints.json
"""
import json
import numpy as np
import xarray as xr

from darkening.config import ROOT, RAW, OUT
from darkening.grids import land_fraction_1deg
from darkening.ccf import interp_periodic
from darkening.stats import deseasonalize
from darkening import runlog

T0, T1 = "2003-07", "2022-04"
SEED, NBOOT = 20261029, 2000


def trend_map(x):
    """OLS slope per decade at every grid point of a deseasonalised monthly field."""
    a = deseasonalize(x)
    t = xr.DataArray(np.arange(a.time.size) / 120.0, dims="time", coords={"time": a.time})
    ok = a.notnull()
    tm = t - t.where(ok).mean("time")
    return ((a - a.mean("time")) * tm).where(ok).sum("time") / (tm**2).where(ok).sum("time")


def to5(x):
    return x.coarsen(lat=5, lon=5, boundary="trim").mean()


def main():
    b = xr.open_dataarray(OUT / "stage0" / "brightness_trend_map.nc")
    fb = xr.open_mfdataset(sorted((ROOT / "data" / "extract" / "fbct42_ta_4a").glob("*.nc")), combine="by_coords").sel(time=slice(T0, T1))
    low = fb.sel(press_layer=fb.press_layer[:2]); Lw = (low.amount_liq / 100).where(low.re_liq.notnull())
    re_low = (low.re_liq * Lw).sum(("od_bin", "press_layer"), min_count=1) / Lw.sum(("od_bin", "press_layer"), min_count=1)
    m2 = xr.open_mfdataset(sorted((ROOT / "data" / "extract" / "m2tmnxaer").glob("*.nc")), combine="by_coords").sel(time=slice(T0, T1))
    su = interp_periodic(np.log(m2.SUEXTTAU.clip(min=1e-4)), fb)   # periodic lon fix (was NaN at 359.5)
    sst = xr.open_dataset(RAW / "noaa_oisst_v2.1" / "sst.mon.mean.nc")["sst"].sel(time=slice(T0, T1))
    sst = sst.coarsen(lat=4, lon=4, boundary="trim").mean().interp(lat=fb.lat, lon=fb.lon)
    fields = {"brightness": b, "ln_sulfate_aod": trend_map(su), "sst": trend_map(sst), "re_low": trend_map(re_low), "sza": trend_map(fb.sza)}
    ocean = (land_fraction_1deg() < 0.5) & (abs(fb.lat) <= 60)
    grid = {k: to5(v.where(ocean)).compute() for k, v in fields.items()}
    df = xr.Dataset(grid).to_dataframe().dropna()
    names = ["ln_sulfate_aod", "sst", "re_low", "sza"]
    z = (df - df.mean()) / df.std()
    X = np.column_stack([np.ones(len(z))] + [z[n].values for n in names]); y = z["brightness"].values
    beta = np.linalg.lstsq(X, y, rcond=None)[0][1:]
    # spatial block bootstrap: 4x4 boxes of 5 degrees
    blk = (np.floor((df.index.get_level_values("lat") + 90) / 20).astype(int) * 100
           + np.floor(df.index.get_level_values("lon") / 20).astype(int))
    ub = np.unique(blk); rng = np.random.default_rng(SEED); boots = []
    for _ in range(NBOOT):
        pick = rng.choice(ub, ub.size, replace=True)
        idx = np.concatenate([np.flatnonzero(blk == u) for u in pick])
        boots.append(np.linalg.lstsq(X[idx], y[idx], rcond=None)[0][1:])
    boots = np.array(boots)
    res = {"n_boxes": int(len(df)), "n_blocks": int(ub.size), "deviation": "OISST v2.1 used in place of ERA5 SST",
           "standardised_coefficients": {n: {"beta": float(beta[i]), "ci95": [float(np.percentile(boots[:, i], 2.5)), float(np.percentile(boots[:, i], 97.5))]}
                                         for i, n in enumerate(names)},
           "pairwise_r_with_brightness": {n: float(np.corrcoef(df[n], df["brightness"])[0, 1]) for n in names}}
    for n, v in res["standardised_coefficients"].items():
        print(f"{n:15s} beta {v['beta']:+.3f}  95% [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]  r={res['pairwise_r_with_brightness'][n]:+.3f}")
    out = OUT / "p1a"; out.mkdir(parents=True, exist_ok=True)
    (out / "t5_fingerprints.json").write_text(json.dumps(res, indent=1))
    runlog.write(out / "t5_log", {"brightness_map": "outputs/stage0/brightness_trend_map.nc", "merra2": "data/extract/m2tmnxaer",
                                   "oisst": "data/raw/noaa_oisst_v2.1/sst.mon.mean.nc", "fbct": "data/extract/fbct42_ta_4a"},
                 {"seed": SEED, "n_boot": NBOOT})


if __name__ == "__main__":
    main()
