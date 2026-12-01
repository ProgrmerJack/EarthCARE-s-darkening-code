"""Stage 0c diagnosis: what part of the CERES-FBCT low-cloud SW CRE trend is cloud amount vs per-type brightness?

Why: Ceppi et al. 2026 state that "nearly all of the SWCRE_low trend is associated with decreasing cloud amount,
as opposed to decreasing optical depth (respectively 0.21 and 0.01 W m-2 per decade; not shown)". In
stage0c_swcre_low.py a climatological-kernel variant gives only 0.05 of the 0.26 trend, i.e. most of the trend
comes from changes in per-type fluxes. This script locates that difference (a disagreement has a locatable cause); it is a
diagnosis of the reproduction, not a new analysis.

Exact monthly decomposition per cell, low clouds (cloud-top pressure > 680 hPa), CRE positive downward,
no obscuration or insolation normalisation (stage0c variants show these change the trend by <= 0.03):
  C = sum_b K_b L_b,   K_b = R_clr - R_b
  dC = sum K_clim dL            (amount: cloud cover and shifts between tau bins)
     + sum L_clim dR_clr        (clear-sky flux change seen through the low-cloud mask)
     - sum L_clim dR_b          (per-type cloud brightness change at fixed histogram)
     + residual                 (cross term dK dL and gap effects; reported)
  The brightness term is split into the part explained by the in-bin mean optical-depth change,
  -sum L_clim (dR/dtau)_b dtau_b, with (dR/dtau)_b from the climatological flux-vs-tau curve across the
  6 tau bins of the same cell, calendar month and pressure layer (central differences), and a remainder.
Periods (fixed in advance): Terra+Aqua Jul 2003 - Apr 2022 (the segment Ceppi use before the NOAA-20 merge);
Jan 2003 - Dec 2019 (before Terra/Aqua orbit drift).
Output: outputs/stage0/swcre_low_decomposition.json
"""
import json
import numpy as np
import xarray as xr

from darkening.config import ROOT, OUT
from darkening.stats import area_mean, deseasonalize, linear_trend, zone_weights
from darkening import runlog

PERIODS = {"ta_2003-07_2022-04": ("2003-07", "2022-04"), "ta_2003-01_2019-12": ("2003-01", "2019-12")}


def clim(x):
    return x.groupby("time.month").mean("time")


def anom(x):
    return (x.groupby("time.month") - clim(x)).drop_vars("month")


def at(c, ds):
    return c.sel(month=ds["time.month"]).drop_vars("month")


def dR_dtau(Rc, tc):
    """Slope of climatological flux vs mean tau across od bins (same layer/cell/month).

    Central differences; a NaN bin (no climatological flux) is first filled by linear interpolation in
    tau-bin index so it does not blank its neighbours' slopes (review defect 3, 2026-10-29).
    """
    Rc = Rc.interpolate_na("od_bin"); tc = tc.interpolate_na("od_bin")
    return Rc.differentiate("od_bin") / tc.differentiate("od_bin")


def decompose(ds):
    low = ds.sel(press_layer=ds.press_layer[:2])
    L = (low.amount / 100).fillna(0)
    clr = ds.clr_sw
    # Bins with cloud amount > 0 but no flux (~4-5k bins/month): use that bin's calendar-month climatological
    # flux in every term so they are treated consistently (review defect 2). Count is returned.
    R0 = low.sw
    R = xr.where(R0.isnull() & (L > 0), at(clim(R0), ds), R0)
    n_filled = int((R0.isnull() & (L > 0)).sum())
    tau = low.od
    K = clr - R
    C = (K.fillna(0) * L).sum(("od_bin", "press_layer")).where(clr.notnull())
    Lc, Kc, Rc, tc = at(clim(L), ds), at(clim(K), ds), at(clim(R), ds), at(clim(tau), ds)
    dL, dclr = anom(L), anom(clr)
    dR = (R - Rc)
    dtau = (tau - tc)
    slope = at(dR_dtau(clim(R), clim(tau)), ds)
    terms = {
        "total": anom(C),
        "amount": (Kc.fillna(0) * dL).sum(("od_bin", "press_layer")),
        "clear_sky": (Lc * dclr).sum(("od_bin", "press_layer")),
        "brightness": -(Lc * dR.fillna(0)).sum(("od_bin", "press_layer")),
        "brightness_from_tau": -(Lc * (slope * dtau).fillna(0)).sum(("od_bin", "press_layer")),
    }
    terms["brightness_remainder"] = terms["brightness"] - terms["brightness_from_tau"]
    terms["residual"] = terms["total"] - terms["amount"] - terms["clear_sky"] - terms["brightness"]
    valid = clr.notnull()                 # same cells in every term, so area means add up (review defect 1)
    terms = {k: v.where(valid) for k, v in terms.items()}
    terms["_n_flux_filled"] = n_filled
    return terms


def main():
    files = sorted((ROOT / "data" / "extract" / "fbct42_ta_4a").glob("fbct42_ta_4a_*.nc"))
    ds_all = xr.open_mfdataset(files, combine="by_coords")
    res = {}
    for pname, (t0, t1) in PERIODS.items():
        ds = ds_all.sel(time=slice(t0, t1))
        lat60 = (abs(ds.lat) <= 60).broadcast_like(ds.clr_sw.isel(time=0, drop=True))
        w = zone_weights(ds.lat); frac60 = float(w.where(abs(ds.lat) <= 60).sum() / w.sum())
        terms = decompose(ds)
        res[pname] = {"n_flux_filled_bins": terms.pop("_n_flux_filled")}
        for k, v in terms.items():
            s = (area_mean(v.where(lat60), lat60) * frac60).compute()
            tr = linear_trend(deseasonalize(s).values)
            res[pname][k] = {"slope": tr["slope"], "ci95": tr["ci95"]}
            print(f"{pname} {k:22s} {tr['slope']:+.3f} +- {tr['ci95']:.3f} (95%) W m-2/dec", flush=True)
        # check the in-bin optical-depth trend itself (area/amount weighted mean tau of low clouds)
        low = ds.sel(press_layer=ds.press_layer[:2])
        Lw = (low.amount / 100)
        tau_low = ((low.od * Lw).sum(("od_bin", "press_layer")) / Lw.sum(("od_bin", "press_layer")))
        s = area_mean(tau_low.where(lat60), lat60).compute()
        tr = linear_trend(deseasonalize(s).values)
        res[pname]["mean_low_tau"] = {"slope": tr["slope"], "ci95": tr["ci95"], "mean": float(s.mean())}
        print(f"{pname} mean low-cloud tau trend {tr['slope']:+.3f} +- {tr['ci95']:.3f} per dec (mean {float(s.mean()):.2f})", flush=True)
    (OUT / "stage0" / "swcre_low_decomposition.json").write_text(json.dumps(res, indent=1, default=float))
    runlog.write(OUT / "stage0" / "swcre_low_decomposition_log", {"extracts": "data/extract/fbct42_ta_4a", "n_files": len(files)})




def fingerprints(t0="2003-07", t1="2022-04"):
    """Locate the brightness term: zonal/hemispheric pattern, and trends of in-bin r_e and solar zenith angle.

    Each candidate cause predicts a different fingerprint: above-cloud water vapour (warming; tropics and
    subtropics, both hemispheres), larger droplets at fixed tau (aerosol decline; NH outflow regions),
    sampling (SZA trend), calibration (spatially uniform). Output: outputs/stage0/brightness_fingerprints.json
    and brightness_trend_map.nc.
    """
    files = sorted((ROOT / "data" / "extract" / "fbct42_ta_4a").glob("fbct42_ta_4a_*.nc"))
    ds = xr.open_mfdataset(files, combine="by_coords").sel(time=slice(t0, t1))
    terms = decompose(ds); terms.pop("_n_flux_filled")
    b = deseasonalize(terms["brightness"]).compute()
    tt = np.arange(b.time.size) / 120.0
    t_da = xr.DataArray(tt, dims="time", coords={"time": b.time})
    bm = b - b.mean("time"); tm = t_da - t_da.mean()
    slope_map = (bm * tm).sum("time") / (tm ** 2).sum()
    slope_map.rename("brightness_trend_W_m2_dec").to_netcdf(OUT / "stage0" / "brightness_trend_map.nc")
    out = {}
    w = zone_weights(ds.lat)
    for name, sl in {"90S-60S": (-90, -60), "60S-30S": (-60, -30), "30S-0": (-30, 0), "0-30N": (0, 30), "30N-60N": (30, 60), "60N-90N": (60, 90)}.items():
        band = (ds.lat > sl[0]) & (ds.lat <= sl[1])
        m = band.broadcast_like(ds.clr_sw.isel(time=0, drop=True))
        out[f"band_{name}"] = float(area_mean(slope_map.expand_dims(time=[0]).where(m), m).squeeze())
    low = ds.sel(press_layer=ds.press_layer[:2]); Lw = (low.amount_liq / 100).where(low.re_liq.notnull())
    re_low = (low.re_liq * Lw).sum(("od_bin", "press_layer"), min_count=1) / Lw.sum(("od_bin", "press_layer"), min_count=1)  # defect 4
    lat60 = (abs(ds.lat) <= 60).broadcast_like(ds.clr_sw.isel(time=0, drop=True))
    for name, field in {"re_liq_low_um": re_low, "sza_deg": ds.sza, "clr_sw": ds.clr_sw}.items():
        s = area_mean(field.where(lat60), lat60).compute()
        tr = linear_trend(deseasonalize(s).values)
        out[f"trend_{name}_per_dec"] = {"slope": tr["slope"], "ci95": tr["ci95"], "mean": float(s.mean())}
    (OUT / "stage0" / "brightness_fingerprints.json").write_text(json.dumps(out, indent=1, default=float))
    for k, v in out.items():
        print(k, v if not isinstance(v, float) else round(v, 3))


if __name__ == "__main__":
    import sys
    fingerprints() if "--fingerprints" in sys.argv else main()
