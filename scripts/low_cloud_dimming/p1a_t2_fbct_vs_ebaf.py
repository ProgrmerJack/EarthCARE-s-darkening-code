"""P1-A T2: is the FBCT all-sky SW record consistent with CERES EBAF Ed4.2.1 over the same cells and months?

FBCT fluxes are daytime means, EBAF fluxes are 24-h means, so both are compared as albedo
(all-sky SW / insolation of the same product). Decision rule (docs/analysis_plan.md, P1-A): an FBCT-minus-EBAF
SW drift >= 50 % of the low-cloud brightness term (0.189 W m-2 dec-1) flags an artefact.
The albedo drift is converted to W m-2 with the EBAF mean insolation of the domain.
Period Jul 2003 - Apr 2022, 60S-60N, global-scaled. Output: outputs/p1a/t2_fbct_vs_ebaf.json
"""
import json
import xarray as xr

from darkening.config import ROOT, RAW, OUT
from darkening.stats import area_mean, deseasonalize, linear_trend, zone_weights
from darkening import runlog

BRIGHTNESS = 0.189


def main():
    fb = xr.open_mfdataset(sorted((ROOT / "data" / "extract" / "fbct42_ta_4a").glob("*.nc")), combine="by_coords",
                           data_vars="minimal")[["all_sw", "insol"]].sel(time=slice("2003-07", "2022-04"))
    eb = xr.open_dataset(RAW / "ceres_ebaf_ed4.2.1" / "CERES_EBAF_Edition4.2.1_200003-202605.nc")[["toa_sw_all_mon", "solar_mon"]]
    eb = eb.sel(time=slice("2003-07", "2022-04"))
    eb = eb.assign_coords(time=fb.time)                     # both monthly, mid-month stamps differ by convention
    a_fb = (fb.all_sw / fb.insol)
    a_eb = (eb.toa_sw_all_mon / eb.solar_mon)
    both = a_fb.notnull() & a_eb.notnull() & (abs(fb.lat) <= 60)
    w = zone_weights(fb.lat); frac = float(w.where(abs(fb.lat) <= 60).sum() / w.sum())
    S = float(area_mean(eb.solar_mon.where(both)).mean())
    res = {}
    for name, a in {"fbct_albedo": a_fb, "ebaf_albedo": a_eb, "fbct_minus_ebaf": a_fb - a_eb}.items():
        s = area_mean(a.where(both)).compute()
        tr = linear_trend(deseasonalize(s).values)
        res[name] = {"albedo_per_dec": tr["slope"], "ci95": tr["ci95"], "W_m2_per_dec_global_scaled": tr["slope"] * S * frac,
                     "ci95_W": tr["ci95"] * S * frac}
        print(f"{name:16s} albedo trend {tr['slope']*100:+.3f} +- {tr['ci95']*100:.3f} %/dec  ->  {tr['slope']*S*frac:+.3f} +- {tr['ci95']*S*frac:.3f} W m-2/dec")
    drift = res["fbct_minus_ebaf"]["W_m2_per_dec_global_scaled"]
    res["artefact_flag"] = abs(drift) >= 0.5 * BRIGHTNESS
    res["note"] = "sign: positive albedo drift = FBCT brightening relative to EBAF; the brightness term is FBCT low-cloud darkening"
    print("artefact flag (|drift| >= 0.5 x brightness term):", res["artefact_flag"])
    out = OUT / "p1a"; out.mkdir(parents=True, exist_ok=True)
    (out / "t2_fbct_vs_ebaf.json").write_text(json.dumps(res, indent=1, default=float))
    runlog.write(out / "t2_log", {"fbct": "data/extract/fbct42_ta_4a", "ebaf": "data/raw/ceres_ebaf_ed4.2.1"})


if __name__ == "__main__":
    main()
