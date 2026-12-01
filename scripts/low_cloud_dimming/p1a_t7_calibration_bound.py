"""P1-A T7 (post-hoc, added after P1-C): how large an imager-vs-CERES calibration drift would be needed to produce
the fixed-tau brightness terms as an artefact?

Reasoning (first order): if imager reflectance drifts by a fraction c relative to CERES, retrieved optical depth
shifts by d ln tau = c / (d ln R / d ln tau). For a cloud type with climatological flux R_b, the reported-bin flux
then changes by dR_b = -(dR/dtau) tau d ln tau = -c R_b, independent of the flux-tau curve. Hence the spurious
brightness term (absorbed-SW sign) is c * sum_b f_b R_b. The required drift is c = brightness / sum_b f_b R_b.
Positive brightness (darker at fixed tau) requires c > 0 (imager brightening relative to CERES).
Published constraint: Corbett & Loeb 2015 (JGR, doi:10.1002/2015JD023484) report Terra MODIS narrowband
reflectances drifting relative to CERES SW by "less than -1.33 % decade-1" (i.e. the opposite sign).
Units follow P1-C (albedo -> EBAF mean insolation, 60S-60N, global-scaled). Output: outputs/p1a/t7_calibration_bound.json
"""
import json
import xarray as xr

from darkening.config import ROOT, RAW, OUT
from darkening.stats import area_mean, zone_weights
from darkening import runlog

T0, T1 = "2003-07", "2022-04"
GROUPS = {"low": [0, 1], "mid": [2, 3], "high": [4, 5, 6]}


def main():
    budget = json.loads((OUT / "p1c" / "sw_budget.json").read_text())
    fb = xr.open_mfdataset(sorted((ROOT / "data" / "extract" / "fbct42_ta_4a").glob("*.nc")), combine="by_coords").sel(time=slice(T0, T1))
    w = zone_weights(fb.lat); frac = float(w.where(abs(fb.lat) <= 60).sum() / w.sum())
    fb = fb.sel(lat=slice(-60, 60))
    eb = xr.open_dataset(RAW / "ceres_ebaf_ed4.2.1" / "CERES_EBAF_Edition4.2.1_200003-202605.nc").sel(time=slice(T0, T1))
    S = float(area_mean(eb.solar_mon.where(abs(eb.lat) <= 60)).mean())
    f = (fb.amount / 100).fillna(0)
    res = {}
    for g, idx in GROUPS.items():
        fR = (f * fb.sw.fillna(0)).sel(press_layer=fb.press_layer[idx]).sum(("od_bin", "press_layer")) / fb.insol
        fR_mean = float(area_mean(fR.where(fb.insol > 0)).mean().compute()) * S * frac
        b = budget[f"brightness_{g}"]["slope"]; ci = budget[f"brightness_{g}"]["ci95"]
        c = b / fR_mean
        res[g] = {"sum_fR_W_m2": fR_mean, "brightness_W_m2_dec": b, "required_drift_pct_per_dec": 100 * c,
                  "required_drift_range_pct_per_dec": [100 * (b - ci) / fR_mean, 100 * (b + ci) / fR_mean]}
        print(f"{g:4s}: sum f*R = {fR_mean:6.2f} W m-2; brightness {b:+.3f}; required imager drift {100*c:+.2f} %/dec "
              f"(95% range {100*(b-ci)/fR_mean:+.2f} to {100*(b+ci)/fR_mean:+.2f})")
    res["published_bound"] = "Corbett & Loeb 2015: Terra MODIS vs CERES relative drift < -1.33 %/dec (opposite sign)"
    out = OUT / "p1a"; (out / "t7_calibration_bound.json").write_text(json.dumps(res, indent=1))
    runlog.write(out / "t7_log", {"budget": "outputs/p1c/sw_budget.json", "fbct": "data/extract/fbct42_ta_4a"})


if __name__ == "__main__":
    main()
