"""G53: does the meteorological residual survive every plausible CERES drift? (pre-registered in docs/analysis_plan.md,
2026-11-17T10:03:06Z). Corrected residual r' = (O - R_member) - A(d), A(d) = (d/100) * (R_clr - R_all) per decade, for the ocean
bands 40-60 S and 40-60 N (G21 T21c class: 5-degree boxes with land fraction < 0.1).

Inputs (stored outputs only plus EBAF):
  outputs/g21/structural.json      O (ocean, trend + lag-1 CI), R mean/min/max, T21e residual (all boxes)
  outputs/g13/allcloud_boxes.nc    per-member box trends (G21 stores only mean/min/max for the ocean class; G21's R is this file's
                                   recon_trend of the 16 primary members, reproduced to 1e-6 by G21's box-level check)
  outputs/g43/invariant_targets.json  desert drift d and CI
  outputs/g50p/scene.json          ScaRaB drifts (item 5)
  outputs/g45 / g50p g45_units     conversion factor 3.578
  data/raw/ceres_ebaf_ed4.2.1      toa_sw_all_mon, toa_sw_clr_t_mon (total-region clear sky, as G20/G45), solar_mon

Stages: verify | run.   `run` refuses to start unless `verify` passed.  Light (seconds), one BLAS thread.
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
from darkening.config import RAW, OUT
from darkening.grids import land_fraction_1deg
from darkening.stats import zone_weights
from darkening import runlog

OD = OUT / "g53"
BANDS = ("40-60S", "40-60N")
T0, T1 = "2003-07", "2024-06"                       # G21 trend period (TT0, TT1)
PRIMARY = ("era5", "merra2")                        # G17 PRIMARY EIS sources -> the 16 members of G21
TOL_VERIF, TOL_UNITS = 0.001, 0.10
EBAF = sorted((RAW / "ceres_ebaf_ed4.2.1").glob("CERES_EBAF_Edition4.2.1_*.nc"))[0]
# sun-angle envelope weights: S1 reflected-flux shares at 40-60 S, SZA < 40 and >= 40 (registration text; 0.027+0.168 | 0.273+0.225+0.177+0.129)
W_SZA = (0.195, 0.805)


def jd(o):
    return json.dumps(o, indent=1, default=float)


# ---------------------------------------------------------------------------------------------- stored G21 quantities
def g21():
    return json.loads((OUT / "g21" / "structural.json").read_text())


def ocean_mask(lat, lon5):
    lf = land_fraction_1deg().sel(lat=slice(-60, 60)).coarsen(lat=5, lon=5, boundary="trim").mean()
    lf5 = lf.reindex(lat=lat, lon=lon5, method="nearest", tolerance=0.01).values
    assert np.isfinite(lf5).all()
    return lf5 < 0.1


def band_masks(lat):
    la = np.asarray(lat)
    return {"40-60S": np.broadcast_to((la < -40)[:, None], (la.size, 72)), "40-60N": np.broadcast_to((la > 40)[:, None], (la.size, 72))}


def area(v, lat, mask):
    w = np.broadcast_to(zone_weights(xr.DataArray(np.asarray(lat), dims="lat", coords={"lat": np.asarray(lat)})).values[:, None], v.shape)
    ok = np.isfinite(v) & mask
    return float(np.sum(v[ok] * w[ok]) / w[ok].sum())


def member_R():
    """Per-member ocean-band R of the 16 primary members (G13 box trends, G21 T21c mask and weights) and the ocean O."""
    d = xr.open_dataset(OUT / "g13" / "allcloud_boxes.nc").load()
    lat = d.lat.values
    oc = ocean_mask(d.lat, d.lon.values)
    names = [m for m in d.member.values if str(m).split("|")[0] in PRIMARY]
    out = {}
    for b, bm in band_masks(lat).items():
        mk = bm & oc
        out[b] = {"R": {str(m): area(d.recon_trend.sel(member=m).values, lat, mk) for m in names},
                  "O": area(d.obs_trend.values, lat, mk), "n_boxes": int(mk.sum())}
    return out, names


# ---------------------------------------------------------------------------------------------- EBAF band means
def ebaf_levels():
    eb = xr.open_dataset(EBAF)
    sel = eb.sel(time=slice(T0 + "-01", pd.Timestamp(T1 + "-01") + pd.offsets.MonthEnd(1)))
    n_months = int(sel.time.size)
    lat5 = np.arange(-57.5, 60, 5.0)[:]
    lf = land_fraction_1deg().sel(lat=slice(-60, 60)).coarsen(lat=5, lon=5, boundary="trim").mean()
    lon5 = lf.lon.values
    oc = ocean_mask(xr.DataArray(lat5, dims="lat", coords={"lat": lat5}), lon5)

    def box_mean(var):
        x = sel[var].mean("time")                                          # window-mean 1-degree map
        x = x.sel(lat=slice(-60, 60)).coarsen(lat=5, lon=5, boundary="trim").mean()
        return x.reindex(lat=lat5, lon=lon5, method="nearest", tolerance=0.01).values
    maps = {k: box_mean(v) for k, v in (("all", "toa_sw_all_mon"), ("clr", "toa_sw_clr_t_mon"), ("sol", "solar_mon"))}
    res = {"n_months": n_months, "window": [T0, T1], "file": EBAF.name}
    for b, bm in band_masks(lat5).items():
        mk = bm & oc
        r = {k: area(v, lat5, mk) for k, v in maps.items()}
        r["n_boxes"] = int(mk.sum())
        r["R_clr_minus_R_all"] = r["clr"] - r["all"]
        r["alpha_all"] = r["all"] / r["sol"]; r["alpha_clr"] = r["clr"] / r["sol"]
        res[b] = r
    return res


# ---------------------------------------------------------------------------------------------- drift envelopes
def envelopes():
    g43 = json.loads((OUT / "g43" / "invariant_targets.json").read_text())["deserts"]["main"]
    sc = json.loads((OUT / "g50p" / "scene.json").read_text())["item5_albedo_ratio"]
    E = {"desert_G43": (g43["per_decade"], g43["ci95_per_decade"])}
    E["scarab_aqua"] = (sc["aqua"]["T"], sc["aqua"]["ci95"])
    E["scarab_terra_aqua"] = (sc["combined"]["T"], sc["combined"]["ci95"])
    lo, hi = sc["sza_lt40"], sc["sza_ge40"]
    dsz = W_SZA[0] * lo["T"] + W_SZA[1] * hi["T"]
    csz = float(np.hypot(W_SZA[0] * lo["ci95"], W_SZA[1] * hi["ci95"]))     # class intervals combined as independent (choice, not fixed by the text)
    E["sun_angle"] = (dsz, csz)
    return {k: {"d": float(v[0]), "ci95": float(v[1]), "lo": float(v[0] - v[1])} for k, v in E.items()}


def A_of(d, lev):
    return d / 100.0 * lev["R_clr_minus_R_all"]


# ---------------------------------------------------------------------------------------------- verify
def verify():
    S = g21(); mR, names = member_R(); lev = ebaf_levels(); ok = True; out = {"tolerance": TOL_VERIF}
    for b in BANDS:
        res = S["T21e"][b]; v = S["verification"]["bands"][b]
        Oc = S["T21c"][b]["ocean"]; Rc = S["T21c"][b]["ocean"]["R"]
        Rm = np.array(list(mR[b]["R"].values()))
        o = {"stored_all_boxes_O": res["O"], "stored_all_boxes_R_member_mean": res["R_member_mean"], "stored_residual_O_minus_R": res["O_minus_R"],
             "stored_residual_trend_slope": res["residual_trend"]["slope"], "stored_residual_ci95": res["residual_trend"]["ci95"],
             "stored_ocean_O": Oc["O"]["slope"], "stored_ocean_O_ci95": Oc["O"]["ci95"],
             "stored_ocean_R_mean_min_max": [Rc["mean"], Rc["min"], Rc["max"]],
             "recomputed_ocean_O": mR[b]["O"], "recomputed_ocean_R_mean_min_max": [float(Rm.mean()), float(Rm.min()), float(Rm.max())],
             "n_members": len(Rm), "n_ocean_boxes": mR[b]["n_boxes"], "stored_n_ocean_boxes": S["T21c"][b]["ocean"]["n_boxes"]}
        o["diff_residual_vs_O_minus_R"] = abs(o["stored_residual_trend_slope"] - o["stored_all_boxes_O"] + o["stored_all_boxes_R_member_mean"])
        o["diffs"] = {"ocean_O": abs(o["recomputed_ocean_O"] - o["stored_ocean_O"]),
                      "ocean_R_mean": abs(Rm.mean() - Rc["mean"]), "ocean_R_min": abs(Rm.min() - Rc["min"]), "ocean_R_max": abs(Rm.max() - Rc["max"])}
        o["pass"] = bool(max(o["diffs"].values()) <= TOL_VERIF and abs(round(o["stored_residual_trend_slope"], 3) - {"40-60S": 1.080, "40-60N": 0.951}[b]) <= TOL_VERIF
                         and o["diff_residual_vs_O_minus_R"] <= TOL_VERIF and o["n_members"] == 16 and o["n_ocean_boxes"] == o["stored_n_ocean_boxes"])
        out[b] = o; ok &= o["pass"]
    # unit check against G45's conversion (factor 3.578e-3 albedo per (% per decade) over SEP = 0.9 decades; reproduces -2.40 for d = -0.67)
    g45u = json.loads((OUT / "g50p" / "scene.json").read_text())["item3_south"]["g45_units"]
    d = -0.67
    S_ = lev["40-60S"]
    A_flux = A_of(d, S_)                                              # W m-2 dec-1, cloud-effect (darkening-positive) convention
    A_alb_03 = A_flux / S_["sol"] * g45u["SEP_decades"] * 1e3         # 1e-3 albedo over the 0.9-decade separation, magnitude of the cloud-effect albedo change
    g45_term = abs(d * g45u["factor_1e-3_albedo_per_pct_per_decade"])
    out["units"] = {"d": d, "A_flux_W_m2_per_decade": A_flux, "S_mean_W_m2_ebaf": S_["sol"], "A_albedo_1e-3_over_0.9_decades": A_alb_03,
                    "g45_calibration_term_1e-3_for_d": g45_term, "ratio_A_over_g45": A_alb_03 / g45_term,
                    "g45_alpha_40_60S": g45u["alpha_40_60S"], "ebaf_alpha_all_ocean_40_60S_G21_window": S_["alpha_all"],
                    "ebaf_alpha_clr": S_["alpha_clr"], "expected_ratio_if_only_clear_share_differs": (S_["alpha_all"] - S_["alpha_clr"]) / S_["alpha_all"],
                    "within_10pct": bool(abs(A_alb_03 / g45_term - 1) <= TOL_UNITS),
                    "all_sky_albedo_drift_1e-3_over_0.9_decades_EBAF_alpha": abs(d) / 100 * S_["alpha_all"] * g45u["SEP_decades"] * 1e3,
                    "ratio_all_sky_albedo_drift_over_g45": abs(d) / 100 * S_["alpha_all"] * g45u["SEP_decades"] * 1e3 / g45_term,
                    "note": "G45 applies d to the all-sky albedo (a*SEP*d/100); G53 applies it to the cloud effect (R_clr - R_all), so the two differ by (alpha_all - alpha_clr)/alpha_all unless the all-sky albedo drift is compared"}
    out["ebaf"] = lev
    out["passed_stored_reproduction"] = ok
    out["passed"] = bool(ok)                                           # the 10 % unit criterion is a registered falsifier, reported separately
    OD.mkdir(parents=True, exist_ok=True)
    (OD / "verify.json").write_text(jd(out))
    runlog.write(OD / "verify_log", {"inputs": ["outputs/g21/structural.json", "outputs/g13/allcloud_boxes.nc", str(EBAF.relative_to(RAW.parent.parent)), "outputs/g43/invariant_targets.json", "outputs/g50p/scene.json"]}, {"stage": "verify"})
    print(jd({b: {k: out[b][k] for k in ("diffs", "pass", "stored_residual_trend_slope")} for b in BANDS}))
    print(jd(out["units"])); print(jd(lev))
    return out


# ---------------------------------------------------------------------------------------------- run
def run():
    v = json.loads((OD / "verify.json").read_text()) if (OD / "verify.json").exists() else {}
    if not v.get("passed"):
        sys.exit("verify has not passed: run `verify` first")
    S = g21(); mR, names = member_R(); lev = ebaf_levels(); E = envelopes()
    ciO = {b: S["T21c"][b]["ocean"]["O"]["ci95"] for b in BANDS}
    O = {b: S["T21c"][b]["ocean"]["O"]["slope"] for b in BANDS}
    # power arithmetic first (stored intervals only): expected half-width of r' = sqrt(ciO^2 + ciA^2)
    power = {}
    for b in BANDS:
        power[b] = {"ciO": ciO[b], "R_clr_minus_R_all": lev[b]["R_clr_minus_R_all"],
                    "envelopes": {k: {"A_central": A_of(e["d"], lev[b]), "ciA": abs(e["ci95"] / 100 * lev[b]["R_clr_minus_R_all"]),
                                      "halfwidth_r_prime": float(np.hypot(ciO[b], e["ci95"] / 100 * lev[b]["R_clr_minus_R_all"])),
                                      "halfwidth_r_prime_worst_case_O_only": ciO[b]} for k, e in E.items()}}
        mr = np.array(list(mR[b]["R"].values()))
        power[b]["central_r_prime_range_if_A_were_zero"] = [float(O[b] - mr.max()), float(O[b] - mr.min())]
    (OD / "power.json").write_text(jd(power))
    print("POWER (before any r' is evaluated)"); print(jd(power))
    res = {"meta": {"prereg": "docs/analysis_plan.md G53, 2026-11-17T10:03:06Z", "members": names, "ebaf": lev, "envelopes": E,
                    "window": [T0, T1], "sza_weights": W_SZA,
                    "choices_not_fixed_by_text": [
                        "ocean-band O and R (G21 T21c, 16 primary members) are used, not the all-box residual 1.080/0.951",
                        "per-member R recomputed from outputs/g13/allcloud_boxes.nc (G21 stores only mean/min/max for the ocean class)",
                        "EBAF means: window-mean 1-degree maps coarsened to 5-degree boxes, G21 ocean mask, zone_weights; raw (not S-normalised) fluxes; clear sky = toa_sw_clr_t_mon",
                        "sun-angle envelope: weighted mean of the two class drifts, class intervals combined in quadrature (independent)",
                        "worst case: d set to the envelope's lower bound (d - ci95); interval = O's CI only (primary; the bound already carries d's uncertainty) and, as sensitivity, O and A's CI in quadrature"]}}
    verdict = {}
    for b in BANDS:
        rb = {}
        for ek, e in E.items():
            rows = {}
            for scen, d in (("central", e["d"]), ("worst_case", e["lo"])):
                A = A_of(d, lev[b]); ciA = abs(e["ci95"] / 100 * lev[b]["R_clr_minus_R_all"])
                hw = float(np.hypot(ciO[b], ciA)) if scen == "central" else ciO[b]
                hw_q = float(np.hypot(ciO[b], ciA))
                members = {}
                for m, R in mR[b]["R"].items():
                    r = O[b] - R - A
                    members[m] = {"O": O[b], "R": R, "A": A, "r_prime": r, "half_width": hw, "lower": r - hw, "upper": r + hw,
                                  "lower_with_A_interval": r - hw_q}
                rows[scen] = {"d": d, "A": A, "half_width": hw, "half_width_with_A_interval": hw_q, "members": members,
                              "min_r_prime": min(x["r_prime"] for x in members.values()), "min_lower": min(x["lower"] for x in members.values()),
                              "min_lower_with_A_interval": min(x["lower_with_A_interval"] for x in members.values()),
                              "n_members_lower_gt_0": sum(x["lower"] > 0 for x in members.values())}
            rb[ek] = rows
        cen = [rb[k]["central"] for k in E]; wc = [rb[k]["worst_case"] for k in E]
        not_robust = any(c["min_r_prime"] <= 0 for c in cen)
        robust = all(c["min_lower"] > 0 for c in cen)
        robust_wc = robust and all(w["min_lower"] > 0 for w in wc)
        verdict[b] = {"verdict": "not robust" if not_robust else ("robust to the worst case" if robust_wc else ("robust to calibration (central envelopes), not to the worst case" if robust else "central r' > 0 for every member but a lower bound <= 0 (neither robust nor not robust by the rule)")),
                      "robust_to_calibration": robust, "robust_to_worst_case": robust_wc, "not_robust": not_robust,
                      "per_envelope": {k: {"central_min_r_prime": rb[k]["central"]["min_r_prime"], "central_min_lower": rb[k]["central"]["min_lower"],
                                           "central_min_lower_with_A_interval_sensitivity": rb[k]["central"]["min_lower_with_A_interval"],
                                           "worst_min_r_prime": rb[k]["worst_case"]["min_r_prime"], "worst_min_lower": rb[k]["worst_case"]["min_lower"],
                                           "worst_min_lower_with_A_interval_sensitivity": rb[k]["worst_case"]["min_lower_with_A_interval"]} for k in E}}
        res[b] = {"O": O[b], "O_ci95": ciO[b], "n_members": len(mR[b]["R"]), "envelopes": rb, "decision": verdict[b]}
    (OD / "calibrated_sign.json").write_text(jd(res))
    runlog.write(OD / "log", {"inputs": ["outputs/g53/verify.json", "outputs/g53/power.json", "outputs/g13/allcloud_boxes.nc", "outputs/g21/structural.json"]}, {"stage": "run"})
    for b in BANDS:
        print(b, "O %.3f +- %.3f" % (O[b], ciO[b]))
        for ek in E:
            for scen in ("central", "worst_case"):
                r = res[b]["envelopes"][ek][scen]
                print("  %-18s %-10s d=%+.3f A=%+.3f hw=%.3f  r' min %.3f  min lower %.3f  (with A interval %.3f)  members lower>0: %d/16"
                      % (ek, scen, r["d"], r["A"], r["half_width"], r["min_r_prime"], r["min_lower"], r["min_lower_with_A_interval"], r["n_members_lower_gt_0"]))
        print("  DECISION:", verdict[b]["verdict"])


if __name__ == "__main__":
    st = sys.argv[1] if len(sys.argv) > 1 else ""
    if st == "verify":
        verify()
    elif st == "run":
        run()
    else:
        sys.exit("usage: g53_calibrated_sign.py verify|run")
