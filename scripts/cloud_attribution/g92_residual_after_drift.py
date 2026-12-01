"""G92 (docs/analysis_plan.md, pre-registered 2026-11-25T05:42:01Z; registration committed in ed0c2b0 before this script): the global
cloud darkening left after the radiosonde-consistent cloud-controlling-factor reconstruction AND the largest uniform CERES drift
allowed by ocean heat uptake (G85), for the all-cloud (G13) and low-cloud (G5/G88) targets.
.venv/bin/python scripts/cloud_attribution/g92_residual_after_drift.py -> outputs/g92/result.json (+ run_log.json)
"""
import json, sys
from pathlib import Path

import numpy as np
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
from darkening.config import OUT  # noqa: E402
from darkening.stats import zone_weights  # noqa: E402
from darkening import runlog  # noqa: E402

OD = OUT / "g92"
GHG = 0.05                                  # Ceppi et al. (2026) model GHG adjustment, quoted (not recomputed)


def main():
    OD.mkdir(parents=True, exist_ok=True)
    g13 = json.loads((OUT / "g13" / "allcloud.json").read_text())["primary_g6b"]["60S-60N"]
    g88 = json.loads((OUT / "g88" / "result.json").read_text())
    g85 = json.loads((OUT / "g85" / "result.json").read_text())
    g20 = json.loads((OUT / "g20" / "cmip6_bands_esgf.json").read_text())
    g5 = json.loads((OUT / "g5" / "ensemble.json").read_text())
    res = {"registration": "G92", "verification": {}}
    # frac60 as in G5 (5-degree boxes 60S-60N over the globe)
    tgt = xr.open_dataset(OUT / "g5" / "target5.nc").swcre_low
    w5 = zone_weights(tgt.lat).values
    frac60 = float(w5.sum() / zone_weights(xr.DataArray(np.arange(-87.5, 90, 5.0), dims="lat")).values.sum())
    # v2: frac60 consistent with G5's scaling of its target: observed_trend_5deg = area-mean box trend * frac60
    res["verification"]["v2_frac60"] = {"frac60": frac60, "pass": bool(0.85 < frac60 < 0.88)}
    T_all, R_all_mean, R_all_max = g13["observed"], g13["reconstructed_mean"], g13["reconstructed_max"]
    res["verification"]["v1_g13_values"] = {"target": T_all, "recon_mean": R_all_mean, "recon_max": R_all_max,
                                           "pass": bool(abs(T_all - 0.5405) < 0.001 and abs(R_all_mean - 0.1482) < 0.001)}
    Cbar_all = abs(g20["observed"]["raw"]["60S-60N"]["C"]["clim"])
    W = np.broadcast_to(w5[:, None], tgt.shape[1:])
    clim_low = tgt.mean("time").values; ok = np.isfinite(clim_low)
    Cbar_low = abs(float(np.sum(clim_low[ok] * W[ok]) / W[ok].sum()))
    A = lambda g, C: (g / 100.0) * C * frac60
    res["verification"]["v3_zero"] = {"A0": A(0.0, Cbar_all), "pass": A(0.0, Cbar_all) == 0.0}
    gs = {"primary_IAP": g85["windows"]["2005-07_2022-12"]["bounds"]["IAP_k1.0_ceresx1.0"]["g_max_global_pct"],
          "largest_variant": max(v["g_max_global_pct"] for w in g85["windows"].values() for v in w["bounds"].values())}
    ok_all = all(v["pass"] for v in res["verification"].values())
    print(json.dumps(res["verification"], indent=1, default=float), flush=True)
    if not ok_all:
        (OD / "result.json").write_text(json.dumps(res, indent=1, default=float)); print("verification failed; stopping"); return
    low = g88["groups"]["sonde_consistent"]["total"]
    T_low = g88["target"]
    out = {"Cbar_all_EBAF": Cbar_all, "Cbar_low_target": Cbar_low, "frac60": frac60, "g": gs, "all_cloud": {}, "low_cloud": {}}
    for k, g in gs.items():
        out["all_cloud"][k] = {"drift_artefact": A(g, Cbar_all), "residual_member_mean": T_all - R_all_mean - A(g, Cbar_all),
                               "residual_member_max_recon": T_all - R_all_max - A(g, Cbar_all),
                               "share_of_target_mean": (T_all - R_all_mean - A(g, Cbar_all)) / T_all}
        out["low_cloud"][k] = {"drift_artefact": A(g, Cbar_low), "residual_mean": T_low - low["mean"] - GHG - A(g, Cbar_low),
                               "residual_member_max_total": T_low - low["max"] - GHG - A(g, Cbar_low),
                               "share_of_target_mean": (T_low - low["mean"] - GHG - A(g, Cbar_low)) / T_low}
    out["all_cloud"]["no_drift"] = {"residual_member_mean": T_all - R_all_mean, "residual_member_max_recon": T_all - R_all_max}
    out["low_cloud"]["no_drift"] = {"residual_mean": T_low - low["mean"] - GHG}
    res.update(out)
    r_p, r_l = out["all_cloud"]["primary_IAP"]["residual_member_mean"], out["all_cloud"]["largest_variant"]["residual_member_mean"]
    res["decision"] = ("a global unexplained darkening survives OHC-bounded calibration" if r_l > 0 else
                       "it survives only under the primary bound" if r_p > 0 else "it does not survive")
    (OD / "result.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: res[k] for k in ("Cbar_all_EBAF", "Cbar_low_target", "frac60", "g", "all_cloud", "low_cloud")}, indent=1, default=float))
    print("DECISION:", res["decision"])
    runlog.write(OD, {"inputs": ["outputs/g13/allcloud.json", "outputs/g88/result.json", "outputs/g85/result.json",
                                 "outputs/g20/cmip6_bands_esgf.json", "outputs/g5/target5.nc"]}, {})


if __name__ == "__main__":
    main()
