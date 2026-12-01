"""G7: is the CCF residual of the low-cloud darkening patterned like the sulphate decline?

Pre-registered in docs/analysis_plan.md (2026-10-31 04:10 UTC). Residual per 5-degree box = observed SWCRE_low' trend -
mean reconstructed trend over the G5 members whose EIS source is consistent with the radiosondes (final G6; if none,
the source with the smallest |D|). Correlated (area-weighted) with -dlog10(sulphate AOD)/dt from CAMS and MERRA-2; null
from 1000 random longitude rotations of the aerosol map (seed 20261031); NH and SH residual means.
Usage: python scripts/cloud_attribution/g7_residual_aerosol.py [--allow-missing jra3q]
Output: outputs/g7/residual_aerosol.json
"""
import json, sys
from pathlib import Path

import numpy as np
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
from g5_ccf_ensemble import anomalies, box_trend
from darkening.config import OUT
from darkening.grids import land_fraction_1deg
from darkening.stats import zone_weights
from darkening import runlog

SEED, NROT = 20261031, 1000


def wcorr(a, b, w):
    ok = np.isfinite(a) & np.isfinite(b) & (w > 0)
    a, b, w = a[ok], b[ok], w[ok]
    am, bm = np.sum(w * a) / w.sum(), np.sum(w * b) / w.sum()
    return float(np.sum(w * (a - am) * (b - bm)) / np.sqrt(np.sum(w * (a - am) ** 2) * np.sum(w * (b - bm) ** 2)))


def main():
    missing_ok = sys.argv[sys.argv.index("--allow-missing") + 1].split(",") if "--allow-missing" in sys.argv else []
    tag = "" if not missing_ok else "_without_" + "_".join(missing_ok)
    g6 = json.loads((OUT / "g6" / f"sonde_t700{tag}.json").read_text())
    rb = xr.open_dataset(OUT / "g5" / f"recon_boxes{tag}.nc")
    cons = [p for p, c in g6["decision"]["consistent"].items() if c]
    if "--g6b" in sys.argv:          # post-hoc sensitivity (2026-11-05): the members consistent with the homogenised sondes
        cons = [p for p, c in json.loads((OUT / "g6b" / "cuon.json").read_text())["decision"]["consistent"].items() if c]
        tag += "_g6b"
    if not cons:
        d = {p: abs(g6["samples"]["all"][f"D_{p}"]["mean"]) for p in g6["products"]}
        cons = [min(d, key=d.get)]
    mem = [m for m in rb.member.values if m.split("|")[0] in cons]
    R = (rb.obs_trend - rb.recon_trend.sel(member=mem).mean("member"))
    ccf = xr.open_dataset(OUT / "g5" / "ccf5.nc")
    lat = R.lat
    w = zone_weights(lat).broadcast_like(R).values
    lf = land_fraction_1deg().sel(lat=slice(-60, 60))
    ocean5 = (lf < 0.5).coarsen(lat=5, lon=5).mean().values >= 0.5
    rng = np.random.default_rng(SEED)
    shifts = rng.integers(1, R.lon.size, NROT)
    res = {"eis_sources_used": cons, "n_members": len(mem), "label": "pre-registered" if not missing_ok else "interim (JRA-3Q missing)"}
    for aer in ("aer_cams_aod", "aer_m2_aod"):
        tr = -box_trend(anomalies(ccf[aer])[1]).transpose("lat", "lon").values
        out = {}
        for name, mask in (("all", np.ones_like(ocean5, bool)), ("ocean", ocean5)):
            Rv = np.where(mask, R.transpose("lat", "lon").values, np.nan)
            r = wcorr(Rv, tr, w)
            null = np.array([wcorr(Rv, np.roll(tr, s, axis=1), w) for s in shifts])
            out[name] = {"r": r, "p_rotation": float(np.mean(np.abs(null) >= abs(r))), "null_sd": float(null.std())}
        res[aer] = out
        print(aer, {k: (round(v["r"], 3), v["p_rotation"]) for k, v in out.items()}, flush=True)
    Rv = R.transpose("lat", "lon").values
    hemi = {}
    for h, m in (("NH", lat.values > 0), ("SH", lat.values < 0)):
        ww = w[m]; vv = Rv[m]; ok = np.isfinite(vv)
        hemi[h] = float(np.sum(vv[ok] * ww[ok]) / ww[ok].sum())
    res["residual_mean_by_hemisphere"] = hemi
    ok = np.isfinite(Rv)
    res["residual_mean_60S60N_unscaled"] = float(np.sum(Rv[ok] * w[ok]) / w[ok].sum())
    pos = lambda a: res[a]["all"]["r"] > 0 and res[a]["all"]["p_rotation"] < 0.05
    if pos("aer_cams_aod") and pos("aer_m2_aod") and hemi["NH"] > hemi["SH"]:
        verdict = "aerosol-patterned residual"
    elif not pos("aer_cams_aod") and not pos("aer_m2_aod"):
        verdict = "not aerosol-patterned"
    else:
        verdict = "mixed"
    res["verdict"] = verdict
    print(hemi, verdict, flush=True)
    od = OUT / "g7"; od.mkdir(parents=True, exist_ok=True)
    (od / f"residual_aerosol{tag}.json").write_text(json.dumps(res, indent=1, default=float))
    xr.Dataset({"residual": R, "obs": rb.obs_trend}).to_netcdf(od / f"residual{tag}.nc")
    runlog.write(od / f"log{tag}", {"inputs": [f"outputs/g5/recon_boxes{tag.replace('_g6b', '')}.nc", f"outputs/g6/sonde_t700{tag.replace('_g6b', '')}.json", "outputs/g5/ccf5.nc"]})


if __name__ == "__main__":
    main()
