"""G15: do marine biogenic aerosol (chlorophyll-a proxy) or smoke (OM, BC AOD) explain the unexplained darkening?
(pre-registered in docs/analysis_plan.md, 2026-11-10 04:14 UTC; sha256 in docs/prereg_hashes.txt)

T15a: SH mid-latitude low-cloud residual, exactly the G9 set-up (24 sonde-consistent members, 42.5-57.5 S boxes, base
must reproduce G8 0.4328) with added blocks log10 chl, log10 OM AOD, log10 BC AOD, and all three; G9 decision rule.
T15b: pattern correlation of the G13 primary all-cloud residual with 5-degree trend maps of log10 chl (ocean boxes),
-dlog10 OM AOD/dt and -dlog10 BC AOD/dt (CAMS, MERRA-2), rotation p (1000, seed 20261110).
Output: outputs/g15/biogenic_smoke.json
Usage: python scripts/cloud_attribution/g15_biogenic_smoke.py [--workers N]
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import itertools, json, sys
from pathlib import Path

import numpy as np
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
from g5_ccf_ensemble import (anomalies, box_trend, month_index, regrid, ext, cams, to5, AER_SRC, MET_SRC, OD as G5,
                             T0, T1, TR0, TR1, TT0, TT1)
from g9_sh_candidates import build, run_configs, summarise, ceres_grid, EIS_OK, REGION, G8_BASE
from g7_residual_aerosol import wcorr
from darkening.config import ROOT, OUT
from darkening.grids import land_fraction_1deg
from darkening.stats import zone_weights
from darkening import runlog

OD = OUT / "g15"
SEED, NROT = 20261110, 1000


def fields():
    grid = ceres_grid()
    sel = lambda x: month_index(x).sel(time=slice(T0, T1))
    lg = lambda v: np.log10(v.clip(min=1e-12))
    chl = xr.open_mfdataset(sorted((ROOT / "data" / "extract" / "modisa_chl").glob("modisa_chl_????-??.nc")), combine="by_coords").log10_chl
    chl = sel(chl.reindex(lat=grid.lat, lon=grid.lon, method="nearest", tolerance=0.01))
    out = {"CHL": chl,
           "OM_cams": sel(regrid(lg(cams("sl", "omaod550")), grid)), "BC_cams": sel(regrid(lg(cams("sl", "bcaod550")), grid))}
    m2 = ext("m2tmnxaer")
    out["OM_m2"] = sel(regrid(lg(m2.OCEXTTAU), grid)); out["BC_m2"] = sel(regrid(lg(m2.BCEXTTAU), grid))
    return {k: to5(v.drop_vars([c for c in v.coords if c not in ("time", "lat", "lon")]).astype("float32")).compute() for k, v in out.items()}


def main():
    OD.mkdir(parents=True, exist_ok=True)
    ccf = xr.open_dataset(G5 / "ccf5.nc"); tgt = xr.open_dataset(G5 / "target5.nc").swcre_low
    ex = {k: v.reindex(lat=tgt.lat, lon=tgt.lon) for k, v in fields().items()}
    members = {f"{e}|{a}|{o}": [f"SST_{o}", f"EIS_{e}", f"RH700_{o}", f"omega700_{o}", f"SSTadv_{o}", f"WS_{o}", f"aer_{a}"]
               for e, a, o in itertools.product(EIS_OK, AER_SRC, MET_SRC)}
    fam = lambda m: "cams" if m.split("|")[1].startswith("cams") else "m2"
    blocks = {"base": lambda m: [], "T15a_chl": lambda m: ["CHL"], "T15a_om": lambda m: [f"OM_{fam(m)}"],
              "T15a_bc": lambda m: [f"BC_{fam(m)}"], "T15a_joint": lambda m: ["CHL", f"OM_{fam(m)}", f"BC_{fam(m)}"]}
    flds = {k: ccf[k] for k in sorted(set(sum(members.values(), [])))} | ex
    lat = tgt.lat.values
    rows = [i for i, la in enumerate(lat) if REGION[0] <= la <= REGION[1]]
    boxes = [(i, j) for i in rows for j in range(tgt.lon.size)]
    w = zone_weights(tgt.lat).values
    yv, Xd, Xt, sd, obs = build(flds, tgt, TR0, TR1, TT0, TT1)
    usable = lambda r, q: np.isfinite(sd["CHL"][r, q]) and np.isfinite(Xd["CHL"][:, r, q]).mean() >= 0.75
    nl = tgt.lon.size
    hood = lambda i, j: [(r, (j + d) % nl) for r in range(max(0, i - 2), min(len(lat), i + 3)) for d in range(-2, 3)]
    boxes_keep = sum(1 for i, j in boxes if any(usable(r, q) for r, q in hood(i, j)))
    cells = {c for i, j in boxes for c in hood(i, j)}
    chl_ok = {"boxes_keeping_chl": int(boxes_keep), "of_boxes": len(boxes),
              "distinct_neighbourhood_cells_usable": int(sum(usable(*c) for c in cells)), "of_cells": len(cells)}
    res = run_configs(list(blocks), yv, Xd, Xt, sd, members, blocks, {c: [] for c in blocks}, boxes)
    summ = {c: summarise(res[c], obs, w, members) for c in res}
    base = np.array([summ["base"][m][0] for m in members])
    out = {"t15a": {"base_residual_mean": float(base.mean()), "chl_usability": chl_ok}}
    if abs(base.mean() - G8_BASE) > 0.001:
        raise SystemExit(f"base {base.mean():.4f} does not reproduce G8 {G8_BASE:.4f}: stop")
    for c in blocks:
        if c == "base":
            continue
        r = np.array([summ[c][m][0] for m in members]); red = base - r
        p10, p90 = np.percentile(red, [10, 90]); frac = float(np.mean(red / base))
        cvd = float(np.mean([summ[c][m][2] - summ["base"][m][2] for m in members]))
        out["t15a"][c] = {"residual_mean": float(r.mean()), "reduction_fraction_mean": frac, "reduction_abs_p10_p90": [float(p10), float(p90)],
                          "extra_contribution_mean": float(np.mean([summ[c][m][1] for m in members])), "cv_skill_change": cvd,
                          "verdict": "explains" if frac >= 0.5 and p10 > 0 else ("partial" if frac >= 0.2 else "does not explain"),
                          "flag_reduction_without_cv_gain": bool(frac >= 0.2 and cvd <= 0)}
        print(c, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out["t15a"][c].items()}, flush=True)
    # T15b: global all-cloud residual pattern
    g13 = xr.open_dataset(OUT / "g13" / "allcloud_boxes.nc")
    R = g13["residual_primary_g6b"].values
    lf5 = land_fraction_1deg().sel(lat=slice(-60, 60)).coarsen(lat=5, lon=5, boundary="trim").mean().reindex(lat=tgt.lat, lon=tgt.lon, method="nearest").values
    w2 = zone_weights(tgt.lat).broadcast_like(tgt.isel(time=0, drop=True)).values
    shifts = np.random.default_rng(SEED).integers(1, R.shape[1], NROT)
    t15b = {}
    for k, sign in (("CHL", 1), ("OM_cams", -1), ("OM_m2", -1), ("BC_cams", -1), ("BC_m2", -1)):
        tr = sign * box_trend(anomalies(ex[k])[1]).transpose("lat", "lon").values
        if k == "CHL":
            tr = np.where(lf5 < 0.5, tr, np.nan)
        r = wcorr(R, tr, w2); null = np.array([wcorr(R, np.roll(tr, s, axis=1), w2) for s in shifts])
        t15b[("" if sign > 0 else "minus_") + k + "_trend"] = {"r": r, "p_rotation": float(np.mean(np.abs(null) >= abs(r)))}
    out["t15b"] = t15b
    print("T15b", {k: (round(v["r"], 3), v["p_rotation"]) for k, v in t15b.items()}, flush=True)
    (OD / "biogenic_smoke.json").write_text(json.dumps(out, indent=1, default=float))
    runlog.write(OD / "log", {"inputs": ["data/extract/modisa_chl", "data/raw/cams_eac4", "data/extract/m2tmnxaer", "outputs/g5/ccf5.nc",
                                         "outputs/g5/target5.nc", "outputs/g13/allcloud_boxes.nc"]})


if __name__ == "__main__":
    main()
