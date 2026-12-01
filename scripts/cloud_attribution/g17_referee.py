"""G17: answers to the referee review of the draft (pre-registered in docs/analysis_plan.md, 2026-11-10 04:41 UTC;
sha256 in docs/prereg_hashes.txt).

  a  synthetic trend recovery (ridge attenuation) for the 16 primary members, all-cloud target
  b  G13 primary fit without the S-bar/S insolation normalisation
  c  pattern of -dlnN_d/dt (Aqua MODIS) vs the G13 all-cloud residual and the G9 SH low-cloud residual
  d  G9/G15 candidate controls on the all-cloud target with the 16 primary members, 42.5-57.5 S and 42.5-57.5 N
  e  fraction explained at zero product-minus-sonde difference for 8 sonde samples; D by latitude band
Usage: python scripts/cloud_attribution/g17_referee.py [a b c d e] [--workers N]     Output: outputs/g17/<part>.json
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import itertools, json, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g5_ccf_ensemble as g5
from g5_ccf_ensemble import anomalies, box_trend, month_index, to5, ALPHAS, CCFS, AER_SRC, MET_SRC, T0, T1, TT0, TT1
import g13_global_allcloud as g13
from g13_global_allcloud import fit_boxes, area, recon, frac60, members
from g14_robustness import allcloud_fbct
from g7_residual_aerosol import wcorr
from darkening.config import ROOT, OUT
from darkening.grids import land_fraction_1deg
from darkening.stats import zone_weights
from darkening import runlog

OD = OUT / "g17"
PRIMARY = ("era5", "merra2")
SEED = 20261110
WORKERS = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 3


def base_inputs():
    ccf = xr.open_dataset(g5.OD / "ccf5.nc"); t5 = xr.open_dataset(g5.OD / "target5.nc").swcre_low
    tgt = allcloud_fbct().reindex(lat=t5.lat, lon=t5.lon, method="nearest", tolerance=0.01)
    mem = {m: v for m, v in members().items() if m.split("|")[0] in PRIMARY}
    return ccf, t5, tgt, mem


def rot_test(a, b, w):
    """Correlation and exhaustive rotation p over all 71 non-zero longitude shifts."""
    r = wcorr(a, b, w)
    null = np.array([wcorr(a, np.roll(b, s, axis=1), w) for s in range(1, a.shape[1])])
    return {"r": r, "p_rotation": float(np.mean(np.abs(null) >= abs(r))), "n_rotations": int(null.size)}


# ------------------------------------------------------------------------------------------------- a: recovery
_G = {}


def _init(g):
    _G.update(g)


def coef_box(args):
    """g5.ridge_box for one member, returning the CV-alpha coefficients, their (key, row, col) and residual stats."""
    i, j, m = args
    y = _G["y"][:, i, j]
    if np.isfinite(y).mean() < 0.75:
        return None
    nlat, nlon = _G["y"].shape[1:]
    rows = [r for r in range(i - 2, i + 3) if 0 <= r < nlat]; cols = [(j + d) % nlon for d in range(-2, 3)]
    ok_y = np.isfinite(y); yy = y[ok_y] - y[ok_y].mean(); n = yy.size; folds = np.array_split(np.arange(n), 5)
    blocks, idx = [], []
    for key in _G["members"][m]:
        Xd = _G["Xd"][key]
        for r in rows:
            for q in cols:
                col = Xd[:, r, q]
                if not np.isfinite(_G["sd"][key][r, q]) or np.isfinite(col).mean() < 0.75:
                    continue
                blocks.append(np.nan_to_num(col[ok_y])); idx.append((key, r, q))
    X = np.column_stack(blocks); X = X - X.mean(0)
    mse = np.zeros(len(ALPHAS))
    for f in folds:
        trn = np.setdiff1d(np.arange(n), f); xm = X[trn].mean(0)
        U, s, Vt = np.linalg.svd(X[trn] - xm, full_matrices=False); uy = U.T @ (yy[trn] - yy[trn].mean())
        for k, a in enumerate(ALPHAS):
            b = Vt.T @ (s / (s ** 2 + a) * uy)
            mse[k] += np.sum((yy[f] - yy[trn].mean() - (X[f] - xm) @ b) ** 2)
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    b = Vt.T @ (s / (s ** 2 + ALPHAS[int(np.argmin(mse))]) * (U.T @ yy))
    e = yy - X @ b
    phi = float(np.corrcoef(e[:-1], e[1:])[0, 1]) if e.std() > 0 else 0.0
    return (i, j, m, b, idx, float(e.std()), phi, float(np.sqrt(mse.min() / n)))


def part_a():
    ccf, t5, tgt, mem = base_inputs()
    keys = sorted(set(sum(mem.values(), [])))
    y_dt, y_a = anomalies(tgt)
    Xd, Xfull, Xt, sd = {}, {}, {}, {}
    for k in keys:
        d, a = anomalies(ccf[k]); s = d.std("time"); s = s.where(s > 0)
        Xd[k] = (d / s).sel(time=y_dt.time).transpose("time", "lat", "lon").values.astype(np.float64)
        Xfull[k] = (a / s).sel(time=tgt.time).transpose("time", "lat", "lon").values.astype(np.float64)
        Xt[k] = box_trend(a / s).transpose("lat", "lon").values
        sd[k] = s.transpose("lat", "lon").values
    yv = y_dt.transpose("time", "lat", "lon").values.astype(np.float64)
    nlat, nlon = yv.shape[1:]
    g = {"y": yv, "Xd": Xd, "sd": sd, "members": mem}
    with Pool(WORKERS, initializer=_init, initargs=(g,)) as pool:
        fits = [r for r in pool.imap_unordered(coef_box, [(i, j, m) for m in mem for i in range(nlat) for j in range(nlon)], chunksize=16) if r is not None]
    # review fix (2026-11-10): the noise was drawn in pool-completion order, so a rerun with the same seed differed;
    # draw in a fixed (member, i, j) order
    fits.sort(key=lambda f: (f[2], f[0], f[1]))
    out = synth(fits, Xfull, Xt, tgt, t5, ccf, mem, SEED, "insample")
    # post-hoc sensitivity (labelled, after the review): 4 more noise realisations, and the noise sigma set to the
    # CV RMSE at the chosen alpha instead of the in-sample residual SD
    sens = {"insample": [out["ensemble_recovery_ratio"]], "cv_rmse": []}
    for k in range(5):
        if k > 0:
            sens["insample"].append(synth(fits, Xfull, Xt, tgt, t5, ccf, mem, SEED + k, "insample")["ensemble_recovery_ratio"])
        sens["cv_rmse"].append(synth(fits, Xfull, Xt, tgt, t5, ccf, mem, SEED + k, "cv")["ensemble_recovery_ratio"])
    out["posthoc_sensitivity_ratios"] = {**sens, "seeds": [SEED + k for k in range(5)],
                                         "insample_mean": float(np.mean(sens["insample"])), "cv_rmse_mean": float(np.mean(sens["cv_rmse"]))}
    print(json.dumps(out["posthoc_sensitivity_ratios"], default=float), flush=True)
    return out


def synth(fits, Xfull, Xt, tgt, t5, ccf, mem, seed, sigma_kind):
    rng = np.random.default_rng(seed)
    nt = tgt.time.size; nlat, nlon = t5.shape[1:]
    res = {}
    lat = t5.lat; fr = frac60(lat)
    for m in mem:
        ysyn = np.full((nt, nlat, nlon), np.nan); true = np.full((nlat, nlon), np.nan)
        for i, j, mm, b, idx, sig_in, phi, sig_cv in (f for f in fits if f[2] == m):
            sig = sig_in if sigma_kind == "insample" else sig_cv
            sig_x = np.column_stack([np.nan_to_num(Xfull[k][:, r, q]) for k, r, q in idx])
            eps = np.empty(nt); eps[0] = rng.standard_normal() * sig
            innov = sig * np.sqrt(max(1 - phi ** 2, 1e-6))
            for t in range(1, nt):
                eps[t] = phi * eps[t - 1] + innov * rng.standard_normal()
            ysyn[:, i, j] = sig_x @ b + eps
            true[i, j] = float(np.sum(b * np.array([Xt[k][r, q] for k, r, q in idx])))
        ys = xr.DataArray(ysyn, dims=("time", "lat", "lon"), coords={"time": tgt.time, "lat": tgt.lat, "lon": tgt.lon})
        C, _ = fit_boxes(ys, ccf, {m: mem[m]})
        rc = area(recon(C[m]), lat) * fr; tr = area(true, lat) * fr
        res[m] = {"true": tr, "recovered": rc, "ratio": rc / tr}
        print(m, f"true {tr:+.3f} recovered {rc:+.3f} ratio {rc / tr:.2f}", flush=True)
    ratios = np.array([v["ratio"] for v in res.values()])
    mean_ratio = float(np.mean([v["recovered"] for v in res.values()]) / np.mean([v["true"] for v in res.values()]))
    j13 = json.loads((OUT / "g13" / "allcloud.json").read_text())["primary_g6b"]["60S-60N"]["fraction_explained"]
    reading = ("unbiased; the 27 % stands" if 0.8 <= mean_ratio <= 1.2 else "attenuated" if mean_ratio < 0.8 else "inflated")
    out = {"members": res, "ensemble_recovery_ratio": mean_ratio, "member_ratio_range": [float(ratios.min()), float(ratios.max())],
           "reading": reading, "g13_fraction": j13, "corrected_fraction": j13 / mean_ratio}
    print(json.dumps({k: v for k, v in out.items() if k != "members"}, default=float), flush=True)
    return out


# ------------------------------------------------------------------------------------------------- b: raw target
def part_b():
    ccf, t5, _, _ = base_inputs()
    from g10_sh_cloudtypes import merged
    f, ins = merged(lambda d: {"cre": d.clr_sw - d.all_sw}, lat=(-60.0, 60.0))
    tgt = to5(month_index(f["cre"].compute())).sel(time=slice(T0, T1)).reindex(lat=t5.lat, lon=t5.lon, method="nearest", tolerance=0.01)
    mem_all = members()
    C, obs = fit_boxes(tgt, ccf, mem_all)
    lat = t5.lat; fr = frac60(lat); o = area(obs, lat) * fr
    gm = g13.gmst_trend()
    out = {"observed_raw": o}
    for name, eis in (("primary_g6b", PRIMARY), ("sounders", ("airs", "climcaps")), ("all_40", tuple(g5.EIS_SRC))):
        ms = [m for m in mem_all if m.split("|")[0] in eis]
        rec = np.array([area(recon(C[m]), lat) * fr for m in ms])
        out[name] = {"reconstructed_mean": float(rec.mean()), "fraction": float(rec.mean() / o), "fraction_min": float(np.min(rec / o)),
                     "fraction_max": float(np.max(rec / o)),
                     "per_K_hadcrut5": {"observed": o / gm["hadcrut5"]["slope"], "reconstructed": float(rec.mean()) / gm["hadcrut5"]["slope"]}}
    p = out["primary_g6b"]
    out["verdict"] = ("meteorology explains a minority" if p["fraction"] < 0.5 and p["fraction_max"] < 0.5
                      else "meteorology explains most" if p["fraction"] >= 0.5 and p["fraction_min"] >= 0.33 else "mixed")
    # post-hoc (added 2026-11-10 after the pre-registered numbers above were recorded): where the raw-target fraction
    # differs from G13, by band, primary members; band means are not scaled to the global area (as in G13)
    la = lat.values; ms = [m for m in mem_all if m.split("|")[0] in PRIMARY]
    regs = {"NH": la > 0, "SH": la < 0, "20S-20N": abs(la) < 20, "20-40S": (la > -40) & (la < -20), "40-60S": la < -40,
            "20-40N": (la > 20) & (la < 40), "40-60N": la > 40}
    out["posthoc_bands_primary"] = {}
    for k, rows in regs.items():
        mask = np.broadcast_to(rows[:, None], obs.shape)
        rec = np.array([area(recon(C[m]), lat, mask) for m in ms])
        out["posthoc_bands_primary"][k] = {"observed": area(obs, lat, mask), "reconstructed_mean": float(rec.mean()),
                                           "reconstructed_min": float(rec.min()), "reconstructed_max": float(rec.max())}
    print(json.dumps(out, default=float)[:600], flush=True)
    return out


# ------------------------------------------------------------------------------------------------- c: N_d pattern
def part_c():
    from darkening.modis import droplet_number
    t5 = xr.open_dataset(g5.OD / "target5.nc").swcre_low
    ds = xr.open_mfdataset(sorted((ROOT / "data" / "extract" / "myd08_m3").glob("*.nc")), combine="by_coords")
    nd = droplet_number(ds["Cloud_Optical_Thickness_Liquid_Mean_Mean"], ds["Cloud_Effective_Radius_Liquid_Mean_Mean"])
    lnd = np.log(nd.where(nd > 0))
    lnd5 = to5(month_index(lnd.compute())).sel(time=slice(T0, T1)).reindex(lat=t5.lat, lon=t5.lon, method="nearest", tolerance=0.01)
    tr = -box_trend(anomalies(lnd5)[1]).transpose("lat", "lon").values
    lf5 = land_fraction_1deg().sel(lat=slice(-60, 60)).coarsen(lat=5, lon=5, boundary="trim").mean().reindex(lat=t5.lat, lon=t5.lon, method="nearest").values
    tr = np.where(lf5 < 0.5, tr, np.nan)
    w = zone_weights(t5.lat).broadcast_like(t5.isel(time=0, drop=True)).values
    R13 = xr.open_dataset(OUT / "g13" / "allcloud_boxes.nc")["residual_primary_g6b"].values
    R9 = xr.open_dataarray(OUT / "g9" / "base_residual_map.nc").values
    rows = ((t5.lat >= -57.5) & (t5.lat <= -42.5)).values[:, None]
    out = {"i_g13_allcloud_residual": rot_test(R13, tr, w), "ii_g9_sh_lowcloud_residual": rot_test(np.where(rows, R9, np.nan), np.where(rows, tr, np.nan), w),
           "mean_minus_dlnNd_ocean_60S60N_per_dec": area(tr, t5.lat)}
    for k in ("i_g13_allcloud_residual", "ii_g9_sh_lowcloud_residual"):
        out[k]["verdict"] = "N_d-patterned" if out[k]["r"] > 0 and out[k]["p_rotation"] < 0.05 else "not N_d-patterned"
    print(json.dumps(out, default=float), flush=True)
    return out


# ------------------------------------------------------------------------------------------------- d: controls, all cloud
def part_d():
    from g9_sh_candidates import build, run_configs, summarise, anomalies_w, box_trend_w
    import g15_biogenic_smoke as g15
    ccf, t5, tgt, mem = base_inputs()
    ex5 = xr.open_dataset(OUT / "g9" / "extra5.nc"); ex15 = {k: v.reindex(lat=t5.lat, lon=t5.lon) for k, v in g15.fields().items()}
    fam = lambda m: "cams" if m.split("|")[1].startswith("cams") else "m2"
    met = lambda m: m.split("|")[2]
    flds = {k: ccf[k] for k in sorted(set(sum(mem.values(), [])))}
    for k in ("STORM_era5", "MCAO_era5", "MCAO_merra2", "SS_cams", "SS_m2", "DU_cams", "DU_m2"):
        flds[k] = ex5[k].reindex(lat=t5.lat, lon=t5.lon)
    flds |= ex15
    yv, Xd, Xt, sd, obs = build(flds, tgt, g5.TR0, g5.TR1, TT0, TT1)
    lat = t5.lat.values; w = zone_weights(t5.lat).values; nlon = t5.lon.size
    ice = ex5.ICE_sector; ice_d, ice_a = anomalies_w(ice, g5.TR0, g5.TR1); ice_cols = {}
    for j in range(nlon):
        sdw = float(ice_d.isel(lon5=j).std("time"))
        ice_cols[j] = None if not np.isfinite(sdw) or sdw <= 0 else (
            (ice_d.isel(lon5=j) / sdw).sel(time=tgt.sel(time=slice(g5.TR0, g5.TR1)).time).values.astype(np.float64),
            float(box_trend_w(ice_a.isel(lon5=j) / sdw, TT0, TT1)))
    common = {"base": lambda m: [], "MCAO": lambda m: [f"MCAO_{met(m)}"], "sea_salt": lambda m: [f"SS_{fam(m)}"],
              "dust": lambda m: [f"DU_{fam(m)}"], "chl": lambda m: ["CHL"], "OM": lambda m: [f"OM_{fam(m)}"], "BC": lambda m: [f"BC_{fam(m)}"]}
    regions = {"SH_42.5-57.5S": ((-57.5, -42.5), {**common, "storm": lambda m: ["STORM_era5"], "sea_ice": lambda m: [],
                                                 "joint": lambda m: ["STORM_era5", f"MCAO_{met(m)}", f"SS_{fam(m)}", f"DU_{fam(m)}", "CHL", f"OM_{fam(m)}", f"BC_{fam(m)}"],
                                                 # review fix: the two pre-registered joints (G9 T6, G15); "joint" above
                                                 # (all eight) was not pre-registered for the SH
                                                 "joint_T6": lambda m: ["STORM_era5", f"MCAO_{met(m)}", f"SS_{fam(m)}", f"DU_{fam(m)}"],
                                                 "joint_G15": lambda m: ["CHL", f"OM_{fam(m)}", f"BC_{fam(m)}"]}),
               "NH_42.5-57.5N": ((42.5, 57.5), {**common, "joint": lambda m: [f"MCAO_{met(m)}", f"SS_{fam(m)}", f"DU_{fam(m)}", "CHL", f"OM_{fam(m)}", f"BC_{fam(m)}"]})}
    g13b = xr.open_dataset(OUT / "g13" / "allcloud_boxes.nc")
    out = {}
    for rname, ((la0, la1), blocks) in regions.items():
        rows = [i for i, la in enumerate(lat) if la0 <= la <= la1]
        boxes = [(i, j) for i in rows for j in range(nlon)]
        box_cols = {c: [] for c in blocks}
        if rname.startswith("SH"):
            box_cols["sea_ice"] = [lambda i, j: ice_cols[j]]; box_cols["joint"] = box_cols["sea_ice"]; box_cols["joint_T6"] = box_cols["sea_ice"]
        res = run_configs(list(blocks), yv, Xd, Xt, sd, mem, blocks, box_cols, boxes, nproc=WORKERS)
        summ = {c: summarise(res[c], obs, w, mem) for c in res}
        base = np.array([summ["base"][m][0] for m in mem])
        # consistency check against the G13 primary residual over the same boxes
        Rg = g13b["residual_primary_g6b"].values
        chk = float(sum(w[i] * Rg[i, j] for i, j in boxes if np.isfinite(Rg[i, j])) / sum(w[i] for i, j in boxes if np.isfinite(Rg[i, j])))
        r = {"base_residual_mean": float(base.mean()), "g13_residual_same_boxes": chk}
        if abs(base.mean() - chk) > 0.002:
            raise SystemExit(f"{rname}: base {base.mean():.4f} != G13 residual {chk:.4f}: stop")
        for c in blocks:
            if c == "base":
                continue
            rr = np.array([summ[c][m][0] for m in mem]); red = base - rr; p10, p90 = np.percentile(red, [10, 90]); frac = float(np.mean(red / base))
            cvd = float(np.mean([summ[c][m][2] - summ["base"][m][2] for m in mem]))
            r[c] = {"residual_mean": float(rr.mean()), "reduction_fraction_mean": frac, "reduction_abs_p10_p90": [float(p10), float(p90)],
                    "cv_skill_change": cvd, "verdict": "explains" if frac >= 0.5 and p10 > 0 else ("partial" if frac >= 0.2 else "does not explain"),
                    "flag_reduction_without_cv_gain": bool(frac >= 0.2 and cvd <= 0)}
        out[rname] = r
        print(rname, {k: (round(v["reduction_fraction_mean"], 3), v["verdict"]) for k, v in r.items() if isinstance(v, dict)}, flush=True)
    return out


# ------------------------------------------------------------------------------------------------- e: sonde samples
def part_e():
    from g6_sonde_t700 import box_stats, SEED as S6
    d = xr.open_dataset(OUT / "g13" / "allcloud_boxes.nc"); lat = d.lat; fr = frac60(lat); o = area(d.obs_trend.values, lat) * fr
    srcs = list(g5.EIS_SRC)
    frac_src = {s: np.mean([area(d.recon_trend.sel(member=m).values, lat) * fr for m in d.member.values if m.startswith(s + "|")]) / o for s in srcs}
    g6 = json.loads((OUT / "g6" / "sonde_t700.json").read_text()); g6b = json.loads((OUT / "g6b" / "cuon.json").read_text())
    out = {"fraction_by_source": frac_src, "samples": {}}
    for lab, J, key in (("raw", g6, "D_{}"), ("homogenised", g6b, "D_{}_hom")):
        for smp in ("all", "marine", "lat35", "known_elevation"):
            if smp not in J["samples"]:
                continue
            x = np.array([J["samples"][smp][key.format(s)]["mean"] for s in srcs]); y = np.array([frac_src[s] for s in srcs])
            b = np.polyfit(x, y, 1)
            out["samples"][f"{lab}_{smp}"] = {"fraction_at_D0": float(np.polyval(b, 0.0)), "slope": float(b[0])}
    vals = [v["fraction_at_D0"] for v in out["samples"].values()]
    out["range"] = [float(min(vals)), float(max(vals))]
    st = pd.DataFrame(g6["stations"]).set_index("id"); adj = pd.DataFrame(g6b["stations"]).set_index("id")["trend_adj"]
    st = st.join(adj, how="inner").dropna(subset=["trend_adj"])
    bl = np.floor(st.lat.values / 5) * 5 + 2.5; bo = np.floor((st.lon.values % 360) / 5) * 5 + 2.5
    boxes = np.array([f"{a:+.1f}_{b:.1f}" for a, b in zip(bl, bo)])
    wts = pd.Series({k: float(np.cos(np.deg2rad(float(k.split("_")[0])))) for k in np.unique(boxes)})
    bands = {"40-60S": (-60, -40), "20-40S": (-40, -20), "20S-20N": (-20, 20), "20-40N": (20, 40), "40-60N": (40, 60)}
    out["D_hom_by_band"] = {}
    for bn, (a0, a1) in bands.items():
        mk = ((st.lat >= a0) & (st.lat < a1)).values
        out["D_hom_by_band"][bn] = {"n_stations": int(mk.sum()),
                                    **{s: box_stats((st[f"D_{s}"] + st.trend_adj).values[mk], boxes[mk], wts, np.random.default_rng(S6)) for s in srcs}}
    print(json.dumps({"samples": out["samples"], "range": out["range"]}, default=float), flush=True)
    return out


# ------------------------------------------------------------- f: POST-HOC (2026-11-10, after a-e): bands by EIS source
def part_f():
    """Descriptive, not pre-registered: G13 (normalised all-cloud) band means of the observed trend and of the
    reconstruction for each EIS source (8 members each), from outputs/g13/allcloud_boxes.nc. Band means are not scaled
    to the global area."""
    d = xr.open_dataset(OUT / "g13" / "allcloud_boxes.nc"); la = d.lat.values; obs = d.obs_trend.values
    bands = {"40-60S": la < -40, "20-40S": (la < -20) & (la > -40), "20S-20N": abs(la) < 20, "20-40N": (la > 20) & (la < 40),
             "40-60N": la > 40}
    mask = lambda rows: np.broadcast_to(rows[:, None], obs.shape)
    out = {"observed": {b: area(obs, d.lat, mask(r)) for b, r in bands.items()}, "by_eis": {}}
    for s in g5.EIS_SRC:
        ms = [m for m in d.member.values if m.split("|")[0] == s]
        rec = {b: np.array([area(d.recon_trend.sel(member=m).values, d.lat, mask(r)) for m in ms]) for b, r in bands.items()}
        out["by_eis"][s] = {b: {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max())} for b, v in rec.items()}
    allm = {b: np.array([area(d.recon_trend.sel(member=m).values, d.lat, mask(r)) for m in d.member.values]) for b, r in bands.items()}
    out["all_40_max"] = {b: float(v.max()) for b, v in allm.items()}
    ok = np.isfinite(obs); w = np.broadcast_to(zone_weights(d.lat).values[:, None], obs.shape) * ok
    out["share_of_observed_from_abs_lat_gt_40"] = float(np.nansum((obs * w)[abs(la) > 40]) / np.nansum(obs * w))
    print(json.dumps(out, default=float)[:800], flush=True)
    return out


# ------------------------------------------------- g: POST-HOC (2026-11-10, after G19): band contributions by CCF
def part_g():
    """Descriptive, not pre-registered: which CCFs carry the reconstructed trend in each band (G13 primary fit,
    normalised all-cloud target, 16 members; band means not scaled to the global area)."""
    ccf, t5, tgt, mem = base_inputs()
    C, obs = fit_boxes(tgt, ccf, mem)
    la = t5.lat.values
    bands = {"40-60S": la < -40, "20-40S": (la < -20) & (la > -40), "20S-20N": abs(la) < 20, "20-40N": (la > 20) & (la < 40), "40-60N": la > 40}
    out = {"check_obs_40-60S": area(obs, t5.lat, np.broadcast_to(bands["40-60S"][:, None], obs.shape))}
    for b, rows in bands.items():
        mask = np.broadcast_to(rows[:, None], obs.shape)
        out[b] = {c: float(np.mean([area(C[m][:, :, k], t5.lat, mask) for m in mem])) for k, c in enumerate(CCFS)}
        out[b]["total"] = float(np.mean([area(recon(C[m]), t5.lat, mask) for m in mem]))
    print(json.dumps(out, default=float), flush=True)
    return out


if __name__ == "__main__":
    OD.mkdir(parents=True, exist_ok=True)
    parts = [p for p in sys.argv[1:] if p in "abcdefg" and len(p) == 1] or list("abcde")
    for p in parts:
        r = {"a": part_a, "b": part_b, "c": part_c, "d": part_d, "e": part_e, "f": part_f, "g": part_g}[p]()
        (OD / f"part_{p}.json").write_text(json.dumps(r, indent=1, default=float))
    runlog.write(OD / f"log_{''.join(parts)}", {"inputs": ["outputs/g5/ccf5.nc", "outputs/g5/target5.nc", "outputs/g13/allcloud_boxes.nc",
               "outputs/g9/extra5.nc", "outputs/g9/base_residual_map.nc", "outputs/g6/sonde_t700.json", "outputs/g6b/cuon.json",
               "data/extract/fbct42_ta_4a", "data/extract/fbct42_n20_1b", "data/extract/myd08_m3", "data/extract/modisa_chl"]})
