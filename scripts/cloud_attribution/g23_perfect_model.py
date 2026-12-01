"""G23: does the CCF method reconstruct mid-latitude SW cloud trends in models, where the answer is known?
(pre-registered in docs/analysis_plan.md, "G23", 2026-11-10 14:01:34 UTC; text sha256 in outputs/logs/prereg_hashes.txt)

Perfect-model test: in each CMIP6 model of G20's ssp245 sample (data fetched by scripts/acquisition/fetch_cmip6_ccf2d.py), the model's own
SW cloud-radiative-effect trend T_m (C = rsutcs - rsut, S-bar/S-normalised as the G13 target, 5-degree boxes) is reconstructed
(R_m) from the model's own predictors with the G13 ridge fit, called through the same functions as G21
(g21_structural.prepare / run_fits / postprocess -> g17.coef_box, g18.skill_box, g13 recon / area). E_m = T_m - R_m.
Primary configuration: six factors (SST, EIS, RH700, omega700, SSTadv, WS), no aerosol, one member per model. The observed
counterpart is the same six-factor fit on the observed fields (4 members); the observed seven-factor fit through this code path
must reproduce G13's band reconstructions to 1e-6 (verification ii) before any model is fitted.

Stages (python scripts/cloud_attribution/g23_perfect_model.py <stage> [--workers N] [--models A,B] [--redo]):
  prep    per model: native fields -> 1-degree CERES-type grid (interp_periodic, longitude padded) -> predictors, target -> 5-degree
          boxes; outputs/g23/ccf_<model>.nc (gitignored).
  obs     observed counterparts (6-factor 4 members, 7-factor 16, raw, 5-factor no EIS) + verification (ii); outputs/g23/obs.json.
  fit     per model: four configurations (six; six on the raw target; seven with ln od550aer; five without EIS), band statistics,
          verification (i) raw band trends against G20; outputs/g23/model_<model>.json. Refuses to run unless verification (ii) passed.
  synth   verification (iii): synthetic target from known coefficients + white noise; outputs/g23/synthetic.json (registered model only;
          `--all` adds every model, as in the committed file).
  summary across-model statistics, decision rules, sensitivities -> outputs/g23/perfect_model.json (+ run_log.json).
  posthoc POST-HOC descriptions defined 2026-11-11 after the results were seen (calibrated prediction, E on T, registered five-factor
          comparator, T from the window's own climatology); reads the summary, per-model, obs and G21 JSONs only -> outputs/g23/posthoc.json
          (+ outputs/g23/log_posthoc/run_log.json; the summary run_log.json is not rewritten).
From scratch, as committed: prep, obs, `fit --redo` (fit skips a model whose model_<model>.json exists), `synth --all`, summary, posthoc.
Only the boxes of the decision bands are not special: all 24 x 72 boxes are fitted (each box's fit is independent of every other).
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, sys, time, warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats as sps

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g5_ccf_ensemble as g5
from g5_ccf_ensemble import anomalies, to5, eis_lts, sst_adv, CCFS, T0, T1, TT0, TT1, month_index
from g13_global_allcloud import area, recon
import g17_referee as g17
import g21_structural as g21
from g14_robustness import allcloud_fbct
from g10_sh_cloudtypes import merged
from darkening.config import RAW, OUT, ROOT
from darkening.grids import land_fraction_1deg
from darkening.stats import zone_weights, linear_trend, deseasonalize
from darkening import runlog

OD = OUT / "g23"
EX = ROOT / "data" / "extract" / "cmip6_ccf2d"
G20 = OUT / "g20" / "cmip6_bands.json"
WORKERS = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 12
MODELS = sys.argv[sys.argv.index("--models") + 1].split(",") if "--models" in sys.argv else None
REDO = "--redo" in sys.argv
SEED = 20261110
NLAT, NLON = 24, 72
FACTORS = ["SST", "EIS", "RH700", "omega700", "SSTadv", "WS"]
CONFIGS = {"six": (FACTORS, "norm"), "six_raw": (FACTORS, "raw"), "seven": (FACTORS + ["aer"], "norm"),
           "five_noEIS": ([f for f in FACTORS if f != "EIS"], "norm")}
BANDS = {"40-60S": "S", "40-60N": "N", "20S-20N": "T", "60S-60N": "A", "40-60S_ocean": "So", "40-60N_ocean": "No"}
DECISION = ("40-60S", "40-60N")
VERIF_I_LIMIT = 0.03
GRID1 = xr.DataArray(np.zeros((140, 360)), dims=("lat", "lon"), coords={"lat": np.arange(-69.5, 70, 1.0), "lon": np.arange(0.5, 360, 1.0)})
REQUIRED = ["rsut", "rsutcs", "rsdt", "ts", "tas", "psl", "uas", "vas", "sfcWind", "ta", "zg", "hur", "wap"]


# ----------------------------------------------------------------------------------------------------- models and prep
def sample():
    """(models retained, dropped {model: reason}) from the fetch outputs: every required variable file present and not in FAILURES.json."""
    sel = json.loads((EX / "SELECTION.json").read_text())["models"]
    fails = json.loads((EX / "FAILURES.json").read_text()) if (EX / "FAILURES.json").exists() else {}
    keep, drop = {}, {}
    for m, info in sorted(sel.items()):
        mem = info["member"]
        miss = [v for v in info["missing_required"]]
        if miss:
            drop[m] = "required variable missing in the catalogue: " + "; ".join(miss); continue
        bad = [f"{v}: {fails[f'{m}|{mem}|{v}']['error'][:120]}" for v in REQUIRED if f"{m}|{mem}|{v}" in fails]
        absent = [v for v in REQUIRED if not (EX / f"{m}__{mem}__{v}.nc").exists()]
        if bad or absent:
            drop[m] = "data defect or fetch failure: " + "; ".join(bad + [f"{v} file absent" for v in absent if f'{m}|{mem}|{v}' not in fails]); continue
        keep[m] = {"member": mem, "has_aerosol": (EX / f"{m}__{mem}__od550aer.nc").exists()}
    if MODELS:
        keep = {m: v for m, v in keep.items() if m in MODELS}
    return keep, drop


def load_var(m, mem, v):
    d = xr.open_dataset(EX / f"{m}__{mem}__{v}.nc")
    t = pd.PeriodIndex.from_fields(year=d.year.values.astype(int), month=d.month.values.astype(int), freq="M").to_timestamp()
    x = d[v].assign_coords(time=t).load()
    return x.sel(time=slice(T0, T1)), d.attrs


def to_grid(x):
    """Native lat-lon field -> the 1-degree grid, the same operation as darkening.ccf.interp_periodic (sort, wrap, xarray linear interp
    to the grid) with the wrap applied on both sides: longitudes to 0-360 and sorted, the last column also at lon-360 and the first at
    lon+360, so that cells west of the first model longitude are covered (interp_periodic wraps only the eastern side, which leaves
    lon < lon[0] as NaN for models whose first longitude is > 0.5, and cannot be called on an already padded array: duplicate index)."""
    x = x.assign_coords(lon=x.lon % 360).sortby("lon").sortby("lat").transpose("time", "lat", "lon")
    west = x.isel(lon=-1).assign_coords(lon=float(x.lon[-1]) - 360.0)
    east = x.isel(lon=0).assign_coords(lon=float(x.lon[0]) + 360.0)
    return xr.concat([west, x, east], dim="lon").interp(lat=GRID1.lat, lon=GRID1.lon).transpose("time", "lat", "lon")


def prep_model(args):
    m, mem, has_aer = args
    t0 = time.time()
    land = land_fraction_1deg().interp(lat=GRID1.lat, lon=GRID1.lon) >= 0.5
    f, attrs = {}, {}
    for v in REQUIRED + (["od550aer"] if has_aer else []):
        x, a = load_var(m, mem, v)
        if v == "hur":                                              # decision 2026-11-10: record maximum and share > 110 % in 60S-60N
            hv = x.sel(lat=slice(-60, 60)).values if float(x.lat[0]) < float(x.lat[-1]) else x.sel(lat=slice(60, -60)).values
            hv = hv[np.isfinite(hv)]
            hur_stats = {"max": float(np.nanmax(x.values)), "share_gt_110_in_60S60N": float((hv > 110).mean())}
        f[v] = to_grid(np.log(x.clip(min=1e-12)) if v == "od550aer" else x)       # ln od550aer, then regrid (as g5: log, then regrid)
        attrs[v] = {k: a.get(k) for k in ("grid_label", "plev_found_Pa", "finite_fraction")}
    out = {"SST": f["ts"], "RH700": f["hur"], "omega700": f["wap"], "WS": f["sfcWind"], "SSTadv": sst_adv(f["uas"], f["vas"], f["ts"]),
           "EIS": eis_lts(f["tas"], f["psl"], f["ta"], f["zg"], land)}
    if has_aer:
        out["aer"] = f["od550aer"]
    cre = f["rsutcs"] - f["rsut"]
    ins = f["rsdt"]
    cre_n = cre * ins.sel(time=slice(TT0, TT1)).mean("time") / ins.where(ins > 0)       # as g13: cre * S-bar / S
    ds = xr.Dataset({k: to5(v.drop_vars([c for c in v.coords if c not in ("time", "lat", "lon")]).astype("float32")) for k, v in
                     {**out, "tgt_norm": cre_n, "tgt_raw": cre}.items()})
    ds = ds.compute()
    ds.attrs.update({"model": m, "member": mem, "has_aerosol": int(has_aer), "grid": "1-degree lat -69.5..69.5, lon 0.5..359.5, 5-degree boxes",
                     "plev_700": json.dumps({v: attrs[v].get("plev_found_Pa") for v in ("ta", "zg", "hur", "wap")}),
                     "native_grids": json.dumps({v: a["grid_label"] for v, a in attrs.items()})})
    nan_frac = {k: float(ds[k].isnull().mean()) for k in ds}
    ds.attrs["hur_stats"] = json.dumps(hur_stats)
    tmp = OD / f"ccf_{m}.nc.tmp"; ds.to_netcdf(tmp); os.replace(tmp, OD / f"ccf_{m}.nc")
    return m, {"seconds": round(time.time() - t0, 1), "nan_fraction_5deg": nan_frac, "n_time": int(ds.time.size), "hur": hur_stats}


def prep(keep):
    OD.mkdir(parents=True, exist_ok=True)
    todo = [(m, v["member"], v["has_aerosol"]) for m, v in keep.items() if REDO or not (OD / f"ccf_{m}.nc").exists()]
    print(f"prep: {len(todo)} models", flush=True)
    with ProcessPoolExecutor(max_workers=min(WORKERS, 8)) as ex:
        for m, r in ex.map(prep_model, todo):
            print(f"  {m:18s} {r['seconds']:5.1f} s  NaN fraction (5-deg): " + " ".join(f"{k}={x:.3f}" for k, x in r["nan_fraction_5deg"].items() if x > 0), flush=True)


# -------------------------------------------------------------------------------------------------- fits and statistics
class Setup:
    """Geometry shared by every fit: 5-degree box latitudes, area weights, band masks, ocean mask, time axis."""

    def __init__(self, lat, lon, times):
        self.lat = lat; self.lon = lon; self.times = pd.DatetimeIndex(times)
        la = lat.values; self.wlat = zone_weights(lat).values
        lf = land_fraction_1deg().sel(lat=slice(-60, 60)).coarsen(lat=5, lon=5, boundary="trim").mean()
        lf5 = lf.reindex(lat=lat, lon=lon, method="nearest", tolerance=0.01).values
        assert np.isfinite(lf5).all()
        sh = (la.size, lon.size)
        b = lambda rows: np.broadcast_to(rows[:, None], sh)
        ocean = lf5 < 0.1
        self.masks = {"40-60S": b(la < -40), "40-60N": b(la > 40), "20S-20N": b(np.abs(la) < 20), "60S-60N": np.ones(sh, bool)}
        self.masks["40-60S_ocean"] = self.masks["40-60S"] & ocean; self.masks["40-60N_ocean"] = self.masks["40-60N"] & ocean
        self.inwin = (self.times >= pd.Timestamp(TT0 + "-01")) & (self.times <= pd.Timestamp(TT1 + "-01"))


def fit_config(tgt, ccf, mem, skill, workers, boxes=None):
    """G13 fit through g21.prepare / run_fits / postprocess for every box (or `boxes`). Returns a dict of arrays."""
    boxes = boxes or [(i, j) for i in range(tgt.lat.size) for j in range(tgt.lon.size)]
    g, Xfull, Xt, ya, obs = g21.prepare(tgt, ccf, mem)
    fits = g21.run_fits(g, boxes, skill, workers)
    names = list(mem)
    C, Y, _ = g21.postprocess(fits, names, Xfull, Xt, ya.shape)
    fitted = np.zeros(ya.shape[1:], bool)
    for i, j, _, _ in fits:
        fitted[i, j] = True
    sk = {(i, j): s for i, j, _, s in fits} if skill else {}
    return {"C": C, "ya": ya, "obs": obs, "fitted": fitted, "sk": sk, "names": names, "n_boxes_fitted": len(fits), "n_boxes": len(boxes),
            "fits": fits, "Xfull": Xfull, "Xt": Xt, "g": g}


def trend_own_window(ser, times):
    """G20-style trend: calendar-month climatology of the window series itself removed (repo deseasonalize), repo linear_trend."""
    w = (times >= pd.Timestamp(TT0 + "-01")) & (times <= pd.Timestamp(TT1 + "-01"))
    s = xr.DataArray(ser[w], dims="time", coords={"time": times[w]})
    t = linear_trend(deseasonalize(s).values)
    return float(t["slope"])


def band_block(S, fr, mask, raw_target_series=None):
    """All statistics of one (configuration, band): target trend T, reconstructions R, E = T - R, contributions, skill."""
    fm = mask & fr["fitted"]
    n = int(fm.sum())
    if n == 0:
        return {"n_boxes_fitted": 0}
    ser = g21.band_series(fr["ya"], fm, S.wlat)
    T = g21.trend_ci(ser, S.times)
    Rm = {m: float(g21.band_area(recon(fr["C"][m]), S.lat, fm)) for m in fr["names"]}
    R = float(np.mean(list(Rm.values())))
    byf = {c: float(np.mean([g21.band_area(fr["C"][m][:, :, k], S.lat, fm) for m in fr["names"]])) for k, c in enumerate(CCFS)}
    out = {"n_boxes_fitted": n, "n_boxes_band": int(mask.sum()), "T": T["slope"], "T_ci95": T["ci95"], "T_mean_of_box_trends": float(g21.band_area(fr["obs"], S.lat, fm)),
           "T_own_window_climatology": trend_own_window(ser, S.times),
           "R": R, "R_members": Rm, "R_min": min(Rm.values()), "R_max": max(Rm.values()), "E": T["slope"] - R,
           "by_factor": byf, "by_factor_sum_check": float(sum(byf.values()) - R)}
    if fr["sk"]:
        for which, nm in ((0, "cv_r2"), (1, "lowfreq_r")):
            V = np.full(fr["fitted"].shape, np.nan)
            for (i, j), s in fr["sk"].items():
                V[i, j] = np.mean([s[m][which] for m in fr["names"]])
            out[nm] = float(g21.band_area(V, S.lat, fm))
    return out


def all_bands(S, fr):
    return {b: band_block(S, fr, S.masks[b]) for b in BANDS}


def model_mem(factors):
    return {"M": list(factors)}


def load_model(m):
    ds = xr.open_dataset(OD / f"ccf_{m}.nc")
    return ds


def fit_model(m, info, S, workers):
    t0 = time.time()
    ds = load_model(m)
    res = {"model": m, "member": info["member"], "has_aerosol": bool(info["has_aerosol"]), "configs": {}}
    for cname, (factors, tname) in CONFIGS.items():
        if cname == "seven" and not info["has_aerosol"]:
            continue
        tgt = ds["tgt_norm" if tname == "norm" else "tgt_raw"].load()
        tgt = tgt.sel(time=slice(T0, T1)).rename("tgt")
        fr = fit_config(tgt, ds, model_mem(factors), skill=(cname == "six"), workers=workers)
        res["configs"][cname] = {"n_boxes_fitted": fr["n_boxes_fitted"], "bands": all_bands(S, fr)}
        if cname == "six":
            # verification (i): raw band trend from the 5-degree boxes, G20's definition (own-window climatology), against G20
            raw = ds["tgt_raw"].sel(time=slice(T0, T1)).values.astype(np.float64)
            g20 = json.loads(G20.read_text())["scenarios"]["ssp245"]["per_model"][m]
            v1 = {}
            for b in ("40-60S", "40-60N", "20S-20N", "60S-60N"):
                ser = g21.band_series(raw, S.masks[b], S.wlat)
                mine = trend_own_window(ser, S.times)
                ref = g20[b]["C"]["slope"]
                v1[b] = {"from_5deg_boxes": mine, "g20_zonal": ref, "abs_diff": abs(mine - ref), "pass": bool(abs(mine - ref) <= VERIF_I_LIMIT)}
            res["verification_i"] = v1
            res["nan_fraction_target_5deg"] = float(ds["tgt_norm"].isnull().mean())
        print(f"    {m} {cname}: {fr['n_boxes_fitted']} boxes, " + " ".join(
            f"{b} T {res['configs'][cname]['bands'][b]['T']:+.3f} R {res['configs'][cname]['bands'][b]['R']:+.3f}" for b in DECISION), flush=True)
    res["seconds"] = round(time.time() - t0, 1)
    return res


def fit_models(keep, drop):
    obsj = OD / "obs.json"
    if not obsj.exists() or not json.loads(obsj.read_text()).get("verification_ii", {}).get("passed"):
        raise SystemExit("verification (ii) has not passed (outputs/g23/obs.json): no model fit is run")
    ds0 = xr.open_dataset(OD / f"ccf_{next(iter(keep))}.nc")
    S = Setup(ds0.lat, ds0.lon, ds0.time.values)
    for m, info in keep.items():
        p = OD / f"model_{m}.json"
        if p.exists() and not REDO:
            print(f"  {m}: present, skipped", flush=True); continue
        r = fit_model(m, info, S, WORKERS)
        p.write_text(json.dumps(r, indent=1, default=float))


# ------------------------------------------------------------------------------------------------- observed counterpart
def obs_members():
    ccf, t5, tgt, mem7 = g17.base_inputs()                                    # 16 members: EIS (era5, merra2) x aerosol (4) x met (2)
    mem6 = {f"{e}|{o}": [f"SST_{o}", f"EIS_{e}", f"RH700_{o}", f"omega700_{o}", f"SSTadv_{o}", f"WS_{o}"] for e in ("era5", "merra2") for o in ("era5", "merra2")}
    mem5 = {o: [f"SST_{o}", f"RH700_{o}", f"omega700_{o}", f"SSTadv_{o}", f"WS_{o}"] for o in ("era5", "merra2")}
    return ccf, t5, tgt, mem7, mem6, mem5


def obs_stage():
    t0 = time.time()
    OD.mkdir(parents=True, exist_ok=True)
    ccf, t5, tgt, mem7, mem6, mem5 = obs_members()
    assert np.allclose(ccf.lat.values, tgt.lat.values) and np.allclose(ccf.lon.values, tgt.lon.values)
    S = Setup(tgt.lat, tgt.lon, tgt.time.values)
    f, _ = merged(lambda d: {"cre": d.clr_sw - d.all_sw}, lat=(-60.0, 60.0))
    raw = to5(month_index(f["cre"].compute())).sel(time=slice(T0, T1)).reindex(lat=t5.lat, lon=t5.lon, method="nearest", tolerance=0.01)
    res = {"configs": {}}
    # --- seven factors, 16 members: verification (ii)
    fr7 = fit_config(tgt, ccf, mem7, skill=False, workers=WORKERS)
    res["configs"]["seven"] = {"n_boxes_fitted": fr7["n_boxes_fitted"], "bands": all_bands(S, fr7), "members": list(mem7)}
    v = {"tolerance": 1e-6, "bands": {}}
    d = xr.open_dataset(OUT / "g13" / "allcloud_boxes.nc")
    diffs = []
    for m in mem7:
        ref = d.recon_trend.sel(member=m).values; mine = recon(fr7["C"][m]); ok = fr7["fitted"] & np.isfinite(ref)
        diffs.append(float(np.max(np.abs(mine[ok] - ref[ok]))))
    v["box_level_max_abs_diff_vs_g13_allcloud_boxes"] = max(diffs)
    v["box_level_n_boxes_fitted_here_not_finite_in_g13"] = int((fr7["fitted"] & ~np.isfinite(d.recon_trend.sel(member=list(mem7)[0]).values)).sum())
    v["box_level_n_boxes_finite_in_g13_not_fitted_here"] = int((~fr7["fitted"] & np.isfinite(d.recon_trend.sel(member=list(mem7)[0]).values)).sum())
    pg = json.loads((OUT / "g17" / "part_g.json").read_text())
    ok_all = v["box_level_max_abs_diff_vs_g13_allcloud_boxes"] <= 1e-6 and v["box_level_n_boxes_fitted_here_not_finite_in_g13"] == 0
    for b in DECISION:
        mk = S.masks[b]
        ref_file = float(np.mean([area(d.recon_trend.sel(member=m).values, S.lat, mk) for m in mem7]))
        mine = res["configs"]["seven"]["bands"][b]["R"]
        v["bands"][b] = {"R_16_member_mean_here": mine, "R_from_g13_allcloud_boxes_nc": ref_file, "R_committed_g17_part_g": pg[b]["total"],
                         "diff_vs_nc": mine - ref_file, "diff_vs_committed_json": mine - pg[b]["total"]}
        ok_all &= abs(mine - ref_file) <= 1e-6 and abs(mine - pg[b]["total"]) <= 1e-6
    v["passed"] = bool(ok_all)
    res["verification_ii"] = v
    print("verification (ii):", json.dumps({k: x for k, x in v.items() if k != "bands"}, default=float), {b: (round(x["R_16_member_mean_here"], 6), round(x["diff_vs_nc"], 9), round(x["diff_vs_committed_json"], 9)) for b, x in v["bands"].items()}, flush=True)
    # --- six factors, 4 members (primary observed counterpart); raw target; five factors
    fr6 = fit_config(tgt, ccf, mem6, skill=True, workers=WORKERS)
    res["configs"]["six"] = {"n_boxes_fitted": fr6["n_boxes_fitted"], "bands": all_bands(S, fr6), "members": list(mem6)}
    fr6r = fit_config(raw, ccf, mem6, skill=False, workers=WORKERS)
    res["configs"]["six_raw"] = {"n_boxes_fitted": fr6r["n_boxes_fitted"], "bands": all_bands(S, fr6r), "members": list(mem6)}
    fr5 = fit_config(tgt, ccf, mem5, skill=False, workers=WORKERS)
    res["configs"]["five_noEIS"] = {"n_boxes_fitted": fr5["n_boxes_fitted"], "bands": all_bands(S, fr5), "members": list(mem5)}
    for c, x in res["configs"].items():
        print(f"  obs {c}: " + " ".join(f"{b} T {x['bands'][b]['T']:+.3f} R {x['bands'][b]['R']:+.3f} E {x['bands'][b]['E']:+.3f}" for b in DECISION), flush=True)
    # G21 committed numbers beside (T21e residual, T21a no-EIS)
    g21j = json.loads((OUT / "g21" / "structural.json").read_text())
    res["g21_committed"] = {b: {"O": g21j["T21a"][b]["O"], "R_withEIS_16_member_mean": g21j["T21a"][b]["R_withEIS"]["mean"],
                                "E_withEIS": g21j["T21e"][b]["O_minus_R"], "R_noEIS_8_member_mean": g21j["T21a"][b]["R_noEIS"]["mean"],
                                "E_noEIS": g21j["T21a"][b]["O"] - g21j["T21a"][b]["R_noEIS"]["mean"]} for b in DECISION}
    res["seconds"] = round(time.time() - t0, 1)
    (OD / "obs.json").write_text(json.dumps(res, indent=1, default=float))
    if not v["passed"]:
        raise SystemExit("verification (ii) FAILED: see outputs/g23/obs.json; no model fit is allowed")


# ----------------------------------------------------------------------------------------------- verification (iii)
def synth_stage(keep):
    """Synthetic target = sum_k b_k X_k(t) (the model's own CV-alpha coefficients, six factors, normalised target) + white noise with
    the in-sample residual variance of each box; refit; reconstructed band trend against the true one (sum b * predictor trends)."""
    OD.mkdir(parents=True, exist_ok=True)
    first = sorted(keep)[0]
    out = {"registered_model": first, "rule": "reconstructed band trend within 10 % of the true one (|rec - true| <= 0.1 |true|)",
           "seed": SEED, "models": {}}
    ds0 = xr.open_dataset(OD / f"ccf_{first}.nc")
    S = Setup(ds0.lat, ds0.lon, ds0.time.values)
    models = [first] + ([m for m in sorted(keep) if m != first] if "--all" in sys.argv else [])
    for k, m in enumerate(models):
        ds = load_model(m)
        tgt = ds["tgt_norm"].sel(time=slice(T0, T1)).load().rename("tgt")
        fr = fit_config(tgt, ds, model_mem(FACTORS), skill=False, workers=WORKERS)
        g, Xfull, Xt = fr["g"], fr["Xfull"], fr["Xt"]
        rng = np.random.default_rng(SEED + k)
        nt = tgt.time.size
        ysyn = np.full((nt,) + fr["fitted"].shape, np.nan); true = np.full(fr["fitted"].shape, np.nan)
        for i, j, coefs, _ in fr["fits"]:                              # fits are sorted by (i, j): fixed draw order
            b, idx = coefs["M"]
            y = g["y"][:, i, j]; ok = np.isfinite(y)
            X = np.column_stack([np.nan_to_num(g["Xd"][key][:, r, q][ok]) for key, r, q in idx]); X = X - X.mean(0)
            yy = y[ok] - y[ok].mean()
            sig = float((yy - X @ b).std())                           # in-sample residual std of this box's real fit
            cols = np.column_stack([np.nan_to_num(Xfull[key][:, r, q]) for key, r, q in idx])
            ysyn[:, i, j] = cols @ b + (0.0 if "--nonoise" in sys.argv else sig) * rng.standard_normal(nt)
            true[i, j] = float(np.sum(b * np.array([Xt[key][r, q] for key, r, q in idx])))
        ys = xr.DataArray(ysyn, dims=("time", "lat", "lon"), coords={"time": tgt.time, "lat": tgt.lat, "lon": tgt.lon}, name="tgt")
        fr2 = fit_config(ys, ds, model_mem(FACTORS), skill=False, workers=WORKERS)
        r = {}
        for bn in ("40-60S", "40-60N", "60S-60N"):
            fm = S.masks[bn] & fr["fitted"]
            tr = float(g21.band_area(true, S.lat, fm)); rc = float(g21.band_area(recon(fr2["C"]["M"]), S.lat, fm & fr2["fitted"]))
            r[bn] = {"true": tr, "reconstructed": rc, "ratio": rc / tr if tr != 0 else None, "abs_diff": abs(rc - tr), "within_10pct": bool(abs(rc - tr) <= 0.1 * abs(tr))}
        out["models"][m] = r
        print(f"  synth {m}: " + " ".join(f"{b} true {x['true']:+.3f} rec {x['reconstructed']:+.3f} ratio {x['ratio']:.2f}" for b, x in r.items()), flush=True)
    (OD / ("synthetic_nonoise.json" if "--nonoise" in sys.argv else "synthetic.json")).write_text(json.dumps(out, indent=1, default=float))


# --------------------------------------------------------------------------------------------------------- summary
def tcrit(n):
    return float(sps.t.ppf(0.975, n - 1))


def across(E, T, R):
    E, T, R = map(lambda a: np.asarray(a, float), (E, T, R))
    n = E.size
    mean, sd = float(E.mean()), float(E.std(ddof=1))
    ci = tcrit(n) * sd / np.sqrt(n)
    lr = sps.linregress(R, T)
    return {"N": int(n), "r_R_T": float(sps.pearsonr(R, T)[0]), "slope_T_on_R": float(lr.slope), "intercept": float(lr.intercept),
            "mean_E": mean, "mean_E_ci95": [mean - ci, mean + ci], "SD_E": sd, "RMS_E": float(np.sqrt(np.mean(E ** 2))),
            "n_observed_kind_failures": int(np.sum((T > 0) & (R < 0) & (np.abs(E) >= 0.5))), "mean_T": float(T.mean()), "mean_R": float(R.mean()),
            "spearman_R_T": float(sps.spearmanr(R, T)[0])}


def obs_vs(E, e_obs):
    E = np.asarray(E, float)
    return {"E_obs": float(e_obs), "rank_from_top": int(1 + np.sum(E > e_obs)), "n_models_ge_E_obs": int(np.sum(E >= e_obs)), "percentile_of_E_obs": float(100 * np.mean(E < e_obs)),
            "p90_of_E_m": float(np.percentile(E, 90)), "z": float((e_obs - E.mean()) / E.std(ddof=1)), "E_obs_exceeds_every_E_m": bool(e_obs > E.max()), "max_E_m": float(E.max())}


def verdicts(st, ov):
    r1 = ("outside the perfect-model error range" if ov["E_obs_exceeds_every_E_m"] else
          "upper tail" if ov["E_obs"] >= ov["p90_of_E_m"] else "within the perfect-model error range")
    r2 = ("reconstructs model trends" if st["r_R_T"] >= 0.6 and st["RMS_E"] <= 0.35 else
          "does not reconstruct model trends" if st["r_R_T"] < 0.3 or st["RMS_E"] >= 0.70 else "partial")
    lo, hi = st["mean_E_ci95"]
    r3 = "under-predicts darkening in models" if lo > 0 else "over-predicts" if hi < 0 else "no bias detected"
    return {"rule1": r1, "rule2": r2, "rule3": r3}


def stats_for(models, cfg, band, obs_cfg, obs_key="six"):
    ms = [m for m in sorted(models) if cfg in models[m]["configs"] and models[m]["configs"][cfg]["bands"][band].get("n_boxes_fitted", 0) > 0]
    b = {m: models[m]["configs"][cfg]["bands"][band] for m in ms}
    T = [b[m]["T"] for m in ms]; R = [b[m]["R"] for m in ms]; E = [b[m]["E"] for m in ms]
    st = across(E, T, R)
    ob = obs_cfg["bands"][band]
    st["observed"] = {"O": ob["T"], "R_mean": ob["R"], "R_min": ob["R_min"], "R_max": ob["R_max"], "R_members": ob["R_members"], "E_obs": ob["E"]}
    st.update(obs_vs(E, ob["E"]))
    return st, ms


def zelinka(ms, models):
    p = RAW / "zelinka_ecs" / "cmip56_forcing_feedback_ecs.json"
    if not p.exists():
        return None
    z = json.loads(p.read_text()); tab = {}
    for m in ms:
        v = z["CMIP6"].get(m)
        if v:
            mem = models[m]["member"]; mem = mem if mem in v else sorted(v)[0]
            tab[m] = {"SWCLD": v[mem]["SWCLD"], "variant": mem}
    return tab, z["metadata"]["version"]


def gm_trend(m, mem):
    p = EX / f"{m}__{mem}__ts_gm.nc"
    if not p.exists():
        return None
    d = xr.open_dataset(p)
    t = pd.PeriodIndex.from_fields(year=d.year.values.astype(int), month=d.month.values.astype(int), freq="M").to_timestamp()
    s = xr.DataArray(d.ts_gm.values, dims="time", coords={"time": t}).sel(time=slice(TT0, TT1))
    return float(linear_trend(deseasonalize(s).values)["slope"])


def summary(keep, drop):
    t0 = time.time()
    obs = json.loads((OD / "obs.json").read_text())
    if not obs["verification_ii"]["passed"]:
        raise SystemExit("verification (ii) not passed")
    models = {m: json.loads((OD / f"model_{m}.json").read_text()) for m in sorted(keep) if (OD / f"model_{m}.json").exists()}
    missing = [m for m in keep if m not in models]
    if missing:
        raise SystemExit(f"model results missing: {missing}")
    N = len(models)
    res = {"prereg": "docs/analysis_plan.md G23, 2026-11-10T14:01:34Z", "N_models": N, "models": sorted(models), "dropped": drop,
           "members": {m: models[m]["member"] for m in models}, "has_aerosol": {m: models[m]["has_aerosol"] for m in models},
           "window": [TT0, TT1], "training": ["2003-01", "2022-12"],
           "verification_ii": obs["verification_ii"], "verification_i": {m: models[m]["verification_i"] for m in models}}
    syn = OD / "synthetic.json"
    res["verification_iii"] = json.loads(syn.read_text()) if syn.exists() else None
    if N < 15:
        res["verdict"] = f"fewer than 15 models remain ({N}): G23 gives no verdict"
    # per-model table, primary
    res["per_model_primary_six"] = {m: {b: {k: models[m]["configs"]["six"]["bands"][b].get(k) for k in
                                           ("T", "T_ci95", "T_mean_of_box_trends", "T_own_window_climatology", "R", "E", "cv_r2", "lowfreq_r", "by_factor", "n_boxes_fitted")}
                                       for b in BANDS} for m in models}
    prim = {}
    for b in DECISION:
        st, ms = stats_for(models, "six", b, obs["configs"]["six"])
        st["verdicts"] = verdicts(st, st) if N >= 15 else None
        if st["verdicts"] and st["verdicts"]["rule3"] != "no bias detected":
            st["bias_corrected"] = {"E_obs_minus_mean_E_m": st["E_obs"] - st["mean_E"]}
        st["seven_factor_16_member_E_obs"] = obs["configs"]["seven"]["bands"][b]["E"]
        st["seven_factor_16_member"] = {k: obs["configs"]["seven"]["bands"][b][k] for k in ("T", "R", "R_min", "R_max", "E")}
        prim[b] = st
    res["primary"] = prim
    # observed counterpart skill + factor contributions beside the multi-model mean
    res["observed_six"] = {b: obs["configs"]["six"]["bands"][b] for b in BANDS}
    res["factor_contributions"] = {b: {"model_mean_six": {c: float(np.mean([models[m]["configs"]["six"]["bands"][b]["by_factor"][c] for m in models])) for c in CCFS if c != "aer"},
                                      "observed_six": {c: obs["configs"]["six"]["bands"][b]["by_factor"][c] for c in CCFS if c != "aer"},
                                      "observed_seven_16": obs["configs"]["seven"]["bands"][b]["by_factor"]} for b in DECISION}
    res["observed_cv_skill_six"] = {b: {k: obs["configs"]["six"]["bands"][b].get(k) for k in ("cv_r2", "lowfreq_r")} for b in DECISION}
    # sensitivities (reported, no decision)
    sens = {}
    for cfg, cname, bands in (("six_raw", "raw target", DECISION), ("seven", "seven factors with ln od550aer", DECISION), ("five_noEIS", "five factors, no EIS", DECISION),
                              ("six", "primary configuration on other bands", ("20S-20N", "60S-60N", "40-60S_ocean", "40-60N_ocean"))):
        sens[cfg if cfg != "six" else "six_other_bands"] = {"description": cname, "bands": {}}
        for b in bands:
            ocfg = obs["configs"]["seven" if cfg == "seven" else cfg]
            st, ms = stats_for(models, cfg, b, ocfg)
            st["models"] = ms
            if cfg == "seven":
                st["observed_comparison"] = "observed 16-member seven-factor fit"
            sens[cfg if cfg != "six" else "six_other_bands"]["bands"][b] = st
    res["sensitivities"] = sens
    # exploratory correlations
    ex = {"status": "exploratory, not a test"}
    zt = zelinka(sorted(models), {m: models[m] for m in models})
    gm = {m: gm_trend(m, models[m]["member"]) for m in models}
    ex["global_mean_ts_trend_K_per_decade"] = gm
    for b in DECISION:
        E = {m: models[m]["configs"]["six"]["bands"][b]["E"] for m in models}; T = {m: models[m]["configs"]["six"]["bands"][b]["T"] for m in models}
        d = {}
        def cor(a, c):
            ms = [m for m in models if a.get(m) is not None and c.get(m) is not None]
            if len(ms) < 5:
                return None
            x, y = np.array([a[m] for m in ms]), np.array([c[m] for m in ms])
            return {"n": len(ms), "pearson_r": float(sps.pearsonr(x, y)[0]), "pearson_p": float(sps.pearsonr(x, y)[1]), "spearman_rho": float(sps.spearmanr(x, y)[0])}
        d["E_vs_T"] = cor(E, T); d["E_vs_global_ts_trend"] = cor(E, gm)
        if zt:
            d["E_vs_SWCLD_feedback"] = cor(E, {m: zt[0][m]["SWCLD"] for m in zt[0]}); ex["zelinka_table_version"] = zt[1]
            ex["zelinka_variant_used"] = {m: zt[0][m]["variant"] for m in zt[0]}
        ex[b] = d
    res["exploratory_correlations"] = ex
    res["seconds_summary"] = round(time.time() - t0, 1)
    (OD / "perfect_model.json").write_text(json.dumps(res, indent=1, default=float))
    runlog.write(OD, {"inputs": ["data/extract/cmip6_ccf2d", "outputs/g20/cmip6_bands.json", "outputs/g5/ccf5.nc", "outputs/g13/allcloud_boxes.nc",
                                  "outputs/g17/part_g.json", "outputs/g21/structural.json", "data/extract/fbct42_ta_4a", "data/extract/fbct42_n20_1b",
                                  "data/raw/era5_invariant/era5_lsm.nc", "data/raw/zelinka_ecs/cmip56_forcing_feedback_ecs.json"]},
                {"stage": "summary", "workers": WORKERS, "N_models": N})
    for b in DECISION:
        p = prim[b]
        print(b, {k: (round(x, 3) if isinstance(x, float) else x) for k, x in p.items() if k in ("N", "r_R_T", "slope_T_on_R", "mean_E", "SD_E", "RMS_E", "E_obs", "z", "rank_from_top", "n_observed_kind_failures")}, p.get("verdicts"), flush=True)


# ---------------------------------------------------------------------------------------------------------- post-hoc
POSTHOC_STATUS = "POST-HOC, defined 2026-11-11 after the G23 results were seen"
PH_BANDS = ("40-60S", "40-60N", "20S-20N", "60S-60N")


def ols_predict(x, y, x0):
    """OLS of y on x (n points), prediction at x0 and its standard error s*sqrt(1 + 1/n + (x0 - mean x)^2 / Sxx), s^2 = SSE/(n-2)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = x.size
    sxx = float(np.sum((x - x.mean()) ** 2))
    slope = float(np.sum((x - x.mean()) * (y - y.mean())) / sxx)
    icpt = float(y.mean() - slope * x.mean())
    s = float(np.sqrt(np.sum((y - (icpt + slope * x)) ** 2) / (n - 2)))
    return {"n": int(n), "slope": slope, "intercept": icpt, "s": s, "x0": float(x0), "prediction": icpt + slope * float(x0),
            "se_prediction": s * float(np.sqrt(1 + 1 / n + (float(x0) - x.mean()) ** 2 / sxx))}


def posthoc():
    pm = json.loads((OD / "perfect_model.json").read_text())
    obs = json.loads((OD / "obs.json").read_text())
    g21j = json.loads((OUT / "g21" / "structural.json").read_text())
    names = list(pm["per_model_primary_six"])                      # the JSON's order
    pms = pm["per_model_primary_six"]
    mj = {m: json.loads((OD / f"model_{m}.json").read_text()) for m in names}
    out = {"status": POSTHOC_STATUS, "inputs": ["outputs/g23/perfect_model.json", "outputs/g23/model_<name>.json", "outputs/g23/obs.json", "outputs/g21/structural.json"],
           "models": names, "N_models": len(names), "P1_calibrated_prediction": {}, "P2_E_on_T": {}, "P3_registered_five_factor_comparator": {}, "P4_T_own_window_climatology": {}}
    for b in PH_BANDS:
        T = np.array([pms[m][b]["T"] for m in names]); R = np.array([pms[m][b]["R"] for m in names]); E = np.array([pms[m][b]["E"] for m in names])
        ob = pm["observed_six"][b]; O, Ro, Eo = ob["T"], ob["R"], ob["E"]
        # P1: T_m on R_m, prediction at the observed R; one-sided t of the observed O (upper tail: the observed darkening exceeds the prediction)
        p1 = ols_predict(R, T, Ro)
        p1.update({"O_observed": O, "t": (O - p1["prediction"]) / p1["se_prediction"], "df": len(names) - 2})
        p1["p_one_sided"] = float(sps.t.sf(p1["t"], p1["df"]))
        out["P1_calibrated_prediction"][b] = p1
        # P2: E_m on T_m, prediction at the observed O; z against the prediction SE
        p2 = ols_predict(T, E, O)
        p2.update({"E_obs": Eo, "z": (Eo - p2["prediction"]) / p2["se_prediction"], "largest_T_m": float(T.max()), "largest_T_m_model": names[int(T.argmax())],
                   "O_observed": O})
        out["P2_E_on_T"][b] = p2
    for b in ("40-60S", "40-60N"):
        # P3: observed E with the G21 no-EIS refit (T21a) R, against the five-factor model errors
        o_six = pm["observed_six"][b]["T"]
        r21 = g21j["T21a"][b]["R_noEIS"]["mean"]
        E5 = np.array([mj[m]["configs"]["five_noEIS"]["bands"][b]["E"] for m in names])
        ealt = o_six - r21
        out["P3_registered_five_factor_comparator"][b] = {"O": o_six, "R_T21a_noEIS_8_member_mean": r21, "E_obs_alt": ealt, "rank_from_top_among_N_plus_1": int(1 + np.sum(E5 > ealt)),
                                                          "mean_E_m_five": float(E5.mean()), "SD_E_m_five": float(E5.std(ddof=1)), "z": float((ealt - E5.mean()) / E5.std(ddof=1)),
                                                          "N": int(E5.size), "largest_E_m_five": float(E5.max())}
        # P4: every T taken from the window's own climatology (E = T_own - R)
        Eo4 = np.array([pms[m][b]["T_own_window_climatology"] - pms[m][b]["R"] for m in names])
        ob = pm["observed_six"][b]
        e4 = ob["T_own_window_climatology"] - ob["R"]
        out["P4_T_own_window_climatology"][b] = {"T_own_obs": ob["T_own_window_climatology"], "R_obs": ob["R"], "E_obs": e4, "rank_from_top_among_N_plus_1": int(1 + np.sum(Eo4 > e4)),
                                                 "mean_E_m": float(Eo4.mean()), "SD_E_m": float(Eo4.std(ddof=1)), "z": float((e4 - Eo4.mean()) / Eo4.std(ddof=1)),
                                                 "largest_E_m": float(Eo4.max()), "max_abs_T_own_minus_T_m": float(max(abs(pms[m][b]["T_own_window_climatology"] - pms[m][b]["T"]) for m in names))}
    (OD / "posthoc.json").write_text(json.dumps(out, indent=1, default=float))
    runlog.write(OD / "log_posthoc", {"inputs": out["inputs"]}, {"stage": "posthoc", "status": POSTHOC_STATUS})
    for k in ("P1_calibrated_prediction", "P2_E_on_T", "P3_registered_five_factor_comparator", "P4_T_own_window_climatology"):
        for b, v in out[k].items():
            print(k, b, {a: (round(x, 3) if isinstance(x, float) else x) for a, x in v.items() if a in (
                "prediction", "se_prediction", "t", "p_one_sided", "z", "E_obs_alt", "E_obs", "rank_from_top_among_N_plus_1", "largest_T_m", "largest_T_m_model", "mean_E_m_five", "SD_E_m_five")})


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    stage = [a for a in sys.argv[1:] if a in ("prep", "obs", "fit", "synth", "summary", "posthoc")]
    if len(stage) != 1:
        raise SystemExit(__doc__)
    OD.mkdir(parents=True, exist_ok=True)
    keep, drop = sample()
    stage = stage[0]
    t0 = time.time()
    if stage == "prep":
        prep(keep)
    elif stage == "obs":
        obs_stage()
    elif stage == "fit":
        fit_models(keep, drop)
    elif stage == "synth":
        synth_stage(keep)
    elif stage == "posthoc":
        posthoc()
    else:
        summary(keep, drop)
    print(f"[{stage}] {time.time() - t0:.0f} s; {len(keep)} models retained, {len(drop)} dropped", flush=True)


if __name__ == "__main__":
    main()
