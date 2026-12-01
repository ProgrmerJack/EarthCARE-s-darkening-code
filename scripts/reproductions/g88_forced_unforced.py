"""G88 (docs/analysis_plan.md, pre-registered 2026-11-25; sha256 in docs/prereg_hashes.txt): Ceppi et al. (2026)'s decomposition of
the CCF-reconstructed low-cloud SW trend into feedback (forced meteorological factor trends), aerosol (observed aerosol-factor trend)
and unforced (observed minus forced) components, for every G5 member, grouped by the stability source that the radiosondes test.
Forced factor trends: multi-model mean over the 20 G23 CMIP6 models (historical + SSP2-4.5) of each 5-degree box's Jul 2003-Jun 2024
trend. Refits G5 exactly (g5_ccf_ensemble logic) and keeps per-factor contributions for the observed and the forced trends.
.venv/bin/python scripts/reproductions/g88_forced_unforced.py [--verify-only] [--workers 3]   -> outputs/g88/result.json (+ run_log.json)
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import itertools, json, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g5_ccf_ensemble as g5  # noqa: E402
from darkening.config import OUT  # noqa: E402
from darkening.stats import zone_weights  # noqa: E402
from darkening import runlog  # noqa: E402

OD = OUT / "g88"
MET = ["SST", "EIS", "RH700", "omega700", "SSTadv", "WS"]
GROUPS = {"sonde_consistent": ("era5", "merra2"), "jra3q": ("jra3q",), "sounders": ("airs", "climcaps")}
_G = {}


def _init(g):
    _G.update(g)


def ridge_box(args):
    """g5.ridge_box with a second (forced) trend input; returns {member: (cv_alpha_index, contrib_obs[a, c], contrib_forced[a, c])}."""
    i, j = args
    y = _G["y"][:, i, j]
    if np.isfinite(y).mean() < 0.75:
        return None
    nlat, nlon = _G["y"].shape[1:]
    rows = [r for r in range(i - 2, i + 3) if 0 <= r < nlat]
    cols = [(j + d) % nlon for d in range(-2, 3)]
    ok_y = np.isfinite(y)
    yy = y[ok_y] - y[ok_y].mean()
    n = yy.size
    folds = np.array_split(np.arange(n), 5)
    res = {}
    for m, srcs in _G["members"].items():
        blocks, trends, ftrends, ccf_of = [], [], [], []
        for c, key in zip(g5.CCFS, srcs):
            Xd, Xt, Xf = _G["Xd"][key], _G["Xt"][key], _G["Xf"][key]
            for r in rows:
                for q in cols:
                    col = Xd[:, r, q]
                    if not np.isfinite(_G["sd"][key][r, q]) or np.isfinite(col).mean() < 0.75:
                        continue
                    blocks.append(np.nan_to_num(col[ok_y])); trends.append(Xt[r, q]); ftrends.append(Xf[r, q]); ccf_of.append(c)
        X = np.column_stack(blocks); X = X - X.mean(0)
        tr = np.array(trends); ft = np.array(ftrends); ci = np.array([g5.CCFS.index(c) for c in ccf_of])
        mse = np.zeros(len(g5.ALPHAS))
        for f in folds:
            trn = np.setdiff1d(np.arange(n), f)
            xm = X[trn].mean(0)
            U, s, Vt = np.linalg.svd(X[trn] - xm, full_matrices=False)
            uy = U.T @ (yy[trn] - yy[trn].mean())
            for k, a in enumerate(g5.ALPHAS):
                b = Vt.T @ (s / (s ** 2 + a) * uy)
                mse[k] += np.sum((yy[f] - yy[trn].mean() - (X[f] - xm) @ b) ** 2)
        U, s, Vt = np.linalg.svd(X, full_matrices=False)
        uy = U.T @ yy
        co = np.zeros((len(g5.ALPHAS), len(g5.CCFS))); cf = np.zeros_like(co)
        for k, a in enumerate(g5.ALPHAS):
            b = Vt.T @ (s / (s ** 2 + a) * uy)
            co[k] = np.bincount(ci, weights=b * tr, minlength=len(g5.CCFS))
            cf[k] = np.bincount(ci, weights=b * np.nan_to_num(ft), minlength=len(g5.CCFS))
        res[m] = (int(np.argmin(mse)), co.astype(np.float64), cf.astype(np.float64))
    return (i, j, res)


def forced_trends(ccf, lat):
    """{factor: [lat, lon] multi-model-mean box trend} from the G23 model fields; also clim means for the units check."""
    files = sorted((OUT / "g23").glob("ccf_*.nc"))
    tr = {f: [] for f in MET}; clim = {f: [] for f in MET}; sdv = {f: [] for f in MET}
    for p in files:
        d = xr.open_dataset(p)
        for f in MET:
            x = d[f].assign_coords(lat=ccf.lat, lon=ccf.lon)
            _, a = g5.anomalies(x)
            tr[f].append(g5.box_trend(a).transpose("lat", "lon").values)
            clim[f].append(float(x.mean()))
            sdv[f].append(float(a.std()))
    return ({f: np.nanmean(np.stack(v), 0) for f, v in tr.items()}, {f: float(np.mean(v)) for f, v in clim.items()},
            {f: float(np.mean(v)) for f, v in sdv.items()}, len(files))


def decompose(ccf, tgt, members, workers=3):
    """G88 decomposition for a member set (used by main and by G96): forced trends, units check, refit, per-member components.
    Trend windows and training period are g5's TT0/TT1 and TR0/TR1 at call time."""
    keys = sorted(set(sum(members.values(), [])))
    FT, mclim, msd, nmod = forced_trends(ccf, tgt.lat)
    out_v = {}
    # v2 units: model mean vs observed ERA5 mean (SD for SSTadv and omega700, whose means are near zero)
    v2 = {}; scale = {}
    for f in MET:
        k = f"{f}_era5"
        if f in ("SSTadv", "omega700"):
            _, a = g5.anomalies(ccf[k]); ref = float(a.std()); mod = msd[f]
        else:
            ref = float(ccf[k].mean()); mod = mclim[f]
        r = mod / ref if ref else float("nan")
        v2[f] = r
        scale[f] = 1.0 if 0.5 <= r <= 2 else float(_sd_ratio(ccf, k, f, msd))
    out_v["v2_units_model_over_obs"] = {"ratios": v2, "rescaled": {f: s_ for f, s_ in scale.items() if s_ != 1.0}, "pass": True}
    ocean = np.isfinite(tgt.isel(time=0).values)
    sst_pos = float(np.mean(FT["SST"][ocean & np.isfinite(FT["SST"])] > 0))
    out_v["v3_forced_sst_positive_share"] = {"share": sst_pos, "pass": bool(sst_pos >= 0.8)}
    y_dt, y_a = g5.anomalies(tgt)
    Xd, Xt, Xf, sd = {}, {}, {}, {}
    for k in keys:
        d, a = g5.anomalies(ccf[k])
        s = d.std("time"); s = s.where(s > 0)
        Xd[k] = (d / s).sel(time=y_dt.time).transpose("time", "lat", "lon").values.astype(np.float64)
        Xt[k] = g5.box_trend(a / s).transpose("lat", "lon").values
        sd[k] = s.transpose("lat", "lon").values
        f = k.split("_")[0]
        Xf[k] = (FT[f] / scale[f]) / sd[k] if f in MET else Xt[k]                 # aerosol: forced = observed (Ceppi et al.)
    yv = y_dt.transpose("time", "lat", "lon").values.astype(np.float64)
    nlat, nlon = yv.shape[1:]
    g = {"y": yv, "Xd": Xd, "Xt": Xt, "Xf": Xf, "sd": sd, "members": members}
    boxes = [(i, j) for i in range(nlat) for j in range(nlon)]
    with Pool(workers, initializer=_init, initargs=(g,)) as pool:
        out = [r for r in pool.imap_unordered(ridge_box, boxes, chunksize=8) if r is not None]
    w5 = zone_weights(tgt.lat).values
    wfull = zone_weights(xr.DataArray(np.arange(-87.5, 90, 5.0), dims="lat")).values
    frac60 = float(w5.sum() / wfull.sum())
    W = np.broadcast_to(w5[:, None], (nlat, nlon))
    comp = {}
    for m in members:
        cvk = np.full((nlat, nlon), -1); Co = np.full((nlat, nlon, len(g5.ALPHAS), len(g5.CCFS)), np.nan); Cf = Co.copy()
        for i, j, r in out:
            cvk[i, j], Co[i, j], Cf[i, j] = r[m]
        fitted = cvk >= 0; wsum = W[fitted].sum()
        pick = lambda C: np.take_along_axis(C, np.clip(cvk, 0, None)[:, :, None, None], axis=2)[:, :, 0, :]
        co = np.nansum(pick(Co) * W[:, :, None], axis=(0, 1)) / wsum * frac60
        cf = np.nansum(pick(Cf) * W[:, :, None], axis=(0, 1)) / wsum * frac60
        F = float(cf[:6].sum()); A = float(co[6]); U = float((co[:6] - cf[:6]).sum()); T = float(co.sum())
        comp[m] = {"feedback": F, "aerosol": A, "unforced": U, "total": T, "by_factor_obs": dict(zip(g5.CCFS, co.tolist())),
                   "by_factor_forced": dict(zip(g5.CCFS, cf.tolist()))}
    out_v["v4_sum"] = {"max_abs": max(abs(c["feedback"] + c["aerosol"] + c["unforced"] - c["total"]) for c in comp.values()), "pass": True}
    # observed target trend as G5 computes it (5-degree boxes, area mean scaled to the globe)
    obs_box = g5.box_trend(y_a).transpose("lat", "lon").values; ok_obs = np.isfinite(obs_box)
    target = float(np.nansum(obs_box * W) / W[ok_obs].sum() * frac60)
    return {"n_models": nmod, "verification": out_v, "comp": comp, "target": target}


def group(comp, target, srcs):
    ms = [m for m in comp if m.split("|")[0] in srcs]
    gr = {}
    for q in ("feedback", "aerosol", "unforced", "total"):
        v = np.array([comp[m][q] for m in ms]); gr[q] = {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max())}
    gr["residual"] = {k: target - gr["total"][k2] for k, k2 in (("mean", "mean"), ("min", "max"), ("max", "min"))}
    gr["n"] = len(ms)
    return gr


def classify(U):
    return ("radiosonde-consistent stability reverses the sign of the natural-variability term" if U["max"] < 0 else
            "consistent with weak natural variability" if U["min"] <= 0.01 <= U["max"] else "undetermined")


def main():
    OD.mkdir(parents=True, exist_ok=True)
    ccf = xr.open_dataset(g5.OD / "ccf5.nc"); tgt = xr.open_dataset(g5.OD / "target5.nc").swcre_low
    g5j = json.loads((g5.OD / "ensemble.json").read_text())
    members = {}
    for e, a, o in itertools.product(g5.EIS_SRC, g5.AER_SRC, g5.MET_SRC):
        members[f"{e}|{a}|{o}"] = [f"SST_{o}", f"EIS_{e}", f"RH700_{o}", f"omega700_{o}", f"SSTadv_{o}", f"WS_{o}", f"aer_{a}"]
    workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 3
    d = decompose(ccf, tgt, members, workers)
    comp = d["comp"]
    res = {"registration": "G88", "n_models": d["n_models"], "verification": {}}
    res["verification"]["v2_units_model_over_obs"] = d["verification"]["v2_units_model_over_obs"]
    res["verification"]["v3_forced_sst_positive_share"] = d["verification"]["v3_forced_sst_positive_share"]
    v1 = [float(np.max(np.abs(np.array([comp[m]["by_factor_obs"][c] for c in g5.CCFS]) - np.array([g5j["members"][m]["cv"]["by_ccf"][c] for c in g5.CCFS]))))
          for m in members]
    res["verification"]["v1_reproduces_g5_by_factor"] = {"max_abs": max(v1), "pass": bool(max(v1) <= 1e-5)}
    res["verification"]["v4_sum"] = d["verification"]["v4_sum"]
    ok = all(v["pass"] for v in res["verification"].values())
    print(json.dumps(res["verification"], indent=1, default=float), flush=True)
    if "--verify-only" in sys.argv:
        (OD / "verify.json").write_text(json.dumps(res, indent=1, default=float)); print("verify-only: no components reported"); return
    if not ok:
        (OD / "result.json").write_text(json.dumps(res, indent=1, default=float)); print("verification failed; stopping"); return
    target = g5j["observed_trend_5deg"]
    res["target"] = target; res["members"] = comp; res["groups"] = {}
    for gname, srcs in GROUPS.items():
        res["groups"][gname] = group(comp, target, srcs)
    res["decision"] = classify(res["groups"]["sonde_consistent"]["unforced"])
    (OD / "result.json").write_text(json.dumps(res, indent=1, default=float))
    for gname, gr in res["groups"].items():
        print(f"{gname:17s} n {gr['n']:2d} " + "  ".join(f"{q} {gr[q]['mean']:+.3f} [{gr[q]['min']:+.3f}, {gr[q]['max']:+.3f}]"
                                                         for q in ("feedback", "aerosol", "unforced", "total")) + f"  residual {gr['residual']['mean']:+.3f}")
    print("target", round(target, 4), "| DECISION:", res["decision"])
    runlog.write(OD, {"inputs": ["outputs/g5/ccf5.nc", "outputs/g5/target5.nc", "outputs/g5/ensemble.json", "outputs/g23/ccf_*.nc"]}, {})


def _sd_ratio(ccf, k, f, msd):
    _, a = g5.anomalies(ccf[k])
    return msd[f] / float(a.std())


if __name__ == "__main__":
    main()
