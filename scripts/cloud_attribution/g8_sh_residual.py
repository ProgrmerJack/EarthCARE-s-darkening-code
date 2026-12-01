"""G8: why do local CCFs miss the SH mid-latitude darkening? (pre-registered in docs/analysis_plan.md, 2026-10-31 07:20 UTC)

Region: 5-degree target boxes centred 42.5-57.5 S. Members: the 24 sonde-consistent G5 members (EIS from ERA5, MERRA-2,
JRA-3Q). Configurations, all otherwise as scripts/reproductions/g5_ccf_ensemble.py fit:
  base  5 x 5 neighbourhood (reproduces G5 in the region)
  T1    9 x 9 neighbourhood
  T2    5 x 5 plus a SAM index column (Gong & Wang 1999: normalised zonal-mean ERA5 MSLP 40 S minus 65 S)
Output: outputs/g8/sh_residual.json
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):   # one BLAS thread per pool worker: with the
    os.environ.setdefault(_v, "1")   # default (one thread per core in every worker), 3 workers on 24 cores ran ~19x slower (2026-11-04)
import itertools, json, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
from g5_ccf_ensemble import (anomalies, box_trend, month_index, ALPHAS, CCFS, AER_SRC, MET_SRC, OD as G5, T0, T1)
from darkening.ccf import load_era5
from darkening.config import OUT
from darkening.stats import zone_weights
from darkening import runlog

EIS_OK = ["era5", "merra2", "jra3q"]
if "--g6b" in sys.argv:          # post-hoc sensitivity (2026-11-05): EIS sources consistent with the homogenised sondes (G6b)
    EIS_OK = ["era5", "merra2"]
TAG = "_g6b" if "--g6b" in sys.argv else ""
REGION = (-57.5, -42.5)
_G = {}


def _init(g):
    _G.update(g)


def ridge_box(args):
    """As g5_ccf_ensemble.ridge_box (fold-centred CV), with neighbourhood half-width `half` and optional extra
    region-independent columns. Returns {member: reconstructed trend at the CV alpha}."""
    i, j, half, extra = args
    y = _G["y"][:, i, j]
    if np.isfinite(y).mean() < 0.75:
        return None
    nlat, nlon = _G["y"].shape[1:]
    rows = [r for r in range(i - half, i + half + 1) if 0 <= r < nlat]
    cols = [(j + d) % nlon for d in range(-half, half + 1)]
    ok_y = np.isfinite(y)
    yy = y[ok_y] - y[ok_y].mean()
    n = yy.size
    folds = np.array_split(np.arange(n), 5)
    res = {}
    for m, srcs in _G["members"].items():
        blocks, trends = [], []
        for key in srcs:
            Xd, Xt = _G["Xd"][key], _G["Xt"][key]
            for r in rows:
                for q in cols:
                    col = Xd[:, r, q]
                    if not np.isfinite(_G["sd"][key][r, q]) or np.isfinite(col).mean() < 0.75:
                        continue
                    blocks.append(np.nan_to_num(col[ok_y])); trends.append(Xt[r, q])
        n_extra = 0
        if extra:
            for col, tr in _G["extra"]:
                blocks.append(np.nan_to_num(col[ok_y])); trends.append(tr); n_extra += 1
        X = np.column_stack(blocks); X = X - X.mean(0)
        tr = np.array(trends)
        mse = np.zeros(len(ALPHAS))
        for f in folds:
            trn = np.setdiff1d(np.arange(n), f)
            xm = X[trn].mean(0)
            U, s, Vt = np.linalg.svd(X[trn] - xm, full_matrices=False)
            uy = U.T @ (yy[trn] - yy[trn].mean())
            for k, a in enumerate(ALPHAS):
                b = Vt.T @ (s / (s ** 2 + a) * uy)
                mse[k] += np.sum((yy[f] - yy[trn].mean() - (X[f] - xm) @ b) ** 2)
        U, s, Vt = np.linalg.svd(X, full_matrices=False)
        a = ALPHAS[int(np.argmin(mse))]
        b = Vt.T @ (s / (s ** 2 + a) * (U.T @ yy))
        res[m] = (float(b @ tr), float(b[-n_extra:] @ tr[-n_extra:]) if n_extra else 0.0)
    return (i, j, res)


def sam_index(times):
    sl, _ = load_era5(T0, T1)
    msl = month_index(sl.msl).sel(time=slice(T0, T1))
    p40 = msl.sel(lat=[-39.5, -40.5], method="nearest").mean(("lat", "lon"))
    p65 = msl.sel(lat=[-64.5, -65.5], method="nearest").mean(("lat", "lon"))
    norm = lambda p: (p.groupby("time.month") - p.sel(time=slice("2003-01", "2022-12")).groupby("time.month").mean("time")).groupby("time.month") / \
        p.sel(time=slice("2003-01", "2022-12")).groupby("time.month").std("time")
    return (norm(p40) - norm(p65)).drop_vars("month").compute().reindex(time=times)


def main():
    ccf = xr.open_dataset(G5 / "ccf5.nc"); tgt = xr.open_dataset(G5 / "target5.nc").swcre_low
    members = {f"{e}|{a}|{o}": [f"SST_{o}", f"EIS_{e}", f"RH700_{o}", f"omega700_{o}", f"SSTadv_{o}", f"WS_{o}", f"aer_{a}"]
               for e, a, o in itertools.product(EIS_OK, AER_SRC, MET_SRC)}
    keys = sorted(set(sum(members.values(), [])))
    y_dt, y_a = anomalies(tgt)
    Xd, Xt, sd = {}, {}, {}
    for k in keys:
        d, a = anomalies(ccf[k]); s = d.std("time"); s = s.where(s > 0)
        Xd[k] = (d / s).sel(time=y_dt.time).transpose("time", "lat", "lon").values.astype(np.float64)
        Xt[k] = box_trend(a / s).transpose("lat", "lon").values
        sd[k] = s.transpose("lat", "lon").values
    sam = sam_index(tgt.time)
    sd_, sa = anomalies(sam)
    s_sd = float(sd_.std("time"))
    sam_col = (sd_ / s_sd).sel(time=y_dt.time).values.astype(np.float64)
    sam_tr = float(box_trend(sa / s_sd))
    print(f"SAM index trend {sam_tr:+.3f} sigma/dec", flush=True)
    yv = y_dt.transpose("time", "lat", "lon").values.astype(np.float64)
    lat = tgt.lat.values
    rows = [i for i, la in enumerate(lat) if REGION[0] <= la <= REGION[1]]
    boxes = [(i, j) for i in rows for j in range(yv.shape[2])]
    g = {"y": yv, "Xd": Xd, "Xt": Xt, "sd": sd, "members": members, "extra": [(sam_col, sam_tr)]}
    obs = box_trend(y_a).transpose("lat", "lon").values
    w = zone_weights(tgt.lat).values
    out = {"region_lat_centres": [float(lat[i]) for i in rows], "members": list(members), "sam_trend_sigma_per_dec": sam_tr}
    cfg = {"base_5x5": (2, False), "T1_9x9": (4, False), "T2_5x5_SAM": (2, True)}
    resid = {}
    workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 3
    with Pool(workers, initializer=_init, initargs=(g,)) as pool:
        for name, (half, extra) in cfg.items():
            res = [r for r in pool.imap_unordered(ridge_box, [(i, j, half, extra) for i, j in boxes], chunksize=4) if r is not None]
            per_m, sam_c = {}, {}
            for m in members:
                num = den = snum = 0.0
                for i, j, r in res:
                    if np.isfinite(obs[i, j]):
                        num += w[i] * (obs[i, j] - r[m][0]); snum += w[i] * r[m][1]; den += w[i]
                per_m[m] = num / den; sam_c[m] = snum / den
            resid[name] = per_m
            out[name] = {"residual_mean": float(np.mean(list(per_m.values()))), "residual_by_member": per_m,
                         "sam_contribution_mean": float(np.mean(list(sam_c.values()))), "n_boxes": len(res)}
            print(f"{name:12s} regional residual {out[name]['residual_mean']:+.3f} (SAM term {out[name]['sam_contribution_mean']:+.3f})", flush=True)
    obs_reg = float(sum(w[i] * obs[i, j] for i, j in boxes if np.isfinite(obs[i, j])) / sum(w[i] for i, j in boxes if np.isfinite(obs[i, j])))
    out["observed_regional_trend"] = obs_reg
    base = np.array([resid["base_5x5"][m] for m in members])
    for t in ("T1_9x9", "T2_5x5_SAM"):
        red = (base - np.array([resid[t][m] for m in members])) / base
        p10, p90 = np.percentile(base - np.array([resid[t][m] for m in members]), [10, 90])
        frac = float(np.mean(red))
        verdict = "explains" if frac >= 0.5 and p10 > 0 else ("partial" if frac >= 0.2 else "does not explain")
        out[t]["reduction_fraction_mean"] = frac
        out[t]["reduction_p10_p90"] = [float(p10), float(p90)]
        out[t]["verdict"] = verdict
        print(t, f"reduction {frac:+.2f} (abs p10-p90 {p10:+.3f}..{p90:+.3f}) -> {verdict}", flush=True)
    od = OUT / "g8"; od.mkdir(parents=True, exist_ok=True)
    (od / f"sh_residual{TAG}.json").write_text(json.dumps(out, indent=1, default=float))
    runlog.write(od / f"log{TAG}", {"inputs": ["outputs/g5/ccf5.nc", "outputs/g5/target5.nc", "data/raw/era5_monthly"]})


if __name__ == "__main__":
    main()
