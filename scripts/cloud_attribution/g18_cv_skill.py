"""G18: does the CCF model have interannual skill where its trend fails (40-60 degrees)?
(pre-registered in docs/analysis_plan.md, 2026-11-10 04:58 UTC; sha256 in docs/prereg_hashes.txt)

Set-up exactly G13 (all-cloud S-bar/S-normalised SW CRE, 5-degree boxes 60S-60N, 16 primary members, training
Jan 2003-Dec 2022 deseasonalised and detrended, 5x5 neighbourhood, 5 contiguous folds, CV alpha). Per box and member:
(i) CV R^2 from out-of-fold predictions at the CV-chosen alpha; (ii) correlation of 12-month running means of the
out-of-fold prediction and the target. Member mean, then equal-area band means.
Output: outputs/g18/cv_skill.json
Usage: python scripts/cloud_attribution/g18_cv_skill.py [--workers N]
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g5_ccf_ensemble as g5
from g5_ccf_ensemble import anomalies, ALPHAS
from g17_referee import base_inputs
from darkening.config import OUT
from darkening.stats import zone_weights
from darkening import runlog

OD = OUT / "g18"
WORKERS = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 3
BANDS = {"40-60S": (-60, -40), "20-40S": (-40, -20), "20S-20N": (-20, 20), "20-40N": (20, 40), "40-60N": (40, 60)}
_G = {}


def _init(g):
    _G.update(g)


def running12(x):
    return np.convolve(x, np.ones(12) / 12, mode="valid")


def skill_box(args):
    """G5 ridge_box design; returns {member: (CV R^2, low-frequency r)} for one box, or None."""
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
        blocks = []
        for key in srcs:
            Xd = _G["Xd"][key]
            for r in rows:
                for q in cols:
                    col = Xd[:, r, q]
                    if not np.isfinite(_G["sd"][key][r, q]) or np.isfinite(col).mean() < 0.75:
                        continue
                    blocks.append(np.nan_to_num(col[ok_y]))
        X = np.column_stack(blocks); X = X - X.mean(0)
        pred = np.zeros((len(ALPHAS), n))
        for f in folds:
            trn = np.setdiff1d(np.arange(n), f)
            xm = X[trn].mean(0)
            U, s, Vt = np.linalg.svd(X[trn] - xm, full_matrices=False)
            uy = U.T @ (yy[trn] - yy[trn].mean())
            for k, a in enumerate(ALPHAS):
                b = Vt.T @ (s / (s ** 2 + a) * uy)
                pred[k, f] = yy[trn].mean() + (X[f] - xm) @ b
        mse = ((pred - yy) ** 2).sum(1)                         # identical to the G5 fold-summed CV criterion
        p = pred[int(np.argmin(mse))]
        r2 = 1.0 - np.sum((yy - p) ** 2) / np.sum((yy - yy.mean()) ** 2)
        lf = np.corrcoef(running12(p), running12(yy))[0, 1]
        res[m] = (float(r2), float(lf))
    return (i, j, res)


def main():
    OD.mkdir(parents=True, exist_ok=True)
    ccf, t5, tgt, mem = base_inputs()
    keys = sorted(set(sum(mem.values(), [])))
    y_dt, _ = anomalies(tgt)
    Xd, sd = {}, {}
    for k in keys:
        d, _ = anomalies(ccf[k]); s = d.std("time"); s = s.where(s > 0)
        Xd[k] = (d / s).sel(time=y_dt.time).transpose("time", "lat", "lon").values.astype(np.float64)
        sd[k] = s.transpose("lat", "lon").values
    yv = y_dt.transpose("time", "lat", "lon").values.astype(np.float64)
    nlat, nlon = yv.shape[1:]
    with Pool(WORKERS, initializer=_init, initargs=({"y": yv, "Xd": Xd, "sd": sd, "members": mem},)) as pool:
        out = [r for r in pool.imap_unordered(skill_box, [(i, j) for i in range(nlat) for j in range(nlon)], chunksize=8) if r is not None]
    R2 = np.full((nlat, nlon), np.nan); LF = np.full((nlat, nlon), np.nan)
    for i, j, r in out:
        R2[i, j] = np.mean([r[m][0] for m in mem]); LF[i, j] = np.mean([r[m][1] for m in mem])
    lat = tgt.lat.values; w = np.broadcast_to(zone_weights(tgt.lat).values[:, None], R2.shape)
    res = {"n_members": len(mem), "n_boxes_fitted": len(out), "bands": {}}
    for b, (a0, a1) in BANDS.items():
        mk = np.broadcast_to(((lat > a0) & (lat < a1))[:, None], R2.shape) & np.isfinite(R2)
        r2, lf = float(np.sum(R2[mk] * w[mk]) / w[mk].sum()), float(np.sum(LF[mk] * w[mk]) / w[mk].sum())
        v = {"cv_r2": r2, "lowfreq_r": lf, "n_boxes": int(mk.sum()),
             "cv_r2_box_p10_p90": [float(x) for x in np.percentile(R2[mk], [10, 90])]}
        if b in ("40-60S", "40-60N"):
            v["verdict"] = ("skilful" if r2 >= 0.2 and lf >= 0.5 else "unskilful" if r2 < 0.1 or lf < 0.3 else "intermediate")
        res["bands"][b] = v
        print(b, {k: (round(x, 3) if isinstance(x, float) else x) for k, x in v.items()}, flush=True)
    (OD / "cv_skill.json").write_text(json.dumps(res, indent=1, default=float))
    np.savez(OD / "cv_skill_maps.npz", cv_r2=R2, lowfreq_r=LF, lat=lat, lon=tgt.lon.values)
    runlog.write(OD / "log", {"inputs": ["outputs/g5/ccf5.nc", "outputs/g5/target5.nc", "data/extract/fbct42_ta_4a",
                                         "data/extract/fbct42_n20_1b"]})


if __name__ == "__main__":
    main()
