"""G5: reproduce the 40-member ridge CCF reconstruction of Ceppi et al. 2026 (ACP 26:4153) on the Stage 0c target.

Pre-registered in docs/analysis_plan.md (2026-10-31 03:17 UTC, commit acdaef3). Configuration (paper App. A2-A3):
- Target: SWCRE_low' of scripts/reproductions/stage0c_swcre_low.py `main` (Terra+Aqua Ed4A to Apr 2022, NOAA-20 Ed1B shifted by the
  overlap climatology difference after), as a monthly field Jan 2003 - Jul 2024, averaged to 5-degree boxes.
- Predictors, 7 CCFs on 5-degree boxes, each target box using its 5 x 5 neighbourhood (longitude periodic; rows beyond
  60 S-60 N are absent, so edge boxes have fewer predictors): SST, EIS (LTS over land, as in the paper), RH700, omega700,
  SST advection, 10-m wind speed, aerosol.
- Ridge regression per target box on deseasonalised, linearly detrended anomalies (training Jan 2003 - Dec 2022),
  predictors standardised; alpha by 5-fold contiguous-block CV over 10^[-2, 4] (13 values); sensitivity: one alpha for
  all boxes, the median of the CV choices. Reconstructed trend = sum Theta * dX/dt over Jul 2003 - Jun 2024 with the
  observed (deseasonalised, not detrended) predictor anomalies in training-standard-deviation units.
- 40 members = 5 EIS (ERA5, MERRA-2, JRA-3Q, AIRS T700 + ERA5, CLIMCAPS T700 + ERA5) x 4 aerosol (log sulphate AOD and
  log s from CAMS (925 hPa) and MERRA-2 (910 hPa reconstruction)) x 2 sources for the other five CCFs (ERA5, MERRA-2).
Choices not stated in the paper (ours, fixed before any CCF-ensemble quantity was computed):
- Over land, SST is the skin temperature (ERA5 skt; MERRA-2 TS everywhere) and LTS = theta700 - theta_slp with the
  Zelinka et al. calc_EIS potential temperatures; a 1-degree cell is land where the ERA5 land fraction >= 0.5.
- SST advection uses 10-m wind across the gradient of that SST field (Zelinka et al. calc_adv).
- AIRS T700: mean of ascending and descending (either where only one exists); CLIMCAPS T700: interpolated in ln p
  between 683.7 and 706.6 hPa, mean of the two passes. CAMS and MERRA-2 fields are interpolated to the CERES 1-degree
  grid, then averaged to 5 degrees as all fields are.
- A predictor column with > 25 % of training months missing is dropped for that box; remaining missing anomalies are
  set to 0 (the climatological value). A target box needs >= 75 % valid training months.
Stages: `prep` writes outputs/g5/ccf5.nc and target5.nc; `fit [--allow-missing jra3q] [--workers N]` writes outputs/g5/ensemble.json.
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):   # one BLAS thread per pool worker: with the
    os.environ.setdefault(_v, "1")   # default (one thread per core in every worker), 3 workers on 24 cores ran ~19x slower (2026-11-04)
import json, sys, zipfile, itertools
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
from stage0c_swcre_low import load, swcre_low
from darkening.config import ROOT, RAW, OUT
from darkening.ccf import load_era5, load_merra2_met, interp_periodic, _load
from darkening.grids import land_fraction_1deg
from darkening.stats import deseasonalize, linear_trend, zone_weights
from darkening import runlog

EX = ROOT / "data" / "extract"
OD = OUT / "g5"
T0, T1 = "2003-01", "2024-07"                  # record used
TR0, TR1 = "2003-01", "2022-12"                # training
TT0, TT1 = "2003-07", "2024-06"                # trend window
ALPHAS = 10.0 ** np.linspace(-2, 4, 13)
EIS_SRC = ["era5", "merra2", "jra3q", "airs", "climcaps"]
AER_SRC = ["cams_aod", "cams_s", "m2_aod", "m2_s"]
MET_SRC = ["era5", "merra2"]
OTHER = ["SST", "RH700", "omega700", "SSTadv", "WS"]
CCFS = ["SST", "EIS", "RH700", "omega700", "SSTadv", "WS", "aer"]


def month_index(da):
    t = pd.to_datetime(np.asarray(da.time.values))
    return da.assign_coords(time=pd.to_datetime([f"{x.year:04d}-{x.month:02d}-01" for x in t]))


def to5(x):
    return x.sel(lat=slice(-60, 60)).coarsen(lat=5, lon=5, boundary="trim").mean()


# ----------------------------------------------------------------------------------------------------------- prep
def target_field():
    """Stage 0c `main` merged SWCRE_low' on the 1-degree grid, Jan 2003 - Jul 2024 (S-bar over the trend window, so the
    trend window is identical to stage0c's)."""
    ta, _ = load("fbct_ta_4a"); n20, _ = load("fbct_n20_1b")
    cre_ta = swcre_low(ta.sel(time=slice("2003-01", "2022-04")))[0]
    cre_n20 = swcre_low(n20.sel(time=slice("2018-05", "2024-07")))[0]
    ov = slice("2018-05", "2022-04")
    diff = cre_n20.sel(time=ov).groupby("time.month").mean("time") - cre_ta.sel(time=ov).groupby("time.month").mean("time")
    n20_adj = (cre_n20.sel(time=slice("2022-05", "2024-07")).groupby("time.month") - diff).drop_vars("month")
    cre = xr.concat([cre_ta, n20_adj], "time")
    ins = xr.concat([ta.insol.sel(time=slice("2003-01", "2022-04")), n20.insol.sel(time=slice("2022-05", "2024-07"))], "time")
    cre_n = cre * ins.sel(time=slice(TT0, TT1)).mean("time") / ins
    return month_index(cre_n.compute())


def eis_lts(tsfc, slp, t700, z700, land):
    eis, lts = _load("calc_EIS").calc_EIS(tsfc, slp, t700, z700)
    return xr.where(land, lts, eis)


def sst_adv(u10, v10, sst):
    adv_mod = _load("calc_adv")
    s = sst.load()
    a = adv_mod.calc_adv(u10.values, v10.values, s.values, s.lat.values, s.lon.values)[2]
    return xr.DataArray(a * 86400.0, coords=s.coords, dims=s.dims)


def cams(kind, var, level=None):
    """CAMS EAC4 monthly field from the delivered zips (unpacked one block at a time to a temporary file)."""
    out = []
    for zp in sorted((RAW / "cams_eac4").glob(f"eac4_{kind}_????-????.zip")):
        with zipfile.ZipFile(zp) as z:
            name = [n for n in z.namelist() if n.endswith(".nc")][0]
            tmp = OD / f"_cams_{zp.stem}.nc"; tmp.write_bytes(z.read(name))
        with xr.open_dataset(tmp) as d:
            v = d[var] if level is None else d[var].sel(pressure_level=level)
            out.append(v.load())
        tmp.unlink()
    v = xr.concat(out, "valid_time").rename(valid_time="time", latitude="lat", longitude="lon")
    v = v.assign_coords(lon=(v.lon % 360)).sortby("lon").sortby("lat")
    return v.drop_vars([c for c in v.coords if c not in ("time", "lat", "lon")])


def regrid(x, grid):
    """To the CERES 1-degree grid; longitudes wrapped to [0, 360) first (AIRS, CLIMCAPS and m2_so4_910 use -180..180)."""
    return interp_periodic(x.assign_coords(lon=x.lon % 360).sortby("lon"), grid)


def ext(name, pattern=None):
    files = sorted((EX / name).glob(pattern or f"{name}_*.nc"))
    return xr.open_mfdataset(files, combine="by_coords")


def prep():
    OD.mkdir(parents=True, exist_ok=True)
    tgt = target_field()
    grid = tgt.isel(time=0, drop=True)
    land = land_fraction_1deg().interp(lat=grid.lat, lon=grid.lon) >= 0.5
    print("target done", flush=True)
    sel = lambda x: month_index(x).sel(time=slice(T0, T1))
    sl, pl = load_era5(T0, T1)
    sl, pl = sl.reindex(lat=grid.lat, lon=grid.lon, method="nearest", tolerance=0.01), pl.reindex(lat=grid.lat, lon=grid.lon, method="nearest", tolerance=0.01)
    sl, pl = sel(sl), sel(pl)
    out = {}
    e_t700, e_z700 = pl.t.sel(pressure_level=700), pl.z.sel(pressure_level=700) / 9.80665
    e_sst = sl.sst.fillna(sl.skt)
    out["SST_era5"] = e_sst; out["RH700_era5"] = pl.r.sel(pressure_level=700); out["omega700_era5"] = pl.w.sel(pressure_level=700)
    out["WS_era5"] = sl.si10; out["SSTadv_era5"] = sst_adv(sl.u10, sl.v10, e_sst)
    out["EIS_era5"] = eis_lts(sl.t2m, sl.msl, e_t700, e_z700, land)
    print("era5 done", flush=True)
    msl_, mpl = load_merra2_met(T0, T1, grid)
    msl_, mpl = sel(msl_), sel(mpl)
    out["SST_merra2"] = msl_.sst; out["RH700_merra2"] = mpl.r.sel(pressure_level=700); out["omega700_merra2"] = mpl.w.sel(pressure_level=700)
    out["WS_merra2"] = msl_.si10; out["SSTadv_merra2"] = sst_adv(msl_.u10, msl_.v10, msl_.sst)
    out["EIS_merra2"] = eis_lts(msl_.t2m, msl_.msl, mpl.t.sel(pressure_level=700), mpl.z.sel(pressure_level=700) / 9.80665, land)
    print("merra2 done", flush=True)
    j = sel(regrid(ext("jra3q_mon"), grid))
    out["EIS_jra3q"] = eis_lts(j.tas, j.psl, j.t700, j.z700, land)
    a = ext("airs3stm").sel(plev=700)
    a_t700 = a.Temperature_A.where(a.Temperature_A.notnull(), a.Temperature_D)
    a_t700 = xr.where(a.Temperature_A.notnull() & a.Temperature_D.notnull(), (a.Temperature_A + a.Temperature_D) / 2, a_t700)
    out["EIS_airs"] = eis_lts(sl.t2m, sl.msl, sel(regrid(a_t700, grid)), e_z700, land)
    c = ext("climcaps_aqua").air_temp.mean("orbit_pass")
    lp = np.log(c.plev); w = float((np.log(700) - lp.sel(plev=683.6675, method="nearest")) / (lp.sel(plev=706.5656, method="nearest") - lp.sel(plev=683.6675, method="nearest")))
    c_t700 = c.sel(plev=683.6675, method="nearest", drop=True) * (1 - w) + c.sel(plev=706.5656, method="nearest", drop=True) * w
    out["EIS_climcaps"] = eis_lts(sl.t2m, sl.msl, sel(regrid(c_t700, grid)), e_z700, land)
    print("EIS done", flush=True)
    lg = lambda v: np.log10(v.clip(min=1e-12))
    out["aer_cams_aod"] = sel(regrid(lg(cams("sl", "suaod550")), grid))
    out["aer_cams_s"] = sel(regrid(lg(cams("pl", "aermr11", 925)), grid))
    m2 = ext("m2tmnxaer")
    out["aer_m2_aod"] = sel(regrid(lg(m2.SUEXTTAU), grid))
    out["aer_m2_s"] = sel(regrid(lg(ext("m2_so4_910").s910), grid))
    print("aerosol done", flush=True)
    ds = xr.Dataset({k: to5(v.drop_vars([c for c in v.coords if c not in ("time", "lat", "lon")]).astype("float32")) for k, v in out.items()})
    ds = ds.compute()
    ds.to_netcdf(OD / "ccf5.nc")
    to5(tgt).rename("swcre_low").to_netcdf(OD / "target5.nc")
    counts = {k: int(ds[k].notnull().any(("lat", "lon")).sum()) for k in ds}
    print("months with data:", counts, flush=True)
    runlog.write(OD / "prep_log", {"inputs": ["data/extract/fbct_ta_4a", "data/extract/fbct_n20_1b", "data/raw/era5_monthly",
               "data/extract/m2tmnxslv", "data/extract/m2imnpasm", "data/extract/m2tmnxaer", "data/extract/m2_so4_910",
               "data/extract/jra3q_mon", "data/extract/airs3stm", "data/extract/climcaps_aqua", "data/raw/cams_eac4"],
               "months_with_data": counts})


# ------------------------------------------------------------------------------------------------------------ fit
def anomalies(x):
    """Deseasonalise with the training climatology; return (detrended training anomalies, full-record anomalies)."""
    tr = x.sel(time=slice(TR0, TR1))
    clim = tr.groupby("time.month").mean("time")
    a = (x.groupby("time.month") - clim).drop_vars("month")
    at = a.sel(time=slice(TR0, TR1))
    t = xr.DataArray(np.arange(at.time.size, dtype=float), dims="time", coords={"time": at.time})
    ok = at.notnull(); tm = t - t.where(ok).mean("time")
    s = ((at - at.mean("time")) * tm).where(ok).sum("time") / (tm ** 2).where(ok).sum("time")
    return at - at.mean("time") - s * tm, a


def box_trend(a):
    a = a.sel(time=slice(TT0, TT1))
    t = xr.DataArray(np.arange(a.time.size) / 120.0, dims="time", coords={"time": a.time})
    ok = a.notnull(); tm = t - t.where(ok).mean("time")
    return ((a - a.mean("time")) * tm).where(ok).sum("time") / (tm ** 2).where(ok).sum("time")


_G = {}


def _init(g):
    _G.update(g)


def ridge_box(args):
    """All members for one target box. Returns {member: (cv_alpha_index, contrib[alpha, ccf])} or None."""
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
        blocks, trends, ccf_of = [], [], []
        for c, key in zip(CCFS, srcs):
            Xd, Xt = _G["Xd"][key], _G["Xt"][key]                      # [time, lat, lon] standardised; [lat, lon] trend
            for r in rows:
                for q in cols:
                    col = Xd[:, r, q]
                    if not np.isfinite(_G["sd"][key][r, q]) or np.isfinite(col).mean() < 0.75:
                        continue
                    blocks.append(np.nan_to_num(col[ok_y])); trends.append(Xt[r, q]); ccf_of.append(c)
        X = np.column_stack(blocks); X = X - X.mean(0)
        tr = np.array(trends); ci = np.array([CCFS.index(c) for c in ccf_of])
        mse = np.zeros(len(ALPHAS))
        for f in folds:
            trn = np.setdiff1d(np.arange(n), f)
            xm = X[trn].mean(0)                                   # centre on the training fold (review fix)
            U, s, Vt = np.linalg.svd(X[trn] - xm, full_matrices=False)
            uy = U.T @ (yy[trn] - yy[trn].mean())
            for k, a in enumerate(ALPHAS):
                b = Vt.T @ (s / (s ** 2 + a) * uy)
                mse[k] += np.sum((yy[f] - yy[trn].mean() - (X[f] - xm) @ b) ** 2)
        U, s, Vt = np.linalg.svd(X, full_matrices=False)
        uy = U.T @ yy
        contrib = np.zeros((len(ALPHAS), len(CCFS)))
        for k, a in enumerate(ALPHAS):
            b = Vt.T @ (s / (s ** 2 + a) * uy)
            contrib[k] = np.bincount(ci, weights=b * tr, minlength=len(CCFS))
        res[m] = (int(np.argmin(mse)), contrib.astype(np.float32))
    return (i, j, res)


def fit():
    missing_ok = sys.argv[sys.argv.index("--allow-missing") + 1].split(",") if "--allow-missing" in sys.argv else []
    ccf = xr.open_dataset(OD / "ccf5.nc"); tgt = xr.open_dataset(OD / "target5.nc").swcre_low
    eis = [e for e in EIS_SRC if e not in missing_ok]
    months_needed = pd.date_range(T0, T1, freq="MS").size
    for e in eis:
        have = int(ccf[f"EIS_{e}"].notnull().any(("lat", "lon")).sum())
        if have < months_needed - 1:                                          # CLIMCAPS lacks one month in CMR
            raise SystemExit(f"EIS_{e}: {have}/{months_needed} months; rerun prep when complete or --allow-missing {e}")
    members = {}
    for e, a, o in itertools.product(eis, AER_SRC, MET_SRC):
        members[f"{e}|{a}|{o}"] = [f"SST_{o}", f"EIS_{e}", f"RH700_{o}", f"omega700_{o}", f"SSTadv_{o}", f"WS_{o}", f"aer_{a}"]
    keys = sorted(set(sum(members.values(), [])))
    y_dt, y_a = anomalies(tgt)
    Xd, Xt, sd = {}, {}, {}
    for k in keys:
        d, a = anomalies(ccf[k])
        s = d.std("time")
        s = s.where(s > 0)
        Xd[k] = (d / s).sel(time=y_dt.time).transpose("time", "lat", "lon").values.astype(np.float64)
        Xt[k] = box_trend(a / s).transpose("lat", "lon").values
        sd[k] = s.transpose("lat", "lon").values
    yv = y_dt.transpose("time", "lat", "lon").values.astype(np.float64)
    nlat, nlon = yv.shape[1:]
    g = {"y": yv, "Xd": Xd, "Xt": Xt, "sd": sd, "members": members}
    boxes = [(i, j) for i in range(nlat) for j in range(nlon)]
    workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 3
    with Pool(workers, initializer=_init, initargs=(g,)) as pool:
        out = [r for r in pool.imap_unordered(ridge_box, boxes, chunksize=8) if r is not None]
    print(f"fitted {len(out)} of {len(boxes)} boxes", flush=True)
    # area means (5-degree boxes, WGS84 band weights, scaled to the global area as the target)
    lat5 = tgt.lat.values
    w5 = zone_weights(tgt.lat).values
    wfull = zone_weights(xr.DataArray(np.arange(-87.5, 90, 5.0), dims="lat")).values
    frac60 = float(w5.sum() / wfull.sum())
    obs_box = box_trend(y_a).transpose("lat", "lon").values
    ok_obs = np.isfinite(obs_box)
    W = np.broadcast_to(w5[:, None], obs_box.shape)
    observed = float(np.nansum(obs_box * W) / W[ok_obs].sum() * frac60)
    obs_series = (y_a * xr.DataArray(w5, dims="lat", coords={"lat": tgt.lat})).sum(("lat", "lon")) / float(W[ok_obs].sum()) * frac60
    obs_tr = linear_trend(obs_series.sel(time=slice(TT0, TT1)).values)
    res = {"observed_trend_5deg": observed, "observed_trend_5deg_ar1": obs_tr, "n_boxes_fitted": len(out),
           "n_boxes": len(boxes), "alphas": ALPHAS.tolist(), "members": {}, "missing_sources": missing_ok}
    maps = {}
    for m in members:
        cvk = np.full((nlat, nlon), -1)
        C = np.full((nlat, nlon, len(ALPHAS), len(CCFS)), np.nan)
        for i, j, r in out:
            cvk[i, j], C[i, j] = r[m]
        fitted = cvk >= 0
        wsum = W[fitted].sum()
        sel_cv = np.take_along_axis(C, np.clip(cvk, 0, None)[:, :, None, None], axis=2)[:, :, 0, :]
        cv_contrib = np.nansum(sel_cv * W[:, :, None], axis=(0, 1)) / wsum * frac60
        maps[m] = np.where(fitted, np.nansum(sel_cv, axis=2), np.nan)
        kmed = int(np.median(cvk[fitted]))
        one_contrib = np.nansum(C[:, :, kmed, :] * W[:, :, None], axis=(0, 1)) / wsum * frac60
        res["members"][m] = {"cv": {"total": float(cv_contrib.sum()), "by_ccf": dict(zip(CCFS, map(float, cv_contrib)))},
                             "one_alpha": {"alpha": float(ALPHAS[kmed]), "total": float(one_contrib.sum()),
                                           "by_ccf": dict(zip(CCFS, map(float, one_contrib)))},
                             "cv_alpha_median": float(ALPHAS[kmed]), "cv_alpha_iqr": [float(ALPHAS[int(q)]) for q in np.percentile(cvk[fitted], [25, 75])]}
        print(f"{m:28s} recon {cv_contrib.sum():+.3f} (one-alpha {one_contrib.sum():+.3f}) | " +
              " ".join(f"{c} {v:+.3f}" for c, v in zip(CCFS, cv_contrib)), flush=True)
    tot = np.array([v["cv"]["total"] for v in res["members"].values()])
    eis_c = np.array([v["cv"]["by_ccf"]["EIS"] for v in res["members"].values()])
    tot1 = np.array([v["one_alpha"]["total"] for v in res["members"].values()])
    res["ensemble"] = {
        "reconstructed_mean": float(tot.mean()), "reconstructed_sd": float(tot.std(ddof=1)), "reconstructed_range": [float(tot.min()), float(tot.max())],
        "reconstructed_one_alpha_mean": float(tot1.mean()), "reconstructed_one_alpha_sd": float(tot1.std(ddof=1)),
        "by_ccf_mean": {c: float(np.mean([v["cv"]["by_ccf"][c] for v in res["members"].values()])) for c in CCFS},
        "by_ccf_sd": {c: float(np.std([v["cv"]["by_ccf"][c] for v in res["members"].values()], ddof=1)) for c in CCFS},
        "r_EIS_contribution_vs_total": float(np.corrcoef(eis_c, tot)[0, 1]),
        "by_eis_source": {e: float(np.mean([v["cv"]["total"] for k, v in res["members"].items() if k.startswith(e + "|")])) for e in eis},
        "by_aerosol": {a: float(np.mean([v["cv"]["total"] for k, v in res["members"].items() if f"|{a}|" in k])) for a in AER_SRC},
        "by_met": {o: float(np.mean([v["cv"]["total"] for k, v in res["members"].items() if k.endswith("|" + o)])) for o in MET_SRC},
        "n_members": len(members)}
    res["verification"] = {"observed_target": [0.22, 0.03], "reconstructed_target": [0.17, 0.05],
                           "observed_within": abs(observed - 0.22) <= 0.03, "reconstructed_within": abs(tot.mean() - 0.17) <= 0.05}
    print(json.dumps(res["ensemble"], indent=1), "\n", res["verification"], f"\nobserved (5-deg) {observed:+.3f}", flush=True)
    tag = "" if not missing_ok else "_without_" + "_".join(missing_ok)
    xr.Dataset({"recon_trend": (("member", "lat", "lon"), np.stack([maps[m] for m in members])),
                "obs_trend": (("lat", "lon"), obs_box)},
               coords={"member": list(members), "lat": tgt.lat.values, "lon": tgt.lon.values}).to_netcdf(OD / f"recon_boxes{tag}.nc")
    (OD / f"ensemble{tag}.json").write_text(json.dumps(res, indent=1, default=float))
    runlog.write(OD / f"fit{tag}_log", {"inputs": ["outputs/g5/ccf5.nc", "outputs/g5/target5.nc"], "missing_sources": missing_ok})


if __name__ == "__main__":
    {"prep": prep, "fit": fit}[sys.argv[1]]()
