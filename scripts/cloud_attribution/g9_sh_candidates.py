"""G9: candidate causes of the SH mid-latitude CCF residual beyond G8 (pre-registered in docs/analysis_plan.md,
2026-11-04 08:00 UTC; text sha256 in outputs/logs/prereg_hashes.txt).

Region and base exactly as scripts/cloud_attribution/g8_sh_residual.py (24 sonde-consistent members, 5 x 5, fold-centred ridge CV);
the base must reproduce G8's regional residual (0.433) or the run stops.
Stages:
  prep   -> outputs/g9/extra5.nc: storm track (2-6 day band-pass v'^2 at 850 hPa; secondary from MSLP), MCAO index
            (ERA5, MERRA-2), sea-salt and dust AOD (CAMS, MERRA-2), and the sea-ice sector index (OISST)
  fit    -> outputs/g9/sh_candidates.json: T1-T6 predictor tests, T7 ocean-only, T8 Terra+Aqua-only refit
  flux   -> outputs/g9/flux_check.json: T9 EBAF vs FBCT total SW CRE over the region
  descr  -> outputs/g9/descriptive.json: D1 amount/kernel split, D2 low-cloud liquid fraction
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):   # one BLAS thread per pool worker: with the
    os.environ.setdefault(_v, "1")   # default (one thread per core in every worker), 3 workers on 24 cores ran ~19x slower (2026-11-04)
import itertools, json, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
from g5_ccf_ensemble import (anomalies, box_trend, month_index, regrid, ext, cams, to5, ALPHAS, AER_SRC, MET_SRC,
                             OD as G5, T0, T1, TR0, TR1, TT0, TT1)
from darkening.ccf import load_era5, load_merra2_met
from darkening.config import RAW, OUT, ROOT
from darkening.grids import land_fraction_1deg
from darkening.stats import zone_weights, linear_trend, deseasonalize
from darkening import runlog

OD = OUT / "g9"
EIS_OK = ["era5", "merra2", "jra3q"]
REGION = (-57.5, -42.5)
KAPPA = 0.286
G8_BASE = 0.43278583921706093                # outputs/g8/sh_residual.json base_5x5.residual_mean


# ------------------------------------------------------------------------------------------------------------ prep
def ceres_grid():
    """The CERES 1-degree grid (cell centres x.5), as used for every G5 field."""
    lat = xr.DataArray(np.arange(-89.5, 90, 1.0), dims="lat"); lon = xr.DataArray(np.arange(0.5, 360, 1.0), dims="lon")
    return xr.Dataset(coords={"lat": lat, "lon": lon})


def bandpass_sq(row, dt_days, lo_days, hi_days):
    """Square of the FFT band-pass (hard cut-offs, periods lo_days..hi_days) of row [time, ...] sampled every dt_days."""
    row = np.asarray(row, np.float64)
    n = row.shape[0]
    f = np.fft.rfftfreq(n, d=dt_days)
    keep = (f >= 1 / hi_days) & (f <= 1 / lo_days)
    F = np.fft.rfft(row - row.mean(0), axis=0)
    F[~keep] = 0
    return (np.fft.irfft(F, n=n, axis=0) ** 2).astype(np.float32)


def bandpass_var(kind, lo_days=2.0, hi_days=6.0):
    """Monthly mean of the squared 2-6 day band-pass of 6-hourly ERA5 `kind` (v850 or msl), 1-degree, 25-75 S."""
    files = sorted((RAW / "era5_eddy").glob(f"era5_{kind}_????.nc"))
    if len(files) < 23:
        raise SystemExit(f"era5_eddy {kind}: {len(files)} of 23 yearly files")
    ds = xr.open_mfdataset(files, combine="by_coords")
    var = [v for v in ds.data_vars if v in ("v", "msl")][0]
    x = ds[var]
    if "pressure_level" in x.dims:
        x = x.isel(pressure_level=0, drop=True)
    x = x.rename(valid_time="time", latitude="lat", longitude="lon").sortby("lat")
    x = x.sel(time=slice("2002-12-01", "2024-07-31T18:00"))            # pre-registered continuous series
    x = x.drop_vars([c for c in x.coords if c not in ("time", "lat", "lon")])
    t = pd.to_datetime(x.time.values)
    dt = np.diff(t.values).astype("timedelta64[h]").astype(int)
    if not np.all(dt == 6):
        raise SystemExit(f"{kind}: 6-hourly series has gaps ({np.unique(dt)})")
    month = t.to_period("M")
    months = month.unique()
    codes = pd.Index(months).get_indexer(month)
    counts = np.bincount(codes, minlength=months.size)[:, None]
    out = np.empty((months.size, x.lat.size, x.lon.size), np.float32)
    for k in range(x.lat.size):                     # one latitude row at a time; reduce to monthly means at once (memory)
        sq = bandpass_sq(x.isel(lat=k).values, 0.25, lo_days, hi_days).astype(np.float64)
        acc = np.zeros((months.size, sq.shape[1]))
        np.add.at(acc, codes, sq)
        out[:, k, :] = acc / counts
    mon = xr.DataArray(out, dims=("time", "lat", "lon"),
                       coords={"time": months.to_timestamp(), "lat": x.lat.values, "lon": x.lon.values})
    return month_index(mon).sel(time=slice(T0, T1))


def mcao(sst, msl, t850):
    """M = theta(SST) - theta(850 hPa); msl in Pa."""
    return sst * (100000.0 / msl) ** KAPPA - t850 * (1000.0 / 850.0) ** KAPPA


def sea_ice_sector():
    """[time, lon5] OISST sea-ice fraction over 55-75 S, area mean over the 25-degree window (five 5-degree columns)
    centred on each 5-degree target column j (ice-free ocean = 0, land excluded)."""
    ice = xr.open_dataset(RAW / "oisst_icec" / "icec.mon.mean.nc").icec.sel(lat=slice(-75, -55))
    lsm = xr.open_dataset(RAW / "oisst_icec" / "lsmask.oisst.nc").lsmask.isel(time=0, drop=True)
    assert float(lsm.sel(lat=-80, lon=60, method="nearest")) == 0.0, "OISST lsmask: expected 0 = land in Antarctica"
    ocean = lsm.sel(lat=slice(-75, -55)) == 1
    ice = month_index(ice.sel(time=slice(T0, T1))).where(ocean).fillna(0).where(ocean)
    w = np.cos(np.deg2rad(ice.lat))
    col = (ice.lon // 5).astype(int)
    num = (ice * w).groupby(col).sum(("lat", "lon")).rename(lon="c").compute()          # [time, 72]
    den = (w * ocean).groupby(col).sum(("lat", "lon")).rename(lon="c").compute()          # [72]
    win = lambda j: [(j + d) % 72 for d in range(-2, 3)]
    sec = xr.concat([num.isel(c=win(j)).sum("c") / den.isel(c=win(j)).sum("c") for j in range(72)], "lon5")
    return sec.assign_coords(lon5=np.arange(2.5, 360, 5.0)).transpose("time", "lon5")


def prep():
    OD.mkdir(parents=True, exist_ok=True)
    grid = ceres_grid()
    sel = lambda x: month_index(x).sel(time=slice(T0, T1))
    out = {}
    for kind, name in (("v850", "STORM_era5"), ("msl", "STORMMSL_era5")):
        out[name] = regrid(bandpass_var(kind), grid)
        print(name, "done", flush=True)
    sl, pl = load_era5(T0, T1)
    sl, pl = sl.reindex(lat=grid.lat, lon=grid.lon, method="nearest", tolerance=0.01), pl.reindex(lat=grid.lat, lon=grid.lon, method="nearest", tolerance=0.01)
    sl, pl = sel(sl), sel(pl)
    out["MCAO_era5"] = mcao(sl.sst.fillna(sl.skt), sl.msl, pl.t.sel(pressure_level=850))
    msl_, mpl = load_merra2_met(T0, T1, grid)
    msl_, mpl = sel(msl_), sel(mpl)
    out["MCAO_merra2"] = mcao(msl_.sst, msl_.msl, mpl.t.sel(pressure_level=850))
    print("MCAO done", flush=True)
    lg = lambda v: np.log10(v.clip(min=1e-12))
    out["SS_cams"] = sel(regrid(lg(cams("sl", "ssaod550")), grid))
    out["DU_cams"] = sel(regrid(lg(cams("sl", "duaod550")), grid))
    m2 = ext("m2tmnxaer")
    out["SS_m2"] = sel(regrid(lg(m2.SSEXTTAU), grid))
    out["DU_m2"] = sel(regrid(lg(m2.DUEXTTAU), grid))
    print("aerosol done", flush=True)
    ds = xr.Dataset({k: to5(v.drop_vars([c for c in v.coords if c not in ("time", "lat", "lon")]).astype("float32")) for k, v in out.items()})
    ds = ds.compute()
    ice = sea_ice_sector()
    ds["ICE_sector"] = ice.astype("float32")
    ds.to_netcdf(OD / "extra5.nc")
    counts = {k: int(ds[k].notnull().any([d for d in ds[k].dims if d != "time"]).sum()) for k in ds}
    print("months with data:", counts, flush=True)
    runlog.write(OD / "prep_log", {"inputs": ["data/raw/era5_eddy", "data/raw/era5_monthly", "data/extract/m2tmnxslv",
               "data/extract/m2imnpasm", "data/raw/cams_eac4", "data/extract/m2tmnxaer", "data/raw/oisst_icec"],
               "months_with_data": counts})


# ------------------------------------------------------------------------------------------------------------- fit
_G = {}


def _init(g):
    _G.update(g)


def ridge_box(args):
    """As g8_sh_residual.ridge_box (fold-centred CV over ALPHAS), with extra neighbourhood keys per member and optional
    per-box columns. Returns {member: (reconstructed trend, extra-predictor contribution, min CV mse / n)}."""
    i, j, cfg = args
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
        blocks, trends, is_extra = [], [], []
        for key in srcs + _G["extra_keys"][cfg](m):
            Xd, Xt = _G["Xd"][key], _G["Xt"][key]
            extra = key not in srcs
            for r in rows:
                for q in cols:
                    col = Xd[:, r, q]
                    if not np.isfinite(_G["sd"][key][r, q]) or np.isfinite(col).mean() < 0.75:
                        continue
                    blocks.append(np.nan_to_num(col[ok_y])); trends.append(Xt[r, q]); is_extra.append(extra)
        for colfun in _G["box_cols"][cfg]:
            c = colfun(i, j)
            if c is not None:
                col, tr = c
                blocks.append(np.nan_to_num(col[ok_y])); trends.append(tr); is_extra.append(True)
        X = np.column_stack(blocks); X = X - X.mean(0)
        tr = np.array(trends); ex = np.array(is_extra)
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
        res[m] = (float(b @ tr), float(b[ex] @ tr[ex]) if ex.any() else 0.0, float(mse.min() / n), float(yy.var()))
    return (i, j, res)


def anomalies_w(x, tr0, tr1):
    """g5_ccf_ensemble.anomalies with a configurable training window."""
    tr = x.sel(time=slice(tr0, tr1))
    clim = tr.groupby("time.month").mean("time")
    a = (x.groupby("time.month") - clim).drop_vars("month")
    at = a.sel(time=slice(tr0, tr1))
    t = xr.DataArray(np.arange(at.time.size, dtype=float), dims="time", coords={"time": at.time})
    ok = at.notnull(); tm = t - t.where(ok).mean("time")
    s = ((at - at.mean("time")) * tm).where(ok).sum("time") / (tm ** 2).where(ok).sum("time")
    return at - at.mean("time") - s * tm, a


def box_trend_w(a, t0, t1):
    a = a.sel(time=slice(t0, t1))
    t = xr.DataArray(np.arange(a.time.size) / 120.0, dims="time", coords={"time": a.time})
    ok = a.notnull(); tm = t - t.where(ok).mean("time")
    return ((a - a.mean("time")) * tm).where(ok).sum("time") / (tm ** 2).where(ok).sum("time")


def build(fields, tgt, tr0, tr1, tt0, tt1):
    y_dt, y_a = anomalies_w(tgt, tr0, tr1)
    Xd, Xt, sd = {}, {}, {}
    for k, v in fields.items():
        d, a = anomalies_w(v, tr0, tr1); s = d.std("time"); s = s.where(s > 0)
        Xd[k] = (d / s).sel(time=y_dt.time).transpose("time", "lat", "lon").values.astype(np.float64)
        Xt[k] = box_trend_w(a / s, tt0, tt1).transpose("lat", "lon").values
        sd[k] = s.transpose("lat", "lon").values
    obs = box_trend_w(y_a, tt0, tt1).transpose("lat", "lon").values
    return y_dt.transpose("time", "lat", "lon").values.astype(np.float64), Xd, Xt, sd, obs


def run_configs(cfgs, yv, Xd, Xt, sd, members, extra_keys, box_cols, boxes,
                nproc=int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 3):
    g = {"y": yv, "Xd": Xd, "Xt": Xt, "sd": sd, "members": members, "extra_keys": extra_keys, "box_cols": box_cols}
    out = {}
    with Pool(nproc, initializer=_init, initargs=(g,)) as pool:
        for c in cfgs:
            out[c] = [r for r in pool.imap_unordered(ridge_box, [(i, j, c) for i, j in boxes], chunksize=4) if r is not None]
            print("config", c, "boxes", len(out[c]), flush=True)
    return out


def summarise(res, obs, w, members, mask=None):
    """Regional (equal-area) residual, extra contribution and CV skill per member."""
    per = {}
    for m in members:
        num = den = enum = cv = var = 0.0
        for i, j, r in res:
            if np.isfinite(obs[i, j]) and (mask is None or mask[i, j]):
                num += w[i] * (obs[i, j] - r[m][0]); enum += w[i] * r[m][1]; den += w[i]
                cv += w[i] * r[m][2]; var += w[i] * r[m][3]
        per[m] = (num / den, enum / den, 1 - cv / var)
    return per


def fit():
    OD.mkdir(parents=True, exist_ok=True)
    ccf = xr.open_dataset(G5 / "ccf5.nc"); ex5 = xr.open_dataset(OD / "extra5.nc"); tgt = xr.open_dataset(G5 / "target5.nc").swcre_low
    members = {f"{e}|{a}|{o}": [f"SST_{o}", f"EIS_{e}", f"RH700_{o}", f"omega700_{o}", f"SSTadv_{o}", f"WS_{o}", f"aer_{a}"]
               for e, a, o in itertools.product(EIS_OK, AER_SRC, MET_SRC)}
    fam = lambda m: "cams" if m.split("|")[1].startswith("cams") else "m2"
    met = lambda m: m.split("|")[2]
    blocks = {
        "base": lambda m: [],
        "T1_storm": lambda m: ["STORM_era5"],
        "T1b_storm_msl": lambda m: ["STORMMSL_era5"],
        "T2_mcao": lambda m: [f"MCAO_{met(m)}"],
        "T3_seaice": lambda m: [],
        "T4_seasalt": lambda m: [f"SS_{fam(m)}"],
        "T5_dust": lambda m: [f"DU_{fam(m)}"],
        "T6_joint": lambda m: ["STORM_era5", f"MCAO_{met(m)}", f"SS_{fam(m)}", f"DU_{fam(m)}"],
    }
    keys = sorted(set(sum(members.values(), [])))
    fields = {k: ccf[k] for k in keys}
    for k in ("STORM_era5", "STORMMSL_era5", "MCAO_era5", "MCAO_merra2", "SS_cams", "SS_m2", "DU_cams", "DU_m2"):
        fields[k] = ex5[k].reindex(lat=tgt.lat, lon=tgt.lon)
    lat = tgt.lat.values
    rows = [i for i, la in enumerate(lat) if REGION[0] <= la <= REGION[1]]
    nlon = tgt.lon.size
    boxes = [(i, j) for i in rows for j in range(nlon)]
    w = zone_weights(tgt.lat).values
    res_all = {}
    for period, (tr0, tr1, tt0, tt1, t_end) in {"main": (TR0, TR1, TT0, TT1, T1), "T8_terra_aqua": ("2003-01", "2021-12", "2003-07", "2022-04", "2022-04")}.items():
        tg = tgt.sel(time=slice(T0, t_end))
        fl = {k: v.sel(time=slice(T0, t_end)) for k, v in fields.items()}
        yv, Xd, Xt, sd, obs = build(fl, tg, tr0, tr1, tt0, tt1)
        # T3: per-box sea-ice sector column (mean of the five 5-degree columns of the box's longitude window)
        ice = ex5.ICE_sector.sel(time=slice(T0, t_end))
        ice_d, ice_a = anomalies_w(ice, tr0, tr1)
        ice_s = ice_d.std("time")
        ice_cols = {}
        for j in range(nlon):
            sdw = float(ice_d.isel(lon5=j).std("time"))                     # window mean already in ICE_sector
            if not np.isfinite(sdw) or sdw <= 0:
                ice_cols[j] = None; continue
            dcol = (ice_d.isel(lon5=j) / sdw).sel(time=tg.sel(time=slice(tr0, tr1)).time).values
            trw = float(box_trend_w(ice_a.isel(lon5=j) / sdw, tt0, tt1))
            ice_cols[j] = (dcol.astype(np.float64), trw)
        box_cols = {c: [] for c in blocks}
        box_cols["T3_seaice"] = [lambda i, j: ice_cols[j]]
        box_cols["T6_joint"] = box_cols["T3_seaice"]          # T6 = T1-T5 together (review fix: sea ice was missing)
        cfgs = list(blocks) if period == "main" else ["base"]
        res = run_configs(cfgs, yv, Xd, Xt, sd, members, blocks, box_cols, boxes)
        res_all[period] = (res, obs)
    out = {"region_lat_centres": [float(lat[i]) for i in rows], "members": list(members)}
    res, obs = res_all["main"]
    obs_reg = float(sum(w[i] * obs[i, j] for i, j in boxes if np.isfinite(obs[i, j])) / sum(w[i] for i, j in boxes if np.isfinite(obs[i, j])))
    out["observed_regional_trend"] = obs_reg
    summ = {c: summarise(res[c], obs, w, members) for c in res}
    base = np.array([summ["base"][m][0] for m in members])
    out["base"] = {"residual_mean": float(base.mean()), "cv_skill_mean": float(np.mean([summ["base"][m][2] for m in members]))}
    if abs(base.mean() - G8_BASE) > 0.001:
        (OD / "sh_candidates_FAILED_BASE.json").write_text(json.dumps(out, indent=1))
        raise SystemExit(f"base residual {base.mean():.4f} does not reproduce G8 {G8_BASE:.4f}: stop (pre-registered check)")
    for c in res:
        if c == "base":
            continue
        r = np.array([summ[c][m][0] for m in members])
        red_abs = base - r
        p10, p90 = np.percentile(red_abs, [10, 90])
        frac = float(np.mean(red_abs / base))
        verdict = "explains" if frac >= 0.5 and p10 > 0 else ("partial" if frac >= 0.2 else "does not explain")
        out[c] = {"residual_mean": float(r.mean()), "reduction_fraction_mean": frac, "reduction_abs_p10_p90": [float(p10), float(p90)],
                  "extra_contribution_mean": float(np.mean([summ[c][m][1] for m in members])),
                  "cv_skill_mean": float(np.mean([summ[c][m][2] for m in members])),
                  "cv_skill_change": float(np.mean([summ[c][m][2] - summ["base"][m][2] for m in members])),
                  "verdict": verdict if c != "T1b_storm_msl" else f"{verdict} (secondary; not a verdict)"}
        out[c]["flag_reduction_without_cv_gain"] = bool(frac >= 0.2 and out[c]["cv_skill_change"] <= 0)
        print(f"{c:15s} residual {r.mean():+.3f} reduction {frac:+.2f} [{p10:+.3f},{p90:+.3f}] extra {out[c]['extra_contribution_mean']:+.3f} "
              f"dCV {out[c]['cv_skill_change']:+.4f} -> {out[c]['verdict']}", flush=True)
    # predictor trends over the region (regional equal-area mean of the 5-degree field trend, training-sd units and native)
    ptr = {}
    for k in ("STORM_era5", "STORMMSL_era5", "MCAO_era5", "MCAO_merra2", "SS_cams", "SS_m2", "DU_cams", "DU_m2"):
        a = anomalies_w(fields[k], TR0, TR1)[1]
        trm = box_trend_w(a, TT0, TT1).values
        vals = [(w[i], trm[i, j]) for i, j in boxes if np.isfinite(trm[i, j])]
        ptr[k] = float(sum(a * b for a, b in vals) / sum(a for a, _ in vals))
    out["predictor_regional_trend_native_per_dec"] = ptr
    # T7 ocean only
    lf5 = land_fraction_1deg().sel(lat=slice(-60, 60)).coarsen(lat=5, lon=5, boundary="trim").mean().reindex(lat=tgt.lat, lon=tgt.lon, method="nearest").values
    ocean = lf5 < 0.10
    so = summarise(res["base"], obs, w, members, mask=ocean)
    r_oc = float(np.mean([so[m][0] for m in members]))
    n_oc = sum(1 for i, j in boxes if ocean[i, j]); n_all = len(boxes)
    out["T7_ocean_only"] = {"residual_mean": r_oc, "n_boxes": n_oc, "of": n_all, "ratio_to_all": r_oc / float(base.mean()),
                            "verdict": "land artefact" if r_oc < 0.5 * float(base.mean()) else "not a land artefact"}
    # T8 Terra+Aqua only
    res8, obs8 = res_all["T8_terra_aqua"]
    s8 = summarise(res8["base"], obs8, w, members)
    r8 = float(np.mean([s8[m][0] for m in members]))
    obs8_reg = float(sum(w[i] * obs8[i, j] for i, j in boxes if np.isfinite(obs8[i, j])) / sum(w[i] for i, j in boxes if np.isfinite(obs8[i, j])))
    out["T8_terra_aqua"] = {"residual_mean": r8, "observed_regional_trend": obs8_reg, "ratio_to_base": r8 / float(base.mean()),
                            "verdict": "merge artefact" if r8 < 0.5 * float(base.mean()) else "not a merge artefact"}
    print("T7", out["T7_ocean_only"], "\nT8", out["T8_terra_aqua"], flush=True)
    (OD / "sh_candidates.json").write_text(json.dumps(out, indent=1, default=float))
    # per-box base residual map (ensemble mean) for D2
    R = np.full(obs.shape, np.nan)
    for i, j, r in res["base"]:
        R[i, j] = obs[i, j] - np.mean([r[m][0] for m in members])
    xr.DataArray(R, dims=("lat", "lon"), coords={"lat": lat, "lon": tgt.lon.values}, name="residual").to_netcdf(OD / "base_residual_map.nc")
    runlog.write(OD / "fit_log", {"inputs": ["outputs/g5/ccf5.nc", "outputs/g5/target5.nc", "outputs/g9/extra5.nc", "data/raw/era5_invariant"]})


# ------------------------------------------------------------------------------------------------- T9 flux check
BAND = (-60.0, -40.0)          # the 1-degree cells under the 5-degree boxes centred 42.5-57.5 S


def band_series(x, ins=None):
    """Equal-area mean over BAND of a [time, lat, lon] 1-degree field; S-bar/S insolation normalisation if ins given
    (S-bar = the cell's mean over the trend window, as the G5 target)."""
    x = x.sel(lat=slice(*BAND))
    if ins is not None:
        ins = ins.sel(lat=slice(*BAND))
        x = x * ins.sel(time=slice(TT0, TT1)).mean("time") / ins.where(ins > 0)
    w = zone_weights(x.lat).broadcast_like(x.isel(time=0, drop=True))
    ok = x.notnull()
    return ((x * w).where(ok).sum(("lat", "lon")) / w.where(ok).sum(("lat", "lon"))).compute()


def trend_of(s, t0=TT0, t1=TT1):
    s = month_index(s).sel(time=slice(t0, t1))
    return linear_trend(deseasonalize(s).values)


def merged_fbct42(var_fun):
    """FBCT42 Terra+Aqua Ed4A to Apr 2022, NOAA-20 Ed1B after, shifted by the per-cell calendar-month overlap difference
    (May 2018 - Apr 2022), exactly as the G5 target merge."""
    ta = xr.open_mfdataset(sorted((ROOT / "data" / "extract" / "fbct42_ta_4a").glob("*.nc")), combine="by_coords")
    n20 = xr.open_mfdataset(sorted((ROOT / "data" / "extract" / "fbct42_n20_1b").glob("*.nc")), combine="by_coords")
    a = var_fun(ta).sel(time=slice("2003-01", "2022-04")); b = var_fun(n20).sel(time=slice("2018-05", "2024-07"))
    ov = slice("2018-05", "2022-04")
    diff = b.sel(time=ov).groupby("time.month").mean("time") - a.sel(time=ov).groupby("time.month").mean("time")
    b_adj = (b.sel(time=slice("2022-05", "2024-07")).groupby("time.month") - diff).drop_vars("month")
    ins = xr.concat([ta.insol.sel(time=slice("2003-01", "2022-04")), n20.insol.sel(time=slice("2022-05", "2024-07"))], "time")
    return xr.concat([a, b_adj], "time"), ins


def flux():
    OD.mkdir(parents=True, exist_ok=True)
    eb = xr.open_dataset(sorted((RAW / "ceres_ebaf_ed4.2.1").glob("CERES_EBAF_Edition4.2.1_*.nc"))[0])
    need = ["toa_sw_all_mon", "toa_sw_clr_c_mon", "toa_sw_clr_t_mon", "solar_mon"]
    missing = [v for v in need if v not in eb]
    if missing:
        raise SystemExit(f"EBAF lacks {missing}; variables: {list(eb.data_vars)[:40]}")
    eb = eb.assign_coords(lon=eb.lon % 360).sortby("lon").sortby("lat")
    out = {"band": BAND, "window": [TT0, TT1]}
    for name, clr in (("ebaf_cre_clr_c", "toa_sw_clr_c_mon"), ("ebaf_cre_clr_t", "toa_sw_clr_t_mon")):
        cre = eb[clr] - eb.toa_sw_all_mon
        for norm in ("normalised", "raw"):
            s = band_series(cre, eb.solar_mon if norm == "normalised" else None)
            out[f"{name}_{norm}"] = trend_of(s)
    s = band_series(-eb.toa_sw_all_mon, eb.solar_mon)
    out["ebaf_absorbed_minus_insolation_normalised"] = trend_of(s)                       # reflected SW, sign flipped
    cre_f, ins_f = merged_fbct42(lambda d: d.clr_sw - d.all_sw)
    out["fbct42_total_cre_normalised"] = trend_of(band_series(cre_f, ins_f))
    out["fbct42_total_cre_raw"] = trend_of(band_series(cre_f))
    tgt = xr.open_dataset(G5 / "target5.nc").swcre_low.sel(lat=slice(-57.5, -42.5))
    w = zone_weights(tgt.lat).broadcast_like(tgt.isel(time=0, drop=True)); ok = tgt.notnull()
    out["g5_target_low_cre_band"] = trend_of(((tgt * w).where(ok).sum(("lat", "lon")) / w.where(ok).sum(("lat", "lon"))).compute())
    p = out["ebaf_cre_clr_c_normalised"]
    out["verdict"] = "target supported" if p["slope"] - p["ci95"] > 0 else "target not supported by EBAF"
    for k, v in out.items():
        if isinstance(v, dict) and "slope" in v:
            print(f"{k:42s} {v['slope']:+.3f} +- {v['ci95']:.3f} (95%)", flush=True)
    print(out["verdict"], flush=True)
    (OD / "flux_check.json").write_text(json.dumps(out, indent=1, default=float))
    runlog.write(OD / "flux_log", {"inputs": ["data/raw/ceres_ebaf_ed4.2.1", "data/extract/fbct42_ta_4a", "data/extract/fbct42_n20_1b",
                                              "outputs/g5/target5.nc"]})


# ------------------------------------------------------------------------------------------------- D1, D2 descriptive
def descr():
    from g5_split import components
    from stage0c_swcre_low import load
    from g7_residual_aerosol import wcorr
    OD.mkdir(parents=True, exist_ok=True)
    out = {"label": "descriptive (pre-registered D1, D2; no verdict)"}
    # D1: G5 split components, merged as the G5 target, averaged over the band
    ta, _ = load("fbct_ta_4a"); n20, _ = load("fbct_n20_1b")
    cta = components(ta.sel(time=slice("2003-01", "2022-04"))); cn = components(n20.sel(time=slice("2018-05", "2024-07")))
    ins = xr.concat([ta.insol.sel(time=slice("2003-01", "2022-04")), n20.insol.sel(time=slice("2022-05", "2024-07"))], "time")
    ov = slice("2018-05", "2022-04")
    d1 = {}
    for name in cta:
        a, b = cta[name], cn[name]
        diff = b.sel(time=ov).groupby("time.month").mean("time") - a.sel(time=ov).groupby("time.month").mean("time")
        b_adj = (b.sel(time=slice("2022-05", "2024-07")).groupby("time.month") - diff).drop_vars("month")
        f = xr.concat([a, b_adj], "time")
        tr = trend_of(band_series(f, ins))
        d1[name] = {"slope": tr["slope"], "ci95": tr["ci95"]}
        print(f"D1 {name:16s} {tr['slope']:+.3f} +- {tr['ci95']:.3f}", flush=True)
    out["D1_split_band"] = d1
    # D2: low-cloud liquid fraction (FBCT42 Terra+Aqua, low layers), band trend and pattern vs the base residual
    f42 = xr.open_mfdataset(sorted((ROOT / "data" / "extract" / "fbct42_ta_4a").glob("*.nc")), combine="by_coords").sel(time=slice("2003-01", "2022-04"))
    low = f42.isel(press_layer=slice(0, 2))
    liq = low.amount_liq.sum(("od_bin", "press_layer"), min_count=1); amt = low.amount.sum(("od_bin", "press_layer"), min_count=1)
    lf = (liq / amt.where(amt > 0)).compute()
    out["D2_liquid_fraction_band_trend_2003-07_2022-04"] = trend_of(band_series(lf), "2003-07", "2022-04")
    lf5 = to5(month_index(lf))
    a = lf5 - lf5.groupby("time.month").mean("time").sel(month=lf5["time.month"]).drop_vars("month")
    trm = box_trend_w(a, "2003-07", "2022-04").transpose("lat", "lon")
    R = xr.open_dataarray(OD / "base_residual_map.nc")
    rows = (R.lat >= REGION[0]) & (R.lat <= REGION[1])
    Rv = R.where(rows).values; Tv = trm.reindex(lat=R.lat, lon=R.lon, method="nearest").where(rows).values
    wv = zone_weights(R.lat).broadcast_like(R).values
    r = wcorr(Rv, Tv, wv)
    rng = np.random.default_rng(20261031)
    null = np.array([wcorr(Rv, np.roll(Tv, s, axis=1), wv) for s in rng.integers(1, R.lon.size, 1000)])
    out["D2_pattern_corr_with_residual"] = {"r": r, "p_rotation": float(np.mean(np.abs(null) >= abs(r)))}
    print("D2", out["D2_liquid_fraction_band_trend_2003-07_2022-04"]["slope"], out["D2_pattern_corr_with_residual"], flush=True)
    (OD / "descriptive.json").write_text(json.dumps(out, indent=1, default=float))
    runlog.write(OD / "descr_log", {"inputs": ["data/extract/fbct_ta_4a", "data/extract/fbct_n20_1b", "data/extract/fbct42_ta_4a",
                                               "outputs/g9/base_residual_map.nc"]})


if __name__ == "__main__":
    {"prep": prep, "fit": fit, "flux": flux, "descr": descr}[sys.argv[1]]()
