"""G91 (docs/analysis_plan.md, pre-registered 2026-11-25T05:42:01Z; registration committed in ed0c2b0 before this script): lower-
tropospheric stabilisation against CMIP6 by every route (EIS from five sources; raw and homogenised radiosonde T700 against models
sampled at the stations), the zonal profile of (observed - forced EIS) against the G90 residual, and the time structure of the
IR-sounder T700 bias.
.venv/bin/python scripts/temperature_records/g91_stabilisation.py -> outputs/g91/result.json (+ run_log.json)
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import glob, json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g5_ccf_ensemble as g5  # noqa: E402
import g6_sonde_t700 as g6  # noqa: E402
from darkening.config import OUT, ROOT, RAW  # noqa: E402
from darkening.grids import land_fraction_1deg  # noqa: E402
from darkening.stats import zone_weights  # noqa: E402
from darkening import runlog  # noqa: E402

OD = OUT / "g91"
SRCS = ["era5", "merra2", "jra3q", "airs", "climcaps"]


def amean(m, w, mask):
    ok = mask & np.isfinite(m)
    return float(np.sum(m[ok] * w[ok]) / w[ok].sum())


def trend_months(s, t0=g6.TT0, t1=g6.TT1):
    s = s[(s.index >= t0) & (s.index <= t1)]
    s = s - s.groupby(s.index.month).transform("mean")
    ok = s.notna()
    if ok.sum() < 24:
        return np.nan
    x = np.arange(len(s))[ok.values] / 120.0
    return float(np.polyfit(x, s.values[ok.values], 1)[0])


def step_scan(y, months):
    """Linear trend vs trend + one step: best step month (max |t|) over 2005-2022, and delta BIC (step model - trend model)."""
    y = np.asarray(y, float); ok = np.isfinite(y); t = np.arange(len(y)) / 120.0
    X0 = np.column_stack([np.ones(ok.sum()), t[ok]]); b0, r0, *_ = np.linalg.lstsq(X0, y[ok], rcond=None)
    rss0 = float(np.sum((y[ok] - X0 @ b0) ** 2)); n = ok.sum()
    best = (0.0, None, None)
    for k, m in enumerate(months):
        if not ("2005-01" <= m.strftime("%Y-%m") <= "2022-12"):
            continue
        st = (np.arange(len(y)) >= k).astype(float)
        X = np.column_stack([np.ones(n), t[ok], st[ok]]); b, *_ = np.linalg.lstsq(X, y[ok], rcond=None)
        res = y[ok] - X @ b; rss = float(res @ res); s2 = rss / (n - 3)
        cov = s2 * np.linalg.inv(X.T @ X); tt = b[2] / np.sqrt(cov[2, 2])
        if abs(tt) > abs(best[0]):
            best = (float(tt), m.strftime("%Y-%m"), (float(b[2]), rss))
    dbic = n * np.log(best[2][1] / n) + 3 * np.log(n) - (n * np.log(rss0 / n) + 2 * np.log(n))
    return {"trend_per_decade": float(b0[1]), "best_step_month": best[1], "best_step_t": best[0], "step_size": best[2][0], "delta_BIC_step_minus_trend": float(dbic)}


def main():
    OD.mkdir(parents=True, exist_ok=True)
    res = {"registration": "G91", "verification": {}}
    # ---------------- Part A: EIS by source vs models
    ccf = xr.open_dataset(g5.OD / "ccf5.nc"); tgt = xr.open_dataset(g5.OD / "target5.nc").swcre_low
    w = zone_weights(tgt.lat).broadcast_like(tgt.isel(time=0)).values
    lf = land_fraction_1deg().sel(lat=slice(-60, 60))
    ocean5 = (lf < 0.5).coarsen(lat=5, lon=5).mean().values >= 0.5
    allb = np.ones_like(ocean5, bool)
    obs = {s: g5.box_trend(g5.anomalies(ccf[f"EIS_{s}"])[1]).transpose("lat", "lon").values for s in SRCS}
    mods = {}
    for p in sorted((OUT / "g23").glob("ccf_*.nc")):
        x = xr.open_dataset(p)["EIS"].assign_coords(lat=ccf.lat, lon=ccf.lon)
        mods[p.stem[4:]] = g5.box_trend(g5.anomalies(x)[1]).transpose("lat", "lon").values
    A = {}
    for name, mask in (("ocean", ocean5), ("all", allb)):
        mv = np.array([amean(m, w, mask) for m in mods.values()])
        A[name] = {"models": {"min": float(mv.min()), "max": float(mv.max()), "mean": float(mv.mean()), "n": int(mv.size)},
                   "sources": {s: {"trend": amean(obs[s], w, mask), "n_models_below": int((mv < amean(obs[s], w, mask)).sum())} for s in SRCS}}
    res["A_EIS"] = A
    res["verification"]["v1_reproduces_g88_review"] = {"era5_all": A["all"]["sources"]["era5"]["trend"], "merra2_all": A["all"]["sources"]["merra2"]["trend"],
                                                        "pass": bool(abs(A["all"]["sources"]["era5"]["trend"] - 0.073) <= 0.002 and abs(A["all"]["sources"]["merra2"]["trend"] - 0.112) <= 0.002)}
    # ---------------- Part B: stations
    g6j = json.loads((OUT / "g6" / "sonde_t700.json").read_text()); st = pd.DataFrame(g6j["stations"]).set_index("id")
    g6bj = json.loads((OUT / "g6b" / "cuon.json").read_text()); stb = pd.DataFrame(g6bj["stations"]).set_index("id")
    bl = np.floor(st.lat.values / 5) * 5 + 2.5; bo = np.floor((st.lon.values % 360) / 5) * 5 + 2.5
    boxes = np.array([f"{a:+.1f}_{b:.1f}" for a, b in zip(bl, bo)])
    wts = pd.Series({k: float(np.cos(np.deg2rad(float(k.split("_")[0])))) for k in np.unique(boxes)})
    rng = lambda: np.random.default_rng(g6.SEED)
    raw = g6.box_stats(st.trend_sonde.values, boxes, wts, rng())
    hom_v = (st.trend_sonde - stb.trend_adj.reindex(st.index)).values
    hom = g6.box_stats(hom_v, boxes, wts, rng())
    res["verification"]["v2_reproduces_g6_g6b"] = {"raw": raw["mean"], "hom": hom["mean"],
                                                    "pass": bool(abs(raw["mean"] - 0.353) <= 0.002 and abs(hom["mean"] - 0.3755) <= 0.002)}
    mtr = {}; spot = []
    for f in sorted(glob.glob(str(ROOT / "data" / "extract" / "cmip6_ccf2d" / "*__ta.nc"))):
        d = xr.open_dataset(f); model = Path(f).name.split("__")[0]
        idx = pd.DatetimeIndex([f"{y}-{m:02d}-01" for y, m in zip(d.year.values, d.month.values)])
        ta = d.ta.assign_coords(time=idx)
        sel = ta.sel(lat=xr.DataArray(st.lat.values, dims="s"), lon=xr.DataArray(st.lon.values % 360, dims="s"), method="nearest").load()
        arr = sel.transpose("time", "s").values
        tr = np.array([trend_months(pd.Series(arr[:, k], index=idx)) for k in range(arr.shape[1])])
        mtr[model] = g6.box_stats(tr, boxes, wts, rng())["mean"]
        if len(spot) < 3:
            k = len(spot); la, lo = st.lat.values[k], st.lon.values[k] % 360
            i = int(np.argmin(np.abs(ta.lat.values - la))); j = int(np.argmin(np.abs(((ta.lon.values - lo + 180) % 360) - 180)))
            spot.append(bool(np.allclose(ta.isel(lat=i, lon=j).values, arr[:, k], equal_nan=True)))
    res["verification"]["v3_spot_nearest_cell"] = {"checks": spot, "pass": bool(all(spot))}
    mv = np.array(list(mtr.values()))
    res["B_stations_T700"] = {"raw": raw, "hom": hom, "models": {"per_model": mtr, "min": float(mv.min()), "max": float(mv.max()), "mean": float(mv.mean())},
                              "raw_n_models_below": int((mv < raw["mean"]).sum()), "hom_n_models_below": int((mv < hom["mean"]).sum())}
    ok = all(v["pass"] for v in res["verification"].values())
    print(json.dumps(res["verification"], indent=1, default=float), flush=True)
    if not ok:
        (OD / "result.json").write_text(json.dumps(res, indent=1, default=float)); print("verification failed; stopping"); return
    i_ = A["ocean"]["models"]["max"]
    c1 = A["ocean"]["sources"]["era5"]["trend"] > i_ and A["ocean"]["sources"]["merra2"]["trend"] > i_
    c2 = raw["mean"] > mv.max() and hom["mean"] > mv.max()
    res["decision"] = ("the lower troposphere stabilised faster than every CMIP6 model" if c1 and c2 else
                       "not shown" if not c1 and not c2 else f"partly shown ({'EIS reanalyses' if c1 else 'station T700'} only)")
    # ---------------- Part C: zonal profile (descriptive)
    forced = np.nanmean(np.stack(list(mods.values())), 0)
    rb = xr.open_dataset(OUT / "g5" / "recon_boxes.nc"); cons = [p for p, c in g6bj["decision"]["consistent"].items() if c]
    mem = [m for m in rb.member.values if m.split("|")[0] in cons]
    R = (rb.obs_trend - rb.recon_trend.sel(member=mem).mean("member")).transpose("lat", "lon").values
    zx = np.nanmean(np.where(ocean5, obs["era5"] - forced, np.nan), axis=1); zy = np.nanmean(np.where(ocean5, R, np.nan), axis=1)
    okz = np.isfinite(zx) & np.isfinite(zy)
    res["C_zonal"] = {"r_zonal_excessEIS_vs_residual": float(np.corrcoef(zx[okz], zy[okz])[0, 1]), "n_rows": int(okz.sum()),
                      "excess_EIS_by_row": dict(zip(map(str, tgt.lat.values.tolist()), zx.tolist())), "residual_by_row": dict(zip(map(str, tgt.lat.values.tolist()), zy.tolist()))}
    # ---------------- Part D: sounder-bias structure (descriptive)
    s = g6.sonde_t700()
    an = pd.concat([g6.deseason(s[h].reindex(columns=st.index)) for h in s]).groupby(level=0).mean().reindex(g6.MONTHS)
    fields = g6.product_t700()
    lat1 = np.floor(st.lat.values) + 0.5; lon1 = np.floor(st.lon.values % 360) + 0.5
    D = {}
    for p in ("airs", "climcaps"):
        f = fields[p]
        v = pd.DataFrame(f.sel(lat=xr.DataArray(lat1, dims="s"), lon=xr.DataArray(lon1, dims="s"), method="nearest").compute().transpose("time", "s").values,
                         index=g6.MONTHS, columns=st.index)
        va = g6.deseason(v.where(an.notnull())); dif = va - an
        bm = dif.T.groupby(boxes).mean().T                       # box means per month
        wb = wts.reindex(bm.columns).values
        net = (bm * wb).sum(axis=1) / (bm.notna() * wb).sum(axis=1)
        D[p] = step_scan(net.values, g6.MONTHS)
        D[p]["n_months"] = int(net.notna().sum())
    eb = xr.open_dataset(RAW / "ceres_ebaf_ed4.2.1" / "CERES_EBAF_Edition4.2.1_200003-202605.nc")
    cf = eb.cldarea_total_daynight_mon.sel(time=slice(g6.TT0, g6.TT1))
    cfs = cf.sel(lat=xr.DataArray(lat1, dims="s"), lon=xr.DataArray(lon1, dims="s"), method="nearest").load().transpose("time", "s").values
    cidx = pd.DatetimeIndex(cf.time.values).to_period("M").to_timestamp()
    cft = np.array([trend_months(pd.Series(cfs[:, k], index=cidx)) for k in range(cfs.shape[1])])
    da = st.D_airs.values; okc = np.isfinite(da) & np.isfinite(cft)
    rho = float(stats.spearmanr(da[okc], cft[okc])[0])
    ub = np.unique(boxes[okc]); rr = np.random.default_rng(g6.SEED); bs = []
    for _ in range(1000):
        pick = rr.choice(ub, ub.size); idx = np.concatenate([np.where((boxes == b) & okc)[0] for b in pick])
        bs.append(stats.spearmanr(da[idx], cft[idx])[0])
    D["spearman_airs_D_vs_cloudfrac_trend"] = {"rho": rho, "ci95": [float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))], "n": int(okc.sum())}
    res["D_sounder_bias"] = D
    (OD / "result.json").write_text(json.dumps(res, indent=1, default=float))
    for name in ("ocean", "all"):
        a = A[name]
        print(f"A {name}: models [{a['models']['min']:+.3f}, {a['models']['max']:+.3f}] mean {a['models']['mean']:+.3f} | " +
              " ".join(f"{s} {v['trend']:+.3f} ({v['n_models_below']}/20)" for s, v in a["sources"].items()))
    b = res["B_stations_T700"]
    print(f"B stations T700: raw {raw['mean']:+.3f} hom {hom['mean']:+.3f} | models [{b['models']['min']:+.3f}, {b['models']['max']:+.3f}] mean {b['models']['mean']:+.3f}; below raw {b['raw_n_models_below']}/20, below hom {b['hom_n_models_below']}/20")
    print("C zonal r:", round(res["C_zonal"]["r_zonal_excessEIS_vs_residual"], 3), "rows", res["C_zonal"]["n_rows"])
    for p in ("airs", "climcaps"):
        print("D", p, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in D[p].items()})
    print("D spearman", D["spearman_airs_D_vs_cloudfrac_trend"])
    print("DECISION:", res["decision"])
    runlog.write(OD, {"inputs": ["outputs/g5/ccf5.nc", "outputs/g23/ccf_*.nc", "outputs/g6/sonde_t700.json", "outputs/g6b/cuon.json",
                                 "data/extract/cmip6_ccf2d/*__ta.nc", "EBAF Ed4.2.1"]}, {})


if __name__ == "__main__":
    main()
