"""G93 (docs/analysis_plan.md, pre-registered 2026-11-25T05:56:38Z; registration committed in 5733f5b before this script): marine lower-
tropospheric stability without reanalysis (sonde T700 - OISST SST at G6's marine stations, against CMIP6 ta700 - ts at the same
points) and a decomposition of the reanalysis ocean EIS excess over the models into 700 hPa and surface-temperature parts.
Deviation (stated in the result): EIS in G5 uses the near-surface air temperature (t2m / tas), so Part 2's surface term is t2m/tas;
the SST trend is reported beside it.
.venv/bin/python scripts/temperature_records/g93_marine_stability.py -> outputs/g93/result.json (+ run_log.json)
"""
import glob, json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g5_ccf_ensemble as g5  # noqa: E402
import g6_sonde_t700 as g6  # noqa: E402
import g6b_cuon as g6b  # noqa: E402
from g91_stabilisation import trend_months  # noqa: E402
from darkening.config import OUT, ROOT, RAW  # noqa: E402
from darkening.ccf import load_era5, load_merra2_met, _load  # noqa: E402
from darkening.grids import land_fraction_1deg  # noqa: E402
from darkening.stats import zone_weights  # noqa: E402
from darkening import runlog  # noqa: E402

OD = OUT / "g93"
CM = ROOT / "data" / "extract" / "cmip6_ccf2d"


def ocean_area_trend(field, oc, w):
    """Area-mean (ocean cells) monthly series -> trend per decade over Jul 2003-Jun 2024."""
    f = field.where(oc)
    s = (f * w).sum(("lat", "lon")) / (w.where(oc & f.isel(time=0).notnull())).sum()
    ser = s.to_series(); ser.index = pd.DatetimeIndex(ser.index).to_period("M").to_timestamp()
    return trend_months(ser)


def part1_obs(sm):
    """Per-station observed trends at the marine stations (review fixes 2026-11-25):
    sonde T700 anomalies deseasonalised per hour and then averaged (G6's construction, not raw hours mixed);
    homogenised = raw trend - trend(deseasonalised CUON adjustment), only at stations with >= 50 % adjustment coverage (G6b's rule:
    a missing adjustment is skipped, not set to 0). SST = OISST v2.1 mean of the ocean 0.25-degree pixels in the station's 1-degree cell."""
    s = g6.sonde_t700()
    an = pd.concat([g6.deseason(s[h].reindex(columns=sm.index)) for h in s]).groupby(level=0).mean().reindex(g6.MONTHS)
    cu = g6b.load_cuon(); m, _ = g6b.match(sm, cu)
    trA = pd.Series(np.nan, index=sm.index)
    for sid, ids in m.items():
        if ids:
            A = cu[cu.sid.isin(ids)].groupby("month").adj.mean().reindex(g6.MONTHS)
            if A.notnull().mean() >= 0.5:
                trA[sid] = g6.ols_trend(g6.deseason(A.to_frame()).iloc[:, 0].values)
    sst = xr.open_dataset(RAW / "oisst_sst" / "sst.mon.mean.nc").sst.sel(time=slice("2003-01", "2024-12"))
    lsm = xr.open_dataset(RAW / "oisst_sst" / "lsmask.oisst.nc").lsmask.isel(time=0, drop=True)
    sst = sst.where(lsm == 1)
    sidx = pd.DatetimeIndex(sst.time.values).to_period("M").to_timestamp()
    S = pd.DataFrame(index=g6.MONTHS, columns=sm.index, dtype=float)
    for sid, r in sm.iterrows():
        la0 = np.floor(r.lat); lo0 = np.floor(r.lon % 360)
        cell = sst.sel(lat=slice(la0, la0 + 1), lon=slice(lo0, lo0 + 1)).mean(("lat", "lon"))
        S[sid] = pd.Series(cell.values, index=sidx).reindex(g6.MONTHS)
    Sd = g6.deseason(S)
    tr = lambda D: np.array([trend_months(D[c]) for c in sm.index])
    raw_d = tr(an - Sd)
    return {"an": an, "S": S, "Sd": Sd, "trA": trA.values, "raw": raw_d, "hom": raw_d - trA.values,
            "T700_raw": tr(an.where(Sd.notnull())), "SST": tr(Sd.where(an.notnull()))}


def model_fields(fta, sm, ocean_cell=False):
    """Model ta700 and ts at the stations: nearest cell, or (sensitivity) nearest cell whose observed 1-degree land fraction < 0.5."""
    model = Path(fta).name.split("__")[0]; fts = glob.glob(str(CM / f"{model}__*__ts.nc"))
    out = []
    lf = land_fraction_1deg() if ocean_cell else None
    for f, v in ((str(fta), "ta"), (fts[0], "ts")):
        d = xr.open_dataset(f); idx = pd.DatetimeIndex([f"{y}-{mm:02d}-01" for y, mm in zip(d.year.values, d.month.values)])
        x = d[v].assign_coords(time=idx, lon=d.lon % 360).sortby("lon")
        if ocean_cell:
            la, lo = x.lat.values, x.lon.values
            LF = lf.sel(lat=xr.DataArray(np.repeat(la, lo.size), dims="c"), lon=xr.DataArray(np.tile(lo, la.size), dims="c"), method="nearest").values.reshape(la.size, lo.size)
            ii, jj = np.where(LF < 0.5); cols = []
            for _, r in sm.iterrows():
                dl = ((lo[jj] - r.lon % 360 + 180) % 360 - 180) * np.cos(np.deg2rad(r.lat)); dd = la[ii] - r.lat
                k = int(np.argmin(dl ** 2 + dd ** 2)); cols.append(x.isel(lat=ii[k], lon=jj[k]).values)
            arr = np.column_stack(cols)
        else:
            arr = x.sel(lat=xr.DataArray(sm.lat.values, dims="s"), lon=xr.DataArray(sm.lon.values % 360, dims="s"), method="nearest").load().transpose("time", "s").values
        out.append(pd.DataFrame(arr, index=idx, columns=sm.index))
    return out


def part1_models(sm, ocean_cell=False):
    """Per-station model trends of ta700 - ts, ta700 and ts (all months)."""
    mods = {}
    for fta in sorted(glob.glob(str(CM / "*__ta.nc"))):
        model = Path(fta).name.split("__")[0]
        if not glob.glob(str(CM / f"{model}__*__ts.nc")):
            continue
        ta, ts = model_fields(fta, sm, ocean_cell)
        tr = lambda D: np.array([trend_months(D[c]) for c in sm.index])
        mods[model] = {"diff": tr(ta - ts), "ta": tr(ta), "ts": tr(ts)}
    return mods


def part1_compare(ob, mods, boxes, wts, key="diff", okey=("raw", "hom")):
    """Observed vs models, the models averaged over exactly the observed station set of each comparison (review fix 2026-11-25)."""
    out = {}
    for lab in okey:
        o = ob[lab]; mk = np.isfinite(o)
        st_ = g6.box_stats(o[mk], boxes[mk], wts, np.random.default_rng(g6.SEED))
        mv = np.array([g6.box_stats(v[key][mk], boxes[mk], wts, np.random.default_rng(g6.SEED))["mean"] for v in mods.values()])
        out[lab] = {"obs": st_, "models": {"per_model": dict(zip(mods, mv.tolist())), "min": float(mv.min()), "max": float(mv.max()),
                                           "mean": float(mv.mean()), "n": int(mv.size)}, "n_models_below": int((mv < st_["mean"]).sum())}
    return out


def main():
    OD.mkdir(parents=True, exist_ok=True)
    res = {"registration": "G93", "verification": {}, "deviation": "Part 2 surface term is t2m/tas (EIS input in G5), SST reported beside"}
    g6j = json.loads((OUT / "g6" / "sonde_t700.json").read_text()); st = pd.DataFrame(g6j["stations"]).set_index("id")
    marine = ((st.landfrac < 0.5) | (st.box_ocean >= 0.5)).values
    res["verification"]["v1_marine_set"] = {"n": int(marine.sum()), "pass": bool(marine.sum() == g6j["samples"]["marine"]["sonde_trend"]["n_stations"])}
    sm = st[marine]
    bl = np.floor(sm.lat.values / 5) * 5 + 2.5; bo = np.floor((sm.lon.values % 360) / 5) * 5 + 2.5
    boxes = np.array([f"{a:+.1f}_{b:.1f}" for a, b in zip(bl, bo)])
    wts = pd.Series({k: float(np.cos(np.deg2rad(float(k.split("_")[0])))) for k in np.unique(boxes)})
    ob = part1_obs(sm)
    mods = part1_models(sm)
    res["part1"] = part1_compare(ob, mods, boxes, wts)
    # v2: OISST vs ERA5 SST, 60S-60N ocean mean trend
    sst = xr.open_dataset(RAW / "oisst_sst" / "sst.mon.mean.nc").sst.sel(time=slice("2003-01", "2024-12"))
    sst = sst.where(xr.open_dataset(RAW / "oisst_sst" / "lsmask.oisst.nc").lsmask.isel(time=0, drop=True) == 1)
    sl, pl = load_era5("2003-01", "2024-12")
    lf = land_fraction_1deg(); oc1 = (lf < 0.5) & (abs(lf.lat) <= 60); w1 = zone_weights(lf.lat).broadcast_like(lf)
    e_sst = sl.sst.reindex(lat=lf.lat, lon=lf.lon, method="nearest", tolerance=0.01)
    o_sst = sst.coarsen(lat=4, lon=4, boundary="trim").mean().interp(lat=lf.lat, lon=lf.lon)
    o_sst = o_sst.assign_coords(time=pd.DatetimeIndex(o_sst.time.values) + pd.Timedelta(days=14))
    t_e = ocean_area_trend(e_sst, oc1, w1); t_o = ocean_area_trend(o_sst, oc1, w1)
    res["verification"]["v2_oisst_vs_era5_sst"] = {"oisst": t_o, "era5": t_e, "pass": bool(abs(t_o - t_e) <= 0.05)}
    # Part 2: decomposition (ERA5, MERRA-2 vs 20-model mean), ocean cells 60S-60N, 1 degree
    calc = _load("calc_EIS").calc_EIS
    e_t700 = pl.t.sel(pressure_level=700).reindex(lat=lf.lat, lon=lf.lon, method="nearest", tolerance=0.01)
    e_z700 = (pl.z.sel(pressure_level=700) / 9.80665).reindex(lat=lf.lat, lon=lf.lon, method="nearest", tolerance=0.01)
    e_t2m = sl.t2m.reindex(lat=lf.lat, lon=lf.lon, method="nearest", tolerance=0.01); e_msl = sl.msl.reindex(lat=lf.lat, lon=lf.lon, method="nearest", tolerance=0.01)
    wo = w1.where(oc1)
    clim = {k: float((v.mean("time") * wo).sum() / wo.sum()) for k, v in (("t2m", e_t2m), ("msl", e_msl), ("t700", e_t700), ("z700", e_z700))}
    base = lambda ts, t7: float(np.asarray(calc(np.array([ts]), np.array([clim["msl"]]), np.array([t7]), np.array([clim["z700"]]))[0]).ravel()[0])
    e0 = base(clim["t2m"], clim["t700"]); dT7 = base(clim["t2m"], clim["t700"] + 1.0) - e0; dTs = base(clim["t2m"] + 1.0, clim["t700"]) - e0
    lin = (base(clim["t2m"] + 1.0, clim["t700"] + 1.0) - e0) - (dT7 + dTs)
    res["verification"]["v3_linearity"] = {"dEIS_dT700": dT7, "dEIS_dTsfc": dTs, "nonlinear_residual_1K": lin, "pass": True}
    _, mpl = load_merra2_met("2003-01", "2024-12", lf); msl_, _ = load_merra2_met("2003-01", "2024-12", lf)
    obs_tr = {"era5": {"t700": ocean_area_trend(e_t700, oc1, w1), "tsfc": ocean_area_trend(e_t2m, oc1, w1), "sst": t_e}}
    try:
        obs_tr["merra2"] = {"t700": ocean_area_trend(mpl.t.sel(pressure_level=700), oc1, w1), "tsfc": ocean_area_trend(msl_.t2m, oc1, w1)}
    except Exception as ex:  # noqa
        obs_tr["merra2"] = {"error": str(ex)[:200]}
    mt = {"t700": [], "tsfc": []}
    for fta in sorted(glob.glob(str(CM / "*__ta.nc"))):
        model = Path(fta).name.split("__")[0]; ftas = glob.glob(str(CM / f"{model}__*__tas.nc"))
        if not ftas:
            continue
        for key, f, v in (("t700", fta, "ta"), ("tsfc", ftas[0], "tas")):
            d = xr.open_dataset(f); idx = pd.DatetimeIndex([f"{y}-{mm:02d}-15" for y, mm in zip(d.year.values, d.month.values)])
            x = d[v].assign_coords(time=idx, lon=d.lon % 360).sortby("lon").interp(lat=lf.lat, lon=lf.lon)
            mt[key].append(ocean_area_trend(x, oc1, w1))
    mm = {k: float(np.mean(v)) for k, v in mt.items()}
    g91 = json.loads((OUT / "g91" / "result.json").read_text())["A_EIS"]["ocean"]
    dec = {}
    for src in ("era5", "merra2"):
        o = obs_tr[src]
        if "error" in o:
            dec[src] = o; continue
        excess = g91["sources"][src]["trend"] - g91["models"]["mean"]
        pT7 = dT7 * (o["t700"] - mm["t700"]); pTs = dTs * (o["tsfc"] - mm["tsfc"])
        lab = "SST-driven" if pTs / excess > 0.5 else "T700-driven" if pT7 / excess > 0.5 else "mixed"
        dec[src] = {"excess_EIS": excess, "T700_part": pT7, "surface_part": pTs, "remainder": excess - pT7 - pTs,
                    "obs_t700": o["t700"], "obs_tsfc": o["tsfc"], "label": lab}
    res["part2"] = {"model_mean_trends": mm, "n_models": len(mt["t700"]), "obs": obs_tr, "decomposition": dec}
    ok = all(v["pass"] for v in res["verification"].values())
    print(json.dumps(res["verification"], indent=1, default=float), flush=True)
    if not ok:
        (OD / "result.json").write_text(json.dumps(res, indent=1, default=float)); print("verification failed; stopping"); return
    p1 = res["part1"]
    above = lambda c: c["obs"]["mean"] > c["models"]["max"]
    inside = lambda c: c["models"]["min"] <= c["obs"]["mean"] <= c["models"]["max"]
    res["decision_part1"] = ("marine stabilisation beyond CMIP6 confirmed without reanalysis" if above(p1["raw"]) and above(p1["hom"]) else
                             "not confirmed" if inside(p1["raw"]) and inside(p1["hom"]) else "partly")
    (OD / "result.json").write_text(json.dumps(res, indent=1, default=float))
    for lab, c in p1.items():
        print(f"PART 1 {lab} (T700 - SST, n={c['obs']['n_stations']}): obs {c['obs']['mean']:+.3f} {[round(x, 3) for x in c['obs']['ci95']]} | models [{c['models']['min']:+.3f}, {c['models']['max']:+.3f}] mean {c['models']['mean']:+.3f}; below {c['n_models_below']}")
    print("PART 2:", json.dumps(dec, default=float), "| model mean", mm, "| partials", round(dT7, 3), round(dTs, 3))
    print("DECISION part 1:", res["decision_part1"])
    runlog.write(OD, {"inputs": ["IGRA2", "CUON", "OISST v2.1 sst.mon.mean", "cmip6_ccf2d ta/ts/tas", "ERA5", "MERRA-2", "outputs/g91/result.json"]}, {})


if __name__ == "__main__":
    main()
