"""G10: which clouds carry the 40-60 S darkening, and does storm-track activity explain it? (pre-registered in
docs/analysis_plan.md, 2026-11-05 01:52 UTC; text sha256 in outputs/logs/prereg_hashes.txt)

Stages:
  split -> outputs/g10/cloudtype_split.json   D10a: FBCT42 cloud-type split of the band's SW CRE trend
  fit   -> outputs/g10/total_cre_storm.json   T10: ridge CCF (G9 base) on the total-cloud SW CRE target, base vs + STORM
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import itertools, json, sys
from pathlib import Path

import numpy as np
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
from g5_ccf_ensemble import month_index, to5, AER_SRC, MET_SRC, OD as G5, T0, T1, TR0, TR1, TT0, TT1
from g9_sh_candidates import (band_series, trend_of, build, run_configs, summarise, EIS_OK, REGION, OD as G9)
from darkening.config import ROOT, OUT
from darkening.stats import zone_weights
from darkening import runlog

OD = OUT / "g10"
EX = ROOT / "data" / "extract"
CLASSES = {"low": [900.0, 740.0], "mid": [620.0, 500.0], "high": [375.0, 245.0, 95.0]}
BAND = (-60.0, -40.0)


def _open(name, lat=None):
    ds = xr.open_mfdataset(sorted((EX / name).glob("*.nc")), combine="by_coords")
    return ds.sel(lat=slice(*lat)) if lat else ds


def terms(ds):
    """Per-cell monthly class CRE (total and amount term) from FBCT42, W m-2 positive downward."""
    a = ds.amount / 100.0
    k = ds.clr_sw - ds.sw                                                   # per-type kernel (clear minus cloudy TOA SW)
    kclim = k.groupby("time.month").mean("time").sel(month=ds["time.month"]).drop_vars("month")
    k = xr.where(k.isnull() & (a > 0), kclim, k)                            # climatological fill where amount > 0 (as stage0c)
    cre = (a * k).fillna(0)
    cell = ds.all_sw.notnull()                    # both climatologies skip months where the cell is missing (review fix)
    aclim = a.fillna(0).where(cell).groupby("time.month").mean("time").sel(month=ds["time.month"]).drop_vars("month")
    crec = cre.where(cell).groupby("time.month").mean("time").sel(month=ds["time.month"]).drop_vars("month")
    per_amount = (crec / aclim).where(aclim > 0, 0)
    amt = (per_amount * a.fillna(0))
    out = {}
    for c, layers in CLASSES.items():
        sel = dict(press_layer=layers)
        out[f"{c}_cre"] = cre.sel(sel).sum(("od_bin", "press_layer"))
        out[f"{c}_amount"] = amt.sel(sel).sum(("od_bin", "press_layer"))
    out["sum_types"] = cre.sum(("od_bin", "press_layer"))
    out["total_clr_minus_all"] = ds.clr_sw - ds.all_sw
    ok = ds.all_sw.notnull()
    return {n: v.where(ok) for n, v in out.items()}


def merged(name_fun, lat=None):
    ta = _open("fbct42_ta_4a", lat).sel(time=slice("2003-01", "2022-04"))
    n20 = _open("fbct42_n20_1b", lat).sel(time=slice("2018-05", "2024-07"))
    a, b = name_fun(ta), name_fun(n20)
    ins = xr.concat([ta.insol, n20.insol.sel(time=slice("2022-05", "2024-07"))], "time")
    ov = slice("2018-05", "2022-04")
    out = {}
    for n in a:
        diff = b[n].sel(time=ov).groupby("time.month").mean("time") - a[n].sel(time=ov).groupby("time.month").mean("time")
        b_adj = (b[n].sel(time=slice("2022-05", "2024-07")).groupby("time.month") - diff).drop_vars("month")
        out[n] = xr.concat([a[n], b_adj], "time")
    return out, ins


def split():
    OD.mkdir(parents=True, exist_ok=True)
    f, ins = merged(terms, lat=BAND)
    res = {"band": BAND, "window": [TT0, TT1], "classes": CLASSES}
    for n, v in f.items():
        tr = trend_of(band_series(v.compute(), ins))
        res[n] = {"slope": tr["slope"], "ci95": tr["ci95"]}
        print(f"{n:22s} {tr['slope']:+.3f} +- {tr['ci95']:.3f}", flush=True)
    for c in CLASSES:
        res[f"{c}_brightness_residual"] = res[f"{c}_cre"]["slope"] - res[f"{c}_amount"]["slope"]
    tot = res["total_clr_minus_all"]["slope"]
    res["closure"] = {"sum_types_minus_total": res["sum_types"]["slope"] - tot,
                      "classes_sum": sum(res[f"{c}_cre"]["slope"] for c in CLASSES),
                      "fails_10pct": abs(res["sum_types"]["slope"] - tot) > 0.1 * abs(tot)}
    print(json.dumps(res["closure"], default=float), flush=True)
    (OD / "cloudtype_split.json").write_text(json.dumps(res, indent=1, default=float))
    runlog.write(OD / "split_log", {"inputs": ["data/extract/fbct42_ta_4a", "data/extract/fbct42_n20_1b"]})


def fit():
    OD.mkdir(parents=True, exist_ok=True)
    tgt_f, ins = merged(lambda d: {"cre": d.clr_sw - d.all_sw}, lat=(-60.0, 60.0))
    cre = tgt_f["cre"]
    cre_n = cre * ins.sel(time=slice(TT0, TT1)).mean("time") / ins.where(ins > 0)
    tgt = to5(month_index(cre_n.compute())).sel(time=slice(T0, T1)).rename("total_cre")
    ccf = xr.open_dataset(G5 / "ccf5.nc"); ex5 = xr.open_dataset(G9 / "extra5.nc")
    t5 = xr.open_dataset(G5 / "target5.nc").swcre_low
    tgt = tgt.reindex(lat=t5.lat, lon=t5.lon, method="nearest", tolerance=0.01)
    members = {f"{e}|{a}|{o}": [f"SST_{o}", f"EIS_{e}", f"RH700_{o}", f"omega700_{o}", f"SSTadv_{o}", f"WS_{o}", f"aer_{a}"]
               for e, a, o in itertools.product(EIS_OK, AER_SRC, MET_SRC)}
    keys = sorted(set(sum(members.values(), [])))
    fields = {k: ccf[k] for k in keys}
    fields["STORM_era5"] = ex5["STORM_era5"].reindex(lat=t5.lat, lon=t5.lon)
    blocks = {"base": lambda m: [], "T10_storm": lambda m: ["STORM_era5"]}
    lat = t5.lat.values
    rows = [i for i, la in enumerate(lat) if REGION[0] <= la <= REGION[1]]
    boxes = [(i, j) for i in rows for j in range(t5.lon.size)]
    w = zone_weights(t5.lat).values
    yv, Xd, Xt, sd, obs = build(fields, tgt, TR0, TR1, TT0, TT1)
    res = run_configs(list(blocks), yv, Xd, Xt, sd, members, blocks, {c: [] for c in blocks}, boxes)
    summ = {c: summarise(res[c], obs, w, members) for c in res}
    obs_reg = float(sum(w[i] * obs[i, j] for i, j in boxes if np.isfinite(obs[i, j])) / sum(w[i] for i, j in boxes if np.isfinite(obs[i, j])))
    base = np.array([summ["base"][m][0] for m in members]); st = np.array([summ["T10_storm"][m][0] for m in members])
    red = base - st; p10, p90 = np.percentile(red, [10, 90]); frac = float(np.mean(red / base))
    verdict = "explains" if frac >= 0.5 and p10 > 0 else ("partial" if frac >= 0.2 else "does not explain")
    cvd = float(np.mean([summ["T10_storm"][m][2] - summ["base"][m][2] for m in members]))
    out = {"observed_regional_trend": obs_reg, "base_residual_mean": float(base.mean()),
           "base_reconstructed_fraction": float(1 - base.mean() / obs_reg),
           "storm_residual_mean": float(st.mean()), "reduction_fraction_mean": frac, "reduction_abs_p10_p90": [float(p10), float(p90)],
           "storm_contribution_mean": float(np.mean([summ["T10_storm"][m][1] for m in members])),
           "cv_skill_base": float(np.mean([summ["base"][m][2] for m in members])), "cv_skill_change": cvd,
           "verdict": verdict, "flag_reduction_without_cv_gain": bool(frac >= 0.2 and cvd <= 0)}
    print(json.dumps(out, indent=1, default=float), flush=True)
    (OD / "total_cre_storm.json").write_text(json.dumps(out, indent=1, default=float))
    runlog.write(OD / "fit_log", {"inputs": ["data/extract/fbct42_ta_4a", "data/extract/fbct42_n20_1b", "outputs/g5/ccf5.nc", "outputs/g9/extra5.nc"]})


if __name__ == "__main__":
    {"split": split, "fit": fit}[sys.argv[1]]()
