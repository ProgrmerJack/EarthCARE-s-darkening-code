"""G62 (docs/analysis_plan.md, pre-registered 2026-11-18T12:09:30Z): does the part of the low-cloud SW anomaly that climatological-
kernel targets leave out respond to cloud-controlling factors, and how much does it change an observational low-cloud feedback?

Stages (.venv/bin/python scripts/cloud_attribution/g62_class_feedback.py build | run [--workers N]):
  build  pass over data/extract/fbct42_ta_4a: 2003-2014 calendar-month climatologies (K-bar where f > 0, U, clear-sky flux), then per
         month the 1-degree maps of R (= G59 R_low,unobsc, identical code), T (monthly kernel) and T* (kernel with the clear-sky
         climatology) -> outputs/g62/maps.nc (gitignored); check c4 (R equals G59's maps) and c3 (V = T - R exact).
  posthoc (not registered; after the review of 2026-11-18): λ without sea-ice boxes (g24.ice_ever5), the models' 700 hPa warming per
         K of GMST from the fetch cache, and the single-column water-vapour estimate -> outputs/g62/posthoc.json.
  run    needs outputs/g62/dccf/*.nc (scripts/acquisition/fetch_cmip6_dccf.py): per-box OLS sensitivities to the seven CCFs (G59 Part B
         arrangement), year-block bootstrap from per-year sufficient statistics, multi-model-mean dCCF/dT, feedbacks, decision.
CHOICES: R, T, T* use the same 2003-2014 U-bar and K-bar; where sw_k is missing T and T* use K-bar (0 if K-bar is missing);
the bootstrap resamples whole years of the detrended series (the detrending itself is not redone per resample).
"""
import json, os, sys, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g59_zelinka_target as g59  # noqa: E402
from darkening.config import OUT  # noqa: E402
from darkening import runlog  # noqa: E402

OD = OUT / "g62"
MONTHS = g59.MONTHS
SEED, NBOOT = 20261120, 500
MET = ["SST", "EIS", "SSTadv", "RH700", "omega700", "WS"]
OBSNAME = {"SST": "SST_era5", "EIS": "EIS_era5", "SSTadv": "SSTadv_era5", "RH700": "RH700_era5", "omega700": "omega700_era5", "WS": "WS_era5"}
TARGETS = ["R", "T", "Tstar", "V", "Vstar"]
ZEL_RANGE = (-0.02, 0.44)


# ---------------------------------------------------------------------------------------------- build
def p1(t):
    f, sw, clr, _, _ = g59.read_month(t)
    k = clr[None, None] - sw
    pos = np.isfinite(k) & (f > 0)
    U = f[:, g59.UP].sum((0, 1))
    return t.month, t.year, np.where(pos, k, 0.0), pos, U, clr


_C = {}


def _init(path):
    z = np.load(path); _C.update({k: z[k] for k in z.files})


def p2(t):
    m = t.month - 1
    f, sw, clr, al, _ = g59.read_month(t)
    k = clr[None, None] - sw
    U = f[:, g59.UP].sum((0, 1)); oneU = 1.0 - U
    with np.errstate(invalid="ignore", divide="ignore"):
        Ln = f[:, g59.LOW] / oneU[None, None]
    kb = _C["kb"][m]; kbz = np.where(np.isnan(kb), 0.0, kb)
    ub = _C["ub"][m]; cb = _C["cb"][m]
    def S(kk):
        with np.errstate(invalid="ignore"):
            tl = kk[:, g59.LOW] * Ln
            return np.where(np.isnan(tl).all((0, 1)), np.nan, (1 - ub) * np.nansum(tl, (0, 1)))
    R = S(kbz)                                                     # identical expression to g59.pass2 R_lu
    kact = np.where(np.isnan(k), kbz, k)
    kst = np.where(np.isnan(sw), kbz, cb[None, None] - sw)
    T, Ts = S(kact), S(kst)
    bad = ~np.isfinite(clr - al) | ~np.isfinite(U)
    return {n: np.where(bad, np.nan, v).astype(np.float32) for n, v in (("R", R), ("T", T), ("Tstar", Ts))}


def build(workers):
    import tempfile
    OD.mkdir(parents=True, exist_ok=True)
    sh = (12, 6, 7, 120, 360)
    kb_s, kb_n = np.zeros(sh), np.zeros(sh); ub_s, ub_n, cb_s, cb_n = (np.zeros((12, 120, 360)) for _ in range(4))
    with ProcessPoolExecutor(workers) as ex:
        for mo, yr, kpos, pos, U, clr in ex.map(p1, MONTHS, chunksize=2):
            if not (g59.BASE[0] <= yr <= g59.BASE[1]):
                continue
            i = mo - 1
            kb_s[i] += kpos; kb_n[i] += pos
            ok = np.isfinite(U); ub_s[i] += np.where(ok, U, 0); ub_n[i] += ok
            okc = np.isfinite(clr); cb_s[i] += np.where(okc, clr, 0); cb_n[i] += okc
    with np.errstate(invalid="ignore"):
        clim = {"kb": kb_s / np.where(kb_n > 0, kb_n, np.nan), "ub": ub_s / np.where(ub_n > 0, ub_n, np.nan), "cb": cb_s / np.where(cb_n > 0, cb_n, np.nan)}
    del kb_s, kb_n
    maps = {}
    with tempfile.TemporaryDirectory(dir=OD) as td:
        cp = Path(td) / "clim.npz"; np.savez(cp, **clim); del clim
        with ProcessPoolExecutor(min(workers, 4), initializer=_init, initargs=(str(cp),)) as ex:
            for out in ex.map(p2, MONTHS, chunksize=2):
                for k, v in out.items():
                    maps.setdefault(k, []).append(v)
    ds = xr.Dataset({k: (("time", "lat", "lon"), np.stack(v)) for k, v in maps.items()}, coords={"time": MONTHS, "lat": g59.LAT1, "lon": g59.LON1})
    g = xr.open_dataset(OUT / "g59" / "maps.nc")
    a, b = ds.R.values, g.R_low_unobsc.values
    same_nan = bool(np.array_equal(np.isnan(a), np.isnan(b)))
    c4 = float(np.nanmax(np.abs(a.astype(np.float64) - b.astype(np.float64))))
    ds.attrs.update({"c4_R_vs_g59_max_abs": c4, "c4_same_nan": int(same_nan)})
    ds.to_netcdf(OD / "maps.nc")
    chk = {"c4_R_equals_g59": {"max_abs": c4, "same_nan": same_nan, "pass": bool(c4 <= 1e-6 and same_nan)}}
    (OD / "build.json").write_text(json.dumps(chk, indent=1)); print(chk, flush=True)
    runlog.write(OD / "build_log", {"inputs": ["data/extract/fbct42_ta_4a", "outputs/g59/maps.nc"]}, {"stage": "build"})


# ---------------------------------------------------------------------------------------------- run
def obs_inputs():
    ds = xr.open_dataset(OD / "maps.nc"); oc = g59.ocean1()
    sel = ds.time <= np.datetime64(f"{g59.A_END}-01")
    times = pd.DatetimeIndex(ds.time.sel(time=sel).values)
    Y = {}
    for n in ("R", "T", "Tstar"):
        x1 = ds[n].sel(time=sel).values.astype(np.float64)
        Y[n] = g59.to5(np.where(oc[None], g59.anom_field(x1, times), np.nan))
    Y["V"] = Y["T"] - Y["R"]; Y["Vstar"] = Y["Tstar"] - Y["R"]
    c = xr.open_dataset(OUT / "g5" / "ccf5.nc")
    ct = pd.DatetimeIndex(c.time.values); idx = [ct.get_loc(pd.Timestamp(t.year, t.month, 1)) for t in times]
    names = [OBSNAME[k] for k in MET] + ["aer_cams_aod"]
    Xr = np.stack([c[v].transpose("time", "lat", "lon").values.astype(np.float64)[idx] for v in names])
    Xa = np.stack([g59.anom_field(x, times) for x in Xr])
    base = (times.year >= g59.BASE[0]) & (times.year <= g59.BASE[1])
    sd = np.nanstd(Xa[:, base], 1)
    Xd = np.stack([g59.detrend(x / s[None]) for x, s in zip(Xa, sd)])
    return times, Y, Xd, sd


def suff_stats(y, X, years):
    """Per year and box: A = Z'Z, b = Z'y with Z = [1, X] over months where y and all X are finite; n months."""
    yrs = np.unique(years); k = X.shape[0] + 1; nl, nm = y.shape[1:]
    A = np.zeros((yrs.size, nl, nm, k, k)); b = np.zeros((yrs.size, nl, nm, k)); n = np.zeros((yrs.size, nl, nm))
    for iy, Yr in enumerate(yrs):
        sm = years == Yr
        yy = y[sm]; XX = X[:, sm]
        ok = np.isfinite(yy) & np.isfinite(XX).all(0)
        Z = np.concatenate([np.ones((1,) + yy.shape), XX], 0)            # (k, t, nl, nm)
        Z = np.where(ok[None], Z, 0.0); yz = np.where(ok, yy, 0.0)
        A[iy] = np.einsum("itab,jtab->abij", Z, Z); b[iy] = np.einsum("itab,tab->abi", Z, yz); n[iy] = ok.sum(0)
    return yrs, A, b, n


def solve(A, b, valid):
    out = np.full(b.shape[:-1] + (b.shape[-1] - 1,), np.nan)
    Av, bv = A[valid], b[valid]
    try:
        sol = np.linalg.solve(Av, bv[..., None])[..., 0]
    except np.linalg.LinAlgError:
        sol = np.stack([np.linalg.lstsq(a, c, rcond=None)[0] for a, c in zip(Av, bv)])
    out[valid] = sol[:, 1:]
    return out


def lam(coef, dX, sd, mask, w):
    """Cos-weighted mean over mask of sum_i coef_i / sd_i * dX_i (six meteorological CCFs)."""
    s = np.nansum(coef[..., :6] / np.moveaxis(sd[:6], 0, -1) * np.moveaxis(dX, 0, -1), -1)
    s = np.where(np.isfinite(coef[..., :6]).all(-1) & np.isfinite(dX).all(0), s, np.nan)
    ok = mask & np.isfinite(s)
    return float((s * w)[ok].sum() / w[ok].sum())


def run():
    bj = json.loads((OD / "build.json").read_text())
    if not bj["c4_R_equals_g59"]["pass"]:
        raise SystemExit("G62 run refused: c4 failed")
    man = json.loads((OD / "dccf" / "MANIFEST.json").read_text())
    models = sorted(m for m, r in man.items() if r.get("status") == "ok" and (OD / "dccf" / f"{m}.nc").exists())
    times, Y, Xd, sd = obs_inputs()
    years = times.year.values
    lat5 = g59.LAT5; w = np.cos(np.radians(lat5))[:, None] * np.ones((1, 72))
    lf = g59.land_fraction_1deg().sel(lat=slice(-60, 60)).coarsen(lat=5, lon=5, boundary="trim").mean().values
    ocean5 = lf < 0.5
    dX, dg = {}, {}
    for m in models:
        d = xr.open_dataset(OD / "dccf" / f"{m}.nc")
        assert np.allclose(d.lat.values, lat5) and np.allclose(d.lon.values, g59.LON5)
        dg[m] = float(d.attrs["dgmst"])
        dX[m] = np.stack([(d[f"{k}_abrupt"] - d[f"{k}_pi"]).values / dg[m] for k in MET])
    mmm = np.nanmean(np.stack(list(dX.values())), 0)
    res = {"models": models, "dgmst": dg, "c2_dgmst_3_to_9K": bool(all(3 <= v <= 9 for v in dg.values())), "targets": {}}
    # c3: the split is exact by construction; checked numerically
    res["c3_split_exact_max_abs"] = float(np.nanmax(np.abs(Y["V"] - (Y["T"] - Y["R"]))))
    rng = np.random.default_rng(SEED)
    yrs_all = np.unique(years)
    boot_idx = [rng.integers(0, yrs_all.size, yrs_all.size) for _ in range(NBOOT)]
    regions = {"60S-60N": ((-60, 60), (0, 360)), "40-60S": ((-60, -40), (0, 360)), "40-60N": ((40, 60), (0, 360)), "20S-20N": ((-20, 20), (0, 360))}
    for name in TARGETS:
        y = g59.detrend(Y[name])
        yrs, A, b, n = suff_stats(y, Xd, years)
        ntot = n.sum(0); valid = ntot >= 0.75 * len(times)
        coef = solve(A.sum(0), b.sum(0), valid)
        early = yrs <= 2015
        coef_e = solve(A[early].sum(0), b[early].sum(0), valid & (n[early].sum(0) >= 0.75 * early.sum() * 12))
        boots = []
        for bi in boot_idx:
            cnt = np.bincount(bi, minlength=yrs.size).astype(float)
            Ab = np.einsum("y,yabij->abij", cnt, A); bb = np.einsum("y,yabi->abi", cnt, b)
            boots.append(solve(Ab + 1e-12 * np.eye(A.shape[-1]), bb, valid))
        R = {}
        for rn, (la, lo) in regions.items():
            mask = g59.reg_mask5(la, lo) & ocean5
            l0 = lam(coef, mmm, sd, mask, w)
            lb = np.array([lam(c, mmm, sd, mask, w) for c in boots])
            lg = np.array([lam(coef, dX[m], sd, mask, w) for m in models])
            le = lam(coef_e, mmm, sd, mask, w)
            hw = 1.96 * np.sqrt(np.nanvar(lb, ddof=1) + np.nanvar(lg, ddof=1))
            frac_globe = float(w[mask & np.isfinite(coef[..., 0])].sum() / (np.cos(np.radians(np.arange(-87.5, 90, 5.0)))[:, None] * np.ones((1, 72))).sum())
            R[rn] = {"lambda": l0, "ci95": float(hw), "sd_bootstrap": float(np.nanstd(lb, ddof=1)), "sd_gcm": float(np.nanstd(lg, ddof=1)),
                     "lambda_by_model": dict(zip(models, lg.tolist())), "lambda_fit_2003_2015": le, "globe_share": frac_globe,
                     "lambda_global_scaled": l0 * frac_globe, "n_boxes": int((mask & np.isfinite(coef[..., 0])).sum())}
        res["targets"][name] = {"regions": R, "coef_area_mean_per_sigma_60S60N": {k: float(np.nanmean(np.where(g59.reg_mask5((-60, 60), (0, 360)) & ocean5, coef[..., i], np.nan)))
                                                                                    for i, k in enumerate(MET + ["SAOD"])}}
    v = res["targets"]["Vstar"]["regions"]["60S-60N"]; lv, hv = v["lambda"], v["ci95"]
    if hv > 0.10:
        dec = "cannot decide at 0.05"
    elif lv > 0 and lv - hv > 0 and lv >= 0.05:
        dec = "the omitted per-class response adds to the low-cloud feedback"
    elif lv < 0 and lv + hv < 0 and abs(lv) >= 0.05:
        dec = "it reduces it"
    elif lv - hv >= -0.05 and lv + hv <= 0.05:
        dec = "negligible"
    else:
        dec = "undetermined"
    lr = res["targets"]["R"]["regions"]["60S-60N"]["lambda"]
    res["decision"] = dec
    res["c1_lambda_R_within_zelinka_90pct"] = bool(ZEL_RANGE[0] <= lr <= ZEL_RANGE[1])
    (OD / "result.json").write_text(json.dumps(res, indent=1, default=float))
    for name in TARGETS:
        r = res["targets"][name]["regions"]
        print(f"{name:6s} " + "  ".join(f"{rn} {r[rn]['lambda']:+.3f}±{r[rn]['ci95']:.3f} (2003-15 {r[rn]['lambda_fit_2003_2015']:+.3f})" for rn in r), flush=True)
    print("decision:", dec, "| c1", res["c1_lambda_R_within_zelinka_90pct"], "| c2", res["c2_dgmst_3_to_9K"], "| c3", res["c3_split_exact_max_abs"], "| models", len(models))
    runlog.write(OD, {"inputs": ["outputs/g62/maps.nc", "outputs/g5/ccf5.nc", "outputs/g62/dccf"]}, {"stage": "run", "seed": SEED, "nboot": NBOOT})


def posthoc():
    import glob
    import g24_property_budget as g24
    man = json.loads((OD / "dccf" / "MANIFEST.json").read_text())
    models = sorted(m for m, r in man.items() if r.get("status") == "ok")
    times, Y, Xd, sd = obs_inputs(); years = times.year.values
    lat5 = g59.LAT5; w = np.cos(np.radians(lat5))[:, None] * np.ones((1, 72))
    lf = g59.land_fraction_1deg().sel(lat=slice(-60, 60)).coarsen(lat=5, lon=5, boundary="trim").mean().values
    ocean5 = lf < 0.5; ice = g24.ice_ever5()
    dX = {}
    for m in models:
        d = xr.open_dataset(OD / "dccf" / f"{m}.nc"); dX[m] = np.stack([(d[f"{k}_abrupt"] - d[f"{k}_pi"]).values / float(d.attrs["dgmst"]) for k in MET])
    mmm = np.nanmean(np.stack(list(dX.values())), 0)
    out = {"ice_mask": "g24.ice_ever5 (OISST ice > 15 % in any month Jul 2003 - Jun 2024)", "n_ice_boxes_ocean": int((ice & ocean5).sum()), "lambda": {}}
    regions = {"60S-60N": ((-60, 60), (0, 360)), "40-60S": ((-60, -40), (0, 360)), "40-60N": ((40, 60), (0, 360))}
    for name in TARGETS:
        y = g59.detrend(Y[name]); yrs, A, b, n = suff_stats(y, Xd, years)
        coef = solve(A.sum(0), b.sum(0), n.sum(0) >= 0.75 * len(times))
        out["lambda"][name] = {rn: {"all_boxes": lam(coef, mmm, sd, g59.reg_mask5(la, lo) & ocean5, w),
                                    "ice_free": lam(coef, mmm, sd, g59.reg_mask5(la, lo) & ocean5 & ~ice, w)} for rn, (la, lo) in regions.items()}
    # 700 hPa and SST warming per K of GMST (60S-60N, cos-weighted, all longitudes) from the fetch cache
    cache = g59.ROOT / "data" / "extract" / "cmip6_dccf_cache"; t7, ts_ = {}, {}
    for m in models:
        d = xr.open_dataset(OD / "dccf" / f"{m}.nc"); dg = float(d.attrs["dgmst"]); ma, mp = d.attrs["member_abrupt"], d.attrs["member_piControl"]
        def emean(var, mem, exp):
            f = sorted(glob.glob(str(cache / f"{m}__{mem}__{exp}__{var}__*.npz")))[0]; z = np.load(f)
            la = z["lat"]; sel = np.abs(la) <= 60; x = np.nanmean(z["data"][:, sel], 0); ww = np.cos(np.radians(la[sel]))[:, None] * np.ones_like(x)
            ok = np.isfinite(x); return float((x * ww)[ok].sum() / ww[ok].sum())
        t7[m] = (emean("ta", ma, "abrupt-4xCO2") - emean("ta", mp, "piControl")) / dg
        ts_[m] = (emean("ts", ma, "abrupt-4xCO2") - emean("ts", mp, "piControl")) / dg
    out["dT700_dGMST"] = {"mmm": float(np.mean(list(t7.values()))), "range": [min(t7.values()), max(t7.values())]}
    out["dTs_dGMST_60S60N_all"] = {"mmm": float(np.mean(list(ts_.values()))), "range": [min(ts_.values()), max(ts_.values())]}
    # single-column vapour estimate: P1-D dR (vapour above 850 hPa x 1.07, i.e. +1 K at fixed RH) x mean(low amount x insolation)
    rt = json.loads((OUT / "p1d" / "rt_sensitivities.json").read_text())["grid"]
    dR = {tau: float(np.mean([g["dR_dWV7pct_frac"] for g in rt if g["profile"] == "manabe" and g["tau"] == tau])) for tau in (2, 5, 10, 20)}
    oc = g59.ocean1(); w1 = np.where(oc, np.cos(np.radians(g59.LAT1))[:, None] * np.ones((1, 360)), 0)
    LS = []
    for tm in g59.MONTHS[g59.MONTHS.year <= 2014]:
        f, sw, clr, al, ins = g59.read_month(tm); low = f[:, g59.LOW].sum((0, 1)); ok = np.isfinite(low) & np.isfinite(ins)
        LS.append(float((low * ins * w1)[ok].sum() / w1[ok].sum()))
    ls = float(np.mean(LS))
    out["vapour_estimate"] = {"dR_frac_per_K_by_tau": dR, "mean_low_amount_x_insolation_W_m2": ls,
                              "W_m2_K_tau5_10_T700_scaling": [-dR[5] * ls * out["dT700_dGMST"]["range"][0], -dR[10] * ls * out["dT700_dGMST"]["range"][1]],
                              "W_m2_K_tau5_10_SST_scaling": [-dR[5] * ls * out["dTs_dGMST_60S60N_all"]["range"][0], -dR[10] * ls * out["dTs_dGMST_60S60N_all"]["range"][1]]}
    (OD / "posthoc.json").write_text(json.dumps(out, indent=1, default=float)); print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    st = sys.argv[1] if len(sys.argv) > 1 else ""
    wk = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 6
    if st == "build":
        build(wk)
    elif st == "run":
        run()
    elif st == "posthoc":
        posthoc()
    else:
        raise SystemExit("usage: g62_class_feedback.py build | run")
