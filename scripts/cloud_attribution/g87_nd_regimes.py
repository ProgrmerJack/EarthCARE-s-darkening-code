"""G87 (docs/analysis_plan.md, pre-registered 2026-11-24T15:21:52Z; sha256 in docs/prereg_hashes.txt): marine cloud droplet number (N_d)
trends in remote (low, unchanging sulfate) versus outflow (falling sulfate) ocean regimes, and NOAA-20 continuity of the Aqua record.

Stages (run in order; `run` refuses to start before `regimes` has written outputs/g87/regimes.json and passed its separability gate):
  .venv/bin/python scripts/cloud_attribution/g87_nd_regimes.py regimes   -> outputs/g87/regimes.json, regimes.nc   (CAMS / MERRA-2 only; no N_d read)
  .venv/bin/python scripts/cloud_attribution/g87_nd_regimes.py run       -> outputs/g87/result.json (+ run_log.json)
N_d series use P1-G's construction (p1g_nd_continuity.series: ln of the area-mean eq.-11 N_d, deseasonalised over the source's record).
"""
import json, sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import p1g_nd_continuity as p1g  # noqa: E402
import g35_independent_step as g35  # noqa: E402
from darkening.config import OUT, ROOT  # noqa: E402
from darkening.grids import land_fraction_1deg  # noqa: E402
from darkening.modis import droplet_number  # noqa: E402
from darkening.stats import zone_weights, area_mean, deseasonalize  # noqa: E402
from darkening import runlog  # noqa: E402

OD = OUT / "g87"
RT0, RT1 = "2003-07", "2022-06"                      # regime window and primary N_d window
THR, MINAREA, SEP = 5.0, 0.10, -10.0
INFL, NBOOT, BLOCK, SEED = 1.5, 2000, 24, 87
REG = ("remote", "intermediate", "outflow")


# ------------------------------------------------------------------------------------------------ statistics
def tr_floor(y):
    """OLS trend per decade (x100 for ln series: % dec-1 when y is ln), AR(1) n_eff with r1 floored at 0, 95 % half-width x INFL."""
    y = np.asarray(y, float); ok = np.isfinite(y); t = np.arange(y.size, dtype=float)[ok]; y = y[ok]; n = y.size
    X = np.column_stack([np.ones(n), t - t.mean()]); b, *_ = np.linalg.lstsq(X, y, rcond=None); r = y - X @ b
    r1 = max(0.0, float(np.corrcoef(r[:-1], r[1:])[0, 1])); ne = n * (1 - r1) / (1 + r1)
    se = np.sqrt((r @ r) / (ne - 2) / ((t - t.mean()) ** 2).sum())
    return {"slope": float(b[1] * 120), "ci95": float(INFL * stats.t.ppf(0.975, ne - 2) * se * 120), "r1": r1, "n": int(n)}


def tr_annual(y):
    """OLS on consecutive 12-month means from the window start (complete years only), t interval, per decade."""
    y = np.asarray(y, float); k = y.size // 12
    a = np.array([np.nanmean(y[12 * i:12 * i + 12]) if np.isfinite(y[12 * i:12 * i + 12]).all() else np.nan for i in range(k)])
    ok = np.isfinite(a); x = np.arange(k, dtype=float)[ok]
    s = stats.linregress(x, a[ok])
    return {"slope": float(s.slope * 10), "ci95": float(stats.t.ppf(0.975, ok.sum() - 2) * s.stderr * 10)}


def tr_mbb(y, rng):
    """Moving-block bootstrap of the OLS residuals (24-month blocks) around the fitted line; half-width = 1.96 sd of slopes."""
    y = np.asarray(y, float); ok = np.isfinite(y); t = np.arange(y.size, dtype=float)[ok]; y = y[ok]; n = y.size
    X = np.column_stack([np.ones(n), t - t.mean()]); b, *_ = np.linalg.lstsq(X, y, rcond=None); r = y - X @ b; fit = X @ b
    sl = np.empty(NBOOT); nb = int(np.ceil(n / BLOCK))
    for i in range(NBOOT):
        st = rng.integers(0, n - BLOCK + 1, nb); rr = np.concatenate([r[s:s + BLOCK] for s in st])[:n]
        sl[i] = np.linalg.lstsq(X, fit + rr, rcond=None)[0][1]
    return {"slope": float(b[1] * 120), "ci95": float(1.96 * sl.std(ddof=1) * 120)}


def pct(d):
    return {k: (100 * v if k in ("slope", "ci95") else v) for k, v in d.items()}


# ------------------------------------------------------------------------------------------------ masks and regimes
def ocean():
    lf = land_fraction_1deg()
    return (lf < 0.5) & (abs(lf.lat) <= 60)


def sulfate(kind):
    if kind == "cams":
        import g5_ccf_ensemble as g5
        x = g5.cams("sl", "suaod550")
        x = x.assign_coords(time=pd.DatetimeIndex(x.time.values).to_period("M").to_timestamp())
        x = x.resample(time="MS").mean()
        grid = land_fraction_1deg()
        return g5.regrid(x, grid)
    import g5_ccf_ensemble as g5
    files = sorted((ROOT / "data" / "extract" / "m2tmnxaer").glob("m2tmnxaer_*.nc"))
    x = xr.open_mfdataset(files, combine="by_coords")["SUEXTTAU"].sel(time=slice("2003-01", "2022-12")).load()
    x = x.assign_coords(time=pd.DatetimeIndex(x.time.values).to_period("M").to_timestamp())
    return g5.regrid(x, land_fraction_1deg())


def cell_stats(x, oc):
    """Per 1-degree ocean cell: window-mean SAOD and the OLS trend of deseasonalised ln SAOD (% dec-1)."""
    w = x.sel(time=slice(RT0, RT1))
    assert w.sizes["time"] == 228, w.sizes["time"]
    lg = np.log(w.where(w > 0))
    an = (lg.groupby("time.month") - lg.groupby("time.month").mean("time")).values          # (T, lat, lon)
    full = np.isfinite(an).all(0)
    assert full[oc.values].all(), "sulfate has gaps or non-positive values over ocean cells"
    tc = np.arange(an.shape[0], dtype=float); tc -= tc.mean()
    slope = np.where(full, np.einsum("t,tij->ij", tc, np.where(np.isfinite(an), an, 0.0)) / (tc ** 2).sum() * 120 * 100, np.nan)
    m = w.mean("time").values
    oc_ = oc.values & np.isfinite(m) & np.isfinite(slope)
    return m, slope, oc_


def wquant(v, w, q):
    o = np.argsort(v); cw = np.cumsum(w[o]) / w.sum()
    return float(v[o][np.searchsorted(cw, q)])


def classify(m, slope, oc_, wgt):
    v = oc_; mm, ss, ww = m[v], slope[v], wgt[v]
    low_m = wquant(mm, ww, 1 / 3); low_s = wquant(ss, ww, 1 / 3)
    lowest = v & (m <= low_m)
    remote = lowest & (np.abs(slope) <= THR)
    rule = f"|trend| <= {THR} % dec-1"
    if wgt[remote].sum() / wgt[v].sum() < MINAREA:
        half = wquant(np.abs(slope[lowest]), wgt[lowest], 0.5)
        remote = lowest & (np.abs(slope) <= half); rule = f"fallback: |trend| <= {half:.2f} (lower half within lowest third)"
    outflow = v & (slope <= low_s)
    remote = remote & ~outflow
    inter = v & ~remote & ~outflow
    return {"remote": remote, "intermediate": inter, "outflow": outflow}, {"mean_saod_tercile": low_m, "trend_tercile": low_s, "remote_rule": rule}


def regime_saod_trend(x, mask, wgt):
    w = x.sel(time=slice(RT0, RT1)); wm = xr.DataArray(np.where(mask, wgt, 0.0), dims=("lat", "lon"), coords={"lat": w.lat, "lon": w.lon})
    s = np.log(w.weighted(wm).mean(("lat", "lon")))
    s = (s.groupby("time.month") - s.groupby("time.month").mean("time")).values
    return pct(tr_floor(s))


def stage_regimes():
    OD.mkdir(parents=True, exist_ok=True)
    oc = ocean(); wgt = zone_weights(oc.lat).broadcast_like(oc).values * oc.values
    res = {"registration": "G87 stage regimes", "window": f"{RT0}..{RT1}"}
    sets = {}
    sul = {"cams": sulfate("cams"), "merra2": sulfate("merra2")}
    for kind in ("cams", "merra2"):
        m, sl, oc_ = cell_stats(sul[kind], oc)
        R, info = classify(m, sl, oc_, wgt)
        sets[kind] = R
        tot = wgt[oc_].sum()
        res[kind] = {"thresholds": info, "area_share": {k: float(wgt[v].sum() / tot) for k, v in R.items()},
                     "cells": {k: int(v.sum()) for k, v in R.items()},
                     "hemisphere_area_share": {h: {k: float(wgt[v & hm].sum() / wgt[oc_ & hm].sum()) for k, v in R.items()}
                                               for h, hm in (("NH", (oc.lat > 0).values[:, None] & np.ones((1, 360), bool)),
                                                             ("SH", (oc.lat < 0).values[:, None] & np.ones((1, 360), bool)))},
                     "saod_trend_pct": {f"{k}_{src}": regime_saod_trend(sul[src], v, wgt) for k, v in R.items() for src in ("cams", "merra2")}}
    c = res["cams"]["saod_trend_pct"]
    sep = c["outflow_cams"]["slope"] - c["remote_cams"]["slope"]
    res["separability"] = {"outflow_minus_remote_cams_pct": sep, "gate": SEP, "pass": bool(sep <= SEP)}
    ds = xr.Dataset({f"{kind}_{k}": (("lat", "lon"), v.astype(np.int8)) for kind, R in sets.items() for k, v in R.items()},
                    coords={"lat": oc.lat, "lon": oc.lon})
    ds.to_netcdf(OD / "regimes.nc")
    (OD / "regimes.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))
    runlog.write(OD / "regimes_log", {"inputs": ["data/raw/cams_eac4", "data/extract/m2tmnxaer"]}, {"stage": "regimes"})


# ------------------------------------------------------------------------------------------------ N_d
RETR = {"re37": p1g.RETR["re37"], "standard": p1g.RETR["standard"]}
_DS = {}


def ds_of(src):
    if src not in _DS:
        files = sorted((ROOT / "data" / "extract" / src).glob(f"{src}_*.nc"))
        ds = xr.open_mfdataset(files, combine="by_coords")
        _DS[src] = ds.assign_coords(time=ds.time.dt.floor("D") - (ds.time.dt.day - 1).astype("timedelta64[D]"))
    return _DS[src]


def regime_series(src, retr, mask):
    """ln area-mean N_d (deseasonalised over the record), plus ln area-mean tau and r_e on the same cells, and area-mean N_d."""
    ds = ds_of(src); tau, re = ds[RETR[retr][0]], ds[RETR[retr][1]]
    ok = np.isfinite(tau) & np.isfinite(re) & (tau > 0) & (re > 0)
    nd = droplet_number(tau.where(ok), re.where(ok))
    m = xr.DataArray(mask, dims=("lat", "lon"), coords={"lat": ds.lat, "lon": ds.lon})
    a_nd = area_mean(nd, m).compute()
    out = {"lnNd": deseasonalize(np.log(a_nd)).drop_vars("month", errors="ignore"),
           "lntau": deseasonalize(np.log(area_mean(tau.where(ok), m).compute())).drop_vars("month", errors="ignore"),
           "lnre": deseasonalize(np.log(area_mean(re.where(ok), m).compute())).drop_vars("month", errors="ignore"),
           "Nd": deseasonalize(a_nd).drop_vars("month", errors="ignore")}
    return out


def win(s, t0, t1):
    return s.sel(time=slice(t0, t1)).values


def stage_run():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    rj = OD / "regimes.json"
    if not rj.exists() or not json.loads(rj.read_text())["separability"]["pass"]:
        raise SystemExit("stage regimes not run or separability gate failed: not running")
    reg = xr.open_dataset(OD / "regimes.nc")
    oc = ocean(); wgt = zone_weights(oc.lat).broadcast_like(oc).values * oc.values
    sets = {kind: {k: reg[f"{kind}_{k}"].values.astype(bool) for k in REG} for kind in ("cams", "merra2")}
    allc = sets["cams"]["remote"] | sets["cams"]["intermediate"] | sets["cams"]["outflow"]
    res = {"registration": "G87 stage run", "verification": {}}
    # v1: P1-G construction reproduces stored values
    v1 = {}
    for src, retr, t0, t1, ref in (("myd08_m3", "standard", "2003-01", "2023-12", -6.91), ("cldprop_aqua", "standard", "2012-02", "2023-12", -9.44),
                                   ("cldprop_snpp", "standard", "2012-02", "2023-12", -9.27)):
        s = p1g.series(src, retr, oc)
        got = 100 * p1g.linear_trend(s.sel(time=slice(t0, t1)).values)["slope"]
        v1[f"{src}_{retr}"] = {"got": float(got), "ref": ref, "pass": bool(abs(got - ref) <= 0.05)}
    res["verification"]["v1_reproduce"] = {"values": v1, "pass": bool(all(v["pass"] for v in v1.values()))}
    disj = not ((sets["cams"]["remote"] & sets["cams"]["outflow"]).any() or (sets["cams"]["remote"] & sets["cams"]["intermediate"]).any()
                or (sets["cams"]["intermediate"] & sets["cams"]["outflow"]).any())
    res["verification"]["v2_partition"] = {"disjoint": disj, "covers_cells": int(allc.sum()), "pass": bool(disj)}
    prim = {k: regime_series("myd08_m3", "re37", sets["cams"][k]) for k in REG}
    y = win(prim["remote"]["lnNd"], RT0, RT1); yi = y - 0.05 * (np.arange(y.size) - (y.size - 1) / 2) / 120
    a, b = tr_floor(y), tr_floor(yi)
    res["verification"]["v3_injection"] = {"recovered_pct": 100 * (b["slope"] - a["slope"]), "pass": bool(abs(100 * (b["slope"] - a["slope"]) + 5) <= 100 * b["ci95"])}
    ok = all(v["pass"] for v in res["verification"].values())
    print(json.dumps(res["verification"], indent=1, default=float), flush=True)
    if "--verify-only" in sys.argv:
        print("verify-only: no trends reported"); return
    if not ok:
        (OD / "result.json").write_text(json.dumps(res, indent=1, default=float)); print("verification failed; stopping"); return

    rng = np.random.default_rng(SEED)
    def block(src, retr, kind, t0, t1, masks=None, boot=False):
        R = masks or sets[kind]
        S = {k: regime_series(src, retr, R[k]) for k in REG}
        out = {}
        for k in REG:
            y = win(S[k]["lnNd"], t0, t1)
            if np.isfinite(y).sum() < 36:
                out[k] = None; continue
            o = {"lnNd": pct(tr_floor(y)), "half_lntau": pct({"slope": 0.5 * tr_floor(win(S[k]["lntau"], t0, t1))["slope"], "ci95": np.nan}),
                 "m52_lnre": pct({"slope": -2.5 * tr_floor(win(S[k]["lnre"], t0, t1))["slope"], "ci95": np.nan}),
                 "Nd_abs_slope": tr_floor(win(S[k]["Nd"], t0, t1))["slope"]}
            o["split_remainder"] = o["lnNd"]["slope"] - o["half_lntau"]["slope"] - o["m52_lnre"]["slope"]
            if boot:
                o["annual"] = pct(tr_annual(y)); o["mbb"] = pct(tr_mbb(y, rng))
            out[k] = o
        if out["remote"] and out["outflow"]:
            d = win(S["outflow"]["lnNd"], t0, t1) - win(S["remote"]["lnNd"], t0, t1)
            out["D_outflow_minus_remote"] = pct(tr_floor(d))
            if boot:
                out["D_annual"] = pct(tr_annual(d)); out["D_mbb"] = pct(tr_mbb(d, rng))
            W = {k: float(wgt[R[k]].sum() / wgt[R["remote"] | R["intermediate"] | R["outflow"]].sum()) for k in REG}
            tot = sum(W[k] * out[k]["Nd_abs_slope"] for k in REG if out[k])
            out["share_of_decline"] = {k: W[k] * out[k]["Nd_abs_slope"] / tot for k in REG if out[k]}
            out["area_weight"] = W
        return out

    T = {}
    T["primary"] = block("myd08_m3", "re37", "cams", RT0, RT1, boot=True)
    T["std_2.1"] = block("myd08_m3", "standard", "cams", RT0, RT1, boot=True)
    T["re37_2003_2024"] = block("myd08_m3", "re37", "cams", "2003-01", "2024-12")
    T["re37_2003_2019"] = block("myd08_m3", "re37", "cams", "2003-01", "2019-12")
    T["merra2_regimes"] = block("myd08_m3", "re37", "merra2", RT0, RT1)
    T["terra_re37_2003_2019"] = block("mod08_m3", "re37", "cams", "2003-01", "2019-12")
    for src in ("cldprop_aqua", "cldprop_snpp"):
        for retr in ("re37", "standard"):
            T[f"{src}_{retr}_2012_2022"] = block(src, retr, "cams", "2012-03", "2022-06")
    lat2 = oc.lat.values[:, None] * np.ones((1, 360))
    for h, hm in (("NH", lat2 > 0), ("SH", lat2 < 0)):
        Rh = {k: sets["cams"][k] & hm for k in REG}
        sh = {k: float(wgt[Rh[k]].sum() / wgt[oc.values & hm].sum()) for k in REG}
        T[f"within_{h}"] = block("myd08_m3", "re37", "cams", RT0, RT1, masks=Rh) if min(sh["remote"], sh["outflow"]) >= 0.02 else \
            {"not_available": sh}
    import g4_stage1_power as g4
    sf = g4.ship_flux().reindex_like(oc, method="nearest", tolerance=0.01).values
    v = oc.values & np.isfinite(sf)
    top = sf >= wquant(sf[v], wgt[v], 0.9)
    T["no_shipping_top10"] = block("myd08_m3", "re37", "cams", RT0, RT1, masks={k: sets["cams"][k] & ~top for k in REG})
    res["trends"] = T
    P = T["primary"]; Rr, Oo, D = P["remote"]["lnNd"], P["outflow"]["lnNd"], P["D_outflow_minus_remote"]
    if Rr["slope"] + Rr["ci95"] < 0 and Oo["slope"] < 0 and Rr["slope"] / Oo["slope"] >= 0.5:
        dec = "not sulfate-led"
    elif Rr["slope"] - Rr["ci95"] <= 0 <= Rr["slope"] + Rr["ci95"] and D["slope"] + D["ci95"] < 0:
        dec = "sulfate-led"
    else:
        dec = "mixed"
    res["decision"] = dec
    # Part 2: NOAA-20 continuity
    p2 = {}
    for retr in ("re37", "standard"):
        S = {src: p1g.series(src, retr, oc) for src in ("cldprop_aqua", "cldprop_snpp", "cldprop_n20", "myd08_m3")}
        for a, b_, after in (("cldprop_aqua", "cldprop_n20", ("2023-01", "2023-12")), ("cldprop_snpp", "cldprop_n20", ("2023-01", "2023-12")),
                             ("myd08_m3", "cldprop_n20", ("2023-01", "2025-12"))):
            d = (S[a] - S[b_])
            pre = d.sel(time=slice("2018-05", "2022-12")).values; post = d.sel(time=slice(*after)).values
            st = g35.step(pre, post)
            p2[f"{a}-{b_}_{retr}"] = {"pre_trend_pct": pct(tr_floor(pre)), "departure_pct": 100 * st["step"], "departure_ci95_pct": 100 * st["ci95"],
                                     "after": f"{after[0]}..{after[1]}", "n_pre": int(np.isfinite(pre).sum()), "n_post": int(np.isfinite(post).sum())}
    res["part2"] = p2
    m3, sn = p2["myd08_m3-cldprop_n20_re37"], p2["cldprop_snpp-cldprop_n20_re37"]
    res["part2_decision"] = ("post-2022 Aqua departure present" if (m3["departure_pct"] - m3["departure_ci95_pct"] > 0 and
                             abs(sn["departure_pct"]) <= sn["departure_ci95_pct"]) else "not shown")
    (OD / "result.json").write_text(json.dumps(res, indent=1, default=float))
    for name, B in T.items():
        if "not_available" in B:
            print(name, "not available", B["not_available"]); continue
        line = "  ".join(f"{k} {B[k]['lnNd']['slope']:+.2f}±{B[k]['lnNd']['ci95']:.2f}" for k in REG if B.get(k))
        dd = B.get("D_outflow_minus_remote")
        print(f"{name:28s} {line}  D {dd['slope']:+.2f}±{dd['ci95']:.2f}" if dd else f"{name:28s} {line}")
    print("primary split:", {k: (round(P[k]["half_lntau"]["slope"], 2), round(P[k]["m52_lnre"]["slope"], 2), round(P[k]["split_remainder"], 2)) for k in REG})
    print("primary shares:", {k: round(v, 3) for k, v in P["share_of_decline"].items()}, "areas", {k: round(v, 3) for k, v in P["area_weight"].items()})
    print("primary sensitivities:", {k: (P[k]["annual"], P[k]["mbb"]) for k in ("remote", "outflow")}, P["D_annual"], P["D_mbb"])
    print("DECISION:", dec)
    for k, v in p2.items():
        print(f"P2 {k:34s} pre {v['pre_trend_pct']['slope']:+.2f}±{v['pre_trend_pct']['ci95']:.2f}  departure {v['departure_pct']:+.2f}±{v['departure_ci95_pct']:.2f} ({v['after']})")
    print("PART 2 DECISION:", res["part2_decision"])
    runlog.write(OD, {"inputs": ["data/extract/myd08_m3", "data/extract/mod08_m3", "data/extract/cldprop_aqua", "data/extract/cldprop_snpp",
                                 "data/extract/cldprop_n20", "outputs/g87/regimes.nc", "data/raw/edgar_htap_v32_so2"]}, {"seed": SEED, "inflation": INFL})


if __name__ == "__main__":
    {"regimes": stage_regimes, "run": stage_run}[sys.argv[1]]()
