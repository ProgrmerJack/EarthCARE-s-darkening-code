"""G44: do the passive imagers and the lidar agree on whether cloud cover fell while CERES albedo fell? Steps 2017-2022 minus
2007-2014 of imager cloud fraction (Aqua, Terra MODIS; EBAF cloud area) and of the lidar cover proxy and opaque fraction, ocean,
G42's regions; radiative share of each. Pre-registered in docs/analysis_plan.md, 2026-11-14; sha256 in docs/prereg_hashes.txt.

Stages:  .venv/bin/python scripts/southern_shift/g44_cover_imager_vs_lidar.py verify   -> outputs/g44/verification.json
         .venv/bin/python scripts/southern_shift/g44_cover_imager_vs_lidar.py run      -> outputs/g44/cover_imager_vs_lidar.json (refuses unless verified)
Reuses G42's loaders, masks, step and detrended regression. Run as its own systemd unit with a memory cap.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g34_ice_and_evenness as g34
import g36_lidar_step as g36
import g42_lidar_closure_global as g42
from darkening.config import ROOT, OUT
from darkening.grids import land_fraction_1deg
from darkening import runlog

OD = OUT / "g44"
EX = ROOT / "data" / "extract"
M = g42.MONTHS3
BEFORE, AFTER = g42.BEFORE_Y, g42.AFTER_Y
REGIONS = {**g42.BANDS6, **g42.BELTS12}
LFIELDS = ("N", "TA0", "CFMAX")
SEED = 20261114


def jd(o):
    return json.dumps(o, indent=1, default=float)


# ------------------------------------------------------------------------------------------------ data
def load_imager(coll, lat, lon):
    out = {k: np.full((len(M), lat.size, lon.size), np.nan) for k in ("day", "daynight")}
    names = {"day": "Cloud_Fraction_Day_Mean_Mean", "daynight": "Cloud_Fraction_Mean_Mean"}
    missing = []
    for i, t in enumerate(M):
        p = EX / coll / f"{coll}_{t.year:04d}{t.month:02d}.nc"
        if not p.exists():
            missing.append(str(t.date())); continue
        with xr.open_dataset(p) as d:
            d = d.sortby("lat")
            assert np.allclose(d.lat.values, lat) and np.allclose(d.lon.values, lon)
            for k, n in names.items():
                out[k][i] = d[n].isel(time=0).values
    out["missing_months"] = missing
    return out


def load_all():
    L = {l: g42.load3(k, M, LFIELDS) for l, k in g36.LIGHT.items()}
    llat, llon = L["night"]["lat"], L["night"]["lon"]
    lf = g36.lidar_land_fraction(llat, llon)
    eb = g34.ebaf()
    lf1 = land_fraction_1deg()
    E = g42.ebaf_arrays(eb, M, lf1)
    sel = dict(time=slice(str(M[0].date()), str((M[-1] + pd.offsets.MonthEnd(1)).date())))
    ca = g42.month_index(eb.cldarea_total_daynight_mon.sel(**sel).load()).reindex(time=M).values.astype(float)
    E["cldarea"] = ca / (100.0 if np.nanmax(ca) > 1.5 else 1.0)
    I = {c: load_imager(c, E["lat"], E["lon"]) for c in ("myd08_m3", "mod08_m3")}
    return L, lf, E, I


def field_series(E, X, lo, hi, lidar_lat):
    """Ocean mean of a 1-degree field over the EBAF rows that g42.albedo_series uses; cos(lat) weights over the finite cells."""
    r = lidar_lat[(lidar_lat >= lo) & (lidar_lat < hi)]
    rows = (E["lat"] >= float(r.min() - 1.0)) & (E["lat"] <= float(r.max() + 1.0))
    w = np.cos(np.deg2rad(E["lat"]))[:, None] * (E["lf"] < g34.LAND_MAX) * rows[:, None] * np.ones((1, E["lon"].size))
    ok = np.isfinite(X)
    den = (w * ok).sum((1, 2))
    return pd.Series(np.where(den > 0, (np.where(ok, X, 0.0) * w).sum((1, 2)) / np.where(den > 0, den, 1.0), np.nan), index=M)


def lidar_series(L, lf, lo, hi):
    out = {}
    S = {}
    for l in g42.LIGHTS:
        m = g42.cell_mask(L[l]["lat"], L[l]["lon"], lf, lo, hi)
        cov = np.maximum(L[l]["CFMAX"], L[l]["TA0"])[:, m].sum(1).astype(float)
        n = L[l]["N"][:, m].sum(1).astype(float); ta = L[l]["TA0"][:, m].sum(1).astype(float)
        for a in (cov, n, ta):
            a[~L[l]["present"]] = np.nan
        S[l] = (cov, n, ta)
        out[f"proxy_{l}"] = pd.Series(cov / n, index=M); out[f"Fop_{l}"] = pd.Series(ta / n, index=M)
    out["proxy_pooled"] = pd.Series((S["night"][0] + S["day"][0]) / (S["night"][1] + S["day"][1]), index=M)
    out["Fop_pooled"] = pd.Series((S["night"][2] + S["day"][2]) / (S["night"][1] + S["day"][1]), index=M)
    return out


# ------------------------------------------------------------------------------------------------ statistics
def anom(s):
    return s - s.groupby(s.index.month).transform("mean")


def rel_step(s, after=AFTER):
    st = g42.step_y(anom(s), BEFORE, after)
    mb = float(g42.win(s, *BEFORE).mean())
    return {"step": st["step"], "ci95": st["ci95"], "mean_before": mb, "rel_pct": 100 * st["step"] / mb, "rel_ci95": 100 * st["ci95"] / mb}


def cover_verdict(m, l):
    rm, cm, rl, cl = m["rel_pct"], m["rel_ci95"], l["rel_pct"], l["rel_ci95"]
    if not all(np.isfinite(v) for v in (rm, cm, rl, cl)):
        return "no value"
    if rm + cm < 0 and rl + cl < 0:
        return "both show a loss of cover"
    if rm + cm < 0 and rl + cl >= 0 and rl - cl > rm:
        return "the imager's loss of cover is not confirmed by the lidar"
    if rl + cl < 0 and rm + cm >= 0 and rm - cm > rl:
        return "the lidar shows a loss the imager does not"
    if rm + cm >= 0 and rl + cl >= 0:
        return "no loss of cover in either"
    return "undetermined"


def radiative(alpha, x, after=AFTER):
    aa, xa = anom(alpha), anom(x)
    b = g42.regress_detrended(aa, xa)
    da, dx = g42.step_y(aa, BEFORE, after), g42.step_y(xa, BEFORE, after)
    P = b["slope"] * dx["step"]; ciP = float(np.hypot(b["slope"] * dx["ci95"], dx["step"] * b["ci95"]))
    u = g42.step_y(aa - b["slope"] * xa, BEFORE, after)
    U, ciU = u["step"], float(np.hypot(u["ci95"], dx["step"] * b["ci95"]))
    share = P / da["step"]
    if not b["positive_with_interval"]:
        v = "no radiative verdict (slope not positive with its interval)"
    elif da["step"] + da["ci95"] >= 0:
        v = "no darkening to account for"
    elif share >= 0.5 and P + ciP < 0:
        v = "accounts for the darkening"
    elif share < 0.5 and U + ciU < 0:
        v = "does not account for the darkening"
    else:
        v = "undetermined"
    return {"b": b["slope"], "b_ci95": b["ci95"], "r2": b["r2"], "delta_alpha": da["step"], "delta_alpha_ci95": da["ci95"], "P": P, "P_ci95": ciP,
            "U": U, "U_ci95": ciU, "share": share, "verdict": v}


def detr_corr(a, b):
    ya, yb = g42.win(anom(a), *g42.REG_Y).values, g42.win(anom(b), *g42.REG_Y).values
    ok = np.isfinite(ya) & np.isfinite(yb); t = np.arange(ya.size, dtype=float)[ok]
    ya, yb = ya[ok] - np.polyval(np.polyfit(t, ya[ok], 1), t), yb[ok] - np.polyval(np.polyfit(t, yb[ok], 1), t)
    return float(np.corrcoef(ya, yb)[0, 1])


def region(name, lo, hi, L, lf, E, I, llat):
    alpha, _ = g42.albedo_series(E, M, lo, hi, llat)
    X = lidar_series(L, lf, lo, hi)
    X["aqua_day"] = field_series(E, I["myd08_m3"]["day"], lo, hi, llat); X["aqua_daynight"] = field_series(E, I["myd08_m3"]["daynight"], lo, hi, llat)
    X["terra_day"] = field_series(E, I["mod08_m3"]["day"], lo, hi, llat); X["ebaf_cldarea"] = field_series(E, E["cldarea"], lo, hi, llat)
    R = {"lat_range": [lo, hi], "steps": {k: rel_step(s) for k, s in X.items()}, "radiative": {k: radiative(alpha, s) for k, s in X.items()}}
    R["corr_proxy_aqua_detrended_2007_2014"] = detr_corr(X["proxy_pooled"], X["aqua_day"])
    R["comparison_drawn"] = bool(R["corr_proxy_aqua_detrended_2007_2014"] >= 0.3)
    main = cover_verdict(R["steps"]["aqua_day"], R["steps"]["proxy_pooled"])
    R["cover_verdict"] = main if R["comparison_drawn"] else "comparison not drawn (lidar proxy and imager fraction correlate below 0.3)"
    pairs = {"after_2017_2018": ("aqua_day", "proxy_pooled", (2017, 2018)), "after_2017_2020": ("aqua_day", "proxy_pooled", (2017, 2020)),
             "lidar_day_alone": ("aqua_day", "proxy_day", AFTER), "aqua_daynight": ("aqua_daynight", "proxy_pooled", AFTER),
             "terra_after_2017_2019": ("terra_day", "proxy_pooled", (2017, 2019)), "ebaf_cldarea_after_2017_2021": ("ebaf_cldarea", "proxy_pooled", (2017, 2021)),
             "F_op_in_place_of_proxy": ("aqua_day", "Fop_pooled", AFTER)}
    R["checks"] = {}
    for k, (mi, li, aw) in pairs.items():
        sm, sl = rel_step(X[mi], aw), rel_step(X[li], aw)
        R["checks"][k] = {"imager": sm, "lidar": sl, "verdict": cover_verdict(sm, sl)}
    R["labels"] = [k for k, c in R["checks"].items() if c["verdict"] != main]
    a19, t19 = rel_step(X["aqua_day"], (2017, 2019)), rel_step(X["terra_day"], (2017, 2019))
    R["aqua_vs_terra_2017_2019"] = {"aqua": a19, "terra": t19, "differ": bool(abs(a19["rel_pct"] - t19["rel_pct"]) > np.hypot(a19["rel_ci95"], t19["rel_ci95"]))}
    R["yearly"] = {k: {int(y): float(v) for y, v in X[k].groupby(X[k].index.year).mean().items()} for k in ("aqua_day", "terra_day", "ebaf_cldarea", "proxy_pooled", "Fop_pooled")}
    return R, alpha, X


# ------------------------------------------------------------------------------------------------ verification
def synthetic():
    rng = np.random.default_rng(SEED)
    hit = {"both": 0, "imager_only": 0}
    N = 500
    for _ in range(N):
        def ar(mean):
            e = np.empty(len(M)); e[0] = rng.normal()
            for i in range(1, len(M)):
                e[i] = 0.5 * e[i - 1] + np.sqrt(0.75) * rng.normal()
            return mean * (1 + 0.006 * e)
        loss = np.where(M.year >= 2017, 0.98, 1.0)
        im, li, li0 = pd.Series(ar(0.70) * loss, index=M), pd.Series(ar(0.45) * loss, index=M), pd.Series(ar(0.45), index=M)
        hit["both"] += cover_verdict(rel_step(im), rel_step(li)) == "both show a loss of cover"
        hit["imager_only"] += cover_verdict(rel_step(im), rel_step(li0)) == "the imager's loss of cover is not confirmed by the lidar"
    r = {"trials": N, "share_both": hit["both"] / N, "share_imager_only": hit["imager_only"] / N}
    r["passed"] = bool(r["share_both"] >= 0.90 and r["share_imager_only"] >= 0.90)
    return r


def verify(L, lf, E, I):
    ref = json.loads((OUT / "g42" / "lidar_closure_global.json").read_text())["regions"]
    llat = L["night"]["lat"]
    it1, ok = {}, True
    for k, (lo, hi) in g42.BANDS6.items():
        alpha, _ = g42.albedo_series(E, M, lo, hi, llat)
        X = lidar_series(L, lf, lo, hi)
        da, df = g42.step_y(anom(alpha))["step"], g42.step_y(anom(X["Fop_pooled"]))["step"]
        p = bool(abs(da - ref[k]["delta_alpha"]["value"]) < 1e-6 and abs(df - ref[k]["delta_F_op"]["value"]) < 1e-6)
        it1[k] = {"delta_alpha": da, "committed": ref[k]["delta_alpha"]["value"], "delta_F_op": df, "committed_F": ref[k]["delta_F_op"]["value"], "passed": p}
        ok &= p
    X = lidar_series(L, lf, -60.0, 60.0)
    pr = g42.step_y(anom(X["proxy_pooled"]))
    it1["proxy_60S_60N"] = {"step": pr["step"], "ci95": pr["ci95"], "review_value": 0.0042, "passed": bool(abs(pr["step"] - 0.0042) <= 0.0003)}
    ok &= it1["proxy_60S_60N"]["passed"]
    means = {c: {k: float(np.nanmean(I[c][k][:, (np.abs(E["lat"]) < 60)][:, :, :])) for k in ("day", "daynight")} | {"missing_months": I[c]["missing_months"]} for c in I}
    means["ebaf_cldarea"] = float(np.nanmean(E["cldarea"][:, np.abs(E["lat"]) < 60]))
    plaus = all(0.3 < means[c]["day"] < 0.95 for c in I) and 0.3 < means["ebaf_cldarea"] < 0.95
    v = {"item1_g42_reproduced": it1, "imager_means_60S_60N": means, "imager_scale_plausible": bool(plaus), "item2_synthetic": synthetic()}
    v["passed"] = bool(ok and plaus and v["item2_synthetic"]["passed"])
    return v


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    OD.mkdir(parents=True, exist_ok=True)
    L, lf, E, I = load_all()
    if stage == "verify":
        v = verify(L, lf, E, I)
        (OD / "verification.json").write_text(jd(v)); print(jd(v), flush=True)
        print("VERIFY PASSED" if v["passed"] else "VERIFY FAILED", flush=True)
    elif stage == "run":
        vf = OD / "verification.json"
        if not (vf.exists() and json.loads(vf.read_text()).get("passed")):
            raise SystemExit("verification not stored as passed: run the verify stage first")
        llat = L["night"]["lat"]
        res = {"definitions": {"before": BEFORE, "after": AFTER, "imager_primary": "Aqua MODIS Cloud_Fraction_Day_Mean_Mean", "lidar_primary": "pooled cover proxy sum max(CFMAX, TA0) / sum N",
                               "relative_step": "100 x step of the anomaly / mean of the raw series in the before-window"}, "regions": {}}
        for k, (lo, hi) in REGIONS.items():
            R, _, _ = region(k, lo, hi, L, lf, E, I, llat)
            res["regions"][k] = R
            s = R["steps"]
            print(f"[{k:8s}] aqua {s['aqua_day']['rel_pct']:+.2f}+-{s['aqua_day']['rel_ci95']:.2f} %  proxy {s['proxy_pooled']['rel_pct']:+.2f}+-{s['proxy_pooled']['rel_ci95']:.2f} %  "
                  f"Fop {s['Fop_pooled']['rel_pct']:+.2f}+-{s['Fop_pooled']['rel_ci95']:.2f} %  r {R['corr_proxy_aqua_detrended_2007_2014']:.2f}  -> {R['cover_verdict']}  | aqua radiative: "
                  f"{R['radiative']['aqua_day']['verdict']} (share {R['radiative']['aqua_day']['share']:+.2f})  labels {R['labels']}", flush=True)
        res["verification"] = json.loads(vf.read_text())
        (OD / "cover_imager_vs_lidar.json").write_text(jd(res))
        runlog.write(OD, {"inputs": ["data/extract/calipso_occ3_n", "data/extract/calipso_occ3_d", "data/extract/myd08_m3", "data/extract/mod08_m3", "data/raw/ceres_ebaf_ed4.2.1"]})
        print("wrote", OD / "cover_imager_vs_lidar.json", flush=True)
    else:
        raise SystemExit("usage: g44_cover_imager_vs_lidar.py verify|run")


if __name__ == "__main__":
    main()
