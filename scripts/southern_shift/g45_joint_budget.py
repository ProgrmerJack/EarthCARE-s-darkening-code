"""G45: does the darkening close? Joint analytic budget of the CERES ocean albedo step (2017-2022 minus 2007-2014) from cloud
amount, microwave cloud water, droplet number and the CERES calibration bound, with Monte Carlo errors. Pre-registered in
docs/analysis_plan.md, 2026-11-14; sha256 in docs/prereg_hashes.txt.

Reads committed outputs: outputs/g42/lidar_closure_global.json (delta alpha, delta x_N, liquid amount), outputs/g44/
cover_imager_vs_lidar.json (cover steps), outputs/g43/invariant_targets.json (drifts), outputs/g26/box5.nc (microwave water,
5-degree boxes). EBAF clear-sky albedo and cloud area from data/raw/ceres_ebaf_ed4.2.1.
f * l (liquid cloud amount) is G42's liquid amount (an area fraction): l = liquid amount / f.
Stages: verify | run  (run refuses unless verify stored as passed). Run as its own systemd unit.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import itertools, json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g34_ice_and_evenness as g34
import g42_lidar_closure_global as g42
import g44_cover_imager_vs_lidar as g44
from darkening.config import OUT
from darkening.grids import land_fraction_1deg
from darkening import runlog

OD = OUT / "g45"
M = g42.MONTHS3
BEFORE, AFTER = g42.BEFORE_Y, g42.AFTER_Y
REGIONS = ["40-60S", "20-40S", "20S-20N", "20-40N", "40-60N", "60S-60N"]
LIDAR_LAT = np.arange(-60.0, 60.1, 2.0)
NDRAW, SEED = 20000, 20261114
COVER = {"ebaf_cldarea": "ebaf_cldarea", "aqua_day": "aqua_day", "lidar_proxy": "proxy_pooled"}
DROP = ("aqua", "terra", "viirs")
CAL = ("desert", "plateau", "none")
SEP = 0.9                                                   # decades between window centres (G42: 9.0 years)


def jd(o):
    return json.dumps(o, indent=1, default=float)


# ------------------------------------------------------------------------------------------------ inputs
def committed():
    g42j = json.loads((OUT / "g42" / "lidar_closure_global.json").read_text())["regions"]
    g44j = json.loads((OUT / "g44" / "cover_imager_vs_lidar.json").read_text())["regions"]
    g43j = json.loads((OUT / "g43" / "invariant_targets.json").read_text())
    cal = {"desert": (g43j["deserts"]["main"]["per_decade"], g43j["deserts"]["main"]["ci95_per_decade"]),
           "plateau": (g43j["plateau"]["main"]["per_decade"], g43j["plateau"]["main"]["ci95_per_decade"]), "none": (0.0, 0.0)}
    out = {}
    for k in REGIONS:
        r, c = g42j[k], g44j[k]
        out[k] = {"dalpha": (r["delta_alpha"]["value"], r["delta_alpha"]["ci95"]), "alpha_before_g42": r["mean_albedo_before_window"],
                  "liq_amount": r["droplets"]["liquid_amount_region_all_months"],
                  "dxN": {t: (r["droplets"]["retrievals"][t]["delta_xN"]["value"], r["droplets"]["retrievals"][t]["delta_xN"]["ci95"]) for t in DROP},
                  "cover_rel": {n: (c["steps"][s]["rel_pct"] / 100, c["steps"][s]["rel_ci95"] / 100) for n, s in COVER.items()}}
    return out, cal


def ebaf_levels():
    eb = g34.ebaf()
    E = g42.ebaf_arrays(eb, M, land_fraction_1deg())
    sel = dict(time=slice(str(M[0].date()), str((M[-1] + pd.offsets.MonthEnd(1)).date())))
    clr = g42.month_index(eb.toa_sw_clr_t_mon.sel(**sel).load()).reindex(time=M).values.astype(float)
    ca = g42.month_index(eb.cldarea_total_daynight_mon.sel(**sel).load()).reindex(time=M).values.astype(float)
    E["cldarea"] = ca / (100.0 if np.nanmax(ca) > 1.5 else 1.0)
    Ec = dict(E, sw=clr)
    lev = {}
    for k in REGIONS:
        lo, hi = g42.BANDS6[k]
        a, _ = g42.albedo_series(E, M, lo, hi, LIDAR_LAT)
        ac, _ = g42.albedo_series(Ec, M, lo, hi, LIDAR_LAT)
        f = g44.field_series(E, E["cldarea"], lo, hi, LIDAR_LAT)
        lev[k] = {"alpha": float(g42.win(a, *BEFORE).mean()), "alpha_clr": float(g42.win(ac, *BEFORE).mean()), "f": float(g42.win(f, *BEFORE).mean())}
    return lev


def water():
    d = xr.open_dataset(OUT / "g26" / "box5.nc").load()
    t = pd.to_datetime(d.time.values)
    lat = d.lat.values
    out = {}
    for s in ("f17", "amsr2"):
        W = d["W"].sel(sensor=s).values.astype(float)            # (T, 24, 72)
        pres = d["present"].sel(sensor=s).values.astype(bool)
        W[~pres] = np.nan
        out[s] = (t, W, pres)
    return out, lat


def valid_boxes(Wd, sensor, t0, t1):
    """(24, 72) bool: boxes with a value in >= 90 % of the months in which the sensor flies between t0 and t1 (F17 starts Dec 2006)."""
    t, W, pres = Wd[sensor]
    sel = (t >= pd.Timestamp(t0)) & (t <= pd.Timestamp(t1))
    return np.isfinite(W[sel][pres[sel]]).mean(0) >= 0.9


def band_water(Wd, lat, lo, hi, t0, t1, sensor="f17", anom_base=(2007, 2022), boxes=None):
    """Relative anomaly band series (fraction of the band mean) of one sensor between t0 and t1 (inclusive months).
    boxes (optional, (24, 72) bool, G46): restrict to these boxes in addition to the sensor's own validity (a common box set of a pair)."""
    t, W, pres = Wd[sensor]
    sel = (t >= pd.Timestamp(t0)) & (t <= pd.Timestamp(t1))
    tt, w = t[sel], W[sel]
    rows = (lat > lo) & (lat < hi)
    valid = valid_boxes(Wd, sensor, t0, t1)
    if boxes is not None:
        valid = valid & boxes
    box = valid & rows[:, None]
    base = (tt.year >= anom_base[0]) & (tt.year <= anom_base[1])
    an = np.full_like(w, np.nan)
    for m in range(1, 13):
        mm = tt.month == m
        an[mm] = w[mm] - np.nanmean(w[mm & base], axis=0)
    cw = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, w.shape[2]))
    num = np.nansum(np.where(box & np.isfinite(an), an * cw, 0.0), (1, 2)); den = np.where(box & np.isfinite(an), cw, 0.0).sum((1, 2))
    mean_w = np.nansum(np.where(box, np.nanmean(w, 0) * cw[...], 0.0)) / (cw * box).sum()
    s = pd.Series(np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan) / mean_w, index=tt)
    return s, int(box.sum()), float(mean_w)


def gaps(s, y0, y1):
    v = g42.win(s, y0, y1)
    return int((~np.isfinite(v.values)).sum()) + (12 * (y1 - y0 + 1) - v.size)


def water_terms(Wd, lat):
    out = {}
    for k in REGIONS:
        lo, hi = g42.BANDS6[k]
        s, nb, mw = band_water(Wd, lat, lo, hi, "2007-01-01", "2022-12-01")
        st = g42.step_y(s, BEFORE, AFTER)
        # sensor systematic: trend of F17 - AMSR2 relative anomalies, Jul 2012 - Dec 2022, % per decade
        a, _, _ = band_water(Wd, lat, lo, hi, "2012-07-01", "2022-12-01", "f17", (2013, 2022))
        b, _, _ = band_water(Wd, lat, lo, hi, "2012-07-01", "2022-12-01", "amsr2", (2013, 2022))
        tr = g42.trend(pd.Series((a - b).values, index=a.index), 2012, 2022)
        out[k] = {"dlnL": st["step"], "dlnL_ci95": st["ci95"], "n_boxes": nb, "mean_W_gm2": mw, "gap_months_before": gaps(s, *BEFORE), "gap_months_after": gaps(s, *AFTER),
                  "f17_minus_amsr2_pct_per_decade": 100 * tr["slope_per_decade"], "f17_minus_amsr2_ci95": 100 * tr["ci95"],
                  "systematic_sd": abs(tr["slope_per_decade"]) * SEP}
        out[k]["water_term_valid"] = bool(out[k]["gap_months_before"] <= 3 and out[k]["gap_months_after"] <= 3)
    return out


# ------------------------------------------------------------------------------------------------ budget
def budget(lev, inp, wat, cal, cover, drop, calk, rng, n=NDRAW):
    a, ac, f = lev["alpha"], lev["alpha_clr"], lev["f"]
    alc = (a - (1 - f) * ac) / f
    fl = inp["liq_amount"]
    k = fl * alc * (1 - alc)
    z = lambda m, ci: m + (ci / 1.96) * rng.standard_normal(n)
    da = z(*inp["dalpha"])
    rf = z(*inp["cover_rel"][cover]); df = f * rf
    dl = z(wat["dlnL"], wat["dlnL_ci95"]) + wat["systematic_sd"] * rng.standard_normal(n) if wat["water_term_valid"] else np.zeros(n)
    dn = z(*inp["dxN"][drop])
    d = z(*cal[calk])
    T = {"amount": (alc - ac) * df, "water": k * (5 / 6) * (dl - rf) if wat["water_term_valid"] else np.zeros(n), "droplets": k * (1 / 3) * dn, "calibration": a * SEP * d / 100}
    rho = da - sum(T.values())
    q = lambda x: [float(np.percentile(x, p)) for p in (2.5, 50, 97.5)]
    lo, med, hi = q(rho)
    v = "closed" if lo <= 0 <= hi else ("a dimming remains" if hi < 0 else "a brightening remains")
    return {"alpha_c": alc, "slope_droplets_analytic": k / 3, "residual": [lo, med, hi], "verdict": v, "terms_median": {t: float(np.median(x)) for t, x in T.items()},
            "terms_ci95": {t: q(x) for t, x in T.items()}, "share_of_dalpha_median": {t: float(np.median(x) / inp["dalpha"][0]) for t, x in T.items()},
            "residual_share_of_dalpha": float(med / inp["dalpha"][0])}


def checks_ok(lev, inp):
    a, ac, f = lev["alpha"], lev["alpha_clr"], lev["f"]
    alc = (a - (1 - f) * ac) / f
    s = inp["liq_amount"] * alc * (1 - alc) / 3
    return bool(ac < alc < 0.9 and 0.02 <= s <= 0.07), alc, s


# ------------------------------------------------------------------------------------------------ verification
def synthetic(rng):
    lev = {"alpha": 0.30, "alpha_clr": 0.10, "f": 0.70}
    inp = {"liq_amount": 0.5, "dxN": {"aqua": (-0.03, 0.017)}, "cover_rel": {"x": (-0.005, 0.004)}}
    wat = {"dlnL": 0.01, "dlnL_ci95": 0.012, "systematic_sd": 0.0, "water_term_valid": True}
    cal = {"c": (-0.5, 0.3)}
    alc = (0.30 - 0.3 * 0.10) / 0.70; k = 0.5 * alc * (1 - alc)
    true = (alc - 0.10) * 0.70 * -0.005 + k * 5 / 6 * (0.01 + 0.005) + k / 3 * -0.03 + 0.30 * SEP * -0.5 / 100
    res = {}
    for name, rho0, need in (("rho_0", 0.0, 0.93), ("rho_-3e-3", -0.003, 0.80)):   # 0.93: correction of 2026-11-14, see the registration
        hits = 0
        for _ in range(500):
            # observed values drawn around the truth with the registered errors
            obs = {"liq_amount": 0.5, "dxN": {"aqua": (-0.03 + 0.017 / 1.96 * rng.standard_normal(), 0.017)},
                   "cover_rel": {"x": (-0.005 + 0.004 / 1.96 * rng.standard_normal(), 0.004)},
                   "dalpha": (true + rho0 + 0.0009 / 1.96 * rng.standard_normal(), 0.0009)}
            w = dict(wat, dlnL=0.01 + 0.012 / 1.96 * rng.standard_normal())
            c = {"c": (-0.5 + 0.3 / 1.96 * rng.standard_normal(), 0.3)}
            b = budget(lev, obs, w, c, "x", "aqua", "c", rng, n=2000)
            hits += b["verdict"] == ("closed" if rho0 == 0 else "a dimming remains")
        res[name] = {"share": hits / 500, "needed": need, "passed": bool(hits / 500 >= need)}
    res["passed"] = bool(all(v["passed"] for v in res.values() if isinstance(v, dict)))
    return res


def verify():
    rng = np.random.default_rng(SEED)
    inp, cal = committed()
    lev = ebaf_levels()
    Wd, lat = water()
    v = {"item1_committed_inputs": {k: {"dalpha": inp[k]["dalpha"], "liq_amount": inp[k]["liq_amount"], "dxN_aqua": inp[k]["dxN"]["aqua"],
                                        "cover_ebaf": inp[k]["cover_rel"]["ebaf_cldarea"]} for k in REGIONS} | {"calibration": cal}}
    da = abs(lev["60S-60N"]["alpha"] - inp["60S-60N"]["alpha_before_g42"])
    v["item1_alpha_before_60S_60N"] = {"here": lev["60S-60N"]["alpha"], "g42": inp["60S-60N"]["alpha_before_g42"], "passed": bool(da < 1e-6)}
    s, nb, mw = band_water(Wd, lat, -60, -40, "2003-07-01", "2024-06-01", anom_base=(2003, 2024))
    tr = g42.trend(s, 2003, 2024)
    ref = json.loads((OUT / "g26" / "microwave_lwp.json").read_text())["samples"]["primary"]["40-60S"]["per_sensor_trends"]["f17"]["pct_per_dec"]["slope"]
    # g42.trend runs over calendar years; restrict to the G26 period by masking outside Jul 2003 - Jun 2024
    v["item2_f17_trend_40_60S"] = {"here_pct_per_decade": 100 * tr["slope_per_decade"], "g26": ref, "n_boxes": nb, "mean_W": mw,
                                   "passed": bool(abs(100 * tr["slope_per_decade"] - ref) <= 0.3)}
    v["item3_synthetic"] = synthetic(rng)
    v["passed"] = bool(v["item1_alpha_before_60S_60N"]["passed"] and v["item2_f17_trend_40_60S"]["passed"] and v["item3_synthetic"]["passed"])
    return v


def run():
    rng = np.random.default_rng(SEED)
    inp, cal = committed()
    lev = ebaf_levels()
    Wd, lat = water()
    wat = water_terms(Wd, lat)
    res = {"definitions": {"before": BEFORE, "after": AFTER, "draws": NDRAW, "seed": SEED, "fl": "G42 liquid cloud amount (area fraction)",
                           "primary": {"cover": "ebaf_cldarea", "droplets": "aqua", "calibration": "desert"}}, "regions": {}}
    for k in REGIONS:
        ok, alc, s = checks_ok(lev[k], inp[k])
        R = {"levels": lev[k], "alpha_c": alc, "analytic_droplet_slope": s, "budget_allowed": ok, "water": wat[k], "inputs": inp[k]}
        if ok:
            R["primary"] = budget(lev[k], inp[k], wat[k], cal, "ebaf_cldarea", "aqua", "desert", rng)
            R["combinations"] = {f"{c}|{d}|{q}": budget(lev[k], inp[k], wat[k], cal, c, d, q, rng) for c, d, q in itertools.product(COVER, DROP, CAL)}
            diff = [n for n, b in R["combinations"].items() if b["verdict"] != R["primary"]["verdict"]]
            R["robust"] = not diff; R["differing_combinations"] = diff
            R["verdict_by_calibration_primary_otherwise"] = {q: R["combinations"][f"ebaf_cldarea|aqua|{q}"]["verdict"] for q in CAL}
        else:
            R["primary"] = {"verdict": "no budget verdict (alpha_c or analytic droplet slope outside the registered range)"}
        res["regions"][k] = R
        p = R["primary"]
        print(f"[{k:8s}] alpha {lev[k]['alpha']:.3f} clr {lev[k]['alpha_clr']:.3f} f {lev[k]['f']:.3f} alpha_c {alc:.3f} slope {s:.3f}  dlnL {wat[k]['dlnL']:+.4f}+-{wat[k]['dlnL_ci95']:.4f} sys {wat[k]['systematic_sd']:.4f}"
              + (f"  rho {1e3 * p['residual'][1]:+.2f} [{1e3 * p['residual'][0]:+.2f}, {1e3 * p['residual'][2]:+.2f}] -> {p['verdict']}  by cal {R['verdict_by_calibration_primary_otherwise']}  robust {R['robust']}" if ok else f"  {p['verdict']}"), flush=True)
    s40, s60 = res["regions"]["40-60S"], res["regions"]["60S-60N"]
    vc = lambda R: R.get("verdict_by_calibration_primary_otherwise", {})
    res["paper_level_reading_applies"] = bool(all(vc(R).get("desert") == "closed" and vc(R).get("plateau") == "a dimming remains" and vc(R).get("none") == "a dimming remains" for R in (s40, s60)))
    return res


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    OD.mkdir(parents=True, exist_ok=True)
    if stage == "verify":
        v = verify()
        (OD / "verification.json").write_text(jd(v)); print(jd(v), flush=True)
        print("VERIFY PASSED" if v["passed"] else "VERIFY FAILED", flush=True)
    elif stage == "run":
        vf = OD / "verification.json"
        if not (vf.exists() and json.loads(vf.read_text()).get("passed")):
            raise SystemExit("verification not stored as passed: run the verify stage first")
        res = run(); res["verification"] = json.loads(vf.read_text())
        (OD / "joint_budget.json").write_text(jd(res))
        runlog.write(OD, {"inputs": ["outputs/g42/lidar_closure_global.json", "outputs/g43/invariant_targets.json", "outputs/g44/cover_imager_vs_lidar.json",
                                     "outputs/g26/box5.nc", "data/raw/ceres_ebaf_ed4.2.1"]})
        print("paper-level reading applies:", res["paper_level_reading_applies"], flush=True)
        print("wrote", OD / "joint_budget.json", flush=True)
    else:
        raise SystemExit("usage: g45_joint_budget.py verify|run")


if __name__ == "__main__":
    main()
