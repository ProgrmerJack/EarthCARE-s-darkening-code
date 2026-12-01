"""G43: does CERES darken where nothing should change? Common-mode change of the CERES SW record at invariant targets
(East Antarctic plateau in midsummer, deserts, Greenland interior) over the windows of the lidar closure (G42), and the
mode of cell-wise changes (Part B). Pre-registered in docs/analysis_plan.md, 2026-11-14; sha256 in docs/prereg_hashes.txt.

Stages:  .venv/bin/python scripts/radiometry/g43_invariant_targets.py verify   -> outputs/g43/verification.json
         .venv/bin/python scripts/radiometry/g43_invariant_targets.py run      -> outputs/g43/invariant_targets.json (refuses unless verified)
Reuses g36.step (step with lag-1 effective sample size). Run as its own systemd unit with a memory cap.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats as sst

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g36_lidar_step as g36
from darkening.config import RAW, OUT
from darkening.grids import land_fraction_1deg
from darkening import runlog

OD = OUT / "g43"
BEFORE, AFTER = (2007, 2014), (2017, 2022)
AFTER_VARIANTS = {"after_2017_2021": (2017, 2021), "after_2017_2020": (2017, 2020)}
BASE = (2007, 2022)                                   # registered: calendar-month means of 2007-2022 removed
TRENDS = ((2003, 2025), (2003, 2010), (2011, 2019), (2011, 2025))
R_REF, U_REF = -1.28, -1.98                           # G42, 60S-60N, % of albedo per decade
SEED = 20261114
DESERT_REG = {"sahara_west_of_15E": lambda la, lo: (lo >= 340) | (lo < 15), "sahara_15_35E": lambda la, lo: (lo >= 15) & (lo < 35),
              "arabia_iran_35_65E": lambda la, lo: (lo >= 35) & (lo < 65)}


def jd(o):
    return json.dumps(o, indent=1, default=float)


def load():
    eb = xr.open_dataset(sorted((RAW / "ceres_ebaf_ed4.2.1").glob("CERES_EBAF_Edition4.2.1_*.nc"))[0])
    eb = eb[["toa_sw_all_mon", "toa_sw_clr_t_mon", "solar_mon", "cldarea_total_daynight_mon"]]
    eb = eb.assign_coords(lon=eb.lon % 360).sortby("lon").sortby("lat").load()
    t = pd.to_datetime(np.asarray(eb.time.values))
    months = pd.to_datetime([f"{x.year:04d}-{x.month:02d}-01" for x in t])
    lf = land_fraction_1deg().sortby("lat").sortby("lon").reindex(lat=eb.lat, lon=eb.lon, method="nearest", tolerance=1e-6)
    assert np.isfinite(lf.values).all()
    return {"all": eb.toa_sw_all_mon.values.astype(float), "clr": eb.toa_sw_clr_t_mon.values.astype(float), "so": eb.solar_mon.values.astype(float),
            "cld": eb.cldarea_total_daynight_mon.values.astype(float), "lat": eb.lat.values, "lon": eb.lon.values, "lf": lf.values, "months": months}


def albedo(E, key, mask):
    """Monthly albedo of the masked cells: sum(w SW) / sum(w solar), w = cos(lat); cell-months without a flux or without sun are left out."""
    w = np.cos(np.deg2rad(E["lat"]))[:, None] * mask
    ok = np.isfinite(E[key]) & (E["so"] > 0)
    num = np.where(ok, E[key], 0.0) * w; den = np.where(ok, E["so"], 0.0) * w
    d = den.sum((1, 2))
    return pd.Series(np.where(d > 0, num.sum((1, 2)) / np.where(d > 0, d, 1.0), np.nan), index=E["months"])


def season(s, cal_months):
    """Keep the given calendar months; season year = year of January (November and December count to the next year when
    the set crosses the new year)."""
    s = s[s.index.month.isin(cal_months)]
    cross = (12 in cal_months) and (1 in cal_months)
    sy = s.index.year + ((s.index.month >= 11) if cross else 0)
    return s, np.asarray(sy)


def anomaly(s, sy):
    """ln albedo minus each calendar month's mean over the season years BASE."""
    x = np.log(s)
    inb = (sy >= BASE[0]) & (sy <= BASE[1])
    clim = x[inb].groupby(x[inb].index.month).mean()
    return x - clim.reindex(x.index.month).values


def step_pct(a, sy, before, after):
    st = g36.step(a.values[(sy >= before[0]) & (sy <= before[1])], a.values[(sy >= after[0]) & (sy <= after[1])])
    sep = ((after[0] + after[1] + 1) - (before[0] + before[1] + 1)) / 2.0 / 10.0       # decades between window centres: 0.90 for the main windows (the registration wrote 0.95 in error; see the result)
    return {"step_pct": 100 * st["step"], "ci95_pct": 100 * st["ci95"], "per_decade": 100 * st["step"] / sep, "ci95_per_decade": 100 * st["ci95"] / sep,
            "separation_decades": sep, "n_before": st["n_before"], "n_after": st["n_after"], "r1_before": st["r1_before"], "r1_after": st["r1_after"]}


def verdict(D, ci):
    if not (np.isfinite(D) and np.isfinite(ci)):
        return "no value"
    lo, hi = D - ci, D + ci
    if hi < 0:
        return "CERES darkens at the target" + ("; by the size of the unexplained part" if (lo <= R_REF <= hi or lo <= U_REF <= hi) else "")
    if lo > 0:
        return "CERES brightens at the target"
    if lo > R_REF:
        return "CERES is stable at the target; a common-mode change of the size of the unexplained remainder is excluded"
    return "undetermined"


def ytrend(yr, v, y0, y1):
    """OLS trend of yearly values, % per decade, lag-1 effective sample size, t interval."""
    m = (yr >= y0) & (yr <= y1) & np.isfinite(v)
    t, y = yr[m].astype(float), v[m]
    n = y.size
    if n < 5:
        return {"n": int(n)}
    X = np.column_stack([np.ones(n), t - t.mean()])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    res = y - X @ b
    r1 = max(float(np.corrcoef(res[:-1], res[1:])[0, 1]), 0.0) if res.std() > 0 else 0.0
    ne = n * (1 - r1) / (1 + r1)
    if ne <= 2.5:
        return {"n": int(n), "slope_per_decade": 1000 * b[1], "ci95": float("nan"), "r1": r1}
    se = np.sqrt(res @ res / (ne - 2) / ((t - t.mean()) ** 2).sum())
    return {"n": int(n), "slope_per_decade": 1000 * b[1], "ci95": 1000 * sst.t.ppf(0.975, ne - 2) * se, "r1": r1}


def analyse(E, key, mask, cal_months, with_trends=True):
    s, sy = season(albedo(E, key, mask), cal_months)
    a = anomaly(s, sy)
    out = {"n_cells": int(mask.sum()), "mean_albedo_before": float(s[(sy >= BEFORE[0]) & (sy <= BEFORE[1])].mean()), "main": step_pct(a, sy, BEFORE, AFTER)}
    out["verdict"] = verdict(out["main"]["per_decade"], out["main"]["ci95_per_decade"])
    for k, aw in AFTER_VARIANTS.items():
        out[k] = step_pct(a, sy, BEFORE, aw); out[k]["verdict"] = verdict(out[k]["per_decade"], out[k]["ci95_per_decade"])
    if with_trends:
        yv = pd.Series(a.values, index=sy).groupby(level=0).mean(); cnt = pd.Series(a.values, index=sy).groupby(level=0).count()
        yv = yv[cnt == cnt.max()]                                                     # only complete seasons / years
        out["yearly_pct"] = {int(y): round(100 * float(v), 4) for y, v in yv.items()}
        out["trends_pct_per_decade"] = {f"{y0}-{y1}": ytrend(yv.index.values, yv.values, y0, y1) for y0, y1 in TRENDS}
    return out


def box(E, la0, la1, lo0, lo1):
    return ((E["lat"] >= la0) & (E["lat"] <= la1))[:, None] & ((E["lon"] >= lo0) & (E["lon"] <= lo1))[None, :]


def desert_mask(E):
    m = E["months"]; w = (m >= "2003-07-01") & (m <= "2019-12-01")
    with np.errstate(invalid="ignore", divide="ignore"):
        kbar = np.nanmean(np.where(E["so"][w] > 0, E["clr"][w] / E["so"][w], np.nan), axis=0)
    cbar = np.nanmean(E["cld"][w], axis=0)
    cthr = 30.0 if np.nanmax(E["cld"]) > 1.5 else 0.30
    return box(E, 10, 40, 0, 360) & (E["lf"] > 0.9) & (kbar >= 0.30) & (cbar <= cthr), cthr


# ------------------------------------------------------------------------------------------------ Part B
def part_b(E):
    rng = np.random.default_rng(SEED)
    m = E["months"]; yb = (m.year >= BEFORE[0]) & (m.year <= BEFORE[1]); ya = (m.year >= AFTER[0]) & (m.year <= AFTER[1])
    rows = (E["lat"] > -60) & (E["lat"] < 60)
    lat, lf = E["lat"][rows], E["lf"][rows]
    w = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, E["lon"].size))
    blk = (np.floor((lat + 60) / 10).astype(int)[:, None] * 36 + np.floor(E["lon"] / 10).astype(int)[None, :])
    edges = np.arange(-15.0, 15.0001, 0.1); cen = 0.5 * (edges[:-1] + edges[1:])
    out = {"definition": "cell-wise 100*(mean 2017-2022 / mean 2007-2014 - 1) of reflected SW; mode of the cos(lat)-weighted histogram (bin 0.1 %, "
                         "5-bin running mean); interval: 1000 bootstrap resamples of 10 x 10 degree blocks"}

    def mode(h):
        return float(cen[np.argmax(np.convolve(h, np.ones(5) / 5, mode="same"))])

    for key in ("all", "clr"):
        b, a = np.nanmean(E[key][yb][:, rows], axis=0), np.nanmean(E[key][ya][:, rows], axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            rel = 100 * (a / b - 1)
        for cls, cm in (("ocean", lf < 0.1), ("land", lf > 0.9), ("all_cells", np.ones_like(lf, bool))):
            ok = cm & np.isfinite(rel)
            H = np.zeros((12 * 36, cen.size))
            ib = np.clip(np.digitize(rel[ok], edges) - 1, 0, cen.size - 1)
            np.add.at(H, (blk[ok], ib), w[ok])
            used = np.flatnonzero(H.sum(1) > 0)
            boot = [mode(H[rng.choice(used, used.size)].sum(0)) for _ in range(1000)]
            o = np.argsort(rel[ok]); cw = np.cumsum(w[ok][o]) / w[ok].sum()
            out[f"{'all_sky' if key == 'all' else 'clear_sky'}_{cls}"] = {
                "mode_pct": mode(H.sum(0)), "mode_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                "mode_per_decade": mode(H.sum(0)) / 0.90, "median_pct": float(rel[ok][o][np.searchsorted(cw, 0.5)]),
                "mean_pct": float((rel[ok] * w[ok]).sum() / w[ok].sum()), "n_cells": int(ok.sum())}
    return out


# ------------------------------------------------------------------------------------------------ verification
def synthetic():
    rng = np.random.default_rng(SEED)
    sy = np.repeat(np.arange(2007, 2023), 2)
    true = -1.0 * 0.95 / 100                                                          # ln units: -1 % per decade over the main windows
    cover = dark0 = 0
    N = 1000
    for _ in range(N):
        e = np.empty(sy.size); e[0] = rng.normal()
        for i in range(1, sy.size):
            e[i] = 0.3 * e[i - 1] + np.sqrt(1 - 0.09) * rng.normal()
        e *= 0.004
        for imp in (true, 0.0):
            x = pd.Series(e + imp * (sy >= AFTER[0]))
            st = step_pct(x - x.mean(), sy, BEFORE, AFTER)
            if imp:
                cover += abs(st["step_pct"] - 100 * imp) <= st["ci95_pct"]
            else:
                dark0 += verdict(st["per_decade"], st["ci95_per_decade"]).startswith("CERES darkens")
    r = {"trials": N, "noise_sd": 0.004, "lag1": 0.3, "coverage_of_imposed_step": cover / N, "null_called_darkens": dark0 / N}
    r["passed"] = bool(r["coverage_of_imposed_step"] >= 0.90 and r["null_called_darkens"] <= 0.05)
    return r


def verify(E):
    ref = json.loads((OUT / "g42" / "lidar_closure_global.json").read_text())["regions"]["60S-60N"]["delta_alpha"]["value"]
    s = albedo(E, "all", box(E, -60, 60, 0, 360) & (E["lf"] < 0.1))
    s = s[(s.index.year >= BASE[0]) & (s.index.year <= BASE[1])]
    an = s - s.groupby(s.index.month).transform("mean")
    yr = an.index.year.values
    st = g36.step(an.values[(yr >= BEFORE[0]) & (yr <= BEFORE[1])], an.values[(yr >= AFTER[0]) & (yr <= AFTER[1])])
    v = {"item1_g42_ocean_albedo_step": {"here": st["step"], "ci95": st["ci95"], "committed_g42": ref, "tolerance": 0.15e-3,
                                         "passed": bool(abs(st["step"] - ref) <= 0.15e-3)},
         "item2_synthetic": synthetic()}
    v["passed"] = bool(v["item1_g42_ocean_albedo_step"]["passed"] and v["item2_synthetic"]["passed"])
    return v


# ------------------------------------------------------------------------------------------------ run
def run(E):
    res = {"definitions": {"before": BEFORE, "after": AFTER, "base": BASE, "R_ref": R_REF, "U_ref": U_REF,
                           "months_in_file": [str(E["months"][0].date()), str(E["months"][-1].date())]}}
    # plateau
    pm = box(E, -83.5, -77.5, 40.5, 119.5)
    P = analyse(E, "all", pm, (12, 1))
    P["sub_boxes"] = {f"{lo}-{lo + 20}E": analyse(E, "all", box(E, -83.5, -77.5, lo + 0.5, lo + 19.5), (12, 1), with_trends=False) for lo in (40, 60, 80, 100)}
    d = [b["main"]["per_decade"] for b in P["sub_boxes"].values()]
    P["sub_box_spread_per_decade"] = float(max(d) - min(d)); P["invariant_enough"] = bool(P["sub_box_spread_per_decade"] <= 1.0)
    P["clear_sky"] = analyse(E, "clr", pm, (12, 1))
    P["clear_minus_all_per_decade"] = P["clear_sky"]["main"]["per_decade"] - P["main"]["per_decade"]
    P["cloud_matters"] = bool(abs(P["clear_minus_all_per_decade"]) > 0.5)
    P["nov_to_feb"] = analyse(E, "all", pm, (11, 12, 1, 2))
    P["mean_cloud_fraction_dec_jan"] = float(np.nanmean(E["cld"][np.isin(E["months"].month, (12, 1))][:, pm]))
    if not P["invariant_enough"]:
        P["verdict"] = "no plateau verdict (sub-boxes differ by more than 1 % per decade)"
    res["plateau"] = P
    # deserts
    dm, cthr = desert_mask(E)
    D = analyse(E, "clr", dm, tuple(range(1, 13)))
    D["cloud_threshold"] = cthr
    D["all_sky"] = analyse(E, "all", dm, tuple(range(1, 13)))
    lo2 = np.broadcast_to(E["lon"][None, :], dm.shape); la2 = np.broadcast_to(E["lat"][:, None], dm.shape)
    D["regions"] = {k: analyse(E, "clr", dm & f(la2, lo2), tuple(range(1, 13)), with_trends=False) for k, f in DESERT_REG.items()}
    res["deserts"] = D
    # Greenland (secondary)
    gm = box(E, 72.5, 75.5, 316.5, 323.5)
    G = analyse(E, "all", gm, (6, 7)); G["clear_sky"] = analyse(E, "clr", gm, (6, 7)); G["note"] = "secondary; enters no verdict"
    res["greenland"] = G
    # reading
    pv, dv = P["verdict"], D["verdict"]
    stable = lambda v: v.startswith("CERES is stable")
    dark = lambda v: v.startswith("CERES darkens")
    res["reading"] = ("the remainder is not a common-mode change of the record of its own size" if stable(pv) and stable(dv) else
                      "a common-mode change is supported, not proven" if dark(pv) and dark(dv) else
                      "the targets disagree: not invariant to the accuracy needed; no reading" if (stable(pv) and dark(dv)) or (dark(pv) and stable(dv)) else
                      "no reading (at least one target undetermined or without verdict)")
    res["labels"] = {t: [k for k in list(AFTER_VARIANTS) + ["nov_to_feb", "clear_sky", "all_sky"] if k in X and X[k].get("verdict", X[k].get("main") and
                         verdict(X[k]["main"]["per_decade"], X[k]["main"]["ci95_per_decade"])) != X["verdict"]] for t, X in (("plateau", P), ("deserts", D))}
    res["part_B"] = part_b(E)
    return res


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    OD.mkdir(parents=True, exist_ok=True)
    E = load()
    if stage == "verify":
        v = verify(E)
        (OD / "verification.json").write_text(jd(v)); print(jd(v), flush=True)
        print("VERIFY PASSED" if v["passed"] else "VERIFY FAILED", flush=True)
    elif stage == "run":
        vf = OD / "verification.json"
        if not (vf.exists() and json.loads(vf.read_text()).get("passed")):
            raise SystemExit("verification not stored as passed: run the verify stage first")
        res = run(E); res["verification"] = json.loads(vf.read_text())
        (OD / "invariant_targets.json").write_text(jd(res))
        runlog.write(OD, {"inputs": ["data/raw/ceres_ebaf_ed4.2.1", "data/raw/era5_invariant/era5_lsm.nc", "outputs/g42/lidar_closure_global.json"]})
        for t in ("plateau", "deserts", "greenland"):
            X = res[t]; m = X["main"]
            print(f"[{t}] n_cells {X['n_cells']}  D {m['per_decade']:+.2f} +- {m['ci95_per_decade']:.2f} % per decade  ->  {X['verdict']}", flush=True)
        print("reading:", res["reading"], flush=True)
        print("wrote", OD / "invariant_targets.json", flush=True)
    else:
        raise SystemExit("usage: g43_invariant_targets.py verify|run")


if __name__ == "__main__":
    main()
