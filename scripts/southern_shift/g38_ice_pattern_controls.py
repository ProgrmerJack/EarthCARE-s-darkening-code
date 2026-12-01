"""G38: is the link between the southern darkening and the sea-ice retreat carried by the cloud-controlling factors or by a
circulation change common to both? (pre-registered in docs/analysis_plan.md, "G38", 2026-11-12T20:24:20Z)

Units: 12 longitude sectors x 4 seasons of 45-55 S (G34), change 2017-2023 minus 2003-2014 (season-year labels, same season).
  L          = -(relative change of Antarctic sea-ice area of the sector and season) (G34 `delta_ice_same`, sign flipped)
  dC_obs     all-cloud SW cloud effect target (G13/G32, positive = darkening) on the 5-degree boxes centred 47.5 and 52.5 S
  dC_pred    ridge model of the 16 primary members trained Jan 2003-Dec 2015 (G32 fits), predicted from the observed predictors
             (member median per unit; each member kept for the member range)
  dC_res     dC_obs - dC_pred
  dX         ERA5 SST, EIS, WS, omega700, RH700, SSTadv (outputs/g5/ccf5.nc) and v10, msl (data/raw/era5_monthly, 5-degree box means)

Stages (`python scripts/southern_shift/g38_ice_pattern_controls.py verify [1 2 3] [--workers N] | run [--workers N]`):
  verify 1  G32 southern band dObs and dPred (median) of both windows reproduced to 0.01 from the same fits; the box-level
            predictions used here equal the band series behind those numbers. No sector statistic.
  verify 2  G34 units (L, albedo change) and r = 0.6349 from the G34 functions; the 287-combination null machinery reproduces
            G34's committed rotation and season nulls on its own subsets.
  verify 3  the box -> sector -> season-year aggregation against an explicit loop on a synthetic field.
  run       refuses to start unless all three items passed. Writes outputs/g38/ice_pattern_controls.json.
Choices not fixed by the registration are marked CHOICE.
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import itertools, json, sys, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g32_step as g32
import g34_ice_and_evenness as g34
import g21_structural as g21
from g5_ccf_ensemble import month_index
from darkening.config import RAW, OUT
from darkening.grids import land_fraction_1deg
from darkening.stats import zone_weights
from darkening import runlog

warnings.filterwarnings("ignore", category=RuntimeWarning)
OD = OUT / "g38"
DEST = OD / "ice_pattern_controls.json"
G32_JSON = OUT / "g32" / "step.json"
G34_JSON = OUT / "g34" / "ice_and_evenness.json"
SEASONS = g34.SEASONS
YEARS, BEFORE, AFTER = g34.YEARS, g34.BEFORE, g34.WINDOWS["main_2017_2023"]
ROWS_LAT = (-52.5, -47.5)                      # 5-degree box rows lying in 45-55 S
LAND_BOX = g34.LAND_MAX                        # CHOICE: a 5-degree box is ocean if its mean 1-degree land fraction < 0.1
CCF_FIELDS = {"SST": "SST_era5", "EIS": "EIS_era5", "WS": "WS_era5", "omega700": "omega700_era5", "RH700": "RH700_era5", "SSTadv": "SSTadv_era5"}
EXTRA_FIELDS = ("v10", "msl")                  # ERA5 10 m meridional wind and mean sea-level pressure (stored; 850 hPa v is not)
FIELDS = list(CCF_FIELDS) + list(EXTRA_FIELDS)
TOL_G32, TOL_G34, TOL_BOX = 0.01, 5e-4, 1e-9
ALPHA = 0.05


def jdump(o):
    return json.loads(json.dumps(o, default=float))


def load_json():
    return json.loads(DEST.read_text()) if DEST.exists() else {}


def save_json(d):
    OD.mkdir(parents=True, exist_ok=True)
    DEST.write_text(json.dumps(d, indent=1, default=float))


def require():
    v = load_json().get("verification", {})
    bad = [i for i in (1, 2, 3) if not v.get(f"item{i}", {}).get("passed")]
    if bad:
        raise SystemExit(f"stored verification items {bad} have not passed: run `verify` first")


# ------------------------------------------------------------------------------------------------ units
def ice_units():
    """From the G34 functions: L = -dI (4, 12) for the 45-55 S primary belt, main window, same season, and the albedo change dalpha (4, 12)."""
    eb, lf = g34.ebaf(), land_fraction_1deg()
    itimes, iarea = g34.load_ice()
    ice_s = g34.season_table(itimes, iarea)
    yb = (YEARS >= BEFORE[0]) & (YEARS <= BEFORE[1]); w = (YEARS >= AFTER[0]) & (YEARS <= AFTER[1])
    base = ice_s[yb].mean(0)
    dI = np.where(base > 0, (ice_s[w].mean(0) - base) / np.where(base > 0, base, np.nan), np.nan)
    tm, R, S = g34.albedo_units(g34.BELTS["45-55S"], eb, lf)
    s0, y0 = g34.season_year(tm)
    keep = np.array([np.nanmean(S[(s0 == ss) & (y0 >= BEFORE[0]) & (y0 <= BEFORE[1])]) >= g34.INS_MIN for ss in range(4)])
    alpha = g34.season_table(tm, R) / g34.season_table(tm, S)
    da = alpha[w].mean(0) - alpha[yb].mean(0)
    da[~keep] = np.nan; dI[~keep] = np.nan
    return -dI, da, keep


def ocean_weights():
    """(2, 72) cos-latitude weights of the ocean 5-degree boxes of the two rows (CHOICE: box land fraction < 0.1)."""
    lf = land_fraction_1deg().sel(lat=slice(-55, -45))
    lf5 = lf.coarsen(lat=5, lon=5, boundary="trim").mean()
    assert np.allclose(lf5.lat.values, ROWS_LAT) and np.allclose(lf5.lon.values, 2.5 + 5 * np.arange(72)), (lf5.lat.values, lf5.lon.values[:3])
    return (lf5.values < LAND_BOX) * np.cos(np.deg2rad(np.array(ROWS_LAT)))[:, None], lf5.values


def sector_series(arr, wbox):
    """arr (T, 2, 72) -> (T, 12): weighted NaN-aware mean over the ocean boxes of each 30-degree sector (6 boxes of 5 degrees)."""
    out = np.full((arr.shape[0], 12), np.nan)
    for k in range(12):
        x = arr[:, :, 6 * k:6 * k + 6]; w = wbox[:, 6 * k:6 * k + 6][None]
        ok = np.isfinite(x) & (w > 0)
        den = (w * ok).sum((1, 2))
        out[:, k] = np.where(den > 0, (np.where(ok, x, 0.0) * w).sum((1, 2)) / np.where(den > 0, den, 1.0), np.nan)
    return out


def unit_delta(times, arr, wbox):
    """(4 seasons, 12 sectors) mean over season-years 2017-2023 minus mean over 2003-2014 of the complete-block seasonal means
    (CHOICE: nanmean over years, so DJF 2003, which lacks Dec 2002 in the target record, drops out of the DJF baseline)."""
    tab = g34.season_table(times, sector_series(arr, wbox))
    yb = (YEARS >= BEFORE[0]) & (YEARS <= BEFORE[1]); w = (YEARS >= AFTER[0]) & (YEARS <= AFTER[1])
    return np.nanmean(tab[w], 0) - np.nanmean(tab[yb], 0)


# ------------------------------------------------------------------------------------------------ statistics
def corr(a, b):
    return g34.corr(np.asarray(a, float).ravel(), np.asarray(b, float).ravel())


def combos():
    """The 287 non-identity combinations of a sector rotation (0..11) and a season permutation (24)."""
    return [(s, p) for s in range(12) for p in itertools.permutations(range(4)) if not (s == 0 and p == (0, 1, 2, 3))]


def null_L(L, s, p):
    return np.roll(L, s, axis=1)[list(p)]


def corr_test(A, L):
    """r = corr(A, L) and the one-sided p = (1 + #{null r >= r}) / 288 over the 287 combinations applied to L."""
    r = corr(A, L)
    nl = np.array([corr(A, null_L(L, s, p)) for s, p in combos()])
    return {"r": r, "p": float((1 + np.sum(nl >= r)) / (1 + nl.size)), "n_null": int(nl.size)}


def residual(y, X):
    A = np.column_stack([np.ones(len(y)), X]) if X is not None and np.size(X) else np.ones((len(y), 1))
    return y - A @ np.linalg.lstsq(A, y, rcond=None)[0]


def partial(y, l, X):
    """Correlation of the residuals of y and l from regressions on X (columns) with an intercept."""
    ok = np.isfinite(y) & np.isfinite(l) & np.all(np.isfinite(X), 1)
    return corr(residual(y[ok], X[ok]), residual(l[ok], X[ok]))


def category(rp, pp, rr, pr):
    if rr > 0 and pr < ALPHA:
        return "outside the controlling factors"
    if rp > 0 and pp < ALPHA and not pr < ALPHA:
        return "carried by the controlling factors"
    return "neither rule met"


# ------------------------------------------------------------------------------------------------ verification
def verify_1():
    F = g32.fit_members(g32.SPLIT_TR1)
    lat, names = F["lat"], list(F["mem"])
    assert np.allclose(lat.values[[1, 2]], ROWS_LAT), lat.values[:4]
    wlat = zone_weights(lat).values
    times = pd.DatetimeIndex(F["tgt"].time.values)
    keep = times <= pd.Timestamp(g32.LAST_MONTH); tk = times[keep]; base = tk <= pd.Timestamp("2015-12-01")
    years = np.arange(2003, 2025); yidx = tk.year.values; base_years = np.arange(2003, 2016)
    mk = g21.band_masks(lat)["40-60S"]
    obs, ser, mm = g32.per_ccf_series(F, mk, wlat)
    obs = obs[keep] - obs[keep][base].mean()
    ser_t = ser["total"][:, keep] - ser["total"][:, keep][:, base].mean(1, keepdims=True)
    ann = lambda s: np.array([np.nanmean(s[yidx == y]) for y in years])
    yo = ann(obs); yp = np.array([ann(s) for s in ser_t])
    ref = json.loads(G32_JSON.read_text())["A"]["bands"]["40-60S"]["windows"]
    out, ok = {"windows": {}, "n_fits": len(F["fits"]), "tolerance": TOL_G32}, True
    for wn, win in g32.WINDOWS.items():
        d_o = g32.window_stats(yo, years, base_years, win)[0]
        d_p = float(np.median([g32.window_stats(yp[k], years, base_years, win)[0] for k in range(len(names))]))
        c = {"delta_obs": d_o, "delta_obs_g32": ref[wn]["delta_obs"], "delta_pred_median": d_p, "delta_pred_median_g32": ref[wn]["delta_pred_median"]}
        c["pass"] = bool(abs(d_o - c["delta_obs_g32"]) <= TOL_G32 and abs(d_p - c["delta_pred_median_g32"]) <= TOL_G32)
        ok &= c["pass"]; out["windows"][wn] = c
        print(f"VERIFY 1 {wn}: dObs {d_o:+.4f} (G32 {c['delta_obs_g32']:+.4f}) dPred median {d_p:+.4f} (G32 {c['delta_pred_median_g32']:+.4f}) {'PASS' if c['pass'] else 'FAIL'}", flush=True)
    # the box-level predictions used in `run` are the ones behind the band series
    C, Y, _ = g21.postprocess(F["fits"], names, F["Xfull"], F["Xt"], F["ya"].shape)
    dif = max(float(np.nanmax(np.abs(g21.band_series(Y[m], mm, wlat) - ser["total"][k]))) for k, m in enumerate(names))
    both = [(i, j) for i in (1, 2) for j in range(72)]
    nfit = len({(i, j) for i, j, _, _ in F["fits"]} & set(both))
    out["box_vs_band_series_max_abs_diff"] = dif; out["boxes_fitted_rows_47.5_52.5"] = nfit
    out["box_check_pass"] = bool(dif <= TOL_BOX and nfit == 144)
    ok &= out["box_check_pass"]
    print(f"VERIFY 1 box-level predictions vs band series: max |diff| {dif:.2e}; fitted boxes in the two rows {nfit} of 144 -> {'PASS' if out['box_check_pass'] else 'FAIL'}", flush=True)
    out["passed"] = bool(ok)
    return out


def verify_2():
    L, da, keep = ice_units()
    ref = json.loads(G34_JSON.read_text())["A"]["belts"]["45-55S"]["main_2017_2023"]
    ss = ref["same_season"]
    lc, dac = np.full((4, 12), np.nan), np.full((4, 12), np.nan)
    for u in ref["units"]:
        lc[SEASONS.index(u["season"]), u["sector_lon0"] // 30] = -u["delta_ice_same"]
        dac[SEASONS.index(u["season"]), u["sector_lon0"] // 30] = u["delta_alpha"]
    out = {"max_abs_diff_L_vs_g34_units": float(np.nanmax(np.abs(L - lc))), "max_abs_diff_dalpha_vs_g34_units": float(np.nanmax(np.abs(da - dac))),
           "nan_patterns_equal": bool(np.array_equal(np.isfinite(L), np.isfinite(lc)) and np.array_equal(np.isfinite(da), np.isfinite(dac)))}
    r = corr(da, -L)
    out.update({"r": r, "r_g34": ss["r"], "n_units": int((np.isfinite(da) & np.isfinite(L)).sum()), "tolerance_r": TOL_G34})
    print(f"VERIFY 2 G34 units: max |dL| {out['max_abs_diff_L_vs_g34_units']:.2e}, max |d dalpha| {out['max_abs_diff_dalpha_vs_g34_units']:.2e}, "
          f"r {r:.4f} (G34 {ss['r']:.4f}), n {out['n_units']}", flush=True)
    # null machinery: the rotation-only and season-only subsets must equal G34's committed null lists (as sorted sets)
    cb = combos()
    rot = np.array([corr(da, null_L(-L, s, (0, 1, 2, 3))) for s in range(1, 12)])
    per = np.array([corr(da, null_L(-L, 0, p)) for s, p in cb if s == 0])
    out["n_combinations"] = len(cb); out["n_distinct_combinations"] = len({(s, p) for s, p in cb})
    out["null_rotation_max_diff"] = float(np.max(np.abs(np.sort(rot) - np.sort(ss["rotation"]["null_values"]))))
    out["null_season_max_diff"] = float(np.max(np.abs(np.sort(per) - np.sort(ss["season_permutation"]["null_values"]))))
    # dI is -L, so the G34 nulls (applied to dI) are the nulls of corr(da, -L rotated); same combinations as the sign flip commutes with roll/permute
    out["passed"] = bool(out["max_abs_diff_L_vs_g34_units"] < 1e-9 and out["max_abs_diff_dalpha_vs_g34_units"] < 1e-9 and out["nan_patterns_equal"]
                         and abs(r - ss["r"]) <= TOL_G34 and out["n_units"] == 48 and len(cb) == 287 and out["n_distinct_combinations"] == 287
                         and out["null_rotation_max_diff"] < 1e-9 and out["null_season_max_diff"] < 1e-9)
    print(f"VERIFY 2 nulls: {len(cb)} combinations ({out['n_distinct_combinations']} distinct); max diff to G34 rotation nulls {out['null_rotation_max_diff']:.2e}, season nulls {out['null_season_max_diff']:.2e}", flush=True)
    return out


def verify_3():
    """unit_delta against an explicit loop on a synthetic field (random values, NaN holes), no model or controlling-factor data."""
    rng = np.random.default_rng(38)
    times = pd.date_range("2003-01-01", "2024-07-01", freq="MS")
    arr = rng.normal(size=(times.size, 2, 72)); arr[rng.random(arr.shape) < 0.03] = np.nan
    wbox = (rng.random((2, 72)) < 0.8) * np.cos(np.deg2rad(np.array(ROWS_LAT)))[:, None]
    got = unit_delta(times, arr, wbox)
    mon_season = {12: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1, 6: 2, 7: 2, 8: 2, 9: 3, 10: 3, 11: 3}
    def block(s, k, yr):
        months = [(yr - 1, 12), (yr, 1), (yr, 2)] if s == 0 else {1: [(yr, 3), (yr, 4), (yr, 5)], 2: [(yr, 6), (yr, 7), (yr, 8)], 3: [(yr, 9), (yr, 10), (yr, 11)]}[s]
        vals = []
        for (y, m) in months:
            idx = np.where((times.year == y) & (times.month == m))[0]
            if idx.size == 0:
                return np.nan
            num = den = 0.0
            for i in range(2):
                for j in range(6 * k, 6 * k + 6):
                    v = arr[idx[0], i, j]
                    if np.isfinite(v) and wbox[i, j] > 0:
                        num += wbox[i, j] * v; den += wbox[i, j]
            vals.append(num / den if den > 0 else np.nan)
        return float(np.mean(vals))
    worst, n = 0.0, 0
    for s in range(4):
        for k in range(12):
            a = [block(s, k, y) for y in range(AFTER[0], AFTER[1] + 1)]; b = [block(s, k, y) for y in range(BEFORE[0], BEFORE[1] + 1)]
            ref = np.nanmean(a) - np.nanmean(b)
            worst = max(worst, abs(ref - got[s, k]) if np.isfinite(ref) else (0.0 if not np.isfinite(got[s, k]) else 1.0)); n += 1
    out = {"units_compared": n, "max_abs_diff": float(worst), "passed": bool(worst < 1e-10)}
    print(f"VERIFY 3 aggregation vs explicit loop on a synthetic field: {n} units, max |diff| {worst:.2e} -> {'PASS' if out['passed'] else 'FAIL'}", flush=True)
    return out


def verify(items):
    d = load_json(); v = d.get("verification", {})
    for i in items:
        v[f"item{i}"] = jdump({1: verify_1, 2: verify_2, 3: verify_3}[i]())
        print(f"VERIFY ITEM {i} {'PASSED' if v[f'item{i}']['passed'] else 'FAILED'}", flush=True)
        d["verification"] = v; save_json(d)
    runlog.write(OD / "verify_log", {"inputs": ["outputs/g32/step.json", "outputs/g34/ice_and_evenness.json", "outputs/g5/ccf5.nc", "outputs/g5/target5.nc"]},
                 {"stage": "verify", "items": items, "passed": {k: x["passed"] for k, x in v.items()}})
    return all(v[f"item{i}"]["passed"] for i in items)


# ------------------------------------------------------------------------------------------------ run
def era5_box(var, times_ref):
    """ERA5 monthly single-level variable on the 5-degree boxes of rows 52.5 and 47.5 S (mean of the 25 1-degree cells, as g5.to5), months of the target."""
    files = sorted((RAW / "era5_monthly").glob("era5_sl_*.nc"))
    x = xr.open_mfdataset(files, combine="by_coords")[var]
    x = x.rename(valid_time="time", latitude="lat", longitude="lon").sortby("lat").sel(lat=slice(-55, -45)).load()
    x = month_index(x).sel(time=times_ref)
    x = x.coarsen(lat=5, lon=5, boundary="trim").mean()
    assert np.allclose(x.lat.values, ROWS_LAT) and x.lon.size == 72
    return x.transpose("time", "lat", "lon").values.astype(np.float64)


def run():
    t0 = time.time()
    require()
    L, _, keep = ice_units()
    wbox, lf5 = ocean_weights()
    F = g32.fit_members(g32.SPLIT_TR1)
    names = list(F["mem"]); times = pd.DatetimeIndex(F["tgt"].time.values)
    C, Y, _ = g21.postprocess(F["fits"], names, F["Xfull"], F["Xt"], F["ya"].shape)
    rows = [1, 2]
    dC_obs = unit_delta(times, F["ya"][:, rows, :], wbox)
    dC_mem = np.array([unit_delta(times, Y[m][:, rows, :], wbox) for m in names])             # (16, 4, 12)
    dC_pred = np.median(dC_mem, 0); dC_res = dC_obs - dC_pred
    ccf = xr.open_dataset(OUT / "g5" / "ccf5.nc")
    assert np.array_equal(pd.DatetimeIndex(ccf.time.values), times)
    X = {}
    for f, v in CCF_FIELDS.items():
        X[f] = unit_delta(times, ccf[v].sel(lat=list(ROWS_LAT)).transpose("time", "lat", "lon").values.astype(np.float64), wbox)
    for f in EXTRA_FIELDS:
        X[f] = unit_delta(times, era5_box({"v10": "v10", "msl": "msl"}[f], times), wbox)
    # usable units: every quantity finite
    use = np.isfinite(L) & np.isfinite(dC_obs) & np.isfinite(dC_pred) & np.all([np.isfinite(v) for v in X.values()], 0)
    msk = lambda a: np.where(use, a, np.nan)
    L, dC_obs, dC_pred, dC_res = map(msk, (L, dC_obs, dC_pred, dC_res)); dC_mem = np.array([msk(a) for a in dC_mem]); X = {k: msk(v) for k, v in X.items()}
    n_use = int(use.sum())
    res = {"meta": {"prereg": "docs/analysis_plan.md G38, 2026-11-12T20:24:20Z", "units": "12 sectors (lon0 = 30 k) x 4 seasons (DJF, MAM, JJA, SON), 45-55 S, 2017-2023 minus 2003-2014",
                    "rows": list(ROWS_LAT), "box_land_fraction_max": LAND_BOX, "n_ocean_boxes_per_sector": [int((wbox[:, 6 * k:6 * k + 6] > 0).sum()) for k in range(12)],
                    "fields": FIELDS, "extra_fields_source": "data/raw/era5_monthly era5_sl v10 (10 m meridional wind) and msl; 850 hPa v is not stored",
                    "members": names, "workers": g21.WORKERS, "n_fits": len(F["fits"]), "units_sign": "dC positive = darkening; L = -dI positive = ice retreat"}}
    res["n_usable_units"] = n_use
    res["units"] = [{"sector_lon0": 30 * k, "season": SEASONS[s], "used": bool(use[s, k]), "L": float(L[s, k]), "dC_obs": float(dC_obs[s, k]), "dC_pred": float(dC_pred[s, k]),
                     "dC_res": float(dC_res[s, k]), **{f"d{f}": float(X[f][s, k]) for f in FIELDS}} for s in range(4) for k in range(12)]
    # r_obs, r_pred, r_res with nulls; member range
    T = {"r_obs": corr_test(dC_obs, L), "r_pred": corr_test(dC_pred, L), "r_res": corr_test(dC_res, L)}
    mem_t = [corr_test(a, L) for a in (dC_mem[k] for k in range(len(names)))]
    mem_res = [corr_test(msk(dC_obs - dC_mem[k]), L) for k in range(len(names))]
    res["tests"] = T
    cat = category(T["r_pred"]["r"], T["r_pred"]["p"], T["r_res"]["r"], T["r_res"]["p"])
    mcat = [category(a["r"], a["p"], b["r"], b["p"]) for a, b in zip(mem_t, mem_res)]
    res["members"] = {"r_pred": dict(zip(names, [a["r"] for a in mem_t])), "p_pred": dict(zip(names, [a["p"] for a in mem_t])),
                      "r_res": dict(zip(names, [b["r"] for b in mem_res])), "p_res": dict(zip(names, [b["p"] for b in mem_res])), "category": dict(zip(names, mcat)),
                      "range": {"r_pred": [min(a["r"] for a in mem_t), max(a["r"] for a in mem_t)], "r_res": [min(b["r"] for b in mem_res), max(b["r"] for b in mem_res)],
                                "p_pred": [min(a["p"] for a in mem_t), max(a["p"] for a in mem_t)], "p_res": [min(b["p"] for b in mem_res), max(b["p"] for b in mem_res)]},
                      "category_counts": {c: mcat.count(c) for c in sorted(set(mcat))}}
    # per-field correlations and partials
    ok = use.ravel()
    y, l = dC_obs.ravel()[ok], L.ravel()[ok]
    XA = np.column_stack([X[f].ravel()[ok] for f in FIELDS]); X6 = XA[:, :len(CCF_FIELDS)]
    fld = {}
    for i, f in enumerate(FIELDS):
        fld[f] = {"corr_dX_L": corr(XA[:, i], l), "corr_dCobs_dX": corr(y, XA[:, i]), "partial_dCobs_L_given_X": partial(y, l, XA[:, [i]])}
    res["fields"] = fld
    res["partial_given_all_fields"] = partial(y, l, XA)
    res["partial_given_six_ccf_fields_supplementary"] = partial(y, l, X6)
    r_obs = T["r_obs"]["r"]
    below = [f for f in FIELDS if fld[f]["partial_dCobs_L_given_X"] < 0.5 * r_obs]
    all_below = res["partial_given_all_fields"] < 0.5 * r_obs
    common = "no field accounts for it" if not below and not all_below else (
        f"a common field accounts for the link: {', '.join(below)}" + ("; all fields together" if all_below else "") if below else "all fields together (no single field)")
    pre = bool(r_obs > 0 and T["r_obs"]["p"] < ALPHA)
    res["verdicts"] = {"precondition_r_obs_positive_p_below_0.05": pre, "controlling_factor_verdict": cat if pre else "not evaluated: precondition not met",
                       "controlling_factor_verdict_if_precondition_ignored": cat, "common_field_verdict": common if pre else "not evaluated: precondition not met",
                       "common_field_verdict_if_precondition_ignored": common, "fields_with_partial_below_half_r_obs": below, "all_fields_partial_below_half_r_obs": bool(all_below),
                       "half_r_obs": 0.5 * r_obs, "member_dependent": bool(any(c != cat for c in mcat)),
                       "prior": "the ice pattern is outside the controlling factors; no field accounts for it"}
    res["approach_wrong_checks"] = {"fewer_than_40_usable_units": bool(n_use < 40), "n_usable_units": n_use,
                                    "whole_record_model_not_reproducing_g32_band_values": not load_json()["verification"]["item1"]["passed"],
                                    "member_spread_changes_verdict": res["verdicts"]["member_dependent"]}
    # means
    mean = lambda a, ax: [float(v) for v in np.nanmean(a, ax)]
    q = {"dC_obs": dC_obs, "dC_pred": dC_pred, "dC_res": dC_res, "L": L, **{f"d{f}": X[f] for f in FIELDS}}
    res["sector_means"] = {"lon0": [30 * k for k in range(12)], **{k: mean(v, 0) for k, v in q.items()}}
    res["season_means"] = {"season": list(SEASONS), **{k: mean(v, 1) for k, v in q.items()}}
    # within each season (12 units each)
    ws = {}
    for s in range(4):
        yy, ll = dC_obs[s], L[s]
        okk = np.isfinite(yy) & np.isfinite(ll)
        Xs = {f: X[f][s] for f in FIELDS}
        d = {"n_units": int(okk.sum()), "r_obs": corr(dC_obs[s], L[s]), "r_pred": corr(dC_pred[s], L[s]), "r_res": corr(dC_res[s], L[s]), "fields": {}}
        for f in FIELDS:
            d["fields"][f] = {"corr_dX_L": corr(Xs[f], ll), "corr_dCobs_dX": corr(yy, Xs[f]), "partial_dCobs_L_given_X": partial(yy, ll, Xs[f][:, None])}
        d["partial_given_all_fields"] = partial(yy, ll, np.column_stack([Xs[f] for f in FIELDS])) if okk.sum() > len(FIELDS) + 2 else None
        ws[SEASONS[s]] = d
    res["within_season"] = ws
    res["verification"] = load_json()["verification"]
    res["meta"]["wall_seconds"] = time.time() - t0
    dd = load_json(); dd.update(jdump(res)); save_json(dd)
    runlog.write(OD, {"inputs": ["outputs/g5/ccf5.nc", "outputs/g5/target5.nc", "outputs/g34/ice_and_evenness.json", "data/raw/oisst_icec", "data/raw/ceres_ebaf_ed4.2.1", "data/raw/era5_monthly"]},
                 {"stage": "run", "wall_seconds": time.time() - t0, "workers": g21.WORKERS})
    print(f"n usable units {n_use}")
    for k, v in T.items():
        print(f"{k} {v['r']:+.4f} p {v['p']:.4f}")
    print("member range", res["members"]["range"], res["members"]["category_counts"])
    for f in FIELDS:
        print(f, {k: round(v, 3) for k, v in fld[f].items()})
    print("partial all", res["partial_given_all_fields"], "six ccf", res["partial_given_six_ccf_fields_supplementary"])
    print(json.dumps(res["verdicts"], indent=1))
    print(f"wrote {DEST} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    args = list(sys.argv[1:])
    if "--workers" in args:
        i = args.index("--workers"); del args[i:i + 2]
    stage = args[0] if args else ""
    if stage == "verify":
        items = [int(a) for a in args[1:]] or [1, 2, 3]
        raise SystemExit(0 if verify(items) else 1)
    elif stage == "run":
        run()
    else:
        raise SystemExit("usage: g38_ice_pattern_controls.py verify [1 2 3] [--workers N] | run [--workers N]")
