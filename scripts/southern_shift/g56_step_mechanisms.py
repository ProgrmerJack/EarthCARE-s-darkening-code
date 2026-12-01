"""G56: what changed in the southern clouds at the 2015-16 step? (pre-registered in docs/analysis_plan.md, "G56", 2026-11-17T18:33:03Z)

Records (all monthly, band means over ocean = land fraction < 0.1):
  MISR   MIL3MCOD cloud-top-height x optical-depth histograms (data/extract/misr_cod, rows 30-70 S): ocean 40-60 S only (the file has no northern or tropical rows).
  LIDAR  CALIOP occ3 (data/extract/calipso_occ3_{n,d}, 2006-06..): opaque and transparent cloud by height, F_op, F_tr; day and night; 40-60 S, 40-60 N, 20 S-20 N.
  LWCRE  EBAF LW cloud effect (toa_cre_lw_mon = toa_lw_clr_t_mon - toa_lw_all_mon, identity checked; the clr_c version differs by up to 27 W m-2 on the globe); three bands. SYN1deg is not used: the SYN1deg extract on disk is
         30 S-30 N and has SW only; EBAF has no day/night split.
  MW     RSS cloud liquid water (LWP) and rain rate, relative anomaly in % of the band mean (g45.band_water): pair = mean of AMSR2 and GMI on their common
         boxes and months (from 2014-03); AMSR2 alone (2012-07..), GMI alone and F17 (2006-12..) reported apart.
Choices not fixed by the registration are marked CHOICE.
Quantities and sign convention: x in percentage points (MISR, lidar: share of all retrieved cloud, F_op/F_tr share of columns), W m-2 (LWCRE) or % (MW).
  MISR  (height class h) x (OD class k): 100 x counts(h, k) / counts(all heights, OD bins 1-7); h in low (hbin 1-6), mid (7-9), high (10-15), above3 (7-15), all (0-15);
        k in thin (OD < 3.6, odbin 1-3), mid (3.6-23, 4-5), thick (> 23, 6-7). CHOICE: normalised by all retrieved cloud so that the classes add up.
  LIDAR 100 x opaque (WO+IO+UO) or transparent (WT+IT+UT) samples of layers 0-3 / 3-7 / 7-12 km over all cloud samples; F_op = 100 TA0/N; F_tr = 100 (CFLB - TA0)/N
        (CFLB = max(CFMAX, TA0) per cell, G36 proxy). Band sums of integer counts, ratio of sums.
Steps: before 2011-01..2015-12, after 2017-01..2019-12 (g36.step on the deseasonalised monthly series, deseasonalised with the calendar-month means of the
  record 2003-01 (or its start)..2022-12), and jointly a linear trend plus a step at 2016-01 over the same record (OLS, interval inflated by sqrt((1+r)/(1-r)), r the
  lag-1 of the residuals floored at 0).
Size needed (the change of x that corresponds to -1 % of the band-mean reflected SW):
  MISR, lidar, LWCRE: D = -1 / b, b = slope of the EBAF band reflected-SW anomaly (% of its 2003-2015 mean) on the anomaly of x, deseasonalised and detrended over
        record start..2015-12 (g42.regress_detrended: the G36/G42 way); defensible only if |b| > its 95 % interval. A conservative size 1/(|b| + interval) is also stored.
        CHOICE: errors in x bias b toward zero and D away from zero, so the point D is anti-conservative; both are reported, the registered gate uses the point value.
  MW LWP: D = -0.01 Sbar / ((5/6) K) as a relative change of L, with K = 3 x G24 (S K / 3) in W m-2 per unit ln tau, K from 29.6 (measured) to 57.6 (analytic); the
        smaller size (K = 57.6) is used for the gate, G26's chain x_tau = x_N/3 + 5 x_L/6.
  MW rain rate: no derivation exists in the project (no rain-to-SW sensitivity): "cannot decide" by rule.
Stages (`python scripts/southern_shift/g56_step_mechanisms.py verify | power | run`):
  verify  data loaders against G11, G42, G45; estimators on synthetic series; no step of a real record.
  power   per quantity (primary region 40-60 S gates; the others are reported): AR(1) noise from the record start..2015-12 residuals only, 2000 simulations of the
          step half-width, size needed; testable / cannot decide. Reads no value after 2015-12 except availability masks.
  run     steps only for testable quantities; refuses for the others.
Output: outputs/g56/{verification,power,steps}.json, series.csv, run_log.json
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, sys, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy.signal import lfilter

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g11_misr_cth as g11
import g26_microwave_lwp as g26
import g34_ice_and_evenness as g34
import g36_lidar_step as g36
import g42_lidar_closure_global as g42
import g45_joint_budget as g45
import g46_water_arbitration as g46
from g5_ccf_ensemble import month_index
from darkening.config import OUT, ROOT, RAW
from darkening.grids import land_fraction_1deg
from darkening import runlog

warnings.filterwarnings("ignore")
EX = ROOT / "data" / "extract"
OD = OUT / "g56"
SERIES = OD / "series.csv"
MASTER = pd.date_range("2002-07-01", "2022-12-01", freq="MS")
MON = MASTER.month.values
REC_START = pd.Timestamp("2003-01-01")
PRE_END = pd.Timestamp("2015-12-01")
BEFORE = ("2011-01-01", "2015-12-01")
AFTER = ("2017-01-01", "2019-12-01")
STEP_AT = pd.Timestamp("2016-01-01")
REGIONS = {"S": (-60.0, -40.0), "N": (40.0, 60.0), "T": (-20.0, 20.0)}
PRIMARY = "S"
LF_MAX = 0.1
NSIM = 2000
SEED = 20261117
LOW, MID, HIGH = slice(0, 3), slice(3, 7), slice(7, 12)
HCLS = {"low": [1, 2, 3, 4, 5, 6], "mid": [7, 8, 9], "high": [10, 11, 12, 13, 14, 15], "above3": list(range(7, 16)), "all": list(range(16))}
OCLS = {"thin": [1, 2, 3], "mid": [4, 5], "thick": [6, 7]}
HLAY = {"low": LOW, "mid": MID, "high": HIGH}
SENS = ("pair", "amsr2", "gmi", "f17")
K_FACTOR = 5.0 / 6.0
EBAF_FILE = RAW / "ceres_ebaf_ed4.2.1" / "CERES_EBAF_Edition4.2.1_200003-202605.nc"


def jd(o):
    def conv(x):
        if isinstance(x, (np.floating, float)):
            return None if not np.isfinite(x) else float(x)
        if isinstance(x, (np.integer,)):
            return int(x)
        if isinstance(x, (np.bool_,)):
            return bool(x)
        if isinstance(x, np.ndarray):
            return [conv(v) for v in x.tolist()]
        if isinstance(x, dict):
            return {str(k): conv(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [conv(v) for v in x]
        return x
    return conv(o)


def load_json(name):
    p = OD / name
    return json.loads(p.read_text()) if p.exists() else {}


def save_json(name, d):
    OD.mkdir(parents=True, exist_ok=True)
    (OD / name).write_text(json.dumps(jd(d), indent=1))


# ------------------------------------------------------------------------------------------------ data: monthly series
def ebaf_series(lf1):
    """EBAF ocean band means (cos-lat weights, 1-degree rows with centres in [lo, hi], land fraction < 0.1): reflected SW, LW cloud effect, insolation."""
    d = xr.open_dataset(EBAF_FILE)
    sel = d[["toa_sw_all_mon", "toa_lw_all_mon", "toa_lw_clr_t_mon", "toa_cre_lw_mon", "solar_mon"]].sel(time=slice("2002-07-01", "2022-12-31")).load()
    sel = month_index(sel)
    assert pd.DatetimeIndex(sel.time.values).equals(MASTER), "EBAF months are not the master index"
    lat, lon = sel.lat.values, sel.lon.values
    assert np.array_equal(lat, lf1.lat.values) and np.array_equal(lon, lf1.lon.values)
    cre_id = float(np.nanmax(np.abs((sel.toa_lw_clr_t_mon - sel.toa_lw_all_mon) - sel.toa_cre_lw_mon).values))
    out = {}
    for r, (lo, hi) in REGIONS.items():
        w = np.cos(np.deg2rad(lat))[:, None] * ((lat >= lo) & (lat <= hi))[:, None] * (lf1.values < LF_MAX)
        den = w.sum()
        for name, v in (("SW", sel.toa_sw_all_mon), ("LWCRE", sel.toa_cre_lw_mon), ("SOL", sel.solar_mon)):
            out[f"{name}@{r}"] = pd.Series((v.values * w).sum((1, 2)) / den, index=MASTER)
    return out, cre_id


def lidar_sums(lf_cache=None):
    """Band sums of integer counts per month and lighting: N, TA0, CFLB, OP_h, TR_h (h = low, mid, high). Months without a file are NaN."""
    out = {}
    for light, tag in (("night", "n"), ("day", "d")):
        files = {pd.Timestamp(p.stem[-7:] + "-01"): p for p in sorted((EX / f"calipso_occ3_{tag}").glob(f"calipso_occ3_{tag}_????-??.nc"))}
        first = xr.open_dataset(next(iter(files.values())))
        lat, lon = first.lat.values, first.lon.values
        first.close()
        lf = g36.lidar_land_fraction(lat, lon) if lf_cache is None else lf_cache
        masks = {r: g42.cell_mask(lat, lon, lf, lo, hi) for r, (lo, hi) in REGIONS.items()}
        fields = ("N", "TA0", "CFMAX", "WT", "WO", "IT", "IO", "UT", "UO")
        for r in REGIONS:
            for k in ("N", "TA0", "CFLB") + tuple(f"{a}_{h}" for a in ("OP", "TR") for h in HLAY):
                out[f"SUM|{k}|{tag}@{r}"] = pd.Series(np.nan, index=MASTER)
        for t, p in files.items():
            if t not in MASTER:
                continue
            with xr.open_dataset(p) as d:
                assert np.array_equal(d.lat.values, lat) and np.array_equal(d.lon.values, lon)
                v = {f: d[f].isel(time=0).values.astype(np.int64) for f in fields}
            op = v["WO"] + v["IO"] + v["UO"]
            tr = v["WT"] + v["IT"] + v["UT"]
            cflb = np.maximum(v["CFMAX"], v["TA0"])
            for r, m in masks.items():
                out[f"SUM|N|{tag}@{r}"][t] = v["N"][m].sum()
                out[f"SUM|TA0|{tag}@{r}"][t] = v["TA0"][m].sum()
                out[f"SUM|CFLB|{tag}@{r}"][t] = cflb[m].sum()
                for h, sl in HLAY.items():
                    out[f"SUM|OP_{h}|{tag}@{r}"][t] = op[m][:, sl].sum()
                    out[f"SUM|TR_{h}|{tag}@{r}"][t] = tr[m][:, sl].sum()
        print(f"lidar {light}: {len(files)} files", flush=True)
    return out


def lidar_quantities(sums):
    out = {}
    for tag in ("n", "d"):
        for r in REGIONS:
            g = lambda k: sums[f"SUM|{k}|{tag}@{r}"]
            cl = sum(g(f"{a}_{h}") for a in ("OP", "TR") for h in HLAY)
            out[f"L_Fop|{tag}@{r}"] = 100 * g("TA0") / g("N")
            out[f"L_Ftr|{tag}@{r}"] = 100 * (g("CFLB") - g("TA0")) / g("N")
            for h in HLAY:
                out[f"L_op_{h}|{tag}@{r}"] = 100 * g(f"OP_{h}") / cl
                out[f"L_tr_{h}|{tag}@{r}"] = 100 * g(f"TR_{h}") / cl
    return out


def misr_files():
    return {pd.Timestamp(p.stem[-6:] + "01"): p for p in sorted((EX / "misr_cod").glob("misr_cod_??????.nc"))}


def misr_hist_sums(path, lf1, ocean=True, band=(-60.0, -40.0)):
    """Counts (16 height bins x 8 OD bins) of the band cells, ocean only (land fraction < 0.1) or all cells (G11 check)."""
    with xr.open_dataset(path) as d:
        h = d.hist.sel(lat=slice(*band)).isel(time=0)
        lf = lf1.sel(lat=h.lat, lon=h.lon, method="nearest")
        assert np.allclose(lf.lat.values, h.lat.values) and np.allclose(lf.lon.values, h.lon.values)
        v = h.values.astype(np.float64)
    if ocean:
        v = v[lf.values < LF_MAX]
    else:
        v = v.reshape(-1, 16, 8)
    return v.sum(0)


def misr_series(lf1):
    files = misr_files()
    keys = [f"{h}|{k}" for h in HCLS for k in OCLS]
    out = {f"MISR_{k}@S": pd.Series(np.nan, index=MASTER) for k in keys}
    cnt = pd.Series(np.nan, index=MASTER)
    for t, p in files.items():
        if t not in MASTER:
            continue
        H = misr_hist_sums(p, lf1)
        den = H[:, 1:].sum()
        cnt[t] = den
        for h, hb in HCLS.items():
            for k, ob in OCLS.items():
                out[f"MISR_{h}|{k}@S"][t] = 100 * H[np.ix_(hb, ob)].sum() / den
    return out, cnt


def gmi_rain_cache():
    """GMI rain rate on the 5-degree boxes (sensor 'gmi' of box5_extra.nc layout), read with g26's own reader; cached in outputs/g56/gmi_rain.nc."""
    p = OD / "gmi_rain.nc"
    if p.exists():
        return xr.open_dataset(p).load()["R"]
    R = np.full((g26.NT, 24, 72), np.nan, np.float32)
    for ti, t in enumerate(g26.MASTER):
        if g26.file_for("gmi", t.year, t.month).exists():
            _, r, _ = g26.read_month("gmi", t.year, t.month)
            R[ti] = g26.to_boxes(r[g26.ROWS])[0]
    out = xr.DataArray(R[None], dims=("sensor", "time", "lat", "lon"), coords={"sensor": ["gmi"], "time": g26.MASTER, "lat": g26.LAT5, "lon": g26.LON5}, name="R")
    OD.mkdir(parents=True, exist_ok=True)
    out.to_dataset().to_netcdf(p)
    return out


def rain_wd():
    d = xr.open_dataset(OUT / "g26" / "box5.nc").load()
    de = xr.open_dataset(OUT / "g46" / "box5_extra.nc").load()
    t = pd.to_datetime(d.time.values)
    Wd = {}
    for s in ("f17", "amsr2"):
        R = d["R"].sel(sensor=s).values.astype(float)
        pres = d["present"].sel(sensor=s).values.astype(bool)
        R[~pres] = np.nan
        Wd[s] = (t, R, pres)
    Wd["gmi"] = g46.entry(xr.Dataset({"W": gmi_rain_cache(), "present": de["present"].sel(sensor=["gmi"])}), "gmi")
    return Wd


def mw_series(Wd, lat, lo, hi, tag):
    """AMSR2, GMI, F17 and the pair (mean of AMSR2 and GMI on their common boxes), relative anomaly in %; keys MW<tag>_<sensor>."""
    out = {}
    t1 = "2022-12-01"
    spec = {"f17": ("2006-12-01", (2007, 2022)), "amsr2": ("2012-07-01", (2013, 2022)), "gmi": ("2014-03-01", (2015, 2022))}
    for s, (t0, base) in spec.items():
        ser, nb, mw = g45.band_water(Wd, lat, lo, hi, t0, t1, s, base)
        out[s] = (100 * ser, nb)
    box = g45.valid_boxes(Wd, "amsr2", "2014-03-01", t1) & g45.valid_boxes(Wd, "gmi", "2014-03-01", t1)
    a, nb, _ = g45.band_water(Wd, lat, lo, hi, "2014-03-01", t1, "amsr2", (2015, 2022), boxes=box)
    b, _, _ = g45.band_water(Wd, lat, lo, hi, "2014-03-01", t1, "gmi", (2015, 2022), boxes=box)
    out["pair"] = (100 * (a + b) / 2, int((box & ((lat > lo) & (lat < hi))[:, None]).sum()))
    return {f"{tag}_{s}": v[0].reindex(MASTER) for s, v in out.items()}, {f"{tag}_{s}": v[1] for s, v in out.items()}


def build_all(force=False):
    if SERIES.exists() and not force:
        return pd.read_csv(SERIES, index_col=0, parse_dates=True)
    t0 = time.time()
    lf1 = land_fraction_1deg()
    S = {}
    eb, cre_id = ebaf_series(lf1)
    S.update(eb)
    print(f"EBAF done; max |(clr-all) - toa_cre_lw_mon| = {cre_id:.3g}", flush=True)
    sums = lidar_sums()
    S.update(sums)
    S.update(lidar_quantities(sums))
    ms, cnt = misr_series(lf1)
    S.update(ms)
    S["MISR_counts@S"] = cnt
    Wd, lat = g46.load_Wd(extra=True)
    Rd = rain_wd()
    nbox = {}
    for r, (lo, hi) in REGIONS.items():
        for name, W in (("MWLWP", Wd), ("MWRAIN", Rd)):
            ss, nb = mw_series(W, lat, lo, hi, name)
            S.update({f"{k}@{r}": v for k, v in ss.items()})
            nbox.update({f"{k}@{r}": v for k, v in nb.items()})
    df = pd.DataFrame(S).reindex(MASTER)
    OD.mkdir(parents=True, exist_ok=True)
    df.to_csv(SERIES, float_format="%.17g")
    save_json("series_meta.json", {"n_boxes": nbox, "ebaf_cre_identity_max_abs_diff": cre_id, "columns": list(df.columns), "seconds": time.time() - t0})
    print(f"series built: {df.shape[1]} columns, {time.time() - t0:.0f} s", flush=True)
    return pd.read_csv(SERIES, index_col=0, parse_dates=True)


# ------------------------------------------------------------------------------------------------ estimators
def dse_np(y, mon=MON):
    """Deseasonalise along the last axis with calendar-month means of the finite values (as g36.dse on a series with gaps)."""
    y = np.asarray(y, float)
    out = y.copy()
    for m in range(1, 13):
        sel = mon == m
        if sel.any():
            mu = np.nanmean(y[..., sel], axis=-1, keepdims=True)
            out[..., sel] = y[..., sel] - mu
    return out


def windows_idx(index):
    b = (index >= BEFORE[0]) & (index <= BEFORE[1])
    a = (index >= AFTER[0]) & (index <= AFTER[1])
    return b, a


def window_step(y, index):
    """y: deseasonalised monthly values on `index`. Returns g36.step on the registered windows."""
    b, a = windows_idx(index)
    return g36.step(y[b], y[a])


def joint_step(y, index, return_trend=False):
    """OLS of y on [1, t(years), 1(t >= 2016-01)] on the finite months; interval of the step coefficient 1.96 se x sqrt((1+r)/(1-r)), r lag-1 of the residuals (>= 0)."""
    t = (index.year.values - 2003) + (index.month.values - 1) / 12.0
    H = (index >= STEP_AT).astype(float)
    ok = np.isfinite(y)
    n = int(ok.sum())
    if n < 8 or H[ok].sum() < 3 or (1 - H[ok]).sum() < 3:
        return {"step": np.nan, "ci95": np.nan, "n": n}
    X = np.column_stack([np.ones(n), t[ok], H[ok]])
    beta, *_ = np.linalg.lstsq(X, y[ok], rcond=None)
    res = y[ok] - X @ beta
    full = np.full(y.size, np.nan)
    full[ok] = res
    pr = np.isfinite(full[:-1]) & np.isfinite(full[1:])
    r = float(np.corrcoef(full[:-1][pr], full[1:][pr])[0, 1]) if pr.sum() > 3 else 0.0
    r = max(r, 0.0)
    s2 = (res ** 2).sum() / (n - 3)
    cov = s2 * np.linalg.inv(X.T @ X)
    se = float(np.sqrt(cov[2, 2]) * np.sqrt((1 + r) / (1 - r)))
    o = {"step": float(beta[2]), "ci95": 1.96 * se, "n": n, "r1_resid": r}
    if return_trend:
        o["trend_per_decade"] = float(10 * beta[1])
    return o


def ar1_noise_params(pre):
    """pre: Series (index MASTER up to PRE_END, NaN gaps). Residual of calendar-month means and a linear trend; returns sigma (dof-corrected), phi (lag-1, floored at 0, capped 0.95), n, dof."""
    idx = pre.index
    y = pre.values.astype(float)
    ok = np.isfinite(y)
    n = int(ok.sum())
    if n < 12:
        return None
    mons = np.unique(idx.month.values[ok])
    d = dse_np(y, idx.month.values)
    t = np.arange(y.size, dtype=float)
    p = np.polyfit(t[ok], d[ok], 1)
    res = np.full(y.size, np.nan)
    res[ok] = d[ok] - np.polyval(p, t[ok])
    dof = n - mons.size - 1
    if dof < 5:
        return {"n": n, "dof": dof, "sigma": np.nan, "phi": np.nan}
    sigma = float(np.sqrt(np.nansum(res ** 2) / dof))
    pr = np.isfinite(res[:-1]) & np.isfinite(res[1:])
    phi = float(np.corrcoef(res[:-1][pr], res[1:][pr])[0, 1]) if pr.sum() > 3 else 0.0
    phi = min(max(phi, 0.0), 0.95)
    return {"n": n, "dof": dof, "sigma": sigma, "phi": phi}


def ar1_sim(rng, nsim, T, sigma, phi, burn=60):
    eps = rng.standard_normal((nsim, T + burn))
    x = lfilter([sigma * np.sqrt(1 - phi ** 2)], [1.0, -phi], eps, axis=1)
    x[:, :burn] = x[:, :burn]
    return x[:, burn:]


def simulate_halfwidths(rng, index, avail, sigma, phi, nsim=NSIM):
    """Median 95 % half-width of the window step and of the joint step for AR(1) noise on the real availability mask."""
    X = ar1_sim(rng, nsim, index.size, sigma, phi)
    X[:, ~avail] = np.nan
    D = dse_np(X, index.month.values)
    hw_w = np.full(nsim, np.nan)
    hw_j = np.full(nsim, np.nan)
    for i in range(nsim):
        hw_w[i] = window_step(D[i], index)["ci95"]
        hw_j[i] = joint_step(D[i], index)["ci95"]
    return hw_w, hw_j


# ------------------------------------------------------------------------------------------------ size needed
def regress_sensitivity(x, sw, rec0):
    """b = slope of the reflected-SW anomaly (% of its pre-2016 mean) on x, deseasonalised and detrended, record start..2015-12 (G42's regression)."""
    xp, sp = x.loc[:PRE_END].copy(), sw.loc[:PRE_END].copy()
    mu = float(sp.loc[rec0:PRE_END].mean())
    xa = pd.Series(dse_np(xp.values, xp.index.month.values), index=xp.index)
    sa = pd.Series(100 * dse_np(sp.values, sp.index.month.values) / mu, index=sp.index)
    r = g42.regress_detrended(sa, xa, period=(rec0.year, PRE_END.year))
    return r, mu


def derive_size(key, df, rec0):
    base, region = key.split("@")
    sw = df[f"SW@{region}"]
    if base.startswith("MWRAIN"):
        return {"kind": "none", "defensible": False, "note": "no rain-rate to reflected-SW sensitivity exists in the project; cannot decide by rule"}
    if base.startswith("MWLWP"):
        k = json.loads((OUT / "g24" / "property_budget.json").read_text())["verification_item4_K_and_SK_over_3"]["40-60S" if region != "N" else "40-60N"]
        K_meas, K_ana = 3 * k["S_K_over_3_measured_W_m2_per_unit_lnNd"], 3 * k["S_K_over_3_analytic_W_m2_per_unit_lnNd"]
        mu = float(sw.loc[rec0:PRE_END].mean())
        if region == "T":
            return {"kind": "none", "defensible": False, "note": "no K for the tropics in the project"}
        d = lambda K: -100.0 * 0.01 * mu / (K_FACTOR * K)
        return {"kind": "G26_chain", "K_measured": K_meas, "K_analytic": K_ana, "Sbar_W_m2": mu, "D_for_K_analytic_pct": d(K_ana), "D_for_K_measured_pct": d(K_meas),
                "D": d(K_ana), "D_conservative": d(K_ana), "defensible": True,
                "note": "-1 % of reflected SW = -0.01 Sbar through (5/6) K per unit ln L; the smaller size (analytic K) is used"}
    r, mu = regress_sensitivity(df[key], sw, rec0)
    b, ci = r["slope"], r["ci95"]
    ok = abs(b) > ci
    out = {"kind": "regression_on_EBAF_SW", "Sbar_W_m2": mu, "b_pct_per_unit": b, "b_ci95": ci, "n_months": r["n"], "r2": r["r2"], "defensible": bool(ok)}
    if ok:
        out["D"] = -1.0 / b
        out["D_conservative"] = -float(np.sign(b)) / (abs(b) + ci)
        out["note"] = "D = -1/b: change of x that goes with -1 % of the band reflected SW (pre-2016 regression)"
    else:
        out["note"] = "the sensitivity interval includes zero: no defensible size"
    return out


# ------------------------------------------------------------------------------------------------ quantity list
def quantity_bases(df):
    bases = []
    for c in df.columns:
        if c.startswith(("SUM|", "SW@", "SOL@", "MISR_counts")):
            continue
        b, r = c.split("@")
        if b not in bases:
            bases.append(b)
    return bases


def power_one(key, df, rng):
    s = df[key]
    fin = s.loc[REC_START:].dropna()
    if fin.empty:
        return {"key": key, "testable": False, "reason": "no data"}
    rec0 = max(fin.index[0], REC_START)
    index = MASTER[MASTER >= rec0]
    pre = s.loc[rec0:PRE_END]
    npar = ar1_noise_params(pre)
    avail = np.isfinite(s.loc[rec0:].values)
    b, a = windows_idx(index)
    o = {"key": key, "record_start": str(rec0.date()), "n_pre_months": int(np.isfinite(pre.values).sum()),
         "n_before_window": int((avail & b).sum()), "n_after_window": int((avail & a).sum()), "noise": npar}
    if npar is None or not np.isfinite(npar["sigma"]):
        return o | {"testable": False, "reason": "fewer than 12 (or dof < 5) pre-2016 months: noise cannot be estimated", "hw_window_median": None}
    if o["n_before_window"] < 12 or o["n_after_window"] < 12:
        return o | {"testable": False, "reason": "fewer than 12 months in a window", "hw_window_median": None}
    hw_w, hw_j = simulate_halfwidths(rng, index, avail, npar["sigma"], npar["phi"])
    o["hw_window_median"] = float(np.nanmedian(hw_w))
    o["hw_window_p10_p90"] = [float(np.nanpercentile(hw_w, 10)), float(np.nanpercentile(hw_w, 90))]
    o["hw_joint_median"] = float(np.nanmedian(hw_j))
    o["n_sim"] = NSIM
    sz = derive_size(key, df, rec0)
    o["size"] = sz
    if not sz["defensible"]:
        return o | {"testable": False, "reason": sz["note"]}
    D = abs(sz["D"])
    o["size_needed_abs"] = D
    o["testable_point"] = bool(o["hw_window_median"] < D)
    o["testable_conservative"] = bool(o["hw_window_median"] < abs(sz["D_conservative"]))
    o["testable_joint"] = bool(o["hw_joint_median"] < D)
    o["testable"] = o["testable_point"]
    o["reason"] = f"half-width {o['hw_window_median']:.4g} {'<' if o['testable'] else '>='} size needed {D:.4g}"
    return o


# ------------------------------------------------------------------------------------------------ verification
def synth_check(rng):
    out = {}
    idx = MASTER[MASTER >= REC_START]
    mon = idx.month.values
    seas = 3.0 * np.sin(2 * np.pi * (mon - 1) / 12.0)
    H = (idx >= STEP_AT).astype(float)
    t = (idx.year.values - 2003) + (mon - 1) / 12.0
    # 1. noiseless: step and trend recovered exactly by the joint fit; window step equals the mean difference
    y = -0.7 * H + 0.05 * t
    j = joint_step(y, idx, return_trend=True)
    out["noiseless_joint_step"] = {"step": j["step"], "imposed": -0.7, "trend_per_decade": j["trend_per_decade"], "trend_imposed": 0.5,
                                   "pass": bool(abs(j["step"] + 0.7) < 1e-9 and abs(j["trend_per_decade"] - 0.5) < 1e-9)}
    # with a seasonal cycle and the calendar-month deseasonalisation, a trend leaks its within-year sawtooth into the "seasonal" part: expected change < 0.01 (documented, not hidden)
    d = dse_np(seas + y, mon)
    jd_ = joint_step(d, idx, return_trend=True)
    out["noiseless_joint_step_after_dse"] = {"step": jd_["step"], "imposed": -0.7, "deviation": jd_["step"] + 0.7, "pass": bool(abs(jd_["step"] + 0.7) < 0.01)}
    w = window_step(d, idx)
    # window step with the same trend: expected = mean(after) - mean(before) of d (exact arithmetic)
    b, a = windows_idx(idx)
    exp = float(d[a].mean() - d[b].mean())
    out["noiseless_window_step"] = {"step": w["step"], "expected_arithmetic": exp, "pass": bool(abs(w["step"] - exp) < 1e-12)}
    # 2. own deseasonaliser equals g36.dse on a gapped series
    yy = rng.standard_normal(idx.size)
    yy[rng.random(idx.size) < 0.1] = np.nan
    ref = g36.dse(pd.Series(yy, index=idx)).values
    out["dse_equals_g36"] = {"max_abs_diff": float(np.nanmax(np.abs(ref - dse_np(yy, mon)))), "pass": bool(np.nanmax(np.abs(ref - dse_np(yy, mon))) < 1e-12)}
    # 3. coverage of both intervals for the imposed step (AR(1) phi 0.5, no trend for the window step; trend 0.3 per decade for the joint fit)
    cov_w, cov_j, nn = 0, 0, 600
    hw_w_all, hw_j_all = [], []
    step_true = -0.4
    for _ in range(nn):
        x = ar1_sim(rng, 1, idx.size, 1.0, 0.5)[0]
        base = x + seas
        # window step: imposed shift is a step at 2016-01 with no trend; true window difference = step (months equally represented)
        yw = dse_np(base + step_true * H, mon)
        sw = window_step(yw, idx)
        cov_w += abs(sw["step"] - step_true) <= sw["ci95"]
        hw_w_all.append(sw["ci95"])
        yj = dse_np(base + step_true * H + 0.03 * t, mon)
        sj = joint_step(yj, idx)
        cov_j += abs(sj["step"] - step_true) <= sj["ci95"]
        hw_j_all.append(sj["ci95"])
    nom = 0.95 - 2 * np.sqrt(0.95 * 0.05 / nn)
    out["coverage"] = {"n_trials": nn, "phi": 0.5, "window_step": cov_w / nn, "joint_step": cov_j / nn, "nominal_minus_2sd": nom,
                       "note": "G35's estimator was reported at 0.905 for the same AR(1); the window interval under-covers and the labels must say so",
                       "pass_report_only": True}
    # 4. half-width machinery: white noise, windows of 60 and 36 months, no gaps: analytic half-width 1.96 sigma sqrt(1/60 + 1/36)
    sim_w, _ = simulate_halfwidths(rng, idx, np.ones(idx.size, bool), 1.0, 0.0, nsim=1000)
    ana = 1.96 * np.sqrt(1 / 60 + 1 / 36)
    med = float(np.nanmedian(sim_w))
    out["halfwidth_white_noise"] = {"median_simulated": med, "analytic": float(ana), "ratio": med / float(ana), "pass": bool(abs(med / ana - 1) < 0.10)}
    # 5. sensitivity regression recovers an imposed slope
    pre_idx = MASTER[MASTER <= PRE_END]
    xs = pd.Series(rng.standard_normal(pre_idx.size) + 2 * np.sin(2 * np.pi * (pre_idx.month.values - 1) / 12), index=pre_idx)
    mu = 100.0
    sw = pd.Series(mu * (1 + 0.003 * (xs.values - 0) * 1.0 + 0.002 * rng.standard_normal(pre_idx.size)), index=pre_idx)
    r, _ = regress_sensitivity(xs, sw, pre_idx[0])
    out["sensitivity_regression"] = {"slope": r["slope"], "ci95": r["ci95"], "imposed_pct_per_unit": 0.3, "pass": bool(abs(r["slope"] - 0.3) < max(r["ci95"], 0.02))}
    out["passed"] = bool(out["noiseless_joint_step"]["pass"] and out["noiseless_joint_step_after_dse"]["pass"] and out["noiseless_window_step"]["pass"] and out["dse_equals_g36"]["pass"]
                         and out["halfwidth_white_noise"]["pass"] and out["sensitivity_regression"]["pass"] and out["coverage"]["window_step"] >= 0.85
                         and out["coverage"]["joint_step"] >= 0.85)
    return out


def verify_g42(df):
    """EBAF albedo and lidar opaque fraction: G42's 40-60 S values reproduced with g42's functions, and this script's lidar band sums equal g42's."""
    ref = json.loads((OUT / "g42" / "lidar_closure_global.json").read_text())["regions"]["40-60S"]
    lf1 = land_fraction_1deg()
    M3 = g42.MONTHS3
    eb = g34.ebaf()
    E = g42.ebaf_arrays(eb, M3, lf1)
    lat_l = np.arange(-60.0, 60.1, 2.0)
    alb, _ = g42.albedo_series(E, M3, -60.0, -40.0, lat_l)
    dal = g42.step_y(g36.dse(alb), g42.BEFORE_Y, g42.AFTER_Y)
    L = {l: g42.load3(k, M3, g42.FIELDS3) for l, k in g36.LIGHT.items()}
    lat, lon = L["night"]["lat"], L["night"]["lon"]
    lf = g36.lidar_land_fraction(lat, lon)
    mask = {l: g42.cell_mask(lat, lon, lf, -60.0, -40.0) for l in g42.LIGHTS}
    S = {l: g42.sums3(L[l], mask[l]) for l in g42.LIGHTS}
    Fp = pd.Series((S["night"]["TA0"] + S["day"]["TA0"]) / (S["night"]["N"] + S["day"]["N"]), index=M3)
    dF = g42.step_y(g36.dse(Fp), g42.BEFORE_Y, g42.AFTER_Y)
    mine = {"n": {}, "d": {}}
    maxdiff = 0.0
    for l, tag in (("night", "n"), ("day", "d")):
        for k in ("N", "TA0"):
            a = S[l][k]
            b = df[f"SUM|{k}|{tag}@S"].reindex(M3).values
            both = np.isfinite(a) & np.isfinite(b)
            maxdiff = max(maxdiff, float(np.abs(a[both] - b[both]).max()), float(abs(np.isfinite(a).sum() - np.isfinite(b).sum())))
    Fp2 = pd.Series((df["SUM|TA0|n@S"] + df["SUM|TA0|d@S"]).reindex(M3).values / (df["SUM|N|n@S"] + df["SUM|N|d@S"]).reindex(M3).values, index=M3)
    dF2 = g42.step_y(g36.dse(Fp2), g42.BEFORE_Y, g42.AFTER_Y)
    ok = (abs(dal["step"] - ref["delta_alpha"]["value"]) < 1e-9 and abs(dF["step"] - ref["delta_F_op"]["value"]) < 1e-9 and maxdiff == 0 and abs(dF2["step"] - ref["delta_F_op"]["value"]) < 1e-9)
    return {"delta_alpha": {"here": dal["step"], "committed": ref["delta_alpha"]["value"]}, "delta_F_op_g42_functions": {"here": dF["step"], "committed": ref["delta_F_op"]["value"]},
            "delta_F_op_this_script_sums": {"here": dF2["step"], "committed": ref["delta_F_op"]["value"]}, "band_sum_max_abs_difference_N_TA0": maxdiff, "tolerance": 1e-9, "pass": bool(ok)}


def verify_g45():
    """F17 40-60 S water step (2007-2014 vs 2017-2022) with g45's band_water, reproduced; AMSR2 minus F17 trend reproduced."""
    ref = json.loads((OUT / "g45" / "joint_budget.json").read_text())["regions"]["40-60S"]["water"]
    Wd, lat = g46.load_Wd(extra=True)
    wt = g45.water_terms({k: Wd[k] for k in ("f17", "amsr2")}, lat)["40-60S"]
    ok = abs(wt["dlnL"] - ref["dlnL"]) < 1e-9 and abs(wt["f17_minus_amsr2_pct_per_decade"] - ref["f17_minus_amsr2_pct_per_decade"]) < 1e-9
    return {"dlnL": {"here": wt["dlnL"], "committed": ref["dlnL"]}, "f17_minus_amsr2_pct_per_decade": {"here": wt["f17_minus_amsr2_pct_per_decade"], "committed": ref["f17_minus_amsr2_pct_per_decade"]},
            "tolerance": 1e-9, "pass": bool(ok)}


def verify_misr(df, lf1):
    """(1) G11's class trends reproduced with its own code (all cells, area-weighted ratios); (2) this script's histogram reducer equals an independent sum on 8 months;
    the pooled-count ratios here differ from G11's area-weighted ratios by construction, so no tolerance comparison is made."""
    ref = json.loads((OUT / "g11" / "misr_cth.json").read_text())["primary_2003-07_2019-12"]["misr"]
    m = xr.open_mfdataset(sorted((EX / "misr_cod").glob("misr_cod_*.nc")), combine="by_coords").sel(lat=slice(*g11.BAND))
    hist = m.hist.astype("float64")
    tot = m.total.astype("float64").where(m.total > 0)
    res = {}
    ok1 = True
    for c, bins in g11.MISR_CLS.items():
        if c == "noretr":
            continue
        cnt = hist.isel(hbin=bins).sum(("hbin", "odbin"))
        s = g11.band_mean(100 * cnt / tot)
        tr = g11.trend(s, *g11.PERIODS["primary_2003-07_2019-12"])
        res[c] = {"here": tr["slope"], "committed": ref[c]["slope"], "diff": tr["slope"] - ref[c]["slope"]}
        ok1 &= abs(tr["slope"] - ref[c]["slope"]) < 1e-6
    files = misr_files()
    ts = [t for t in sorted(files) if t in MASTER][::31][:8]
    maxd = 0.0
    for t in ts:
        with xr.open_dataset(files[t]) as d:
            h = d.hist.sel(lat=slice(-60, -40)).isel(time=0).values.astype(np.float64)
            lf = lf1.sel(lat=d.hist.sel(lat=slice(-60, -40)).lat, lon=d.lon, method="nearest").values
        ind = 0.0
        for i in range(h.shape[0]):
            for j in range(h.shape[1]):
                if lf[i, j] < LF_MAX:
                    ind = ind + h[i, j, 7:16, 4:6].sum()                       # above3, OD 3.6-23, as an explicit loop
        den = sum(h[i, j, :, 1:].sum() for i in range(h.shape[0]) for j in range(h.shape[1]) if lf[i, j] < LF_MAX)
        mine = df["MISR_above3|mid@S"][t]
        maxd = max(maxd, abs(mine - 100 * ind / den))
    return {"g11_class_trends": res, "g11_tolerance": 1e-6, "pass_g11": bool(ok1), "reducer_max_abs_diff_8_months": maxd, "pass_reducer": bool(maxd < 1e-9)}


def verify():
    t0 = time.time()
    df = build_all()
    lf1 = land_fraction_1deg()
    rng = np.random.default_rng(SEED)
    out = {}
    out["item1_g42_ebaf_and_lidar"] = verify_g42(df)
    print("item 1", json.dumps(jd(out["item1_g42_ebaf_and_lidar"])), flush=True)
    out["item2_g45_microwave"] = verify_g45()
    print("item 2", json.dumps(jd(out["item2_g45_microwave"])), flush=True)
    out["item3_misr"] = verify_misr(df, lf1)
    print("item 3", json.dumps(jd(out["item3_misr"])), flush=True)
    out["item4_synthetic"] = synth_check(rng)
    print("item 4", json.dumps(jd(out["item4_synthetic"])), flush=True)
    meta = load_json("series_meta.json")
    out["item5_ebaf_cre_identity_max_abs_diff"] = {"value": meta["ebaf_cre_identity_max_abs_diff"], "pass": bool(meta["ebaf_cre_identity_max_abs_diff"] < 1e-3)}
    out["passed"] = bool(out["item1_g42_ebaf_and_lidar"]["pass"] and out["item2_g45_microwave"]["pass"] and out["item3_misr"]["pass_g11"] and out["item3_misr"]["pass_reducer"]
                         and out["item4_synthetic"]["passed"] and out["item5_ebaf_cre_identity_max_abs_diff"]["pass"])
    out["wall_seconds"] = time.time() - t0
    save_json("verification.json", out)
    print("VERIFY", "PASS" if out["passed"] else "FAIL", flush=True)
    return out


# ------------------------------------------------------------------------------------------------ power
def power():
    v = load_json("verification.json")
    assert v.get("passed"), "verify has not passed"
    t0 = time.time()
    df = build_all()
    # the real series after 2015-12 are not read below except through availability masks (isfinite) in power_one
    rng = np.random.default_rng(SEED + 1)
    res = {}
    for key in [c for c in df.columns if not c.startswith(("SUM|", "SW@", "SOL@", "MISR_counts"))]:
        res[key] = power_one(key, df, rng)
        o = res[key]
        print(f"{key:28s} hw {o.get('hw_window_median', float('nan')) if o.get('hw_window_median') is not None else float('nan'):9.4g} size {o.get('size_needed_abs', float('nan')):9.4g} "
              f"{'TESTABLE' if o['testable'] else 'cannot decide'}  {o.get('reason', '')}", flush=True)
    primary = {k: o for k, o in res.items() if k.endswith("@S")}
    summary = {"testable": sorted(k for k, o in primary.items() if o["testable"]), "cannot_decide": sorted(k for k, o in primary.items() if not o["testable"])}
    save_json("power.json", {"definitions": {"nsim": NSIM, "seed": SEED + 1, "windows": [BEFORE, AFTER], "gate": "primary region 40-60 S: median half-width of the window step < |size needed| (point value), size defensible",
                                             "noise": "residual of calendar-month means and a linear trend over record start..2015-12; AR(1) with phi floored at 0 and capped at 0.95; sigma with dof n - months - 1"},
                             "summary": summary, "quantities": res, "wall_seconds": time.time() - t0})
    print(f"testable (40-60 S): {len(summary['testable'])}; cannot decide: {len(summary['cannot_decide'])}", flush=True)


# ------------------------------------------------------------------------------------------------ run
def label(step, ci, D):
    """D signed size needed. present: interval excludes 0 on the side that lowers SW; excluded: step - ci beyond D on the side of zero (the size needed is not reached)."""
    if D < 0:
        present = step + ci < 0
        excluded = step - ci > D
        larger = step + ci < D
    else:
        present = step - ci > 0
        excluded = step + ci < D
        larger = step - ci > D
    labs = []
    if present:
        labs.append("step present")
    if excluded:
        labs.append("step excluded at the size needed")
    if larger:
        labs.append("step larger than the size needed")
    if not labs:
        labs.append("undetermined")
    return labs, {"present": bool(present), "excluded": bool(excluded), "larger_than_needed": bool(larger)}


def estimate(s):
    """Window and joint steps of one monthly series (record 2003-01 or its start .. 2022-12)."""
    fin = s.loc[REC_START:].dropna()
    rec0 = max(fin.index[0], REC_START)
    ss = s.loc[rec0:]
    index = ss.index
    d = dse_np(ss.values, index.month.values)
    w = window_step(d, index)
    j = joint_step(d, index, return_trend=True)
    return {"window": {k: w[k] for k in ("step", "ci95", "n_before", "n_after", "r1_before", "r1_after", "mean_before", "mean_after")}, "joint": j, "record_start": str(rec0.date())}


def run():
    v = load_json("verification.json")
    p = load_json("power.json")
    assert v.get("passed"), "run refuses: verify has not passed"
    assert p, "run refuses: power has not been run"
    df = build_all()
    testable = p["summary"]["testable"]
    refused = p["summary"]["cannot_decide"]
    res = {"testable_run": {}, "refused_cannot_decide": refused, "definitions": p["definitions"]}
    for key in testable:
        o = p["quantities"][key]
        assert o["testable"] and key.endswith("@S")
        base = key.split("@")[0]
        D = o["size"]["D"]
        e = estimate(df[key])
        labs, flags = label(e["window"]["step"], e["window"]["ci95"], D)
        jl, jf = label(e["joint"]["step"], e["joint"]["ci95"], D)
        Dc = o["size"]["D_conservative"]
        lc, fc = label(e["window"]["step"], e["window"]["ci95"], Dc)
        entry = {"size_needed_signed": D, "size_conservative_signed": Dc, "half_width_power": o["hw_window_median"], "window": e["window"], "joint": e["joint"], "labels_window": labs, "flags_window": flags,
                 "labels_joint_sensitivity": jl, "labels_window_with_conservative_size": lc, "controls": {}}
        for r in ("N", "T"):
            ck = f"{base}@{r}"
            if ck in df.columns and np.isfinite(df[ck]).sum() > 24:
                ec = estimate(df[ck])
                entry["controls"][r] = {"window": ec["window"], "joint": ec["joint"], "note": "control: no label, step reported with its interval"}
            else:
                entry["controls"][r] = None
        res["testable_run"][key] = entry
        w = e["window"]
        print(f"{key:26s} step {w['step']:+9.4g} +- {w['ci95']:7.4g} size {D:+9.4g}  {'; '.join(labs)} | joint {e['joint']['step']:+.4g} +- {e['joint']['ci95']:.4g}", flush=True)
    save_json("steps.json", res)
    runlog.write(OD, {"inputs": ["data/extract/misr_cod", "data/extract/calipso_occ3_n", "data/extract/calipso_occ3_d", "data/raw/ceres_ebaf_ed4.2.1", "outputs/g26/box5.nc", "outputs/g46/box5_extra.nc",
                                 "data/raw/rss_mw/gmi", "outputs/g56/series.csv", "outputs/g56/power.json", "outputs/g56/verification.json"]},
                {"seed": SEED, "nsim": NSIM, "stage": "run"})


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    if stage == "verify":
        verify()
    elif stage == "power":
        power()
    elif stage == "run":
        run()
    elif stage == "build":
        build_all(force=True)
    else:
        sys.exit("usage: g56_step_mechanisms.py build|verify|power|run")


if __name__ == "__main__":
    main()
