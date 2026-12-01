"""G24: did the liquid clouds of the mid-latitude oceans lose droplets or lose water, and does the droplet-number change
account for the darkening? (pre-registered in docs/analysis_plan.md, "G24", 2026-11-11T08:22:17Z; text sha256 in
docs/prereg_hashes.txt)

Bands: 5-degree boxes (g5.to5) centred 42.5-57.5 S and 42.5-57.5 N, equal-area (stats.zone_weights) weights.
Quantities per 1-degree cell and month: x_tau = ln tau, x_r = ln r_e, x_N = ln N_d (darkening.modis.droplet_number),
x_L = ln(tau r_e); box value = mean of x over the box's 1-degree cells with a retrieval (>= 13 of 25 for a valid box-month).
Twomey term P = -S K (1/3) x'_N and water term P_W = -S K (5/6) x'_L with K the climatological albedo sensitivity of liquid
cloud from FBCT42 (measured from od bins, and analytic alpha (1 - alpha)); C = EBAF toa_sw_clr_t_mon - toa_sw_all_mon.
Statistics, decision rules and verification: the G24 section of docs/analysis_plan.md (binding).

Stages (`python scripts/southern_shift/g24_property_budget.py verify|run`):
  verify  verification items 1-3 and the identity check; prints no band-mean trend of tau, r_e, N_d, LWP or P of the data;
          writes the "verification" key of outputs/g24/property_budget.json.
  run     everything else (refuses to start unless the stored verification passed).
Cached intermediates (gitignored *.nc): outputs/g24/fbct_clim.nc (FBCT42 climatology sums), outputs/g24/ice5.nc.
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, re, sys, time, warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats as sps

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g5_ccf_ensemble as g5
from g5_ccf_ensemble import month_index, to5
import g17_referee as g17
from g21_structural import SUN_MONTHS as SUN, band_series
from darkening.config import ROOT, RAW, OUT
from darkening.grids import land_fraction_1deg
from darkening.modis import droplet_number
from darkening.stats import zone_weights, linear_trend, area_mean, deseasonalize
from darkening import runlog

warnings.filterwarnings("ignore", category=RuntimeWarning)
OD = OUT / "g24"
DEST = OD / "property_budget.json"
EX = ROOT / "data" / "extract"
EBAF_FILE = sorted((RAW / "ceres_ebaf_ed4.2.1").glob("CERES_EBAF_Edition4.2.1_*.nc"))[0]
MASTER = pd.date_range("2002-07-01", "2026-09-01", freq="MS")
NT = len(MASTER)
MON = MASTER.month.values
YR = MASTER.year.values
BANDS = ("40-60S", "40-60N")
ROWS = {"40-60S": [0, 1, 2, 3], "40-60N": [20, 21, 22, 23]}
BLK0 = {"40-60S": 0, "40-60N": 20}                    # first 1-degree row of each band in the stored (40-row) FBCT block
LAT5 = np.arange(-57.5, 60.0, 5.0)
LON5 = np.arange(2.5, 360.0, 5.0)
NVALID_MIN, BOX_FRAC = 13, 0.90
ICE_MAX = 0.15
LAND_OCEAN = 0.1
LN10 = float(np.log(10.0))
PAIRS = {"std": ("Cloud_Optical_Thickness_Liquid_Mean_Mean", "Cloud_Effective_Radius_Liquid_Mean_Mean"),
         "re37": ("Cloud_Optical_Thickness_37_Liquid_Mean_Mean", "Cloud_Effective_Radius_37_Liquid_Mean_Mean")}
EXTRA_VARS = {"lwp": "Cloud_Water_Path_Liquid_Mean_Mean", "frac": "Cloud_Retrieval_Fraction_Liquid_FMean"}
LOGTAU_VAR = "Cloud_Optical_Thickness_Liquid_Log_Mean_Mean"
IDENT_TOL = 1e-6
VERIF1_TOL, VERIF2_TOL, VERIF3_REL, VERIF3_ABS = 0.01, 0.005, 0.01, 0.001
G4_RATIO = 0.0050 / 0.061

wlat5 = zone_weights(xr.DataArray(LAT5, dims="lat", coords={"lat": LAT5})).values
COSW = np.broadcast_to(np.cos(np.deg2rad(LAT5))[:, None], (24, 72)).copy()
BAND2D = {b: np.isin(np.arange(24), ROWS[b])[:, None] & np.ones((24, 72), bool) for b in BANDS}


# ------------------------------------------------------------------------------------------------ small helpers
def jdump(o):
    return json.loads(json.dumps(o, default=float))


def load_json():
    return json.loads(DEST.read_text()) if DEST.exists() else {}


def save_json(d):
    OD.mkdir(parents=True, exist_ok=True)
    DEST.write_text(json.dumps(d, indent=1, default=float))


def tr(s, scale=1.0):
    """linear_trend of a monthly series (NaN = missing, positions kept) -> dict, slope/se/ci95 multiplied by scale."""
    try:
        t = linear_trend(s)
    except ValueError as e:
        return {"slope": float("nan"), "ci95": float("nan"), "se": float("nan"), "n": int(np.isfinite(s).sum()), "r1": float("nan"),
                "n_eff": float("nan"), "error": str(e)}
    return {"slope": float(t["slope"]) * scale, "se": float(t["se"]) * scale, "ci95": float(t["ci95"]) * scale, "n": int(t["n"]),
            "r1": float(t["r1"]), "n_eff": float(t["n_eff"])}


def tmask(t0, t1):
    return (MASTER >= pd.Timestamp(t0)) & (MASTER <= pd.Timestamp(t1))


def sample_mask(t0, t1, months):
    m = tmask(t0, t1)
    return m & np.isin(MON, months) if months is not None else m


# ------------------------------------------------------------------------------------------------ data: 1-degree stacks
def _stack_files(src, pattern=None):
    files = sorted(f for f in (EX / src).glob(f"{src}_*.nc") if re.fullmatch(rf"{src}_\d{{6}}\.nc", f.name))
    return files


def load_stack(src, varnames):
    """{var: float32 array (NT, 180, 360)} on MASTER (NaN where a month has no file); month from the file name, checked."""
    out = {v: np.full((NT, 180, 360), np.nan, np.float32) for v in varnames}
    have = np.zeros(NT, bool)
    idx = {(t.year, t.month): i for i, t in enumerate(MASTER)}
    for f in _stack_files(src):
        y, m = int(f.name[-9:-5]), int(f.name[-5:-3])
        if (y, m) not in idx:
            continue
        ds = xr.open_dataset(f)
        t = pd.Timestamp(ds.time.values[0])
        assert (t.year, t.month) == (y, m), (f.name, t)
        assert np.allclose(ds.lat.values, np.arange(-89.5, 90, 1.0)) and np.allclose(ds.lon.values, np.arange(0.5, 360, 1.0)), f.name
        for v in varnames:
            out[v][idx[(y, m)]] = ds[v].values[0]
        have[idx[(y, m)]] = True
        ds.close()
    return out, have


def pair_1deg(tau, re):
    """1-degree stacks of a (tau, r_e) pair -> valid mask and the four logs (float64); a cell is a retrieval where tau and r_e are
    both finite and > 0. N_d = darkening.modis.droplet_number with its defaults."""
    t = np.asarray(tau, np.float64); r = np.asarray(re, np.float64)
    valid = np.isfinite(t) & np.isfinite(r) & (t > 0) & (r > 0)
    t = np.where(valid, t, np.nan); r = np.where(valid, r, np.nan)
    nd = droplet_number(t, r)
    return valid, {"xN": np.log(nd), "xtau": np.log(t), "xr": np.log(r), "xL": np.log(t * r)}, nd


def to5np(a):
    """(T, 180, 360) -> (T, 24, 72) by g5.to5 (mean of the 1-degree cells that hold a value)."""
    da = xr.DataArray(a, dims=("time", "lat", "lon"), coords={"lat": np.arange(-89.5, 90, 1.0), "lon": np.arange(0.5, 360, 1.0)})
    o = to5(da).values
    assert o.shape[1:] == (24, 72) and np.allclose(to5(da).lat.values, LAT5) and np.allclose(to5(da).lon.values, LON5)
    return o


def features5(tau, re, extras=None, logtau=None):
    """5-degree feature dict of one source/pair: count of retrieval cells, valid box-months (>= 13 of 25), logs, optional extras."""
    valid, lg, _ = pair_1deg(tau, re)
    cnt = np.rint(to5np(valid.astype(np.float64)) * 25.0)
    v5 = cnt >= NVALID_MIN
    F = {"valid5": v5, "count": cnt}
    for k, a in lg.items():
        F[k] = np.where(v5, to5np(a), np.nan)
    if extras:
        lwp = np.asarray(extras["lwp"], np.float64)
        F["lwp"] = np.where(v5, to5np(np.where(valid & np.isfinite(lwp) & (lwp > 0), np.log(np.where(lwp > 0, lwp, 1.0)), np.nan)), np.nan)
        fr = np.asarray(extras["frac"], np.float64)
        F["frac"] = np.where(v5, to5np(fr), np.nan)
    if logtau is not None:
        lt = np.asarray(logtau, np.float64)
        F["logtau"] = np.where(v5, to5np(np.where(valid & np.isfinite(lt), LN10 * lt, np.nan)), np.nan)    # field is the mean of log10 tau
    return F


_FEAT = {}


def get_feat(src, pair="std"):
    """Cached 5-degree features: src in myd08, mod08, aqua, snpp (aqua / snpp = CLDPROP)."""
    key = (src, pair)
    if key in _FEAT:
        return _FEAT[key]
    d = {"myd08": "myd08_m3", "mod08": "mod08_m3", "aqua": "cldprop_aqua", "snpp": "cldprop_snpp"}[src]
    tau_v, re_v = PAIRS[pair]
    names = [tau_v, re_v] + ([EXTRA_VARS["lwp"], EXTRA_VARS["frac"]] if src in ("myd08", "mod08") and pair == "std" else [])
    st, have = load_stack(d, names)
    extras = {"lwp": st[EXTRA_VARS["lwp"]], "frac": st[EXTRA_VARS["frac"]]} if len(names) > 2 else None
    logtau = None
    if src == "myd08" and pair == "std":
        sx, hx = load_stack("myd08_m3x", [LOGTAU_VAR, tau_v])
        assert np.array_equal(hx, have), "myd08_m3x months differ from myd08_m3"
        assert np.array_equal(sx[tau_v], st[tau_v], equal_nan=True), "m3x tau differs from m3 tau"
        logtau = sx[LOGTAU_VAR]
    F = features5(st[tau_v], st[re_v], extras, logtau)
    F["have"] = have
    _FEAT[key] = F
    return F


# ------------------------------------------------------------------------------------------------ static masks
def ice_ever5():
    """(24, 72) bool: 5-degree mean OISST ice concentration (mean over the box's ocean 0.25-degree cells, NaN = 0) > 0.15 in any
    month Jul 2003-Jun 2024 (the same ocean-cell mean as g22_displacement.ice_box_climmax)."""
    p = OD / "ice5.nc"
    if p.exists():
        return xr.open_dataarray(p).values.astype(bool)
    ice = xr.open_dataset(RAW / "oisst_icec" / "icec.mon.mean.nc").icec.sel(lat=slice(-60, 60), time=slice("2003-07", "2024-06"))
    lsm = xr.open_dataset(RAW / "oisst_icec" / "lsmask.oisst.nc").lsmask.isel(time=0, drop=True).sel(lat=slice(-60, 60))
    assert ice.time.size == 252 and ice.shape[1:] == (480, 1440) and np.array_equal(lsm.lat.values, ice.lat.values)
    oc = (lsm.values == 1).astype(np.float64)
    n_oc = oc.reshape(24, 20, 72, 20).sum((1, 3))
    mx = np.zeros((24, 72))
    for k in range(ice.time.size):
        v = np.nan_to_num(ice.isel(time=k).values.astype(np.float64)) * oc
        m = v.reshape(24, 20, 72, 20).sum((1, 3)) / np.where(n_oc > 0, n_oc, np.nan)
        mx = np.fmax(mx, m)
    res = np.where(n_oc > 0, mx > ICE_MAX, False)
    OD.mkdir(parents=True, exist_ok=True)
    xr.DataArray(res.astype(np.int8), dims=("lat", "lon"), coords={"lat": LAT5, "lon": LON5}).to_netcdf(p)
    return res


_CAND = {}


def cand_boxes(lf_thr):
    """(24, 72) bool: ocean (5-degree-mean land fraction < lf_thr) and not in the fixed ice mask."""
    if lf_thr not in _CAND:
        lf = land_fraction_1deg().sel(lat=slice(-60, 60)).coarsen(lat=5, lon=5, boundary="trim").mean()
        assert np.allclose(lf.lat.values, LAT5) and np.allclose(lf.lon.values, LON5)
        _CAND[lf_thr] = (lf.values < lf_thr) & ~ice_ever5()
    return _CAND[lf_thr]


_EB = {}


def ebaf5():
    if not _EB:
        eb = xr.open_dataset(EBAF_FILE)
        for k, expr in (("S", lambda e: e.solar_mon), ("C", lambda e: e.toa_sw_clr_t_mon - e.toa_sw_all_mon), ("A", lambda e: -e.toa_sw_all_mon),
                        ("K", lambda e: e.toa_sw_clr_t_mon)):
            x = month_index(expr(eb).sel(lat=slice(-60, 60)).load())
            x = x.reindex(time=MASTER)
            o = to5(x).transpose("time", "lat", "lon")
            assert np.allclose(o.lat.values, LAT5) and np.allclose(o.lon.values, LON5)
            _EB[k] = o.values.astype(np.float64)
        ok = tmask("2002-07", "2026-05")
        for k, v in _EB.items():
            assert np.isfinite(v[ok]).all(), f"non-finite EBAF {k}"
    return _EB


# ------------------------------------------------------------------------------------------------ anomalies, series, trends
def box_set(valid5, smask, cand_band):
    frac = valid5[smask].mean(0)
    return cand_band & (frac >= BOX_FRAC)


def anomaly(x5, smask, boxes, clim_mask=None):
    """x5 (T,24,72) -> per-box anomalies about the calendar-month mean over clim_mask (default smask); NaN outside smask / boxes."""
    cm = smask if clim_mask is None else clim_mask
    out = np.full(x5.shape, np.nan)
    for m in range(1, 13):
        sel = smask & (MON == m)
        if not sel.any():
            continue
        c = np.nanmean(x5[cm & (MON == m)], 0)
        out[sel] = x5[sel] - c
    out[:, ~boxes] = np.nan
    return out


def bseries(a5, boxes, band):
    """Zone-weighted band mean of a5 over the used boxes that are finite in that month (weights renormalised)."""
    mk = boxes & BAND2D[band]
    return band_series(a5, mk, wlat5)


def swin(series, t0, t1):
    return series[tmask(t0, t1)]


# ------------------------------------------------------------------------------------------------ FBCT42 climatology and K
FB_T0, FB_T1 = "2003-07", "2019-06"
SLR = np.r_[30:50, 130:150]            # 1-degree rows: -59.5..-40.5 and 40.5..59.5


def _fb_file(f):
    ds = xr.open_dataset(f)
    g = lambda v: ds[v].isel(time=0, lat=SLR).values.astype(np.float64)
    amt, aliq, sw, od = g("amount"), g("amount_liq"), g("sw"), g("od")
    ins = ds["insol"].isel(time=0, lat=SLR).values.astype(np.float64)
    ds.close()
    valid = np.isfinite(amt) & (amt > 0) & np.isfinite(sw) & np.isfinite(od) & (od > 0) & (ins[None, None] > 0)
    w = np.where(valid, amt, 0.0)
    alpha = np.where(valid, sw / np.where(ins > 0, ins, 1.0)[None, None], 0.0)
    lod = np.where(valid, np.log(np.where(od > 0, od, 1.0)), 0.0)
    return int(f.name[-5:-3]), w, w * alpha, w * lod, np.nan_to_num(aliq) / 100.0


def fbct_clim():
    """Cell-wise sums over Jul 2003-Jun 2019 per calendar month, 1-degree rows 40-60 in each hemisphere (40 rows)."""
    p = OD / "fbct_clim.nc"
    if p.exists():
        d = xr.open_dataset(p).load()
        return {k: d[k].values for k in ("W", "Wa", "Wl", "AL", "nfile")}
    files = [f for f in _stack_files("fbct42_ta_4a") if FB_T0.replace("-", "") <= f.name[-9:-3] <= FB_T1.replace("-", "")]
    assert len(files) == 192, len(files)
    S = {k: np.zeros((12, 6, 7, 40, 360)) for k in ("W", "Wa", "Wl", "AL")}
    nfile = np.zeros(12)
    with Pool(8) as pool:
        for m, w, wa, wl, al in pool.imap(_fb_file, files, chunksize=4):
            S["W"][m - 1] += w; S["Wa"][m - 1] += wa; S["Wl"][m - 1] += wl; S["AL"][m - 1] += al; nfile[m - 1] += 1
    assert (nfile == 16).all(), nfile
    OD.mkdir(parents=True, exist_ok=True)
    xr.Dataset({k: (("m", "od", "pl", "lat", "lon"), v) for k, v in S.items()} | {"nfile": (("m",), nfile)}).to_netcdf(p)
    return S | {"nfile": nfile}


def dalpha(alpha, lnod):
    """Measured D per type: centred difference of alpha against ln od across od bins within a pressure layer (one-sided at the ends);
    NaN where the type or the neighbour(s) it needs have no data. Returns D (6, 7) and the number of non-positive od denominators."""
    D = np.full((6, 7), np.nan); bad = 0
    for p in range(7):
        for j in range(6):
            if not (np.isfinite(alpha[j, p]) and np.isfinite(lnod[j, p])):
                continue
            lo, hi = (j, j + 1) if j == 0 else (j - 1, j) if j == 5 else (j - 1, j + 1)
            if not (np.isfinite(alpha[lo, p]) and np.isfinite(alpha[hi, p]) and np.isfinite(lnod[lo, p]) and np.isfinite(lnod[hi, p])):
                continue
            den = lnod[hi, p] - lnod[lo, p]
            if den <= 0:
                bad += 1
            D[j, p] = (alpha[hi, p] - alpha[lo, p]) / den
    return D, bad


_KK = {}


def albedo_tables(lf_thr):
    """Climatological liquid-cloud albedo sensitivity. Returns dict: a (12,6,7,24,72) box liquid amounts (fractions), Dm / Da per band
    (12,6,7), Kmeas / Kana (12,24,72), diagnostics. NaN outside the band rows."""
    if lf_thr in _KK:
        return _KK[lf_thr]
    C = fbct_clim()
    cand = cand_boxes(lf_thr)
    a_full = np.full((12, 6, 7, 24, 72), np.nan)
    Kmeas = np.full((12, 24, 72), np.nan); Kana = np.full((12, 24, 72), np.nan)
    Dm, Da, alpha_b, lnod_b, bad = {}, {}, {}, {}, 0
    a1 = C["AL"] / C["nfile"][:, None, None, None, None]                                  # (12,6,7,40,360), absent type = 0
    for b in BANDS:
        rows = ROWS[b]; b0 = BLK0[b]
        cm = np.kron(cand[rows].astype(float), np.ones((5, 5))) > 0                       # (20, 360) ocean cells of the band
        blk = slice(b0, b0 + 20)
        sw_ = lambda k: (C[k][:, :, :, blk, :] * cm).sum((3, 4))
        W, Wa, Wl = sw_("W"), sw_("Wa"), sw_("Wl")
        with np.errstate(invalid="ignore", divide="ignore"):
            al = np.where(W > 0, Wa / W, np.nan); lo = np.where(W > 0, Wl / W, np.nan)
        Dm[b] = np.full((12, 6, 7), np.nan)
        for m in range(12):
            Dm[b][m], nb = dalpha(al[m], lo[m]); bad += nb
        Da[b] = al * (1 - al); alpha_b[b] = al; lnod_b[b] = lo
        ab = a1[:, :, :, blk, :].reshape(12, 6, 7, 4, 5, 72, 5).mean((4, 6))               # (12,6,7,4,72) box means of the 1-degree cells
        a_full[:, :, :, rows, :] = ab
        for D, K in ((Dm[b], Kmeas), (Da[b], Kana)):
            ok = np.isfinite(D)
            num = (ab * np.where(ok, D, 0.0)[:, :, :, None, None]).sum((1, 2))             # (12,4,72)
            K[:, rows, :] = np.where(ok.any((1, 2))[:, None, None], num, np.nan)
    _KK[lf_thr] = {"a": a_full, "Dm": Dm, "Da": Da, "alpha": alpha_b, "lnod": lnod_b, "Kmeas": Kmeas, "Kana": Kana,
                   "n_nonpositive_od_denominators": bad}
    return _KK[lf_thr]


def _wmean(K, mk):
    """Zone-weighted mean of K over the boxes of mk where K is finite."""
    ok = mk & np.isfinite(K)
    w = (wlat5[:, None] * np.ones((1, 72)))[ok]
    return float((K[ok] * w).sum() / w.sum())


def k_summary(KK, band, boxes, cal_months):
    """Band-mean K and liquid-amount diagnostics (zone weights over the used boxes), per calendar month and as the sunlit-half-year mean."""
    mk = boxes & BAND2D[band]
    w = wlat5[:, None] * mk
    wsum = w.sum()
    ab = (np.where(mk, KK["a"], 0.0) * w[None, None, None]).sum((3, 4)) / wsum              # (12,6,7) band-mean liquid amount per type
    Dm, Da = KK["Dm"][band], KK["Da"][band]
    out = {"per_month": {}}
    for m in range(1, 13):
        a = ab[m - 1]
        d = Dm[m - 1]; ok = np.isfinite(d)
        tot = float(np.nansum(a))
        order = np.argsort(-a.ravel()); cum = np.cumsum(a.ravel()[order]) / tot
        n90 = int(np.searchsorted(cum, 0.9) + 1); top = order[:n90]
        Dpos_top = bool(np.all(np.isfinite(d.ravel()[top]) & (d.ravel()[top] > 0)))
        Km, Ka = (_wmean(KK[k][m - 1], mk) for k in ("Kmeas", "Kana"))
        out["per_month"][m] = {"K_measured": Km, "K_analytic": Ka, "sum_a": tot,
                               "mean_D_measured_amount_weighted": float((a * np.where(ok, d, 0)).sum() / a[ok].sum()) if a[ok].sum() > 0 else float("nan"),
                               "mean_D_analytic_amount_weighted": float(np.nansum(a * np.where(np.isfinite(Da[m - 1]), Da[m - 1], 0)) / a[np.isfinite(Da[m - 1])].sum()),
                               "share_liquid_in_types_with_D_measured_positive": float(a[ok & (d > 0)].sum() / tot),
                               "share_liquid_lost_D_measured_nan": float(a[~ok].sum() / tot),
                               "types_holding_90pct_liquid": n90, "all_types_holding_90pct_have_D_positive": Dpos_top}
    sun = SUN[band]
    f = lambda k: float(np.mean([out["per_month"][m][k] for m in sun]))
    out["sunlit_mean"] = {k: f(k) for k in ("K_measured", "K_analytic", "sum_a", "mean_D_measured_amount_weighted", "mean_D_analytic_amount_weighted",
                                           "share_liquid_in_types_with_D_measured_positive", "share_liquid_lost_D_measured_nan")}
    out["sunlit_mean"]["ratio_analytic_over_measured_K"] = out["sunlit_mean"]["K_analytic"] / out["sunlit_mean"]["K_measured"]
    out["sunlit_mean"]["all_types_holding_90pct_have_D_positive_all_sunlit_months"] = bool(all(out["per_month"][m]["all_types_holding_90pct_have_D_positive"] for m in sun))
    out["sample_months_mean"] = {k: float(np.mean([out["per_month"][m][k] for m in cal_months])) for k in ("K_measured", "K_analytic")}
    return out


def K_t(KK, kind):
    """(T,24,72) K of each calendar month, indexed by MASTER month."""
    return KK[kind][MON - 1]


# ------------------------------------------------------------------------------------------------ decision rules
def prop_verdict_N(slope, ci):
    return "fell" if slope + ci < 0 else "rose" if slope - ci > 0 else "no change detected"


def prop_verdict_water(slope, ci):
    return "fell" if slope + ci < 0 else "rose" if slope - ci > 1.5 else "no change detected"


def twomey_verdict(O, P, ci):
    """Registered rules 1-6 in order. O, P, ci in the same units (W m-2 dec-1)."""
    inp = {"O": O, "P": P, "ci": ci}
    if not np.isfinite(O) or not np.isfinite(P) or not np.isfinite(ci):
        return {"category": "not computed", "inputs": inp}
    if O <= 0:
        cat = "no darkening on this sample"
    else:
        inp |= {"P_over_O": P / O, "P_minus_ci_over_O": (P - ci) / O, "P_plus_ci_over_O": (P + ci) / O}
        if P / O >= 0.5 and (P - ci) / O > 0.25:
            cat = "the droplet-number change accounts for the darkening"
        elif P - ci > 0 and P / O >= 0.2:
            cat = "contributes"
        elif P + ci < 0:
            cat = "opposes"
        elif (P + ci) / O < 0.2:
            cat = "does not account"
        else:
            cat = "undetermined"
    return {"category": cat, "inputs": inp}


def verdict_after2019(dC, dP, ci):
    v = twomey_verdict(dC, dP, ci)
    phrase = {"the droplet-number change accounts for the darkening": "the N_d fall after 2019 accounts for the change after 2019",
              "contributes": "the N_d fall after 2019 contributes to the change after 2019",
              "opposes": "the N_d fall after 2019 opposes the change after 2019",
              "does not account": "the N_d fall after 2019 does not account for the change after 2019"}
    v["phrase"] = phrase.get(v["category"], v["category"])
    return v


# ------------------------------------------------------------------------------------------------ one sample, one band
def run_band(feat, spec, band, aux=None, KK=None, full=False):
    """spec: t0, t1, months ('sun' | 'all'), lf. Returns the result dict of one band for one sample."""
    EB = ebaf5()
    KK = KK if KK is not None else albedo_tables(spec["lf"])
    months = SUN[band] if spec["months"] == "sun" else None
    cal_months = list(SUN[band]) if months is not None else list(range(1, 13))
    smask = sample_mask(spec["t0"], spec["t1"], months)
    cand = cand_boxes(spec["lf"]) & BAND2D[band]
    boxes = box_set(feat["valid5"], smask, cand)
    r = {"spec": spec | {"months_used": cal_months}, "n_candidate_boxes": int(cand.sum()), "n_boxes": int(boxes.sum()), "n_sample_months": int(smask.sum()),
         "boxes_lat_lon": [[float(LAT5[i]), float(LON5[j])] for i, j in zip(*np.nonzero(boxes))]}
    if boxes.sum() == 0:
        r["error"] = "no boxes"
        return r
    W = lambda s: swin(s, spec["t0"], spec["t1"])
    an = {k: anomaly(feat[k], smask, boxes) for k in ("xN", "xtau", "xr", "xL")}
    ser = {k: bseries(v, boxes, band) for k, v in an.items()}
    pct = {k: tr(W(s), 100.0) for k, s in ser.items()}
    r["trends_pct_per_dec"] = {"x_N": pct["xN"], "x_tau": pct["xtau"], "x_r": pct["xr"], "x_L": pct["xL"]}
    T = {k: (v / 3.0 if k not in ("n", "r1", "n_eff") else v) for k, v in pct["xN"].items() if k in ("slope", "se", "ci95")}
    Wt = {k: v * 5.0 / 6.0 for k, v in pct["xL"].items() if k in ("slope", "se", "ci95")}
    r["T_droplet_part_pct_per_dec"] = T
    r["W_water_part_pct_per_dec"] = Wt
    r["identity_band_level_x_tau_minus_T_minus_W"] = pct["xtau"]["slope"] - T["slope"] - Wt["slope"]
    r["identity_max_abs_box_level"] = float(np.nanmax(np.abs(feat["xtau"] - feat["xN"] / 3 - 5 / 6 * feat["xL"] - np.nanmedian(feat["xtau"] - feat["xN"] / 3 - 5 / 6 * feat["xL"]))[:, boxes][smask]))
    # CERES comparators on the same boxes and months
    cer = {}
    for k in ("C", "A", "K"):
        a = anomaly(EB[k], smask, boxes)
        cer[k] = a
        r.setdefault("ceres_trends_W_m2_per_dec", {})[{"C": "C", "A": "A", "K": "K_clr"}[k]] = tr(W(bseries(a, boxes, band)))
    O = r["ceres_trends_W_m2_per_dec"]["C"]
    # Twomey terms
    S = EB["S"]
    P_out = {}
    for kind, nm in (("Kmeas", "measured"), ("Kana", "analytic")):
        Kt = K_t(KK, kind)
        Pb = -S * Kt / 3.0 * an["xN"]
        PWb = -S * Kt * 5.0 / 6.0 * an["xL"]
        Pt = np.where(np.isfinite(Pb) & np.isfinite(PWb), Pb + PWb, np.nan)
        res = {"P": tr(W(bseries(Pb, boxes, band))), "P_W": tr(W(bseries(PWb, boxes, band))), "P_tau": tr(W(bseries(Pt, boxes, band)))}
        res["S_K_over_3_band_mean_W_m2_per_unit_lnNd"] = float(np.nanmean(W(bseries(S * Kt / 3.0, boxes, band))[smask[tmask(spec["t0"], spec["t1"])]]))
        p, o = res["P"], O
        for q in ("P", "P_W", "P_tau"):
            res[q + "_over_O"] = {"point": res[q]["slope"] / o["slope"] if o["slope"] != 0 else float("nan"),
                                  "lo": (res[q]["slope"] - res[q]["ci95"]) / o["slope"] if o["slope"] != 0 else float("nan"),
                                  "hi": (res[q]["slope"] + res[q]["ci95"]) / o["slope"] if o["slope"] != 0 else float("nan")}
        res["verdict"] = twomey_verdict(o["slope"], p["slope"], p["ci95"])
        res["verdict_if_comparator_A"] = twomey_verdict(r["ceres_trends_W_m2_per_dec"]["A"]["slope"], p["slope"], p["ci95"])["category"]
        res["verdict_if_comparator_Kclr"] = twomey_verdict(r["ceres_trends_W_m2_per_dec"]["K_clr"]["slope"], p["slope"], p["ci95"])["category"]
        P_out[nm] = res
        if nm == "measured":
            P5 = Pb
    r["twomey"] = P_out
    r["O_differs_from_zero"] = bool(O["slope"] - O["ci95"] > 0 or O["slope"] + O["ci95"] < 0)
    r["verdict_N_d"] = {"category": prop_verdict_N(pct["xN"]["slope"], pct["xN"]["ci95"]), "slope": pct["xN"]["slope"], "ci": pct["xN"]["ci95"]}
    r["verdict_water"] = {"category": prop_verdict_water(pct["xL"]["slope"], pct["xL"]["ci95"]), "slope": pct["xL"]["slope"], "ci": pct["xL"]["ci95"],
                          "rose_threshold_pct_per_dec": 1.5}
    r["K"] = k_summary(KK, band, boxes, cal_months)
    # extras of the primary sample
    if "lwp" in feat:
        r["extras"] = {"ln_LWP_field_pct_per_dec": tr(W(bseries(anomaly(feat["lwp"], smask, boxes), boxes, band)), 100.0),
                       "liquid_retrieval_fraction_pp_per_dec": tr(W(bseries(anomaly(feat["frac"], smask, boxes), boxes, band)), 100.0),
                       }
        if "logtau" in feat:
            r["extras"]["log_mean_tau_pct_per_dec"] = tr(W(bseries(anomaly(feat["logtau"], smask, boxes), boxes, band)), 100.0)
        r["sample_dependent"] = bool(abs(r["extras"]["liquid_retrieval_fraction_pp_per_dec"]["slope"]) > 2.0)
    if aux is not None:                                                     # 3.7 um r_e / N_d on this box set
        r["extras_re37_on_these_boxes"] = {k: tr(W(bseries(anomaly(aux[k], smask, boxes), boxes, band)), 100.0) for k in ("xr", "xN")}
    # pattern test over boxes (linear_trend per box on the sample months)
    bt_P = np.full((24, 72), np.nan); bt_C = np.full((24, 72), np.nan)
    wm = tmask(spec["t0"], spec["t1"])
    for i, j in zip(*np.nonzero(boxes)):
        for arr, out in ((P5, bt_P), (cer["C"], bt_C)):
            s = arr[wm, i, j]
            if np.isfinite(s).sum() >= 24:
                try:
                    out[i, j] = linear_trend(s)["slope"]
                except ValueError:
                    pass
    nb = int((np.isfinite(bt_P) & np.isfinite(bt_C)).sum())
    pt = g17.rot_test(np.where(boxes, bt_P, np.nan), np.where(boxes, bt_C, np.nan), COSW)
    pt["n_boxes"] = nb
    r["pattern_test_P_vs_C"] = {**pt, "patterned": bool(pt["r"] > 0 and pt["p_rotation"] < 0.05)}
    # pooled regression slope of detrended C on detrended P (measured K), all boxes and months pooled
    Cn, Pn = [], []
    tt = np.arange(NT, dtype=float)[wm] / 120.0
    for i, j in zip(*np.nonzero(boxes)):
        c, p = cer["C"][wm, i, j], P5[wm, i, j]
        ok = np.isfinite(c) & np.isfinite(p)
        if ok.sum() < 24:
            continue
        x = tt[ok]; x = x - x.mean()
        for v, lst in ((c[ok], Cn), (p[ok], Pn)):
            v = v - v.mean(); lst.append(v - (v @ x) / (x @ x) * x)
    Cn, Pn = np.concatenate(Cn), np.concatenate(Pn)
    r["pooled_regression_C_on_P_detrended"] = {"slope": float(Cn @ Pn / (Pn @ Pn)), "n_pairs": int(Cn.size), "corr": float(np.corrcoef(Cn, Pn)[0, 1])}
    return r


# ------------------------------------------------------------------------------------------------ instrument check, after 2019
def instrument_check(band, t0="2012-03", t1="2022-06"):
    fa, fs = get_feat("aqua"), get_feat("snpp")
    smask = sample_mask(t0, t1, SUN[band])
    cand = cand_boxes(LAND_OCEAN) & BAND2D[band]
    boxes = box_set(fa["valid5"], smask, cand) & box_set(fs["valid5"], smask, cand)
    xa, xs = anomaly(fa["xN"], smask, boxes), anomaly(fs["xN"], smask, boxes)
    both = np.isfinite(xa) & np.isfinite(xs)
    d = np.where(both, xa - xs, np.nan); xa = np.where(both, xa, np.nan); xs = np.where(both, xs, np.nan)
    W = lambda s: swin(s, t0, t1)
    ta, td, ts = (tr(W(bseries(v, boxes, band)), 100.0) for v in (xa, d, xs))
    ok = bool(abs(td["slope"]) <= td["ci95"] or abs(td["slope"]) < 0.5 * abs(ta["slope"]))
    return {"window": [t0, t1], "n_boxes": int(boxes.sum()), "n_sample_months": int(smask.sum()), "trend_aqua_x_N_pct_per_dec": ta,
            "trend_snpp_x_N_pct_per_dec": ts, "trend_aqua_minus_snpp_pct_per_dec": td,
            "interval_includes_zero": bool(abs(td["slope"]) <= td["ci95"]), "abs_diff_smaller_than_half_aqua": bool(abs(td["slope"]) < 0.5 * abs(ta["slope"])),
            "label": "instrument-checked" if ok else "instrument-dependent"}


def welch(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / a.size, b.var(ddof=1) / b.size
    se = np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (a.size - 1) + vb ** 2 / (b.size - 1)) if se > 0 else float("nan")
    return {"diff": float(b.mean() - a.mean()), "se": float(se), "df": float(df), "ci95": float(sps.t.ppf(0.975, df) * se)}


def after2019(feat, band, e2_end, KK):
    EB = ebaf5()
    e1 = tmask("2015-01", "2019-12"); e2 = tmask("2020-01", e2_end)
    sm = (e1 | e2) & np.isin(MON, SUN[band])
    cand = cand_boxes(LAND_OCEAN) & BAND2D[band]
    boxes = box_set(feat["valid5"], sm, cand)
    clim = e1 & np.isin(MON, SUN[band])
    xN = anomaly(feat["xN"], sm, boxes, clim); Cn = anomaly(EB["C"], sm, boxes, clim)
    Kt = K_t(KK, "Kmeas")
    Pb = -EB["S"] * Kt / 3.0 * xN
    out = {"E1": ["2015-01", "2019-12"], "E2": ["2020-01", e2_end], "n_boxes": int(boxes.sum()), "n_sample_months": int(sm.sum()), "months": list(SUN[band])}
    yrs = {}
    for nm, arr in (("x_N", xN), ("C", Cn), ("P", Pb)):
        s = bseries(arr, boxes, band)
        yrs[nm] = {int(y): float(np.nanmean(s[sm & (YR == y)])) for y in range(2015, int(e2_end[:4]) + 1)}
    out["yearly_means"] = yrs
    y1 = [y for y in range(2015, 2020)]; y2 = [y for y in range(2020, int(e2_end[:4]) + 1)]
    for nm in ("x_N", "C", "P"):
        out[f"delta_{nm}"] = welch([yrs[nm][y] for y in y1], [yrs[nm][y] for y in y2]) | {"mean_E1": float(np.mean([yrs[nm][y] for y in y1])),
                                                                                         "mean_E2": float(np.mean([yrs[nm][y] for y in y2]))}
    out["delta_x_N"] = {k: (v * 100 if k in ("diff", "se", "ci95", "mean_E1", "mean_E2") else v) for k, v in out["delta_x_N"].items()} | {"units": "percent (100 x ln)"}
    out["verdict"] = verdict_after2019(out["delta_C"]["diff"], out["delta_P"]["diff"], out["delta_P"]["ci95"])
    return out


# ------------------------------------------------------------------------------------------------ verification
def verify():
    t0 = time.time()
    res = {"tolerances": {"item1_pct_per_dec": VERIF1_TOL, "item2_W_m2_per_dec": VERIF2_TOL, "identity_ln": IDENT_TOL,
                          "item3_relative": VERIF3_REL, "item3_tau_drift_absolute_pct_per_dec": VERIF3_ABS}}
    ok_all = True
    # ---------------- item 1: Stage 0b reproduction by the G24 1-degree loader and pair/N_d code path
    ref = json.loads((OUT / "stage0" / "nd_trend.json").read_text())
    lf = land_fraction_1deg(); mask = (lf < 0.5) & (abs(lf.lat) <= 60)
    it1 = {}
    for key, pair in (("main", "std"), ("re37", "re37")):
        tau_v, re_v = PAIRS[pair]
        st, have = load_stack("myd08_m3", [tau_v, re_v])
        _, _, nd = pair_1deg(st[tau_v], st[re_v])
        da = xr.DataArray(nd, dims=("time", "lat", "lon"), coords={"time": MASTER, "lat": np.arange(-89.5, 90, 1.0), "lon": np.arange(0.5, 360, 1.0)}).sel(time=slice("2003-01", "2023-12"))
        assert da.time.size == 252 and have[(MASTER >= "2003-01-01") & (MASTER <= "2023-12-01")].all()
        s = area_mean(da, mask).compute()
        t = linear_trend(deseasonalize(s).values)
        rel = 100 * t["slope"] / float(s.mean())
        it1[key] = {"reproduced_pct_per_dec": float(rel), "stage0b_committed_pct_per_dec": ref[key]["relative_pct_per_dec"], "diff": float(rel - ref[key]["relative_pct_per_dec"]),
                    "pass": bool(abs(rel - ref[key]["relative_pct_per_dec"]) <= VERIF1_TOL)}
        print(f"item 1 [{key}] reproduced {rel:+.4f}  committed {ref[key]['relative_pct_per_dec']:+.4f}  diff {rel - ref[key]['relative_pct_per_dec']:+.2e}  pass {it1[key]['pass']}", flush=True)
        ok_all &= it1[key]["pass"]
    res["item1_stage0b_reproduction"] = it1
    # ---------------- item 2: EBAF C band trends, all boxes, all months
    g20 = json.loads((OUT / "g20" / "cmip6_bands.json").read_text())["observed"]["raw"]
    EB = ebaf5()
    sm = tmask("2003-07", "2024-06"); assert sm.sum() == 252
    it2 = {}
    for b in BANDS:
        boxes = BAND2D[b]
        t = tr(bseries(anomaly(EB["C"], sm, boxes), boxes, b)[sm])
        ref_ = g20[b]["C"]
        it2[b] = {"slope": t["slope"], "ci95": t["ci95"], "g20_slope": ref_["slope"], "g20_ci95": ref_["ci95"],
                  "diff_slope": t["slope"] - ref_["slope"], "diff_ci95": t["ci95"] - ref_["ci95"],
                  "pass": bool(abs(t["slope"] - ref_["slope"]) <= VERIF2_TOL and abs(t["ci95"] - ref_["ci95"]) <= VERIF2_TOL)}
        print(f"item 2 [{b}] C trend {t['slope']:+.4f} +- {t['ci95']:.4f}  G20 {ref_['slope']:+.4f} +- {ref_['ci95']:.4f}  diff {it2[b]['diff_slope']:+.5f} / {it2[b]['diff_ci95']:+.5f}  pass {it2[b]['pass']}", flush=True)
        ok_all &= it2[b]["pass"]
    res["item2_ebaf_C_band_trends"] = it2
    # ---------------- identity at every 1-degree cell
    ident = {}
    for src, d, pairs in (("myd08", "myd08_m3", ("std", "re37")), ("mod08", "mod08_m3", ("std", "re37")), ("aqua", "cldprop_aqua", ("std", "re37")),
                          ("snpp", "cldprop_snpp", ("std", "re37"))):
        for pair in pairs:
            tau_v, re_v = PAIRS[pair]
            st, _ = load_stack(d, [tau_v, re_v])
            valid, lg, _ = pair_1deg(st[tau_v], st[re_v])
            resid = (lg["xtau"] - lg["xN"] / 3.0 - 5.0 / 6.0 * lg["xL"])[valid]
            const = float(np.median(resid))
            mx = float(np.max(np.abs(resid - const)))
            ident[f"{src}_{pair}"] = {"n_cells": int(valid.sum()), "constant": const, "max_abs_deviation_ln": mx, "pass": bool(mx <= IDENT_TOL)}
            print(f"identity [{src} {pair}] cells {int(valid.sum())}  constant {const:+.6f} (= -ln(c)/3)  max |x_tau - x_N/3 - 5 x_L/6 - const| = {mx:.2e}  pass {mx <= IDENT_TOL}", flush=True)
            ok_all &= bool(mx <= IDENT_TOL)
    res["identity_1deg_all_cells"] = ident
    # ---------------- item 3: synthetic
    res["item3_synthetic"] = synthetic()
    ok_all &= res["item3_synthetic"]["pass"]
    res["passed"] = bool(ok_all)
    res["wall_seconds"] = time.time() - t0
    print("VERIFY PASSED" if ok_all else "VERIFY FAILED", flush=True)
    d = load_json(); d["verification"] = jdump(res); save_json(d)
    runlog.write(OD / "verify_log", {"inputs": ["data/extract/myd08_m3", "data/extract/myd08_m3x", "data/raw/ceres_ebaf_ed4.2.1", "data/extract/fbct42_ta_4a",
                                                 "outputs/stage0/nd_trend.json", "outputs/g20/cmip6_bands.json", "data/raw/oisst_icec", "data/raw/era5_invariant/era5_lsm.nc"]},
                 {"stage": "verify", "passed": res["passed"]})
    return ok_all


def synthetic():
    """Verification 3: climatological tau, r_e of every 1-degree cell with N_d x exp(-0.05 t/decade) imposed at fixed tau r_e;
    then a tau drift of +1 % per decade (tau only). Same code path as the data (features5 -> run_band)."""
    tau_v, re_v = PAIRS["std"]
    st, _ = load_stack("myd08_m3", [tau_v, re_v])
    win = tmask("2003-07", "2022-06")
    t = np.asarray(st[tau_v][win], np.float64); r = np.asarray(st[re_v][win], np.float64)
    bad = ~((t > 0) & (r > 0)); t[bad] = np.nan; r[bad] = np.nan
    mon = MON[win]
    ct = np.full_like(t, np.nan); cr = np.full_like(r, np.nan)
    for m in range(1, 13):
        s = mon == m
        ct[s] = np.nanmean(t[s], 0); cr[s] = np.nanmean(r[s], 0)
    td = (np.arange(NT)[win] - np.arange(NT)[win][0]) / 120.0                                  # decades since Jul 2003
    imp = (-0.05 * td)[:, None, None]                                                          # imposed change of ln N_d
    def full(a):
        o = np.full((NT, 180, 360), np.nan); o[win] = a
        return o
    spec = {"t0": "2003-07", "t1": "2022-06", "months": "sun", "lf": LAND_OCEAN}
    out = {"note": "SYNTHETIC fields: climatology of Aqua tau, r_e per calendar month and 1-degree cell + imposed trend; S and K are the real ones", "bands": {}}
    ok = True
    for tag, drift in (("N_d_minus5pct", 0.0), ("N_d_minus5pct_plus_tau_drift_1pct", 0.01)):
        tau_s = ct * np.exp(imp / 3.0 + drift * td[:, None, None]); re_s = cr * np.exp(-imp / 3.0)
        F = features5(full(tau_s), full(re_s))
        out.setdefault("runs", {})[tag] = {}
        for b in BANDS:
            r_ = run_band(F, spec, b)
            out["runs"][tag][b] = r_
    for b in BANDS:
        r0, r1 = out["runs"]["N_d_minus5pct"][b], out["runs"]["N_d_minus5pct_plus_tau_drift_1pct"][b]
        exp_P = 0.05 * r0["twomey"]["measured"]["S_K_over_3_band_mean_W_m2_per_unit_lnNd"]
        got_P = r0["twomey"]["measured"]["P"]["slope"]
        got_xN = r0["trends_pct_per_dec"]["x_N"]["slope"]
        dT = r1["T_droplet_part_pct_per_dec"]["slope"] - r0["T_droplet_part_pct_per_dec"]["slope"]
        c = {"n_boxes": r0["n_boxes"], "P_trend": got_P, "P_expected_0.05_x_band_mean_SK_over_3": exp_P, "rel_diff": got_P / exp_P - 1.0,
             "x_N_trend_pct_per_dec": got_xN, "T_change_with_tau_drift_pct_per_dec": dT, "T_change_expected": 1.0 / 6.0, "T_change_diff": dT - 1.0 / 6.0,
             "P_change_with_tau_drift": r1["twomey"]["measured"]["P"]["slope"] - got_P}
        c["pass"] = bool(abs(c["rel_diff"]) <= VERIF3_REL and abs(c["T_change_diff"]) <= VERIF3_ABS)
        out["bands"][b] = c
        ok &= c["pass"]
        print(f"item 3 SYNTHETIC [{b}] boxes {c['n_boxes']}  x_N trend {got_xN:+.5f} (imposed -5)  P {got_P:+.5f} vs expected {exp_P:+.5f}  rel diff {c['rel_diff']:+.2e}; "
              f"tau drift 1 %/dec: T change {dT:+.5f} (expected {1 / 6:+.5f})  pass {c['pass']}", flush=True)
    out["runs"] = {k: {b: {kk: vv for kk, vv in v.items() if kk in ("n_boxes", "trends_pct_per_dec", "T_droplet_part_pct_per_dec", "W_water_part_pct_per_dec")} for b, v in d.items()}
                   for k, d in out["runs"].items()}
    out["pass"] = bool(ok)
    return out


# ------------------------------------------------------------------------------------------------ run
SPECS = {"primary": {"src": "myd08", "pair": "std", "t0": "2003-07", "t1": "2022-06", "months": "sun", "lf": LAND_OCEAN},
         "retrieval_3p7um": {"src": "myd08", "pair": "re37", "t0": "2003-07", "t1": "2022-06", "months": "sun", "lf": LAND_OCEAN},
         "window_to_Jun2021": {"src": "myd08", "pair": "std", "t0": "2003-07", "t1": "2021-06", "months": "sun", "lf": LAND_OCEAN},
         "window_to_Jun2024": {"src": "myd08", "pair": "std", "t0": "2003-07", "t1": "2024-06", "months": "sun", "lf": LAND_OCEAN},
         "all_months": {"src": "myd08", "pair": "std", "t0": "2003-07", "t1": "2022-06", "months": "all", "lf": LAND_OCEAN},
         "terra_to_Jun2019": {"src": "mod08", "pair": "std", "t0": "2003-07", "t1": "2019-06", "months": "sun", "lf": LAND_OCEAN},
         "land_fraction_lt_0.5": {"src": "myd08", "pair": "std", "t0": "2003-07", "t1": "2022-06", "months": "sun", "lf": 0.5}}


def mechanism(prim, labels):
    Nv, Wv, Tv = prim["verdict_N_d"]["category"], prim["verdict_water"]["category"], prim["twomey"]["measured"]["verdict"]["category"]
    acc = Tv == "the droplet-number change accounts for the darkening"
    if Nv == "fell" and acc:
        reading = "droplet route"
        if labels["instrument"] == "instrument-dependent" or not labels["patterned"]:
            reading += ": accounts for in the band mean, not confirmed"
    elif Nv != "fell" and Wv == "fell":
        reading = "water route"
    else:
        reading = "neither: the liquid-cloud retrievals do not show the change (search moves to ice and mixed cloud and to cloud structure)"
    return {"reading": reading, "inputs": {"N_d": Nv, "water": Wv, "twomey_measured": Tv}}


def run():
    t0 = time.time()
    d = load_json()
    if not d.get("verification", {}).get("passed"):
        raise SystemExit("stored verification has not passed: run `verify` first")
    out = {"meta": {"prereg": "docs/analysis_plan.md G24, 2026-11-11T08:22:17Z", "specs": SPECS, "utc_start": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
           "verification": d["verification"], "samples": {}}
    feats = {k: get_feat(*k) for k in (("myd08", "std"), ("myd08", "re37"), ("mod08", "std"), ("aqua", "std"), ("snpp", "std"))}
    for name, sp in SPECS.items():
        out["samples"][name] = {}
        feat = feats[(sp["src"], sp["pair"])]
        aux = feats[("myd08", "re37")] if name == "primary" else None
        for b in BANDS:
            out["samples"][name][b] = run_band(feat, sp, b, aux=aux)
            r = out["samples"][name][b]
            print(f"[{name} {b}] boxes {r['n_boxes']} / {r['n_candidate_boxes']}  months {r['n_sample_months']}  x_N {r['trends_pct_per_dec']['x_N']['slope']:+.3f} +- {r['trends_pct_per_dec']['x_N']['ci95']:.3f} %/dec  "
                  f"O {r['ceres_trends_W_m2_per_dec']['C']['slope']:+.3f} +- {r['ceres_trends_W_m2_per_dec']['C']['ci95']:.3f}  "
                  f"P {r['twomey']['measured']['P']['slope']:+.3f} +- {r['twomey']['measured']['P']['ci95']:.3f}  -> {r['twomey']['measured']['verdict']['category']}", flush=True)
    out["instrument_check"] = {b: instrument_check(b) for b in BANDS}
    KK = albedo_tables(LAND_OCEAN)
    out["after_2019"] = {b: {"snpp_E2_to_Dec2023": after2019(feats[("snpp", "std")], b, "2023-12", KK),
                             "aqua_myd08_sensitivity_E2_to_Dec2021": after2019(feats[("myd08", "std")], b, "2021-12", KK)} for b in BANDS}
    # labels, falsifiers, mechanism reading (primary sample)
    out["labels_and_verdicts"] = {}
    for b in BANDS:
        p = out["samples"]["primary"][b]
        cat = lambda r, kind="measured": r["twomey"][kind]["verdict"]["category"]
        labels = {"retrieval_robust": cat(out["samples"]["retrieval_3p7um"][b]) == cat(p),
                  "window_robust": cat(out["samples"]["window_to_Jun2021"][b]) == cat(p),
                  "instrument": out["instrument_check"][b]["label"],
                  "patterned": p["pattern_test_P_vs_C"]["patterned"],
                  "category_analytic_K": cat(p, "analytic")}
        k = p["K"]["sunlit_mean"]
        fals = {"identity_max_abs_box_level_ln": p["identity_max_abs_box_level"], "identity_fails": bool(p["identity_max_abs_box_level"] > IDENT_TOL),
                "ratio_analytic_over_measured_K": k["ratio_analytic_over_measured_K"], "ratio_outside_factor_3": bool(not (1 / 3 <= k["ratio_analytic_over_measured_K"] <= 3)),
                "share_liquid_in_types_with_D_measured_positive": k["share_liquid_in_types_with_D_measured_positive"],
                "share_below_0.9": bool(k["share_liquid_in_types_with_D_measured_positive"] < 0.9),
                "all_types_holding_90pct_have_D_positive_all_sunlit_months": k["all_types_holding_90pct_have_D_positive_all_sunlit_months"],
                "instrument_dependent": labels["instrument"] == "instrument-dependent",
                "retrieval_fraction_trend_pp_per_dec": p["extras"]["liquid_retrieval_fraction_pp_per_dec"]["slope"], "sample_dependent": p["sample_dependent"]}
        fals["twomey_verdict_withheld"] = bool(fals["ratio_outside_factor_3"] or fals["share_below_0.9"])
        out["labels_and_verdicts"][b] = {"verdict_measured_K": p["twomey"]["measured"]["verdict"], "verdict_analytic_K": p["twomey"]["analytic"]["verdict"],
                                         "O_differs_from_zero": p["O_differs_from_zero"], "N_d": p["verdict_N_d"], "water": p["verdict_water"], "labels": labels,
                                         "falsifier_checks": fals, "mechanism_reading": mechanism(p, labels)}
    out["verification_item4_K_and_SK_over_3"] = {b: {"K_measured_sunlit_mean": out["samples"]["primary"][b]["K"]["sunlit_mean"]["K_measured"],
                                                     "K_analytic_sunlit_mean": out["samples"]["primary"][b]["K"]["sunlit_mean"]["K_analytic"],
                                                     "K_over_3_measured": out["samples"]["primary"][b]["K"]["sunlit_mean"]["K_measured"] / 3,
                                                     "S_K_over_3_measured_W_m2_per_unit_lnNd": out["samples"]["primary"][b]["twomey"]["measured"]["S_K_over_3_band_mean_W_m2_per_unit_lnNd"],
                                                     "S_K_over_3_analytic_W_m2_per_unit_lnNd": out["samples"]["primary"][b]["twomey"]["analytic"]["S_K_over_3_band_mean_W_m2_per_unit_lnNd"],
                                                     "G4_corridor_total_albedo_per_unit_lnNd": G4_RATIO} for b in BANDS}
    out["meta"]["wall_seconds"] = time.time() - t0
    save_json(jdump(out))
    runlog.write(OD, {"inputs": ["data/extract/myd08_m3", "data/extract/myd08_m3x", "data/extract/mod08_m3", "data/extract/cldprop_aqua", "data/extract/cldprop_snpp",
                                 "data/extract/fbct42_ta_4a", "data/raw/ceres_ebaf_ed4.2.1", "data/raw/oisst_icec", "data/raw/era5_invariant/era5_lsm.nc"]},
                 {"stage": "run", "wall_seconds": out["meta"]["wall_seconds"]})
    print(f"wrote {DEST} ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    if stage == "verify":
        raise SystemExit(0 if verify() else 1)
    elif stage == "run":
        run()
    else:
        raise SystemExit("usage: g24_property_budget.py verify|run")
