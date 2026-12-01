"""G25: is the 40-60 degree darkening a loss of cloud amount, a shift from thick to thin optical-depth classes, or a dimming
within cloud types? (pre-registered in docs/analysis_plan.md, "G25", 2026-11-11T08:55:17Z; the registration is binding)

Data: CERES FBCT 42 cloud types (6 optical-depth bins x 7 pressure layers), data/extract/fbct42_ta_4a (Terra + Aqua Ed4A,
Jan 2003 - Apr 2022) and fbct42_n20_1b (NOAA-20, May 2018 - Jul 2024), merged as in g10_sh_cloudtypes.merged (calendar-month
mean offset of the overlap May 2018 - Apr 2022 removed from NOAA-20, applied to every term series at the 1-degree cell level).
Bands: 1-degree cells centred 40.5-59.5 S and N, equal-area weights, S-bar/S insolation normalisation as g9.band_series.

Decomposition per cell and month (registration, "Decomposition"), exact:
  q_k = f_k e_k, q_k - qbar_k = M_k + V_k, V_k = V_F,k + V_clr,k; M = M_amt + M_tau + M_p + M_x.
Climatologies (calendar-month, per cell and type): Terra + Aqua, Jul 2003 - Apr 2022, months with a valid all_sw. The same
constants are applied to the NOAA-20 series before the merge.

Stages (`python scripts/southern_shift/g25_type_budget.py verify|run`):
  verify  registered verification items 1-3; prints no trend of any part of the real record (only differences to references);
          writes the "verification" key of outputs/g25/type_budget.json.
  run     everything else (refuses to start unless the stored verification passed).
Cache (gitignored): outputs/g25/fbct_rows_ta.nc, fbct_rows_n20.nc (amount, sw, clr_sw, all_sw, insol of the band rows only).
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, sys, time, warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats as sps

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g9_sh_candidates as g9
from g9_sh_candidates import trend_of
from darkening.config import ROOT, OUT
from darkening.grids import land_fraction_1deg
from darkening.stats import zone_weights
from darkening import runlog

warnings.filterwarnings("ignore", category=RuntimeWarning)
OD = OUT / "g25"
DEST = OD / "type_budget.json"
EX = ROOT / "data" / "extract"
SRC_TA, SRC_N20 = "fbct42_ta_4a", "fbct42_n20_1b"
BANDS = ("40-60S", "40-60N")
BAND_ROWS = {"40-60S": slice(0, 20), "40-60N": slice(20, 40)}          # in the stored 40-row block
SLR = np.r_[30:50, 130:150]                                           # 1-degree rows -59.5..-40.5, 40.5..59.5
SUN = {"40-60S": (10, 11, 12, 1, 2, 3), "40-60N": (4, 5, 6, 7, 8, 9)}   # as g21_structural.SUN_MONTHS
TA_T = pd.date_range("2003-01-01", "2022-04-01", freq="MS")
N20_T = pd.date_range("2018-05-01", "2024-07-01", freq="MS")
MERGED_T = pd.date_range("2003-01-01", "2024-07-01", freq="MS")
CLIM_T0, CLIM_T1 = "2003-07", "2022-04"                                # climatology window (Terra + Aqua within the window)
T0 = "2003-07"
LAYERS = np.array([900.0, 740.0, 620.0, 500.0, 375.0, 245.0, 95.0])
LAYER_CLASS = {"low": [0, 1], "mid": [2, 3], "high": [4, 5, 6]}       # g10_sh_cloudtypes.CLASSES
OD_CLASS = {"thin": [0, 1], "medium": [2, 3], "thick": [4, 5]}         # bin edges 1.27, 3.55, 9.38, 22.63, 60
LAND_OCEAN = 0.1
TOL_SERIES_TREND = 1e-4          # verification 1: recomputed G10 term series vs this code, band trend (W m-2 dec-1)
TOL_COMMITTED = 0.005            # verification 1: committed G10 total
TOL_EXACT = 1e-6                 # verification 2
TOL_SYN = 0.01                   # verification 3 (relative to the synthetic trend)
SCALARS = (["Craw", "C", "M_amt", "M_tau", "M_p", "M_x", "V_F", "V_clr", "tot"]
           + [f"Mtau_od_{c}" for c in OD_CLASS] + [f"Mtau_ly_{c}" for c in LAYER_CLASS]
           + [f"VF_od_{c}" for c in OD_CLASS] + [f"VF_ly_{c}" for c in LAYER_CLASS]
           + [f"amt_{c}" for c in OD_CLASS] + [f"Craw_ly_{c}" for c in LAYER_CLASS])
TYPED = ("f", "M", "VF")
PARTS = ("M_amt", "M_tau", "M_p", "M_x", "V_F", "V_clr")
SAMPLES = {"primary": {"rec": "merged", "t1": "2024-06", "cells": "all", "months": False, "e2_end": 2023},
           "terra_aqua_only": {"rec": "ta", "t1": "2022-04", "cells": "all", "months": False, "e2_end": 2021},
           "ocean_only": {"rec": "merged", "t1": "2024-06", "cells": "ocean", "months": False, "e2_end": 2023},
           "sunlit_half_year": {"rec": "merged", "t1": "2024-06", "cells": "all", "months": True, "e2_end": 2023}}


# ------------------------------------------------------------------------------------------------ small helpers
def jdump(o):
    return json.loads(json.dumps(o, default=float))


def load_json():
    return json.loads(DEST.read_text()) if DEST.exists() else {}


def save_json(d):
    OD.mkdir(parents=True, exist_ok=True)
    DEST.write_text(json.dumps(d, indent=1, default=float))


def tr(s, t0=T0, t1="2024-06", times=None):
    """g9.trend_of of a monthly numpy series (NaN = missing, positions kept) -> dict(slope, se, ci95, n, r1, n_eff)."""
    da = xr.DataArray(np.asarray(s, float), dims="time", coords={"time": times})
    try:
        t = trend_of(da, t0, t1)
    except ValueError as e:
        return {"slope": float("nan"), "se": float("nan"), "ci95": float("nan"), "n": int(np.isfinite(s).sum()), "error": str(e)}
    return {k: float(v) for k, v in t.items()}


def welch(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / a.size, b.var(ddof=1) / b.size
    se = np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (a.size - 1) + vb ** 2 / (b.size - 1)) if se > 0 else float("nan")
    return {"diff": float(b.mean() - a.mean()), "se": float(se), "df": float(df), "ci95": float(sps.t.ppf(0.975, df) * se)}


# ------------------------------------------------------------------------------------------------ raw rows (cached)
class Src:
    """Band-row arrays of one source: amt, sw (T,6,7,Y,X) percent / W m-2; clr, allsw, ins (T,Y,X); t = month starts."""
    def __init__(self, amt, sw, clr, allsw, ins, t):
        self.amt, self.sw, self.clr, self.allsw, self.ins, self.t = amt, sw, clr, allsw, ins, pd.DatetimeIndex(t)
        self.mon = self.t.month.values

    def band(self, b):
        r = BAND_ROWS[b]
        return Src(self.amt[..., r, :], self.sw[..., r, :], self.clr[:, r], self.allsw[:, r], self.ins[:, r], self.t)


def _read(f):
    ds = xr.open_dataset(f)
    assert np.allclose(ds.lat.values[SLR], np.r_[np.arange(-59.5, -39.5), np.arange(40.5, 60.5)]) and ds.od_bin.size == 6 and ds.press_layer.size == 7
    assert np.allclose(ds.press_layer.values, LAYERS)
    t = pd.Timestamp(ds.time.values[0])
    assert (t.year, t.month) == (int(f.name[-9:-5]), int(f.name[-5:-3])), f.name
    g = lambda v: ds[v].isel(time=0, lat=SLR).values.astype(np.float32)
    out = (g("amount"), g("sw"), g("clr_sw"), g("all_sw"), g("insol"))
    ds.close()
    return out


def load_rows(name, times):
    """Rows of one source for the months `times` (cached in outputs/g25)."""
    short = "ta" if name == SRC_TA else "n20"
    p = OD / f"fbct_rows_{short}.nc"
    if p.exists():
        ds = xr.open_dataset(p)
        assert pd.DatetimeIndex(ds.time.values).equals(times)
        S = Src(ds.amt.values, ds.sw.values, ds.clr.values, ds.allsw.values, ds.ins.values, times)
        ds.close()
        return S
    files = [EX / name / f"{name}_{t.year:04d}{t.month:02d}.nc" for t in times]
    missing = [f.name for f in files if not f.exists()]
    assert not missing, missing
    with Pool(8) as pool:
        res = pool.map(_read, files, chunksize=4)
    S = Src(*[np.stack([r[i] for r in res]) for i in range(5)], times)
    OD.mkdir(parents=True, exist_ok=True)
    xr.Dataset({"amt": (("time", "od", "pl", "row", "lon"), S.amt), "sw": (("time", "od", "pl", "row", "lon"), S.sw),
                "clr": (("time", "row", "lon"), S.clr), "allsw": (("time", "row", "lon"), S.allsw), "ins": (("time", "row", "lon"), S.ins)},
               coords={"time": times}).to_netcdf(p)
    return S


# ------------------------------------------------------------------------------------------------ filling and climatology
def fill_clims(S):
    """g10_sh_cloudtypes.terms fill values from the source's own record: calendar-month mean of e = clr - sw per cell and type, and
    of clr per cell (NaN skipped; NaN where none)."""
    Y, X = S.clr.shape[1:]
    ks, kn = np.zeros((12, 6, 7, Y, X)), np.zeros((12, 6, 7, Y, X))
    cs, cn = np.zeros((12, Y, X)), np.zeros((12, Y, X))
    for i in range(S.t.size):
        m = S.mon[i] - 1
        clr = S.clr[i].astype(np.float64)
        e = clr[None, None] - S.sw[i].astype(np.float64)
        fin = np.isfinite(e)
        ks[m] += np.where(fin, e, 0.0); kn[m] += fin
        fc = np.isfinite(clr)
        cs[m] += np.where(fc, clr, 0.0); cn[m] += fc
    with np.errstate(invalid="ignore", divide="ignore"):
        return {"kc": np.where(kn > 0, ks / kn, np.nan), "cc": np.where(cn > 0, cs / cn, np.nan)}


def filled(S, i, fc):
    """f, e, sw, clr (e = clr - sw with g10's climatological fill where a present type has no flux; absent types e = 0) and the
    valid-cell mask (all_sw finite), plus the numbers of filled / unfillable type-cells and the amount weights involved."""
    m = S.mon[i] - 1
    f = np.nan_to_num(S.amt[i].astype(np.float64)) / 100.0
    clr = S.clr[i].astype(np.float64)
    e = clr[None, None] - S.sw[i].astype(np.float64)
    present = f > 0
    miss = np.isnan(e) & present
    e1 = np.where(miss, fc["kc"][m], e)
    unfill = present & np.isnan(e1)
    e1 = np.where(present & ~np.isnan(e1), e1, 0.0)
    clr_f = np.nan_to_num(np.where(np.isnan(clr), fc["cc"][m], clr))
    sw = clr_f[None, None] - e1
    valid = np.isfinite(S.allsw[i])
    diag = (int((miss & valid).sum()), int((unfill & valid).sum()), float((f * (miss & valid)).sum()), float((f * (unfill & valid)).sum()),
            float((f * (present & valid)).sum()))
    return f, e1, sw, clr_f, valid, diag


def clim_from(S, fc):
    """Calendar-month climatology over CLIM_T0..CLIM_T1 (valid cell-months only): fb, eb, cb, sb (12,6,7,Y,X), clrb (12,Y,X)."""
    Y, X = S.clr.shape[1:]
    F, Q, CF, SF = [np.zeros((12, 6, 7, Y, X)) for _ in range(4)]
    CL = np.zeros((12, Y, X))
    n = np.zeros((12, Y, X))
    w = (S.t >= pd.Timestamp(CLIM_T0 + "-01")) & (S.t <= pd.Timestamp(CLIM_T1 + "-01"))
    for i in np.flatnonzero(w):
        f, e, sw, clr, valid, _ = filled(S, i, fc)
        m = S.mon[i] - 1
        v = valid.astype(np.float64)
        F[m] += f * v; Q[m] += f * e * v; CF[m] += f * clr[None, None] * v; SF[m] += f * sw * v; CL[m] += clr * v
        n[m] += v
    with np.errstate(invalid="ignore", divide="ignore"):
        nn = np.where(n > 0, n, np.nan)[:, None, None]
        fb = np.nan_to_num(F / nn)
        pos = fb > 0
        eb = np.where(pos, np.nan_to_num(Q / nn) / np.where(pos, fb, 1.0), 0.0)
        cb = np.where(pos, np.nan_to_num(CF / nn) / np.where(pos, fb, 1.0), 0.0)
        sb = np.where(pos, np.nan_to_num(SF / nn) / np.where(pos, fb, 1.0), 0.0)
        clrb = np.nan_to_num(CL / np.where(n > 0, n, np.nan))
    return {"fb": fb, "eb": eb, "cb": cb, "sb": sb, "clrb": clrb, "n": n}


# ------------------------------------------------------------------------------------------------ the decomposition (one source)
def terms(S, fc, cl):
    """Per-cell monthly term series of one source with climatology `cl`: dict of float64 (T,Y,X) scalars and float32 (T,6,7,Y,X) typed."""
    T = S.t.size
    Y, X = S.clr.shape[1:]
    out = {k: np.full((T, Y, X), np.nan) for k in SCALARS}
    typed = {k: np.full((T, 6, 7, Y, X), np.nan, np.float32) for k in TYPED}
    diag = np.zeros(5)
    odi = {c: OD_CLASS[c] for c in OD_CLASS}
    lyi = {c: LAYER_CLASS[c] for c in LAYER_CLASS}
    for i in range(T):
        f, e, sw, clr, valid, d = filled(S, i, fc)
        diag += d
        m = S.mon[i] - 1
        fb, eb, cb, sb = cl["fb"][m], cl["eb"][m], cl["cb"][m], cl["sb"][m]
        qb = fb * eb
        df = f - fb
        Mk = df * eb
        VFk = -f * (sw - sb)
        VCk = f * (clr[None, None] - cb)
        q = f * e
        ftot = f.sum((0, 1)); ftb = fb.sum((0, 1))
        dft = ftot - ftb
        pbar = np.where(ftb > 0, fb / np.where(ftb > 0, ftb, 1.0), 0.0)
        r = df - dft * pbar
        fj, fl = fb.sum(1), fb.sum(0)                                                 # (6,Y,X), (7,Y,X)
        ej = np.where(fj > 0, qb.sum(1) / np.where(fj > 0, fj, 1.0), 0.0)
        el = np.where(fl > 0, qb.sum(0) / np.where(fl > 0, fl, 1.0), 0.0)
        rj, rl = r.sum(1), r.sum(0)
        Mtau_j = rj * ej
        Mtau = Mtau_j.sum(0)
        Mp = (rl * el).sum(0)
        Mx = (r * eb).sum((0, 1)) - Mtau - Mp
        Mtau_l = (r * ej[:, None]).sum(0)                                              # M_tau allocated to layers (7,Y,X)
        VF_j, VF_l = VFk.sum(1), VFk.sum(0)
        s = {"Craw": q.sum((0, 1)), "C": q.sum((0, 1)) - qb.sum((0, 1)), "M_amt": dft * (pbar * eb).sum((0, 1)), "M_tau": Mtau, "M_p": Mp, "M_x": Mx,
             "V_F": VFk.sum((0, 1)), "V_clr": VCk.sum((0, 1)), "tot": S.clr[i].astype(np.float64) - S.allsw[i].astype(np.float64)}
        for c, idx in odi.items():
            s[f"Mtau_od_{c}"] = Mtau_j[idx].sum(0); s[f"VF_od_{c}"] = VF_j[idx].sum(0); s[f"amt_{c}"] = 100.0 * f.sum(1)[idx].sum(0)
        for c, idx in lyi.items():
            s[f"Mtau_ly_{c}"] = Mtau_l[idx].sum(0); s[f"VF_ly_{c}"] = VF_l[idx].sum(0); s[f"Craw_ly_{c}"] = q.sum(0)[idx].sum(0)
        for k, v in s.items():
            out[k][i] = np.where(valid, v, np.nan)
        for k, v in (("f", f), ("M", Mk), ("VF", VFk)):
            typed[k][i] = np.where(valid[None, None], v, np.nan)
    return out, typed, diag


def merge_series(a, b, ta_t, n_t):
    """g10_sh_cloudtypes.merged for one array (time first): NOAA-20 from May 2022 minus the calendar-month overlap offset."""
    ova = (ta_t >= "2018-05-01") & (ta_t <= "2022-04-01"); ovb = (n_t >= "2018-05-01") & (n_t <= "2022-04-01")
    post = n_t >= "2022-05-01"
    mon_o = n_t.month.values[ovb]
    mon_a = ta_t.month.values[ova]
    bo, ao, bp = b[ovb], a[ova], b[post]
    out = np.empty((post.sum(),) + b.shape[1:], np.float64)
    for m in range(1, 13):
        diff = np.nanmean(bo[mon_o == m].astype(np.float64), 0) - np.nanmean(ao[mon_a == m].astype(np.float64), 0)
        sel = n_t.month.values[post] == m
        out[sel] = bp[sel].astype(np.float64) - diff
    return np.concatenate([a.astype(np.float64), out], 0).astype(a.dtype)


class Rec:
    """Term series of a record (all arrays time first over `t`), plus the insolation S (T,Y,X) and the latitudes of the band rows."""
    def __init__(self, sc, ty, ins, t, lat):
        self.sc, self.ty, self.ins, self.t, self.lat = sc, ty, ins, pd.DatetimeIndex(t), lat


def lat_rows(b):
    return (np.arange(-59.5, -39.5) if b == "40-60S" else np.arange(40.5, 60.5))


def build_records(Sta, Sn20, b, cl=None):
    """Both records (Terra+Aqua only; merged) of one band. Returns (rec_ta, rec_merged, diag, climatology)."""
    ta, n = Sta.band(b), Sn20.band(b)
    fta = fill_clims(ta)
    cl = cl or clim_from(ta, fta)
    sc_a, ty_a, d_a = terms(ta, fta, cl)
    sc_n, ty_n, d_n = terms(n, fill_clims(n), cl)
    lat = lat_rows(b)
    rec_ta = Rec(sc_a, ty_a, ta.ins.astype(np.float64), TA_T, lat)
    post = N20_T >= "2022-05-01"
    sc_m = {k: merge_series(sc_a[k], sc_n[k], TA_T, N20_T) for k in SCALARS}
    ty_m = {k: merge_series(ty_a[k], ty_n[k], TA_T, N20_T) for k in TYPED}
    ins_m = np.concatenate([ta.ins.astype(np.float64), n.ins[post].astype(np.float64)], 0)
    rec_m = Rec(sc_m, ty_m, ins_m, MERGED_T, lat)
    return rec_ta, rec_m, {"ta": d_a, "n20": d_n}, cl


# ------------------------------------------------------------------------------------------------ band series
def ocean_mask(b):
    lf = land_fraction_1deg()
    lat = lat_rows(b)
    sub = lf.sel(lat=slice(lat[0] - 0.01, lat[-1] + 0.01))
    assert np.allclose(sub.lat.values, lat) and sub.lon.size == 360
    return sub.values < LAND_OCEAN


def band_series(rec, spec, b, with_typed=True):
    """Equal-area band means for one sample of the rec: dict name -> (T,) arrays (NaN outside the sample), typed -> (T,6,7).
    Flux terms are multiplied by S-bar/S (S-bar = the cell's mean insolation over the sample window); amount terms are not.
    Cell-months used: all_sw valid, S > 0, the cell mask; the same set for every term."""
    t = rec.t
    win = (t >= pd.Timestamp(T0 + "-01")) & (t <= pd.Timestamp(spec["t1"] + "-01"))
    S = rec.ins
    Sbar = np.nanmean(S[win], 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        G = Sbar[None] / np.where(S > 0, S, np.nan)
    cell = ocean_mask(b) if spec["cells"] == "ocean" else np.ones(S.shape[1:], bool)
    ok = np.isfinite(rec.sc["C"]) & (S > 0) & cell[None]
    wy = zone_weights(xr.DataArray(rec.lat, dims="lat", coords={"lat": rec.lat})).values
    W = wy[None, :, None] * ok
    den = W.sum((1, 2))
    tmask = win.copy()
    if spec["months"]:
        tmask &= np.isin(t.month.values, SUN[b])

    def bm(x, norm):
        x = np.asarray(x, np.float64)
        sh = x.shape
        x = x.reshape(sh[0], -1, sh[-2], sh[-1])
        xz = np.where(ok[:, None], x * (G[:, None] if norm else 1.0), 0.0)
        num = np.einsum("tkyx,tyx->tk", xz, W)
        with np.errstate(invalid="ignore", divide="ignore"):
            o = num / np.where(den > 0, den, np.nan)[:, None]
        o[~tmask] = np.nan
        return o.reshape((sh[0],) + sh[1:-2])

    out = {k: bm(v, not k.startswith("amt_")) for k, v in rec.sc.items()}
    # "tot" (clr_sw - all_sw, a check series only) is missing where the product has no clear-sky flux: mean over its finite cells,
    # as g9.band_series does (a NaN cell would otherwise void the band month; found by verify item 1, fixed before any result).
    xt = np.asarray(rec.sc["tot"], np.float64) * G
    wt = W * np.isfinite(xt)
    with np.errstate(invalid="ignore", divide="ignore"):
        ot = (np.nan_to_num(xt) * wt).sum((1, 2)) / np.where(wt.sum((1, 2)) > 0, wt.sum((1, 2)), np.nan)
    ot[~tmask] = np.nan
    out["tot"] = ot
    ty = {k: bm(v, k != "f") for k, v in rec.ty.items()} if with_typed else {}
    ty_f = ty.get("f")
    if ty_f is not None:
        ty["f"] = ty_f * 100.0                                                        # percentage points
    return out, ty, {"n_cell_months": int(ok[tmask].sum()), "n_months": int(tmask.sum()), "n_cells_ever": int(ok[tmask].any(0).sum()),
                     "check_all_terms_finite_where_ok": bool(all(np.isfinite(np.asarray(v)[ok & tmask[:, None, None]]).all() for k, v in rec.sc.items() if k != "tot"))}


# ------------------------------------------------------------------------------------------------ categories and rules
def category(x, ci, O):
    """Registration, "Decision rules"."""
    if not np.isfinite(x) or not np.isfinite(ci):
        return "not defined"
    if x / O >= 0.5 and (x - ci) / O > 0.25:
        return "carries"
    if x - ci > 0 and x / O >= 0.2:
        return "contributes"
    if x + ci < 0:
        return "opposes"
    return "not detected"


def part_table(series, rec_t, t1, t0=T0, names=None):
    """Trend dicts for the parts and their combinations; series from band_series (scalars)."""
    s = dict(series)
    s["M_tau_plus_V_F"] = s["M_tau"] + s["V_F"]
    s["joint_redistribution"] = s["M_tau"] + s["M_p"] + s["M_x"]
    s["sum_of_parts"] = s["M_amt"] + s["M_tau"] + s["M_p"] + s["M_x"] + s["V_F"] + s["V_clr"]
    return {k: tr(v, t0, t1, rec_t) for k, v in s.items() if names is None or k in names}, s


def categorise(T):
    O, cO = T["C"]["slope"], T["C"]["ci95"]
    detect = bool(O - cO > 0)
    cats = {}
    for k in PARTS + ("M_tau_plus_V_F", "joint_redistribution"):
        cats[k] = category(T[k]["slope"], T[k]["ci95"], O) if detect else "no detectable trend"
    return detect, cats


def reading(T, detect, cats, thick_fell):
    out = {"detectable": detect, "routes_all": [], "route": None}
    if not detect:
        out["route"] = "no detectable trend; no part named"
        return out
    b_state = "not applicable (M_tau neither carries nor contributes)"
    b_cat = None
    if cats["M_tau"] in ("carries", "contributes"):
        if cats["V_F"] == "opposes":
            b_cat = cats["M_tau_plus_V_F"]
            b_state = "optical-depth shift not separable from a retrieval change"
        else:
            b_state = "radiatively confirmed"
    out["radiative_confirmation"] = {"label": b_state, "category_of_M_tau_plus_V_F": b_cat}
    if cats["M_tau"] == "carries" and b_state == "radiatively confirmed" and thick_fell:
        out["routes_all"].append("thick-cloud route")
    if cats["M_amt"] == "carries":
        out["routes_all"].append("amount route")
    if cats["V_F"] == "carries":
        out["routes_all"].append("within-type route")
    out["route"] = out["routes_all"][0] if out["routes_all"] else "no route named; parts listed with their categories"
    out["more_than_one_route_met"] = bool(len(out["routes_all"]) > 1)
    out["parts_categories"] = {k: cats[k] for k in ("M_amt", "M_tau", "V_F")}
    return out


def sample_result(rec, spec, b, full=True):
    series, ty, info = band_series(rec, spec, b)
    t1 = spec["t1"]
    tab, s = part_table(series, rec.t, t1)
    detect, cats = categorise(tab)
    O = tab["C"]["slope"]
    res = {"spec": spec, "info": info, "O": tab["C"], "O_raw_Craw": tr(series["Craw"], T0, t1, rec.t), "O_detectable": detect}
    res["parts"] = {k: dict(tab[k], share_of_O=tab[k]["slope"] / O, category=cats.get(k, "n/a (check series)"))
                    for k in PARTS + ("M_tau_plus_V_F", "joint_redistribution", "sum_of_parts")}
    res["classes_amount_pp_per_dec"] = {c: tr(series[f"amt_{c}"], T0, t1, rec.t) for c in OD_CLASS}
    thick = res["classes_amount_pp_per_dec"]["thick"]
    res["thick_cloud_loss_flag"] = bool(thick["slope"] + thick["ci95"] < 0)
    res["split_od_class"] = {"M_tau": {c: tr(series[f"Mtau_od_{c}"], T0, t1, rec.t) for c in OD_CLASS},
                             "V_F": {c: tr(series[f"VF_od_{c}"], T0, t1, rec.t) for c in OD_CLASS}}
    res["split_layer_class"] = {"M_tau": {c: tr(series[f"Mtau_ly_{c}"], T0, t1, rec.t) for c in LAYER_CLASS},
                                "V_F": {c: tr(series[f"VF_ly_{c}"], T0, t1, rec.t) for c in LAYER_CLASS}}
    res["arrays_6x7"] = {}
    for nm, key in (("M_k", "M"), ("V_F_k", "VF"), ("f_k_pp", "f")):
        sl = np.full((6, 7), np.nan); ci = np.full((6, 7), np.nan)
        for j in range(6):
            for l in range(7):
                d = tr(ty[key][:, j, l], T0, t1, rec.t)
                sl[j, l], ci[j, l] = d["slope"], d["ci95"]
        res["arrays_6x7"][nm] = {"slope": sl.tolist(), "ci95": ci.tolist(), "rows": "od bins 0-5 (edges 1.27, 3.55, 9.38, 22.63, 60)",
                                 "cols": "layers 900, 740, 620, 500, 375, 245, 95 hPa"}
    res["reading"] = reading(tab, detect, cats, res["thick_cloud_loss_flag"])
    # falsifiers
    tot = tr(series["tot"], T0, t1, rec.t)
    mx, mt, mp = abs(tab["M_x"]["slope"]), abs(tab["M_tau"]["slope"]), abs(tab["M_p"]["slope"])
    res["falsifier_checks"] = {"trend_sum_q_minus_trend_clr_minus_all": tab["C"]["slope"] - tot["slope"], "trend_Craw_minus_trend_clr_minus_all": res["O_raw_Craw"]["slope"] - tot["slope"],
                               "clr_minus_all_trend": tot, "exceeds_0.05": bool(abs(res["O_raw_Craw"]["slope"] - tot["slope"]) > 0.05),
                               "abs_Mx_over_larger_of_abs_Mtau_abs_Mp": mx / max(mt, mp) if max(mt, mp) > 0 else float("inf"),
                               "Mx_exceeds_half": bool(mx > 0.5 * max(mt, mp)),
                               "joint_redistribution_trend": tab["joint_redistribution"],
                               "exactness_trend_C_minus_sum_of_parts": tab["C"]["slope"] - tab["sum_of_parts"]["slope"]}
    # to Dec 2019
    tab19, _ = part_table(series, rec.t, "2019-12")
    d19, c19 = categorise(tab19)
    res["trend_to_Dec2019"] = {"window": [T0, "2019-12"], "O": tab19["C"], "O_detectable": d19,
                               "parts": {k: dict(tab19[k], share_of_O=tab19[k]["slope"] / tab19["C"]["slope"], category=c19[k]) for k in cats}}
    # after 2019
    yr = rec.t.year.values
    def ann(x, y):
        m = (yr == y) & np.isfinite(x)
        return float(x[m].mean()) if m.any() else float("nan")
    names = PARTS + ("M_tau_plus_V_F", "C")
    sy = dict(s)
    y1, y2 = list(range(2015, 2020)), list(range(2020, spec["e2_end"] + 1))
    a19 = {"E1": [2015, 2019], "E2": [2020, spec["e2_end"]], "months": "sunlit" if spec["months"] else "all"}
    dC = None
    for k in names:
        v1, v2 = [ann(sy[k], y) for y in y1], [ann(sy[k], y) for y in y2]
        w = welch(v1, v2)
        a19[k] = dict(w, mean_E1=float(np.mean(v1)), mean_E2=float(np.mean(v2)), annual_E1=v1, annual_E2=v2)
    for k in names:
        if k != "C":
            sh = a19[k]["diff"] / a19["C"]["diff"]
            a19[k]["share_of_delta_C"] = sh
            a19[k]["carries_the_change"] = bool(sh >= 0.5 and abs(a19[k]["diff"]) > a19[k]["ci95"])
    res["after_2019"] = a19
    return res


# ------------------------------------------------------------------------------------------------ verification
def g10_reference(b):
    """g10_sh_cloudtypes.merged(terms) band series (g9.band_series; g9.BAND set to the band) for the total and the layer classes."""
    import g10_sh_cloudtypes as g10
    lat = (-60.0, -40.0) if b == "40-60S" else (40.0, 60.0)
    f, ins = g10.merged(g10.terms, lat=lat)
    keep = ["sum_types", "total_clr_minus_all", "low_cre", "mid_cre", "high_cre"]
    old = g9.BAND
    g9.BAND = lat
    try:
        out = {n: g9.band_series(f[n].compute(), ins) for n in keep}
    finally:
        g9.BAND = old
    return out


def verify():
    t0 = time.time()
    Sta, Sn = load_rows(SRC_TA, TA_T), load_rows(SRC_N20, N20_T)
    res = {"tolerances": {"item1_series_trend_W_m2_dec": TOL_SERIES_TREND, "item1_committed": TOL_COMMITTED, "item2": TOL_EXACT, "item3_relative": TOL_SYN},
           "failures_and_fixes": []}
    ok_all = True
    committed = json.loads((OUT / "g10" / "cloudtype_split.json").read_text())
    recs, clims = {}, {}
    # ---- item 1
    it1 = {}
    for b in BANDS:
        rec_ta, rec_m, diag, cl = build_records(Sta, Sn, b)
        recs[b], clims[b] = (rec_ta, rec_m), cl
        mine, _, info = band_series(rec_m, SAMPLES["primary"], b, with_typed=False)
        ref = g10_reference(b)
        mapping = {"sum_types": "Craw", "total_clr_minus_all": "tot", "low_cre": "Craw_ly_low", "mid_cre": "Craw_ly_mid", "high_cre": "Craw_ly_high"}
        it1[b] = {"fill_diagnostics": {k: {"n_filled_type_cells": v[0], "n_unfillable": v[1], "amount_weight_filled": v[2], "amount_weight_unfillable": v[3],
                                           "amount_weight_present": v[4]} for k, v in diag.items()}, "series": {}}
        times = rec_m.t
        for g10n, myn in mapping.items():
            r = ref[g10n]
            rv = np.full(times.size, np.nan)
            rt = pd.DatetimeIndex(r.time.values).to_period("M").to_timestamp()
            idx = times.get_indexer(rt)
            assert (idx >= 0).all()
            rv[idx] = r.values
            m = mine[myn].copy()
            both = np.isfinite(m) & np.isfinite(rv)
            tm, tref = tr(m, T0, "2024-06", times), tr(rv, T0, "2024-06", times)
            d = {"max_abs_series_diff_W_m2": float(np.abs(m[both] - rv[both]).max()), "n_months_compared": int(both.sum()),
                 "n_months_finite_mine_only": int((np.isfinite(m) & ~np.isfinite(rv) & (times >= T0 + "-01")).sum()),
                 "trend_mine": tm["slope"], "trend_g10_recomputed": tref["slope"], "diff": tm["slope"] - tref["slope"],
                 "ci_diff": tm["ci95"] - tref["ci95"]}
            d["pass"] = bool(abs(d["diff"]) <= TOL_SERIES_TREND and abs(d["ci_diff"]) <= 10 * TOL_SERIES_TREND)
            if b == "40-60S" and g10n in committed:
                pass
            it1[b]["series"][g10n] = d
            ok_all &= d["pass"]
            print(f"item 1 [{b}] {g10n:20s} max|series diff| {d['max_abs_series_diff_W_m2']:.2e}  trend diff {d['diff']:+.2e}  ci diff {d['ci_diff']:+.2e}  pass {d['pass']}", flush=True)
        if b == "40-60S":
            for g10n, key in (("sum_types", "sum_types"), ("total_clr_minus_all", "total_clr_minus_all"), ("low_cre", "low_cre"), ("mid_cre", "mid_cre"), ("high_cre", "high_cre")):
                dd = abs(it1[b]["series"][g10n]["trend_mine"] - committed[key]["slope"])
                it1[b]["series"][g10n]["committed_slope"] = committed[key]["slope"]
                it1[b]["series"][g10n]["abs_diff_to_committed"] = dd
                it1[b]["series"][g10n]["pass_committed"] = bool(dd <= TOL_COMMITTED)
                ok_all &= bool(dd <= TOL_COMMITTED)
                print(f"item 1 [{b}] committed G10 {key:20s} {committed[key]['slope']:+.5f}  here {it1[b]['series'][g10n]['trend_mine']:+.5f}  |diff| {dd:.2e}  pass {dd <= TOL_COMMITTED}", flush=True)
    res["item1_g10_reproduction"] = it1
    # ---- item 2: exactness (differences only are printed)
    it2 = {}
    for b in BANDS:
        rec_ta, rec_m = recs[b]
        series, _, info = band_series(rec_m, SAMPLES["primary"], b, with_typed=False)
        parts = sum(series[k] for k in PARTS)
        d = tr(series["C"], T0, "2024-06", rec_m.t)["slope"] - tr(parts, T0, "2024-06", rec_m.t)["slope"]
        series_diff = float(np.nanmax(np.abs(series["C"] - parts)))
        # cell level, Terra+Aqua record before band means
        cell = np.nanmax(np.abs(rec_ta.sc["C"] - sum(rec_ta.sc[k] for k in PARTS)))
        raw_vs_anom = tr(series["Craw"], T0, "2024-06", rec_m.t)["slope"] - tr(series["C"], T0, "2024-06", rec_m.t)["slope"]
        # typed sums equal the scalars
        ty_sum = float(np.nanmax(np.abs(rec_ta.ty["M"].astype(np.float64).sum((1, 2)) - (rec_ta.sc["M_amt"] + rec_ta.sc["M_tau"] + rec_ta.sc["M_p"] + rec_ta.sc["M_x"]))))
        # M_amt + M_tau + M_p + M_x = sum_k M_k
        # od-class splits add up
        spl = float(max(np.nanmax(np.abs(sum(rec_ta.sc[f"Mtau_od_{c}"] for c in OD_CLASS) - rec_ta.sc["M_tau"])),
                        np.nanmax(np.abs(sum(rec_ta.sc[f"Mtau_ly_{c}"] for c in LAYER_CLASS) - rec_ta.sc["M_tau"])),
                        np.nanmax(np.abs(sum(rec_ta.sc[f"VF_od_{c}"] for c in OD_CLASS) - rec_ta.sc["V_F"])),
                        np.nanmax(np.abs(sum(rec_ta.sc[f"VF_ly_{c}"] for c in LAYER_CLASS) - rec_ta.sc["V_F"]))))
        it2[b] = {"trend_C_minus_trend_sum_parts": d, "max_abs_band_series_diff": series_diff, "max_abs_cell_diff_ta_record": float(cell),
                  "max_abs_cell_diff_sum_Mk_vs_M_scalars_float32": ty_sum, "max_abs_cell_diff_class_splits": spl,
                  "trend_Craw_minus_trend_C_anomaly": raw_vs_anom, "n_cell_months": info["n_cell_months"],
                  "all_terms_finite_where_used": info["check_all_terms_finite_where_ok"]}
        it2[b]["pass"] = bool(abs(d) < TOL_EXACT and info["check_all_terms_finite_where_ok"])
        ok_all &= it2[b]["pass"]
        print(f"item 2 [{b}] trend(C) - trend(sum of 6 parts) = {d:+.2e}  max|band series diff| {series_diff:.2e}  max|cell diff| {cell:.2e}  "
              f"typed-sum diff {ty_sum:.2e}  class-split diff {spl:.2e}  Craw-vs-C trend diff {raw_vs_anom:+.2e}  pass {it2[b]['pass']}", flush=True)
    res["item2_exactness"] = it2
    # ---- item 3: synthetic
    res["item3_synthetic"] = synthetic(Sta, clims)
    ok_all &= res["item3_synthetic"]["pass"]
    res["passed"] = bool(ok_all)
    res["wall_seconds"] = time.time() - t0
    print("VERIFY PASSED" if ok_all else "VERIFY FAILED", flush=True)
    d = load_json(); d["verification"] = jdump(res); save_json(d)
    runlog.write(OD / "verify_log", {"inputs": [f"data/extract/{SRC_TA}", f"data/extract/{SRC_N20}", "outputs/g10/cloudtype_split.json"]},
                 {"stage": "verify", "passed": res["passed"]})
    return ok_all


def synthetic(Sta, clims):
    """Verification 3: records built from the real Terra+Aqua climatology (every third longitude), run through the same code."""
    out = {"note": "SYNTHETIC records: climatological f, e, clr of the real Terra + Aqua record per cell and calendar month, imposed changes; lon every 3rd cell", "cases": {}}
    ok = True
    for b in BANDS:
        cl = clims[b]
        sub = {k: v[..., ::3] for k, v in cl.items()}
        Y, X = sub["clrb"].shape[1:]
        ins_c = np.stack([np.nanmean(Sta.band(b).ins[Sta.mon == m][..., ::3], 0) for m in range(1, 13)])
        ftb = sub["fb"].sum((1, 2))                                          # (12,Y,X)
        # case ii shift per decade (per cell and calendar month)
        T_l = sub["fb"][:, 4:6].sum(1)                                       # (12,7,Y,X) thick amount by layer
        sumT = T_l.sum(1)
        D = np.minimum(0.01 * ftb, sumT / 2.5)
        D_l = np.where(sumT[:, None] > 0, D[:, None] * T_l / np.where(sumT[:, None] > 0, sumT[:, None], 1.0), 0.0)
        delta = np.zeros_like(sub["fb"])
        for j in (4, 5):
            delta[:, j] = -np.where(T_l > 0, D_l * sub["fb"][:, j] / np.where(T_l > 0, T_l, 1.0), 0.0)
        Mm = sub["fb"][:, 2:4].sum(1)
        for j in (2, 3):
            w = np.where(Mm > 0, sub["fb"][:, j] / np.where(Mm > 0, Mm, 1.0), 0.5)
            delta[:, j] = D_l * w

        def synth(t, case):
            mon = t.month.values - 1
            td = np.maximum(((t.year.values - 2003) * 12 + (t.month.values - 7)) / 120.0, 0.0)[:, None, None, None, None]
            fb, eb = sub["fb"][mon], sub["eb"][mon]
            if case == "i":
                f, e = fb * (1 - 0.01 * td), eb
            elif case == "ii":
                f, e = fb + delta[mon] * td, eb
            else:
                f, e = fb, eb * (1 - 0.01 * td)
            clr = sub["clrb"][mon]
            sw = clr[:, None, None] - e
            amt = (100.0 * f).astype(np.float32)
            allsw = (0.9 * clr).astype(np.float32)
            return Src(amt, sw.astype(np.float32), clr.astype(np.float32), allsw, ins_c[mon].astype(np.float32), t)
        for case, label in (("i", "i_amounts_scaled_-1pct_per_dec"), ("ii", "ii_thick_to_medium_within_layers"), ("iii", "iii_flux_effect_scaled_-1pct_per_dec")):
            ta, n20 = synth(TA_T, case), synth(N20_T, case)
            # build_records slices rows with Src.band: wrap into full-block Srcs with rows in place
            fake = lambda S: Src(np.concatenate([S.amt, S.amt], -2), np.concatenate([S.sw, S.sw], -2), np.concatenate([S.clr, S.clr], -2),
                                 np.concatenate([S.allsw, S.allsw], -2), np.concatenate([S.ins, S.ins], -2), S.t)
            rec_ta, rec_m, _, _ = build_records(fake(ta), fake(n20), b)
            rec_m.lat = rec_m.lat;
            ser, _, _ = band_series(rec_m, SAMPLES["primary"], b, with_typed=False)
            tC = tr(ser["C"], T0, "2024-06", rec_m.t)["slope"]
            trd = {k: tr(v, T0, "2024-06", rec_m.t)["slope"] for k, v in ser.items() if k in PARTS + ("C", "Craw")}
            trd["M_tau_plus_M_x"] = tr(ser["M_tau"] + ser["M_x"], T0, "2024-06", rec_m.t)["slope"]
            target = {"i": "M_amt", "ii": "M_tau_plus_M_x", "iii": "V_F"}[case]
            others = [k for k in PARTS if k not in (target.split("_plus_")[0], "M_x" if case == "ii" else "")] if case == "ii" else [k for k in PARTS if k != target]
            if case == "ii":
                others = ["M_amt", "V_F", "V_clr"]
            rel = trd[target] / tC - 1.0
            oth = {k: abs(trd[k]) / abs(tC) for k in others}
            passed = bool(abs(rel) <= TOL_SYN and max(oth.values()) <= TOL_SYN and abs(tC) > 0)
            out["cases"][f"{b}|{label}"] = {"trend_C": tC, "trend_target": trd[target], "target": target, "rel_diff_of_target_to_C": rel,
                                            "others_abs_over_abs_C": oth, "all_trends": trd, "pass": passed}
            ok &= passed
            print(f"item 3 SYNTHETIC [{b}] {label:38s} trend C {tC:+.5f}  {target} {trd[target]:+.5f} (rel diff {rel:+.2e})  max other/|C| {max(oth.values()):.2e}  pass {passed}", flush=True)
    out["pass"] = bool(ok)
    return out


# ------------------------------------------------------------------------------------------------ run
PRIOR_TEXT = {"40-60S": "M_tau carries with a fall of the thick class and M_amt near 0.06 of O",
              "40-60N": "M_amt contributes (near 0.27 of O) and carries the change after 2019"}


def run():
    t0 = time.time()
    d = load_json()
    if not d.get("verification", {}).get("passed"):
        raise SystemExit("stored verification has not passed: run `verify` first")
    out = {"meta": {"prereg": "docs/analysis_plan.md G25, 2026-11-11T08:55:17Z", "samples": SAMPLES, "climatology_window": [CLIM_T0, CLIM_T1],
                    "utc_start": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, "verification": d["verification"], "samples": {b: {} for b in BANDS}}
    Sta, Sn = load_rows(SRC_TA, TA_T), load_rows(SRC_N20, N20_T)
    out["samples"] = {nm: {} for nm in SAMPLES}
    for b in BANDS:
        rec_ta, rec_m, diag, _ = build_records(Sta, Sn, b)
        out.setdefault("fill_diagnostics", {})[b] = {k: v.tolist() for k, v in diag.items()}
        for nm, sp in SAMPLES.items():
            r = sample_result(rec_ta if sp["rec"] == "ta" else rec_m, sp, b)
            out["samples"][nm][b] = r
            P = r["parts"]
            print(f"[{nm} {b}] O {r['O']['slope']:+.3f} +- {r['O']['ci95']:.3f} (detectable {r['O_detectable']})  "
                  + "  ".join(f"{k} {P[k]['slope']:+.3f}+-{P[k]['ci95']:.3f} {P[k]['category']}" for k in ("M_amt", "M_tau", "M_p", "M_x", "V_F", "V_clr", "M_tau_plus_V_F"))
                  + f"  thick {r['classes_amount_pp_per_dec']['thick']['slope']:+.3f}+-{r['classes_amount_pp_per_dec']['thick']['ci95']:.3f} pp/dec  "
                  f"-> {r['reading']['route']}", flush=True)
        del rec_ta, rec_m
    # record-dependent labels, priors
    out["record_dependent"], out["priors_check"] = {}, {}
    for b in BANDS:
        p, t = out["samples"]["primary"][b], out["samples"]["terra_aqua_only"][b]
        diff = {k: [p["parts"][k]["category"], t["parts"][k]["category"]] for k in ("M_amt", "M_tau", "V_F") if p["parts"][k]["category"] != t["parts"][k]["category"]}
        out["record_dependent"][b] = {"label": "record-dependent" if diff else "not record-dependent", "differing_parts_primary_vs_terra_aqua": diff,
                                      "rule": "any of the registered parts (a) M_amt, (b) M_tau, (c) V_F has another category in the Terra + Aqua record"}
        P = p["parts"]; a19 = p["after_2019"]
        out["priors_check"][b] = {"registered_prior": PRIOR_TEXT[b], "O_share_M_amt": P["M_amt"]["share_of_O"], "category_M_tau": P["M_tau"]["category"],
                                  "thick_class_fell": p["thick_cloud_loss_flag"], "category_M_amt": P["M_amt"]["category"],
                                  "M_amt_carries_change_after_2019": a19["M_amt"]["carries_the_change"], "reading": p["reading"]["route"]}
    out["meta"]["wall_seconds"] = time.time() - t0
    save_json(jdump(out))
    runlog.write(OD, {"inputs": [f"data/extract/{SRC_TA}", f"data/extract/{SRC_N20}", "data/raw/era5_invariant/era5_lsm.nc"]},
                 {"stage": "run", "wall_seconds": out["meta"]["wall_seconds"]})
    print(f"wrote {DEST} ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    if stage == "verify":
        raise SystemExit(0 if verify() else 1)
    elif stage == "run":
        run()
    else:
        raise SystemExit("usage: g25_type_budget.py verify|run")
