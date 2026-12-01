"""G22: is the mid-latitude SW darkening a displacement of the storm-zone cloud field or a weakening in place, and can a
regime-area decomposition tell the two apart?
(pre-registered in docs/analysis_plan.md, "G22", 2026-11-10 13:53:18 UTC; text sha256 in docs/prereg_hashes.txt)

Data: CERES EBAF Ed4.2.1 1 degree (toa_cre_sw_mon = D, negative; M = -D; solar_mon = S; cldarea_total_daynight_mon),
OISST sea-ice concentration (sensitivity only), ERA5 land fraction (darkening.grids.land_fraction_1deg), the G9 storm-track
field outputs/g9/extra5.nc (Part E). Signs: positive trend in D = darkening. phi_p = latitude measured poleward.
All area weights are cos(latitude) of the 1-degree cell centre (boxes: 2 deg lat x 10 deg lon, weighted 1-degree cells).

Parts (merged into outputs/g22/displacement.json; a full run, with no part given, starts from an empty file):
  v  verification (i): toa_cre_sw_mon vs flux variables; 40-60 degree band trends vs G20; block-bootstrap vs G21's
  a  Part A  regime-area decomposition, replication of the preprint's Table 1 / targets
  b  Part B  synthetic fields S1, S1n, S2 through the same code
  c  Part C  method check (written to the JSON and printed BEFORE the observed fit is computed), observed fit, bootstrap,
             sensitivities
  d  Part D  cloud amount (descriptive)
  e  Part E  storm-track centroid latitude (descriptive)
Usage: python scripts/cloud_attribution/g22_displacement.py [v a b c d e] [--check-only]
  --check-only: stop Part C after the method check (development aid; the observed fit is not computed)
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, sys, time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy.optimize import brentq

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
from darkening.config import RAW, OUT, ROOT
from darkening.grids import land_fraction_1deg
from darkening.stats import linear_trend, deseasonalize
from darkening import runlog

OD = OUT / "g22"
DEST = OD / "displacement.json"
EB = sorted((RAW / "ceres_ebaf_ed4.2.1").glob("CERES_EBAF_Edition4.2.1_*.nc"))[0]
SEED, NBLOCK, NRES = 20261110, 24, 1000
TT0, TT1 = "2003-07", "2024-06"
NWIN = 252
YEARS = np.arange(2001, 2024)
ZONES = {"N": "lat > 30", "S": "lat < -30", "low": "|lat| < 30"}
THR = {"N": -70.0, "S": -65.5, "low": -61.0}
TARGET_TREND = {"N": 0.44, "S": 0.25, "low": 0.56}
TARGET_AREA = {"N": 0.51, "S": 0.38, "low": 0.30}
TARGET_TABLE1 = {"N": (1.02, -0.51, 0.06, -0.13), "S": (0.93, -0.55, 0.12, -0.27), "low": (0.62, -0.32, -0.02, 0.28)}
TOL_TREND, TOL_AREA = 0.08, 0.15
SGN = {"N": 1.0, "S": -1.0}
DOMAIN, BAND, DOMAIN_SENS = (31, 65), (41, 59), (31, 59)
OCEAN_LAND_MAX, ICE_MAX = 0.1, 0.15
G20_JSON = OUT / "g20" / "cmip6_bands.json"
G20_MIN_MTIME = datetime(2026, 11, 10, 13, 50, tzinfo=timezone.utc).timestamp()

# ------------------------------------------------------------------------------------------------ grid and box helpers
LAT = np.arange(-89.5, 90.0, 1.0)
LON = np.arange(0.5, 360.0, 1.0)
W1 = np.cos(np.deg2rad(LAT))                                           # cos(latitude) of 1-degree cell centres
BLAT = -89.0 + 2.0 * np.arange(90)                                     # 2-degree box centres -89 ... 89
BLON = 5.0 + 10.0 * np.arange(36)
BW = np.cos(np.deg2rad(BLAT))


def load(names):
    ds = xr.open_dataset(EB)
    assert np.allclose(ds.lat.values, LAT) and np.allclose(ds.lon.values, LON)
    t = pd.to_datetime(ds.time.values)
    out = {}
    for n in names:
        x = ds[n].values.astype(np.float64)
        if not np.isfinite(x).all():
            raise ValueError(f"non-finite values in {n}")
        out[n] = x
    return t, out


def window_mask(t, start, end):
    ym = t.to_period("M")
    return np.asarray((ym >= pd.Period(start, "M")) & (ym <= pd.Period(end, "M")))


def to_boxes(x):
    """(..., 180, 360) 1-degree -> (..., 90, 36) boxes of 2 deg lat x 10 deg lon, cos(lat)-weighted mean of the 1-degree cells."""
    w = W1[:, None] * np.ones((1, 360))
    sh = x.shape[:-2]
    num = (x * w).reshape(*sh, 90, 2, 36, 10).sum((-3, -1))
    den = w.reshape(90, 2, 36, 10).sum((1, 3))
    return num / den


def deseason(x, months):
    out = x.copy()
    for m in range(1, 13):
        s = months == m
        if s.any():
            out[s] -= x[s].mean(0)
    return out


def slope_axis0(y, x, per=1.0):
    xc = x - x.mean()
    return np.tensordot(xc, y - y.mean(0), axes=(0, 0)) / (xc @ xc) * per


def tmonth(n):
    return np.arange(n, dtype=float)


def dlat_smoothed(a):
    """3-point running mean in latitude (axis 0 of the box field), then centred difference per degree of latitude (2-degree spacing)."""
    s = np.full_like(a, np.nan)
    s[1:-1] = (a[:-2] + a[1:-1] + a[2:]) / 3.0
    d = np.full_like(a, np.nan)
    d[2:-2] = (s[3:-1] - s[1:-3]) / 4.0
    return d


def hemi_rows(h, lo, hi):
    cs = np.arange(lo, hi + 1, 2)
    c = cs if h == "N" else -cs
    return np.sort((c + 89) // 2)


# ------------------------------------------------------------------------------------------------ Part A / B machinery
def zone_mask(z):
    return {"N": LAT > 30, "S": LAT < -30, "low": np.abs(LAT) < 30}[z]


def decompose(Dy, z, w1=None):
    """Regime-area decomposition of annual D maps Dy (Y, 180, 360) in zone z (cos weights unless w1 is given)."""
    w = ((W1 if w1 is None else w1) * zone_mask(z))[None, :, None] * np.ones((1, 1, 360))
    inside = Dy < THR[z]
    ws, wo = w * inside, w * ~inside
    if (ws.sum((1, 2)) <= 0).any() or (wo.sum((1, 2)) <= 0).any():
        raise ValueError(f"zone {z}: a year has an empty regime")
    alpha = ws.sum((1, 2)) / w.sum()
    S_r = (ws * Dy).sum((1, 2)) / ws.sum((1, 2))
    W_r = (wo * Dy).sum((1, 2)) / wo.sum((1, 2))
    zone = (w * Dy).sum((1, 2)) / w.sum()
    sl = lambda y: float(slope_axis0(y, YEARS.astype(float), 10.0))
    T, dal, dS, dW = sl(zone), sl(alpha), sl(S_r), sl(W_r)
    am = float(alpha.mean())
    area = float((S_r.mean() - W_r.mean()) * dal)
    within = am * dS + (1 - am) * dW
    return {"zone_trend": T, "alpha_mean": am, "alpha_trend_per_decade": dal, "alpha_trend_percent_per_decade": 100 * dal,
            "S_r_mean": float(S_r.mean()), "W_r_mean": float(W_r.mean()), "S_r_trend": dS, "W_r_trend": dW,
            "area_term": area, "within_term": float(within), "closure": float(T - area - within),
            "table1_terms": {"S_r_dalpha": float(S_r.mean() * dal), "W_r_minus_dalpha": float(-W_r.mean() * dal),
                             "alpha_dS_r": am * dS, "one_minus_alpha_dW_r": (1 - am) * dW},
            "within_S": am * dS, "within_W": (1 - am) * dW}


def zone_mean_trend(Dy, z):
    w = (W1 * zone_mask(z))[None, :, None] * np.ones((1, 1, 360))
    return float(slope_axis0((w * Dy).sum((1, 2)) / w.sum(), YEARS.astype(float), 10.0))


def shift_field(a, shift_deg):
    """Shift a (180, 360) latitude-dependent field poleward by shift_deg (negative = equatorward) by linear interpolation in
    latitude: out(phi) = a(phi - sign(phi) * shift). The source latitude is held inside the cell-centre range of the same
    hemisphere (the poleward edge value is held; nothing wraps across the equator)."""
    src = LAT - np.sign(LAT) * shift_deg
    src = np.where(LAT > 0, np.clip(src, 0.5, 89.5), np.clip(src, -89.5, -0.5))
    p = src - LAT[0]
    i0 = np.clip(np.floor(p).astype(int), 0, 178)
    w = (p - i0)[:, None]
    return a[i0] * (1 - w) + a[i0 + 1] * w


def synth_S2(Mclim, Sphi, delta, dec):
    """S2 annual maps: -S_clim(phi) * a(phi - s delta dec, lon); dec = (year - 2012)/10 decades; delta in degrees per decade."""
    a = np.where(Sphi[:, None] > 1e-6, Mclim / np.maximum(Sphi[:, None], 1e-6), 0.0)
    return np.stack([-Sphi[:, None] * shift_field(a, delta * d) for d in dec])


def part_a(D):
    yr = D["t"].year.values
    Dy = np.stack([D["D"][yr == y].mean(0) for y in YEARS])
    assert all((yr == y).sum() == 12 for y in YEARS)
    res = {"zones": {}}
    ok = True
    for z in ZONES:
        r = decompose(Dy, z)
        r["target_zone_trend"], r["target_area_term"] = TARGET_TREND[z], TARGET_AREA[z]
        r["diff_zone_trend"], r["diff_area_term"] = r["zone_trend"] - TARGET_TREND[z], r["area_term"] - TARGET_AREA[z]
        r["preprint_table1_terms"] = dict(zip(("S_r_dalpha", "W_r_minus_dalpha", "alpha_dS_r", "one_minus_alpha_dW_r"), TARGET_TABLE1[z]))
        r["within_ok"] = abs(r["diff_zone_trend"]) <= TOL_TREND and abs(r["diff_area_term"]) <= TOL_AREA
        ok &= r["within_ok"]
        res["zones"][z] = r
    res["verdict"] = "replicated" if ok else "not replicated"
    res["tolerances"] = {"zone_trend": TOL_TREND, "area_term": TOL_AREA}
    from darkening.stats import zone_weights
    wg = zone_weights(xr.DataArray(LAT, dims="lat")).values
    res["diagnostic_wgs84_area_weights_not_the_rule"] = {z: {k: v for k, v in decompose(Dy, z, wg).items()
                                                            if k in ("zone_trend", "area_term", "within_term", "closure", "alpha_mean")} for z in ZONES}
    return res, Dy


def part_b(Dy, A):
    dec = (YEARS - 2012) / 10.0
    Sphi = D_S_PHI
    res = {"zones": {}}
    for z in ZONES:
        Tobs = A["zones"][z]["zone_trend"]
        Mclim = -Dy.mean(0)
        wz = (W1 * zone_mask(z))[:, None] * np.ones((1, 360))
        eps = Tobs / float((wz * Mclim).sum() / wz.sum())                  # per decade
        S1 = -Mclim[None] * (1 - eps * dec[:, None, None])
        assert abs(zone_mean_trend(S1, z) - Tobs) < 1e-9, "S1 zone trend != observed"
        anom = Dy - Dy.mean(0)
        xc = YEARS - YEARS.mean()
        anom_dt = anom - (np.tensordot(xc, anom, axes=(0, 0)) / (xc @ xc))[None] * xc[:, None, None]
        S1n = S1 + anom_dt
        r = {"zone_trend_observed": Tobs, "epsilon_per_decade": eps}
        for name, f in (("S1", S1), ("S1n", S1n)):
            d = decompose(f, z)
            r[name] = {"zone_trend": d["zone_trend"], "area_term": d["area_term"], "within_term": d["within_term"], "closure": d["closure"],
                       "alpha_trend_percent_per_decade": d["alpha_trend_percent_per_decade"], "F": d["area_term"] / d["zone_trend"]}
        if z != "low":
            fz = lambda dl: zone_mean_trend(synth_S2(Mclim, Sphi, dl, dec), z) - Tobs
            f3 = fz(3.0)
            if f3 >= 0:
                delta, used = brentq(fz, 0.0, 3.0, xtol=1e-12), "solved"
            else:
                delta, used = 1.0, "no delta <= 3 deg/dec reaches the observed trend; delta = 1 deg/dec"
            S2 = synth_S2(Mclim, Sphi, delta, dec)
            d = decompose(S2, z)
            r["S2"] = {"delta_deg_per_decade": float(delta), "delta_rule": used, "zone_trend": d["zone_trend"], "area_term": d["area_term"],
                       "within_term": d["within_term"], "closure": d["closure"], "alpha_trend_percent_per_decade": d["alpha_trend_percent_per_decade"],
                       "F": d["area_term"] / d["zone_trend"], "trend_at_delta_3": f3 + Tobs}
        res["zones"][z] = r
    Fs = [res["zones"][z]["S1"]["F"] for z in ("N", "S")]
    res["rule_on_S1_high_latitude"] = {"F_N": Fs[0], "F_S": Fs[1],
                                       "verdict": "does not discriminate" if min(Fs) >= 0.5 else "discriminates" if max(Fs) <= 0.2 else "partly"}
    return res


# ------------------------------------------------------------------------------------------------ Part C machinery
class Obj:
    """Window fields on 2 x 10 degree boxes: monthly box series of X, anomalies, trend map (per decade), window means."""
    def __init__(self, X1, months, S1=None):
        self.months = months
        self.Xb = to_boxes(X1)                                         # (T, 90, 36)
        self.anom = deseason(self.Xb, months)
        self.T = slope_axis0(self.anom, tmonth(len(months)), 120.0)
        self.Xbar = self.Xb.mean(0)
        self.Sbar = None if S1 is None else to_boxes(S1.mean(0))


def patterns_D(o, h):
    Mbar = -o.Xbar
    a = Mbar / o.Sbar
    return Mbar, o.Sbar * SGN[h] * dlat_smoothed(a)


def patterns_F(o, h):
    return o.Xbar, SGN[h] * dlat_smoothed(o.Xbar)


class Fit:
    """T = eps Pw + delta Ps (+ c0) over the selected boxes, cos(lat) weights, no intercept unless asked.
    rows: latitude-box indices; mask: (len(rows), 36) bool or None; zonal: collapse longitude first."""
    def __init__(self, Pw, Ps, rows, mask=None, band=BAND, intercept=False, zonal=False):
        self.rows, self.mask, self.zonal, self.intercept = rows, mask, zonal, intercept
        c = BLAT[rows]
        inband = (np.abs(c) >= band[0]) & (np.abs(c) <= band[1])
        cw = BW[rows]
        if zonal:
            self.w, self.inb = cw, inband
        else:
            m = np.ones((len(rows), 36), bool) if mask is None else mask
            self.mask = m
            self.w = (cw[:, None] * np.ones((1, 36)))[m]
            self.inb = (inband[:, None] * np.ones((1, 36), bool))[m]
        self.Pw, self.Ps = self.flat(Pw), self.flat(Ps)
        cols = [self.Pw, self.Ps] + ([np.ones_like(self.Pw)] if intercept else [])
        self.X = np.column_stack(cols)
        sw = np.sqrt(self.w)[:, None]
        self.H = np.linalg.pinv(self.X * sw) * sw.T                    # coefs = H @ y
        bw = self.w * self.inb
        self.bwt = bw / bw.sum()
        self.n = self.X.shape[0]
        self.cos_sim = float((self.w * self.Pw * self.Ps).sum() / np.sqrt((self.w * self.Pw ** 2).sum() * (self.w * self.Ps ** 2).sum()))

    def flat(self, A):
        A = A[..., self.rows, :]
        return A.mean(-1) if self.zonal else A[..., self.mask]

    def apply(self, Y):
        Y = np.asarray(Y, float)
        co = Y @ self.H.T
        Tb = Y @ self.bwt
        cw_, cs_ = co[..., 0] * float(self.bwt @ self.Pw), co[..., 1] * float(self.bwt @ self.Ps)
        c0 = co[..., 2] if self.intercept else 0.0
        fit = co @ self.X.T
        r2 = 1 - (self.w * (Y - fit) ** 2).sum(-1) / (self.w * Y ** 2).sum(-1)
        out = {"eps": co[..., 0], "delta": co[..., 1], "c_w": cw_, "c_s": cs_, "T_band": Tb, "remainder": Tb - cw_ - cs_ - c0, "R2_uncentred": r2}
        if self.intercept:
            out["c_0"] = c0
        return out


def scal(d):
    return {k: float(v) for k, v in d.items()}


def fit_obj(o, h, kind="D", rows=None, mask=None, intercept=False, zonal=False, band=BAND, sign=1.0):
    P = patterns_D(o, h) if kind == "D" else patterns_F(o, h)
    rows = hemi_rows(h, *DOMAIN) if rows is None else rows
    f = Fit(P[0], P[1], rows, mask, band, intercept, zonal)
    r = scal(f.apply(sign * f.flat(o.T)))
    r["cos_sim_Pw_Ps"], r["n_boxes"] = f.cos_sim, int(f.n)
    return f, r


# ------------------------------------------------------------------------------------------------ method check (Part C)
def synth_monthly(D, S, months, tmask, kind, eps=None, delta=1.0):
    """Monthly synthetic D over the window (T, 180, 360). S1: -M_clim(m) (1 - eps tau); S2: -S_clim(phi, m) a_m(phi - s delta tau).
    tau = (t - t_mid) in decades; M_clim(m), S_clim(m) = calendar-month window means (S_clim lon-mean); eps per hemisphere dict."""
    Dw, Sw = D[tmask], S[tmask]
    T = Dw.shape[0]
    tau = (tmonth(T) - (T - 1) / 2.0) / 120.0
    out = np.empty_like(Dw)
    Mc, Sc = {}, {}
    for m in range(1, 13):
        s = months == m
        Mc[m] = -Dw[s].mean(0)
        Sc[m] = Sw[s].mean(0).mean(1)                                  # S_clim(phi, m), lon mean
    for k in range(T):
        m = months[k]
        if kind == "S1":
            e = np.where(LAT > 0, eps["N"], eps["S"])[:, None]
            out[k] = -Mc[m] * (1 - e * tau[k])
        else:
            a = np.where(Sc[m][:, None] > 1e-6, Mc[m] / np.maximum(Sc[m][:, None], 1e-6), 0.0)
            out[k] = -Sc[m][:, None] * shift_field(a, delta * tau[k])
    return out


def method_check(D, S, tmask, months, Tb_obs):
    """S1 (c_s within 0.02 of 0) and S2 at delta = 1 deg/dec (delta within 20 %, c_w < 0.25 T_band), each hemisphere."""
    Sw = S[tmask]
    res = {"S1": {}, "S2": {}}
    o1 = Obj(synth_monthly(D, S, months, tmask, "S1", eps={"N": 1.0, "S": 1.0}), months, Sw)   # eps = 1 per decade, to scale
    eps = {}
    for h in ("N", "S"):
        _, r = fit_obj(o1, h)
        eps[h] = Tb_obs[h] / r["T_band"]                                # synthetic band trend scales linearly with eps
    o1 = Obj(synth_monthly(D, S, months, tmask, "S1", eps=eps), months, Sw)
    o2 = Obj(synth_monthly(D, S, months, tmask, "S2", delta=1.0), months, Sw)
    for h in ("N", "S"):
        _, r1 = fit_obj(o1, h)
        r1["eps_used_per_decade"], r1["pass"] = eps[h], bool(abs(r1["c_s"]) <= 0.02)
        _, r2 = fit_obj(o2, h)
        r2["delta_true"] = 1.0
        r2["pass_delta_within_20pct"] = bool(abs(r2["delta"] - 1.0) <= 0.2)
        r2["pass_c_w_below_quarter_of_band_trend"] = bool(r2["c_w"] < 0.25 * r2["T_band"])
        r2["pass"] = r2["pass_delta_within_20pct"] and r2["pass_c_w_below_quarter_of_band_trend"]
        res["S1"][h], res["S2"][h] = r1, r2
    res["pass_by_hemisphere"] = {h: bool(res["S1"][h]["pass"] and res["S2"][h]["pass"]) for h in ("N", "S")}
    res["S2_pass_by_hemisphere"] = {h: bool(res["S2"][h]["pass"]) for h in ("N", "S")}
    res["pass_all"] = bool(all(res["pass_by_hemisphere"].values()))
    return res


def block_indices():
    """Moving-block bootstrap indices, the same construction and seed as g21_structural.mbb_trend (verified in part v)."""
    n, nb = NWIN, int(np.ceil(NWIN / NBLOCK))
    rng = np.random.default_rng(SEED)
    starts = rng.integers(0, n - NBLOCK + 1, size=(NRES, nb))
    return (starts[:, :, None] + np.arange(NBLOCK)[None, None, :]).reshape(NRES, -1)[:, :n]


def boot_coef(idx):
    """(NRES, NWIN) matrix C so that slope(resampled residuals)[b] (per decade) = C @ resid; same blocks for every box."""
    tc = tmonth(NWIN) - (NWIN - 1) / 2.0
    w = tc / (tc @ tc) * 120.0
    return np.stack([np.bincount(idx[r], weights=w, minlength=NWIN) for r in range(idx.shape[0])])


def observed_fit(o, h, Cmat):
    f, pt = fit_obj(o, h)
    A = f.flat(o.anom)                                                 # (T, n) monthly anomalies of the fit boxes
    tc = tmonth(NWIN) - (NWIN - 1) / 2.0
    s = tc @ (A - A.mean(0)) / (tc @ tc)
    resid = A - A.mean(0) - np.outer(tc, s)
    Tstar = s * 120.0 + Cmat @ resid                                   # fitted trend plus resampled detrended residuals
    b = f.apply(Tstar)
    pt["boot_ci95"] = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in b.items()}
    pt["boot_mean"] = {k: float(v.mean()) for k, v in b.items()}
    return f, pt


def verdict_c(r, check_ok_S2, check_ok_all):
    Tb = r["T_band"]
    ex0 = lambda ci: ci[0] > 0 or ci[1] < 0
    if not check_ok_S2:
        return "unable to detect displacement (method check on S2 failed; no verdict)"
    if r["cos_sim_Pw_Ps"] > 0.9:
        return "not separable (cosine similarity of P_w and P_s > 0.9; no verdict)"
    cw, cs, cci_w, cci_s = r["c_w"], r["c_s"], r["boot_ci95"]["c_w"], r["boot_ci95"]["c_s"]
    if cw >= 0.5 * Tb and ex0(cci_w) and cs < 0.25 * Tb:
        v = "weakening in place"
    elif cs >= 0.5 * Tb and ex0(cci_s) and cw < 0.25 * Tb:
        v = "displacement"
    else:
        v = "mixed"
    if r["R2_uncentred"] < 0.2:
        v += " (patterns describe little of the trend map)"
    if not check_ok_all:
        v += " [S1 check failed]"
    return v


def flank_summary(o, h):
    Mbar, Ps = patterns_D(o, h)
    rows = hemi_rows(h, *DOMAIN)
    zm = Mbar[rows].mean(1)
    pk = rows[int(np.argmax(zm))]
    eq = np.abs(BLAT[rows]) < abs(BLAT[pk])
    pl = np.abs(BLAT[rows]) > abs(BLAT[pk])
    wmean = lambda sel: float((BW[rows][sel] * Ps[rows][sel].mean(1)).sum() / BW[rows][sel].sum()) if sel.any() else None
    return {"peak_Mbar_box_centre": float(BLAT[pk]), "mean_Ps_equatorward_flank": wmean(eq), "mean_Ps_poleward_flank": wmean(pl),
            "zonal_mean_Ps_by_box": {f"{BLAT[r]:.0f}": float(Ps[r].mean()) for r in rows}}


# ------------------------------------------------------------------------------------------------ sea ice / land masks
def box_masks():
    lf = land_fraction_1deg()
    assert np.allclose(lf.lat.values, LAT) and np.allclose(lf.lon.values, LON)
    land_box = to_boxes(lf.values.astype(np.float64))
    return land_box


def ice_box_climmax(tmask_window_start, tmask_window_end):
    """Per box: maximum over calendar months of the window-mean OISST sea-ice concentration (fraction), |lat| 30-70; NaN where no ocean."""
    ice = xr.open_dataset(RAW / "oisst_icec" / "icec.mon.mean.nc").icec
    lsm = xr.open_dataset(RAW / "oisst_icec" / "lsmask.oisst.nc").lsmask.isel(time=0, drop=True)
    assert np.array_equal(lsm.lat.values, ice.lat.values) and np.array_equal(lsm.lon.values, ice.lon.values)
    ocean_q = lsm == 1                                                  # 1 = ocean (as in g9_sh_candidates.sea_ice_sector)
    out = np.full((90, 36), np.nan)
    mx = 0.0
    for lo, hi in ((30.0, 70.0), (-70.0, -30.0)):
        x = ice.sel(lat=slice(lo, hi), time=slice(tmask_window_start, tmask_window_end))
        x = x.fillna(0.0).where(ocean_q.sel(lat=slice(lo, hi)))          # the file is NaN over ice-free ocean: fill 0 before averaging, land stays NaN
        assert x.time.size == NWIN, x.time.size
        clim = x.groupby("time.month").mean("time").values.astype(np.float64)       # (12, nlat, nlon)
        lat = x.lat.values.astype(np.float64)
        assert lat.size == 160 and abs(lat[0] - (lo + 0.125)) < 1e-6, (lat[0], lo)
        fin = np.isfinite(clim)
        wq = np.cos(np.deg2rad(lat))[None, :, None] * fin
        v = np.where(fin, clim, 0.0) * wq
        # 8 lat cells x 40 lon cells per 2 x 10 degree box
        num = v.reshape(12, 20, 8, 36, 40).sum((2, 4)); den = wq.reshape(12, 20, 8, 36, 40).sum((2, 4))
        with np.errstate(invalid="ignore", divide="ignore"):
            m = num / den
        i0 = int((lo + 90) // 2)                                       # box covering lo..lo+2
        out[i0:i0 + 20, :] = m.max(0)
        mx = max(mx, float(np.nanmax(clim)))
    return out, mx


# ------------------------------------------------------------------------------------------------ parts
D_S_PHI = None


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def save(res):
    OD.mkdir(parents=True, exist_ok=True)
    DEST.write_text(json.dumps(jsonable(res), indent=1, sort_keys=False))


def part_v(D):
    """Verification (i) and checks of the shared machinery."""
    all_, clrt, clrc, cre = D["toa_sw_all_mon"], D["toa_sw_clr_t_mon"], D["toa_sw_clr_c_mon"], D["D"]
    v = {"cre_vs_clr_t_minus_all_max_abs_diff": float(np.abs(cre - (clrt - all_)).max()),
         "cre_vs_clr_c_minus_all_max_abs_diff": float(np.abs(cre - (clrc - all_)).max()),
         "cre_vs_clr_t_minus_all_rms_diff": float(np.sqrt(((cre - (clrt - all_)) ** 2).mean())),
         "cre_vs_clr_c_minus_all_rms_diff": float(np.sqrt(((cre - (clrc - all_)) ** 2).mean()))}
    v["clear_sky_variable_matching_toa_cre_sw_mon"] = ("toa_sw_clr_t_mon (total region)" if v["cre_vs_clr_t_minus_all_max_abs_diff"] < v["cre_vs_clr_c_minus_all_max_abs_diff"]
                                                      else "toa_sw_clr_c_mon (clear-sky areas)")
    tm = window_mask(D["t"], TT0, TT1)
    assert tm.sum() == NWIN
    months = D["t"].month.values[tm]
    # band trends of D, G20's definitions (sin-latitude overlap weights of the zonal mean, bands -60..-40 and 40..60) vs G20's JSON
    # and vs this script's own cos-weighted 1-degree cells (same window, deseasonalised OLS)
    from g20_cmip6_bands import load_obs, band_mean as g20_band_mean, trend as g20_trend, DECISION
    obs, _ = load_obs()
    st = os.stat(G20_JSON).st_mtime
    j = json.loads(G20_JSON.read_text())["observed"]["raw"]
    v["g20_json_mtime_utc"] = datetime.fromtimestamp(st, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    v["g20_json_fresh_enough"] = bool(st >= G20_MIN_MTIME)
    v["band_trends"] = {}
    ok = True
    for bn, b in DECISION.items():
        g20_own = g20_trend(g20_band_mean(obs["cre"], obs["latb"], b), obs["year"], obs["month"])["slope"]
        sel = (LAT > b[0]) & (LAT < b[1])
        w = W1[sel]
        ser = (D["D"][tm][:, sel, :].mean(2) * w).sum(1) / w.sum()
        mine = float(slope_axis0(deseason(ser, months), tmonth(NWIN), 120.0))
        mine_lt = float(linear_trend(deseasonalize(xr.DataArray(ser, dims="time", coords={"time": D["t"][tm]})).values)["slope"])
        rec = {"g20_json_C_slope": j[bn]["C"]["slope"], "g20_functions_recomputed": float(g20_own), "this_script_cos_weighted": mine,
               "this_script_via_stats_linear_trend": mine_lt,
               "abs_diff_vs_json": abs(mine - j[bn]["C"]["slope"]), "abs_diff_vs_recomputed": abs(mine - g20_own)}
        rec["pass_0.005"] = bool(rec["abs_diff_vs_json"] <= 0.005 and rec["abs_diff_vs_recomputed"] <= 0.005)
        ok &= rec["pass_0.005"]
        v["band_trends"][bn] = rec
    v["band_trends"]["edges"] = {k: list(b) for k, b in DECISION.items()}
    v["pass_i"] = bool(ok and v["cre_vs_clr_t_minus_all_max_abs_diff"] < 0.01)
    # block bootstrap construction vs g21's own function (one box series, 1000 resamples, same seed)
    import g21_structural as g21
    t0 = D["D"][tm][:, 100, 100]
    ref = g21.mbb_trend(t0, nblock=NBLOCK, nres=NRES, seed=SEED)
    idx = block_indices()
    tc = tmonth(NWIN) - (NWIN - 1) / 2.0
    ser = t0 - t0.mean()
    sl = ser @ tc / (tc @ tc)
    resid = ser - sl * tc
    boot = sl * 120.0 + boot_coef(idx) @ resid
    mine = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
    v["bootstrap_vs_g21_mbb_trend"] = {"g21": ref["boot_ci95"], "this_script": mine,
                                       "max_abs_diff": float(np.abs(np.array(ref["boot_ci95"]) - np.array(mine)).max())}
    v["bootstrap_vs_g21_mbb_trend"]["pass"] = v["bootstrap_vs_g21_mbb_trend"]["max_abs_diff"] < 1e-9
    v["machinery"] = machinery_checks(D)
    return v


def machinery_checks(D):
    r = {}
    r["to_boxes_constant_field"] = float(np.abs(to_boxes(np.full((2, 180, 360), 3.7)) - 3.7).max())
    x = D["D"][100]
    i, j = 40, 7                                                                                # box row 40 (centre -9 deg), lon 70-80
    cells = x[2 * i:2 * i + 2, 10 * j:10 * j + 10]
    r["to_boxes_one_box_vs_manual"] = float(abs(to_boxes(x)[i, j] - (cells * W1[2 * i:2 * i + 2, None]).sum() / (W1[2 * i:2 * i + 2].sum() * 10)))
    r["box_centre_of_row_60_and_29"] = [float(BLAT[60]), float(BLAT[29])]
    a = np.repeat(np.arange(180.0)[:, None], 360, 1)                                          # a ramp in latitude index
    r["shift_zero_identity"] = float(np.abs(shift_field(a, 0.0) - a).max())
    sh = shift_field(a, 1.0)                                                                  # poleward by 1 degree: N value = a(lat - 1), S value = a(lat + 1)
    r["shift_ramp_N_exact"] = float(np.abs(sh[100:170] - a[99:169]).max())
    r["shift_ramp_S_exact"] = float(np.abs(sh[10:80] - a[11:81]).max())
    r["shift_does_not_cross_equator"] = bool(shift_field(a, 30.0)[90:92, 0].min() >= 90 - 1e-9 and shift_field(a, 30.0)[88:90, 0].max() <= 89 + 1e-9)
    rng = np.random.default_rng(1)
    Pw, Ps, y = rng.normal(size=(90, 36)), rng.normal(size=(90, 36)), rng.normal(size=(90, 36))
    rows = hemi_rows("N", *DOMAIN)
    f = Fit(Pw, Ps, rows)
    sw = np.sqrt(f.w)
    co = np.linalg.lstsq(f.X * sw[:, None], f.flat(y) * sw, rcond=None)[0]
    r["fit_vs_lstsq"] = float(np.abs(f.apply(f.flat(y))["eps"] - co[0]) + np.abs(f.apply(f.flat(y))["delta"] - co[1]))
    r["n_rows_N_S_domain"] = [int(len(hemi_rows("N", *DOMAIN))), int(len(hemi_rows("S", *DOMAIN)))]
    r["domain_box_centres_N"] = [float(BLAT[k]) for k in hemi_rows("N", *DOMAIN)][::17]
    r["domain_box_centres_S"] = [float(BLAT[k]) for k in hemi_rows("S", *DOMAIN)][::17]
    r["band_boxes_N"] = int(f.inb.reshape(-1).sum() // 36)
    # analytic sign test of P_s: a Gaussian cloud-albedo band at 50 N; a poleward shift of 1 degree/decade must raise D on the equatorward flank
    a_b = np.repeat(0.5 * np.exp(-0.5 * ((BLAT - 50.0) / 8.0) ** 2)[:, None], 36, 1)
    dd = dlat_smoothed(a_b)
    r["gaussian_band_dadlat_sign_equatorward_flank(positive expected)"] = float(dd[(BLAT > 35) & (BLAT < 45)].mean())
    r["gaussian_band_dadlat_sign_poleward_flank(negative expected)"] = float(dd[(BLAT > 55) & (BLAT < 65)].mean())
    return r


def part_c(D, Dy, A):
    tm = window_mask(D["t"], TT0, TT1)
    assert tm.sum() == NWIN
    months = D["t"].month.values[tm]
    o = Obj(D["D"][tm], months, D["S"][tm])
    res = {}
    Tb_obs = {}
    for h in ("N", "S"):                                                # observed band-mean trend, used only to scale S1 (not printed)
        f0 = fit_obj(o, h)[0]
        Tb_obs[h] = float(f0.bwt @ f0.flat(o.T))
    chk = method_check(D["D"], D["S"], tm, months, Tb_obs)
    chk["note"] = ("S1: monthly -M_clim(m)(1 - eps tau), eps per hemisphere scaled so the synthetic 41-59 band trend equals the observed band-mean "
                   "trend; S2: -S_clim(phi,m) a_m(phi - s delta tau), delta = 1 deg/dec; tau = decades from the window centre; "
                   "same Obj/Fit code as the observed fit")
    res["method_check"] = chk
    full = json.loads(DEST.read_text()) if DEST.exists() else {}
    full["C"] = {"method_check": res["method_check"], "observed": "not yet computed"}
    save(full)                                                         # the check is on disk before the observed fit is computed
    print("PART C METHOD CHECK (written to JSON before the observed fit):")
    for h in ("N", "S"):
        a, b = chk["S1"][h], chk["S2"][h]
        print(f"  {h}: S1 c_s={a['c_s']:.3f} (|c_s|<=0.02: {a['pass']}) | S2 delta_hat={b['delta']:.3f} (0.8-1.2: {b['pass_delta_within_20pct']}) "
              f"c_w={b['c_w']:.3f} T_band_syn={b['T_band']:.3f} (c_w<0.25 T_band: {b['pass_c_w_below_quarter_of_band_trend']}) -> pass {chk['pass_by_hemisphere'][h]}", flush=True)
    print("  pass_all:", chk["pass_all"], flush=True)
    if "--check-only" in sys.argv:
        return None, o, chk
    idx = block_indices()
    Cmat = boot_coef(idx)
    obs = {}
    for h in ("N", "S"):
        f, r = observed_fit(o, h, Cmat)
        r["verdict"] = verdict_c(r, chk["S2_pass_by_hemisphere"][h], chk["S1"][h]["pass"])
        r["flank_Ps"] = flank_summary(o, h)
        r["Pw_band_mean"], r["Ps_band_mean"] = float(f.bwt @ f.Pw), float(f.bwt @ f.Ps)
        obs[h] = r
    res["observed"] = obs
    # ---- sensitivities (point estimates; no verdict, no intervals)
    land = box_masks()
    ice_max, ice_units_max = ice_box_climmax(TT0, TT1)
    sens = {"notes": "point estimates only; patterns computed once from all boxes (except 'annual_means'); band mean over the boxes centred 41-59 that are included"}
    oa = Obj(Dy, np.ones(len(YEARS), int), None)
    oa.Sbar = to_boxes(D["S"][np.isin(D["t"].year.values, YEARS)].mean(0))
    oa.anom = oa.Xb - oa.Xb.mean(0)
    oa.T = slope_axis0(oa.anom, YEARS.astype(float), 10.0)
    for h in ("N", "S"):
        rows = hemi_rows(h, *DOMAIN)
        rows69 = hemi_rows(h, 31, 69)
        ocean = land[rows] < OCEAN_LAND_MAX
        ocean69 = (land[rows69] < OCEAN_LAND_MAX) & (ice_max[rows69] < ICE_MAX)
        s = {}
        s["ocean_boxes_land_lt_0.1"] = fit_obj(o, h, mask=ocean)[1]
        s["domain_31_59"] = fit_obj(o, h, rows=hemi_rows(h, *DOMAIN_SENS))[1]
        s["with_intercept"] = fit_obj(o, h, intercept=True)[1]
        s["annual_means_2001_2023"] = fit_obj(oa, h)[1]
        s["zonal_mean_profile"] = fit_obj(o, h, zonal=True)[1]
        s["ocean_to_69_ice_lt_15pct_all_months"] = fit_obj(o, h, rows=rows69, mask=ocean69)[1]
        s["ocean_to_69_ice_lt_15pct_all_months"]["n_ocean_icefree_boxes_by_row"] = {f"{BLAT[r]:.0f}": int(ocean69[i].sum()) for i, r in enumerate(rows69)}
        sens[h] = s
    sens["oisst_icec_max_of_window_monthly_climatology_fraction_units"] = ice_units_max
    res["sensitivities"] = sens
    return res, o, chk


def part_d(D, chk):
    res = {"convention": ("response for cloud fraction f is -(trend of f), so eps_f > 0 = loss of cloud fraction and delta_f > 0 = poleward "
                          "displacement; raw f-trend fit coefficients are the negatives. Patterns f_bar and df_bar/dphi_p (3-point smooth, "
                          "centred difference, per degree). Amount term -(df/dt) M_bar/f_bar, per-cloud term -f_bar d(M/f)/dt, "
                          "per box on box-mean monthly series, then cos-weighted band mean over boxes centred 41-59; 'split_remainder' = T_band - sum."),
           "windows": {}, "check_status": chk["pass_all"] if chk else None}
    for name, (a, b) in {"full_Jul2003_Jun2024": (TT0, TT1), "Jul2003_Dec2019": (TT0, "2019-12"), "Jul2003_Jun2019": (TT0, "2019-06")}.items():
        tm = window_mask(D["t"], a, b)
        months = D["t"].month.values[tm]
        oD = Obj(D["D"][tm], months, D["S"][tm])
        oF = Obj(D["cldarea_total_daynight_mon"][tm], months)
        Mb = -oD.Xb                                                    # (T, 90, 36) monthly box M
        ratio = deseason(Mb / oF.Xb, months)
        d_ratio = slope_axis0(ratio, tmonth(tm.sum()), 120.0)
        r = {"n_months": int(tm.sum())}
        for h in ("N", "S"):
            fD, rD = fit_obj(oD, h)
            fF, rF = fit_obj(oF, h, kind="F", sign=-1.0)
            rows = hemi_rows(h, *DOMAIN)
            bsel = np.abs(BLAT[rows]) >= BAND[0]
            bsel &= np.abs(BLAT[rows]) <= BAND[1]
            wb = BW[rows][bsel][:, None] * np.ones((1, 36))
            bm = lambda A: float((wb * A[rows][bsel]).sum() / wb.sum())
            amount = bm(-oF.T * (-oD.Xbar) / oF.Xbar)
            percloud = bm(-oF.Xbar * d_ratio)
            Tb = bm(oD.T)
            r[h] = {"D_fit": rD, "cloud_fraction_fit": rF, "T_band_D": Tb, "T_band_cloud_fraction_per_decade": bm(oF.T),
                    "amount_term": amount, "per_cloud_term": percloud, "split_remainder": Tb - amount - percloud}
        res["windows"][name] = r
    return res


def part_e():
    ds = xr.open_dataset(ROOT / "outputs" / "g9" / "extra5.nc").STORM_era5.sel(time=slice(TT0, TT1))
    assert ds.time.size == NWIN
    lat = ds.lat.values
    sel = (lat < -30) & (lat > -70)
    fin = np.isfinite(ds.values).all((0, 2))
    cover = [float(x) for x in lat[sel & fin]]
    missing = [c for c in (-62.5, -67.5) if c not in lat]
    zm = ds.sel(lat=cover).mean("lon").values.astype(np.float64)          # (T, nlat)
    c = np.array(cover)
    res = {"stored_field": "outputs/g9/extra5.nc STORM_era5, 5 x 5 degree boxes, -60..60 only (to5 in g5_ccf_ensemble)",
           "box_centres_with_data_in_30_70S": cover, "box_centres_in_60_70S_not_stored": missing,
           "domain_actually_used_deg_S": [float(-(c.min() - 2.5)), float(-(c.max() + 2.5))]}
    for name, wt in (("cos_lat_weighted", np.cos(np.deg2rad(c))), ("unweighted", np.ones_like(c))):
        cen = -(zm * wt * c).sum(1) / (zm * wt).sum(1)                   # poleward-positive latitude of the v'^2 centroid, degrees
        t = linear_trend(deseasonalize(xr.DataArray(cen, dims="time", coords={"time": ds.time.values})).values)
        res[name] = {"centroid_trend_deg_poleward_per_decade": float(t["slope"]), "ci95": float(t["ci95"]), "mean_centroid_deg_poleward": float(cen.mean())}
    tot = zm.sum(1)
    t = linear_trend(deseasonalize(xr.DataArray(tot, dims="time", coords={"time": ds.time.values})).values)
    res["sum_over_boxes_v2_trend_per_decade"] = {"slope": float(t["slope"]), "ci95": float(t["ci95"]), "mean": float(tot.mean())}
    return res


def main():
    t0 = time.time()
    parts = [p for p in sys.argv[1:] if len(p) == 1 and p in "vabcde"] or list("vabcde")
    full_run = not [p for p in sys.argv[1:] if len(p) == 1 and p in "vabcde"]
    OD.mkdir(parents=True, exist_ok=True)
    res = {} if (full_run or not DEST.exists()) else json.loads(DEST.read_text())
    res["meta"] = {"prereg": "docs/analysis_plan.md G22, 2026-11-10T13:53:18Z (text lines 3707-3810 sha256 4cc12fcd...)", "seed": SEED,
                   "n_resamples": NRES, "block_months": NBLOCK, "window": [TT0, TT1], "ebaf_file": EB.name,
                   "domain_box_centres": DOMAIN, "band_box_centres": BAND, "parts_last_run": parts,
                   "box": "2 deg lat x 10 deg lon, cos(lat)-weighted mean of 1-degree cells; fit boxes are 2-degree-latitude boxes centred on odd degrees"}
    names = ["toa_cre_sw_mon", "solar_mon", "toa_sw_all_mon", "toa_sw_clr_t_mon", "toa_sw_clr_c_mon", "cldarea_total_daynight_mon"]
    t, V = load(names)
    D = {"t": t, "D": V["toa_cre_sw_mon"], "S": V["solar_mon"], "toa_sw_all_mon": V["toa_sw_all_mon"], "toa_sw_clr_t_mon": V["toa_sw_clr_t_mon"],
         "toa_sw_clr_c_mon": V["toa_sw_clr_c_mon"], "cldarea_total_daynight_mon": V["cldarea_total_daynight_mon"]}
    global D_S_PHI
    yrm = np.isin(t.year.values, YEARS)
    D_S_PHI = V["solar_mon"][yrm].mean((0, 2))                          # S_clim(phi): 2001-2023 mean, longitude mean
    assert D_S_PHI.min() > 1.0
    res["meta"]["S_clim_phi_min"] = float(D_S_PHI.min())
    A = Dy = chk = None
    for p in parts:
        t1 = time.time()
        if p == "v":
            res["verification_i"] = part_v(D)
            v = res["verification_i"]
            print("VERIFICATION (i): D vs clr_t-all max|diff| %.2e, vs clr_c-all %.2e -> %s" % (
                v["cre_vs_clr_t_minus_all_max_abs_diff"], v["cre_vs_clr_c_minus_all_max_abs_diff"], v["clear_sky_variable_matching_toa_cre_sw_mon"]))
            for bn in ("40-60S", "40-60N"):
                r = v["band_trends"][bn]
                print(f"  {bn}: G20 json {r['g20_json_C_slope']:.4f} | G20 funcs {r['g20_functions_recomputed']:.4f} | here {r['this_script_cos_weighted']:.4f} "
                      f"(stats.linear_trend {r['this_script_via_stats_linear_trend']:.4f}) pass {r['pass_0.005']}")
            print("  g20 json mtime", v["g20_json_mtime_utc"], "fresh", v["g20_json_fresh_enough"], "| bootstrap vs g21:", v["bootstrap_vs_g21_mbb_trend"], flush=True)
        elif p == "a":
            res["A"], Dy = part_a(D)
            A = res["A"]
            print("PART A:", A["verdict"])
            for z, r in A["zones"].items():
                print(f"  {z}: trend {r['zone_trend']:.3f} (tgt {r['target_zone_trend']}) alpha {r['alpha_mean']:.3f} dalpha {r['alpha_trend_percent_per_decade']:.3f} %/dec "
                      f"area {r['area_term']:.3f} (tgt {r['target_area_term']}) within {r['within_term']:.3f} closure {r['closure']:.3f}", flush=True)
        elif p == "b":
            if A is None:
                A_, Dy = part_a(D); A = A_
            res["B"] = part_b(Dy, A)
            print("PART B:", json.dumps(res["B"]["rule_on_S1_high_latitude"]))
            for z, r in res["B"]["zones"].items():
                print(f"  {z}: eps {r['epsilon_per_decade']:.4f} F S1 {r['S1']['F']:.3f} S1n {r['S1n']['F']:.3f}" +
                      (f" S2 {r['S2']['F']:.3f} (delta {r['S2']['delta_deg_per_decade']:.3f}, trend {r['S2']['zone_trend']:.3f})" if "S2" in r else ""), flush=True)
        elif p == "c":
            if A is None:
                A_, Dy = part_a(D); A = A_
            pc, o, chk = part_c(D, Dy, A)
            if pc is None:
                res["C"] = json.loads(DEST.read_text())["C"]
                save(res)
                print("check-only: stop", flush=True)
                return
            res["C"] = pc
            for h in ("N", "S"):
                r = pc["observed"][h]
                ci = r["boot_ci95"]
                print(f"PART C {h}: eps {r['eps']:.4f} delta {r['delta']:.3f} c_w {r['c_w']:.3f} [{ci['c_w'][0]:.3f},{ci['c_w'][1]:.3f}] "
                      f"c_s {r['c_s']:.3f} [{ci['c_s'][0]:.3f},{ci['c_s'][1]:.3f}] T_band {r['T_band']:.3f} rem {r['remainder']:.3f} cos {r['cos_sim_Pw_Ps']:.3f} "
                      f"R2 {r['R2_uncentred']:.3f} | {r['verdict']}", flush=True)
        elif p == "d":
            if chk is None:
                prev = res.get("C", {}).get("method_check")
                chk = prev
            res["D"] = part_d(D, chk)
            print("PART D done", flush=True)
        elif p == "e":
            res["E"] = part_e()
            print("PART E:", json.dumps({k: res["E"][k] for k in ("cos_lat_weighted", "unweighted")}), flush=True)
        save(res)
        print(f"== part {p} done in {time.time() - t1:.0f} s", flush=True)
    runlog.write(OD / "log", {"inputs": ["data/raw/ceres_ebaf_ed4.2.1", "data/raw/oisst_icec/icec.mon.mean.nc", "data/raw/era5_invariant/era5_lsm.nc",
                                         "outputs/g9/extra5.nc", "outputs/g20/cmip6_bands.json"]},
                 {"parts": parts, "wall_seconds": time.time() - t0})
    print(f"total {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
