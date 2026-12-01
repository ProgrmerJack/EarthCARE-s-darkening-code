"""G69 (docs/analysis_plan.md, pre-registered 2026-11-19T05:02:21Z; sha256 in docs/prereg_hashes.txt): is the 2015-16 southern
shift of the SW cloud effect larger than red noise produces once the choice of break month AND of latitude belt is allowed for?

T(y): y deseasonalised over its own record; H0 OLS y = a + b t (+ c t^2 in sensitivity s2); phi = lag-1 autocorrelation of the H0
residuals; Prais-Winsten transform with phi; for every break month tau with >= 45 months on each side, GLS t of the level shift;
T = max |t|. Computed for many series at once with Frisch-Waugh and reverse cumulative sums (checked against explicit
regressions in verification v0).
.venv/bin/python scripts/southern_shift/g69_selection_null.py  -> outputs/g69/result.json (+ run_log.json). Verification runs first; stops on failure.
"""
import json, sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g20_cmip6_bands as g20  # noqa: E402
from darkening.config import OUT, RAW  # noqa: E402
from darkening.grids import land_fraction_1deg  # noqa: E402
from darkening.stats import zone_weights  # noqa: E402
from darkening import runlog  # noqa: E402

OD = OUT / "g69"
P0, P1 = "2001-01", "2025-12"
K0 = 45
NSIM = 20000
SEED = 20261119
BELTS = {f"{lo:+d}..{lo + 20:+d}": (float(lo), float(lo + 20)) for lo in range(-60, 41, 10)}
SBELT = "-60..-40"
EBAF = RAW / "ceres_ebaf_ed4.2.1" / "CERES_EBAF_Edition4.2.1_200003-202605.nc"


# ------------------------------------------------------------------------------------------------ statistic
def deseason(y, month):
    y = np.array(y, dtype=np.float64)
    out = y.copy()
    for m in range(1, 13):
        s = month == m
        out[..., s] = y[..., s] - y[..., s].mean(-1, keepdims=True)
    return out


def design(n, quad=False):
    t = (np.arange(n) - (n - 1) / 2) / n
    cols = [np.ones(n), t] + ([t ** 2] if quad else [])
    return np.column_stack(cols)


def lag1(e):
    return np.sum(e[..., 1:] * e[..., :-1], -1) / np.sum(e * e, -1)


def h0_resid(Y, X0):
    P = X0 @ np.linalg.pinv(X0)
    return Y - Y @ P.T


def pw(V, phi):
    """Prais-Winsten transform along the time axis (axis 1 of (m, n) or (m, n, p))."""
    ph = phi.reshape((-1,) + (1,) * (V.ndim - 1))
    Z = np.empty_like(V)
    Z[:, 0] = np.sqrt(1 - ph[:, 0] ** 2) * V[:, 0]
    Z[:, 1:] = V[:, 1:] - ph * V[:, :-1]
    return Z


def sup_t(Y, quad=False, k0=K0, profile=False):
    """Y (m, n) deseasonalised series -> dict of T, tau index, delta at tau, phi (per series)."""
    Y = np.atleast_2d(np.asarray(Y, np.float64)); m, n = Y.shape
    X0 = design(n, quad); p = X0.shape[1]
    phi = np.clip(lag1(h0_resid(Y, X0)), -0.99, 0.99)
    z = pw(Y, phi)
    Q = pw(np.broadcast_to(X0, (m, n, p)).copy(), phi)
    G = np.einsum("mnp,mnq->mpq", Q, Q); Gi = np.linalg.inv(G)
    zr = z - np.einsum("mnp,mp->mn", Q, np.einsum("mpq,mq->mp", Gi, np.einsum("mnp,mn->mp", Q, z)))
    taus = np.arange(k0, n - k0 + 1)
    Sz = np.concatenate([np.cumsum(zr[:, ::-1], 1)[:, ::-1], np.zeros((m, 1))], 1)
    Sq = np.concatenate([np.cumsum(Q[:, ::-1], 1)[:, ::-1], np.zeros((m, 1, p))], 1)
    om = (1 - phi)[:, None]
    Hz = zr[:, taus] + om * Sz[:, taus + 1]
    QH = Q[:, taus, :] + om[:, :, None] * Sq[:, taus + 1, :]
    HH = 1 + om ** 2 * (n - 1 - taus)[None]
    hh = HH - np.einsum("mkp,mpq,mkq->mk", QH, Gi, QH)
    zz = np.sum(zr * zr, 1)[:, None]
    d = Hz / hh
    rss = zz - Hz ** 2 / hh
    tv = d / np.sqrt(rss / (n - p - 1) / hh)
    i = np.argmax(np.abs(tv), 1)
    r = {"T": np.abs(tv[np.arange(m), i]), "tau": taus[i], "delta": d[np.arange(m), i], "t": tv[np.arange(m), i], "phi": phi}
    if profile:
        r["profile_t"] = tv
    return r


def explicit_t(y, tau, quad=False):
    """Explicit Prais-Winsten GLS regression for one series and one tau (verification v0)."""
    n = y.size; X0 = design(n, quad)
    e = y - X0 @ np.linalg.lstsq(X0, y, rcond=None)[0]
    phi = np.clip(lag1(e), -0.99, 0.99)
    H = (np.arange(n) >= tau).astype(float)
    X = np.column_stack([X0, H])
    pwv = lambda v: np.concatenate([[np.sqrt(1 - phi ** 2) * v[0]], v[1:] - phi * v[:-1]])
    z = pwv(y); Xs = np.column_stack([pwv(X[:, j]) for j in range(X.shape[1])])
    b, *_ = np.linalg.lstsq(Xs, z, rcond=None)
    r = z - Xs @ b; s2 = r @ r / (n - X.shape[1])
    cov = s2 * np.linalg.inv(Xs.T @ Xs)
    return b[-1] / np.sqrt(cov[-1, -1]), b[-1]


# ------------------------------------------------------------------------------------------------ nulls
def fit_h0(y, quad=False):
    n = y.size; X0 = design(n, quad)
    beta = np.linalg.lstsq(X0, y, rcond=None)[0]
    e = y - X0 @ beta
    ph = float(lag1(e)); phc = float(min(ph + (1 + 3 * ph) / n, 0.99))
    eta = e[1:] - phc * e[:-1]
    return {"beta": beta, "phi": ph, "phi_c": phc, "sigma": float(np.std(eta, ddof=1)), "eta": eta, "quad": quad}


def ar1(eps, phi):
    """eps (m, n) innovations -> stationary AR(1) series."""
    m, n = eps.shape
    u = np.empty_like(eps)
    u[:, 0] = eps[:, 0] / np.sqrt(1 - phi ** 2)
    for t in range(1, n):
        u[:, t] = phi * u[:, t - 1] + eps[:, t]
    return u


def sim_h0(fit, m, n, rng):
    """Null series, deseasonalised like the observed ones (records start in January; review fix 2026-11-24)."""
    X0 = design(n, fit["quad"])
    return deseason(X0 @ fit["beta"] + ar1(rng.standard_normal((m, n)) * fit["sigma"], fit["phi_c"]), np.arange(n) % 12 + 1)


def batched(Y_fn, total, batch=2000, **kw):
    out = {"T": [], "tau": []}
    done = 0
    while done < total:
        b = min(batch, total - done)
        r = sup_t(Y_fn(b), **kw)
        out["T"].append(r["T"]); out["tau"].append(r["tau"]); done += b
    return {k: np.concatenate(v) for k, v in out.items()}


# ------------------------------------------------------------------------------------------------ data
def obs_belts():
    d, _ = g20.load_obs()
    ym = pd.PeriodIndex.from_fields(year=d["year"], month=d["month"], freq="M")
    sel = (ym >= pd.Period(P0, "M")) & (ym <= pd.Period(P1, "M"))
    C = (d["rsutcs"] - d["rsut"])[sel]
    month = d["month"][sel]
    Y = np.array([g20.band_mean(C, d["latb"], b) for b in BELTS.values()])
    return deseason(Y, month), month, ym[sel], d


def obs_ocean_S():
    eb = xr.open_dataset(EBAF)
    t = pd.DatetimeIndex(eb.time.values); ym = t.to_period("M")
    sel = (ym >= pd.Period(P0, "M")) & (ym <= pd.Period(P1, "M"))
    lat = np.arange(-69.5, 70, 1.0); lon = np.arange(0.5, 360, 1.0)
    C = (eb.toa_sw_clr_t_mon - eb.toa_sw_all_mon).isel(time=np.where(sel)[0]).sel(lat=slice(-69.5, 69.5)).values
    lf = land_fraction_1deg().reindex(lat=lat, lon=lon, method="nearest", tolerance=1e-6).values
    m = ((lat >= -60) & (lat <= -40))[:, None] & (lf < 0.5)
    w = zone_weights(xr.DataArray(lat, dims="lat")).values[:, None] * np.ones((1, 360))
    ww = np.where(m, w, 0.0)[None]; ok = np.isfinite(C)
    s = np.where(ok, C * ww, 0).sum((1, 2)) / np.where(ok, ww, 0).sum((1, 2))
    return deseason(s, t.month.values[sel])


def control_windows():
    out, models = [], []
    for p in sorted(g20.ED.glob("*__piControl.nc")):
        d = xr.open_dataset(p)
        year, month = d.year.values.astype(int), d.month.values.astype(int)
        ymi = year * 12 + month - 1
        rsut, rcs = d.rsut.values.astype(np.float64), d.rsutcs.values.astype(np.float64)
        if (not np.all(np.diff(ymi) == 1)) or d.sizes["time"] < 400 * 12 or not (np.isfinite(rsut).all() and np.isfinite(rcs).all()):
            continue
        latb = d.lat_bnds.values.astype(float)
        nm = min(d.sizes["time"], 500 * 12)
        B = np.array([g20.band_mean((rcs - rsut)[:nm], latb, b) for b in BELTS.values()])
        mo = month[:nm]
        for s0 in range(0, nm - 300 + 1, 120):
            out.append(deseason(B[:, s0:s0 + 300], mo[s0:s0 + 300])); models.append(d.attrs["model"])
    return np.array(out), models


# ------------------------------------------------------------------------------------------------ main
def bic(y, tau=None, quad=False):
    n = y.size; X0 = design(n, quad)
    X = X0 if tau is None else np.column_stack([X0, (np.arange(n) >= tau).astype(float)])
    e = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    phi = float(np.clip(lag1(e), -0.99, 0.99))
    pwv = lambda v: np.concatenate([[np.sqrt(1 - phi ** 2) * v[0]], v[1:] - phi * v[:-1]])
    z = pwv(y); Xs = np.column_stack([pwv(X[:, j]) for j in range(X.shape[1])])
    r = z - Xs @ np.linalg.lstsq(Xs, z, rcond=None)[0]
    s2 = r @ r / n
    ll = -0.5 * n * np.log(2 * np.pi * s2) + 0.5 * np.log(1 - phi ** 2) - 0.5 * n
    k = X.shape[1] + 2 + (0 if tau is None else 1)
    return float(-2 * ll + k * np.log(n))


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    OD.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    res = {"verification": {}}
    Y, month, ym, d = obs_belts()
    n = Y.shape[1]; names = list(BELTS); iS = names.index(SBELT)
    lab = lambda i: str(ym[int(i)])
    # ---- verification
    # v0: fast statistic equals explicit regressions
    errs = []
    for j in (iS, names.index("-10..+10")):
        r = sup_t(Y[j:j + 1], profile=True)
        for tau in (K0, 150, 180, n - K0):
            te, _ = explicit_t(Y[j], tau)
            errs.append(abs(r["profile_t"][0, tau - K0] - te))
    for q in (False, True):
        ys = sim_h0(fit_h0(Y[iS], q), 3, n, rng)
        r = sup_t(ys, quad=q, profile=True)
        for k in range(3):
            for tau in (60, 200):
                errs.append(abs(r["profile_t"][k, tau - K0] - explicit_t(ys[k], tau, q)[0]))
    v0 = float(max(errs)); res["verification"]["v0_fast_vs_explicit_max_abs_t"] = {"value": v0, "pass": bool(v0 < 1e-8)}
    # v1: annual means 2004-2023 of 40-60 S (G33 delta)
    zm = d["rsutcs"] - d["rsut"]
    s = g20.band_mean(zm, d["latb"], BELTS[SBELT]); a = pd.Series(s, index=d["year"]).groupby(level=0)
    ann = a.mean()[a.count() == 12].loc[2004:2023]
    delta = float(ann.loc[2016:2023].mean() - ann.loc[2004:2015].mean())
    g33d = json.loads((OUT / "g33" / "shift.json").read_text())["observed"]["40-60S"]["delta"]
    res["verification"]["v1_g33_delta"] = {"here": delta, "g33": g33d, "pass": bool(abs(delta - g33d) <= 1e-3)}
    # v2: control models
    CW, cmod = control_windows()
    g33m = sorted(json.loads((OUT / "g33" / "shift.json").read_text())["control"]["per_model"])
    res["verification"]["v2_control_models"] = {"here": sorted(set(cmod)), "n_windows": len(cmod), "pass": bool(sorted(set(cmod)) == g33m)}
    # v3: size and synthetic shift on the 40-60 S H0 fit
    fS = fit_h0(Y[iS])
    ref = batched(lambda b: sim_h0(fS, b, n, rng), NSIM)["T"]
    crit = float(np.quantile(ref, 0.95))
    test = sup_t(sim_h0(fS, 1000, n, rng))["T"]
    size = float(np.mean(test >= crit))
    ys = sim_h0(fS, 1000, n, rng); ys[:, 180:] += 1.08
    rs = sup_t(ys)
    near = float(np.mean(np.abs(rs["tau"] - 180) <= 12)); det = float(np.mean(rs["T"] >= crit))
    res["verification"]["v3_synthetic"] = {"crit95": crit, "size": size, "tau_within_12_months": near, "detection_rate_at_5pct": det,
                                           "pass": bool(0.03 <= size <= 0.07 and near >= 0.5)}
    ok = all(v["pass"] for v in res["verification"].values())
    print(json.dumps(res["verification"], indent=1, default=float), flush=True)
    if not ok:
        (OD / "result.json").write_text(json.dumps(res, indent=1, default=float)); print("verification failed; stopping"); return
    # ---- observed statistics
    R = sup_t(Y)
    res["observed"] = {nm: {"T": float(R["T"][j]), "tau": lab(R["tau"][j]), "delta": float(R["delta"][j]), "t": float(R["t"][j]),
                            "phi_stat": float(R["phi"][j])} for j, nm in enumerate(names)}
    Tobs = float(R["T"][iS]); tau_S = int(R["tau"][iS])
    # ---- p_A: 40-60 S alone
    nullA = batched(lambda b: sim_h0(fS, b, n, rng), NSIM)
    pA = float(np.mean(nullA["T"] >= Tobs))
    # ---- p_B: joint 11 belts
    fits = [fit_h0(Y[j]) for j in range(len(names))]
    E = np.array([f["eta"] for f in fits]); Sig = np.cov(E); L = np.linalg.cholesky(Sig)
    Tmax = np.full(NSIM, -np.inf); argb = np.zeros(NSIM, int); done = 0
    while done < NSIM:
        b = min(2000, NSIM - done)
        eps = np.einsum("kj,mjn->mkn", L, rng.standard_normal((b, len(names), n)))
        for j, f in enumerate(fits):
            yj = deseason(design(n) @ f["beta"] + ar1(eps[:, j, :], f["phi_c"]), np.arange(n) % 12 + 1)
            Tj = sup_t(yj)["T"]
            upd = Tj > Tmax[done:done + b]
            Tmax[done:done + b] = np.where(upd, Tj, Tmax[done:done + b]); argb[done:done + b] = np.where(upd, j, argb[done:done + b])
        done += b
    pB = float(np.mean(Tmax >= Tobs))
    # ---- p_C: control windows
    nw = CW.shape[0]
    Tc = sup_t(CW.reshape(nw * len(names), 300))["T"].reshape(nw, len(names))
    TcM = Tc.max(1); exc = TcM >= Tobs
    pC = float(np.mean(exc))
    per = {}
    for mdl in sorted(set(cmod)):
        s_ = np.array([c == mdl for c in cmod])
        per[mdl] = {"windows": int(s_.sum()), "exceed": int(exc[s_].sum()), "share": float(exc[s_].mean())}
    top = max(per.values(), key=lambda v: v["exceed"])["exceed"]
    res["p"] = {"T_obs_40_60S": Tobs, "tau_40_60S": lab(tau_S), "p_A": pA, "p_B": pB, "p_C": pC, "n_control_windows": nw,
                "control_exceedances": int(exc.sum()), "control_per_model": per,
                "null_B_belt_of_max_share": {names[j]: float(np.mean(argb == j)) for j in range(len(names))},
                "null_A_crit95": float(np.quantile(nullA["T"], 0.95)), "null_B_crit95": float(np.quantile(Tmax, 0.95)),
                "null_B_crit99": float(np.quantile(Tmax, 0.99)), "control_crit95": float(np.quantile(TcM, 0.95)),
                "control_crit99": float(np.quantile(TcM, 0.99))}
    dec = ("an abrupt shift beyond selection-corrected red noise" if pB <= 0.01 and pC <= 0.01 else
           "not distinguishable from red noise" if pB > 0.10 or pC > 0.10 else "marginal")
    lo, hi = pd.Period("2014-01", "M"), pd.Period("2017-12", "M")
    res["approach_wrong"] = {"tau_outside_2014_2017": bool(not (lo <= ym[tau_S] <= hi)),
                             "one_model_over_half_of_exceedances": bool(exc.sum() > 0 and top > exc.sum() / 2)}
    res["decision"] = dec
    # ---- descriptive: single-belt p_A for every belt
    pAb = {}
    for j, nm in enumerate(names):
        if j == iS:
            pAb[nm] = pA; continue
        nb = batched(lambda b, f=fits[j]: sim_h0(f, b, n, rng), 5000)["T"]
        pAb[nm] = float(np.mean(nb >= R["T"][j]))
    res["descriptive_single_belt_p_A_5000"] = pAb
    # ---- sensitivities (40-60 S)
    sens = {}
    yS = Y[iS]; X0 = design(n)
    X1 = np.column_stack([X0, (np.arange(n) >= tau_S).astype(float)])
    b1 = np.linalg.lstsq(X1, yS, rcond=None)[0]; e1 = yS - X1 @ b1
    ph1 = float(lag1(e1)); ph1c = float(min(ph1 + (1 + 3 * ph1) / n, 0.99))
    f1 = {"beta": fS["beta"], "phi_c": ph1c, "sigma": float(np.std(e1[1:] - ph1c * e1[:-1], ddof=1)), "quad": False}
    sens["s1_null_phi_from_H1"] = {"phi_c_H0": fS["phi_c"], "phi_c_H1": ph1c,
                                   "p_A": float(np.mean(batched(lambda b: sim_h0(f1, b, n, rng), NSIM)["T"] >= Tobs))}
    rq = sup_t(Y[iS:iS + 1], quad=True); fq = fit_h0(yS, True)
    sens["s2_quadratic"] = {"T": float(rq["T"][0]), "tau": lab(rq["tau"][0]), "delta": float(rq["delta"][0]),
                            "p_A": float(np.mean(batched(lambda b: sim_h0(fq, b, n, rng), NSIM, quad=True)["T"] >= rq["T"][0]))}
    n3 = int(np.sum(ym <= pd.Period("2022-12", "M")))
    yS3 = deseason(obs_belts_raw_S()[:n3], month[:n3])
    r3 = sup_t(yS3[None]); f3 = fit_h0(yS3)
    sens["s3_end_2022_12"] = {"n": n3, "T": float(r3["T"][0]), "tau": lab(r3["tau"][0]), "delta": float(r3["delta"][0]),
                              "p_A": float(np.mean(batched(lambda b: sim_h0(f3, b, n3, rng), NSIM)["T"] >= r3["T"][0]))}
    sens["s4_bic"] = {"BIC_H0": bic(yS), "BIC_H1": bic(yS, tau_S), "dBIC_H1_minus_H0": bic(yS, tau_S) - bic(yS)}
    yo = obs_ocean_S(); ro = sup_t(yo[None]); fo = fit_h0(yo)
    sens["ocean_only_40_60S"] = {"T": float(ro["T"][0]), "tau": lab(ro["tau"][0]), "delta": float(ro["delta"][0]),
                                 "p_A": float(np.mean(batched(lambda b: sim_h0(fo, b, n, rng), NSIM)["T"] >= ro["T"][0]))}
    res["sensitivities"] = sens
    res["fits"] = {nm: {"phi": f["phi"], "phi_c": f["phi_c"], "sigma": f["sigma"], "trend_per_decade": float(f["beta"][1] / n * 120)}
                   for nm, f in zip(names, fits)}
    (OD / "result.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: v for k, v in res.items() if k not in ("verification",)}, indent=1, default=float))
    runlog.write(OD, {"inputs": [str(EBAF.relative_to(RAW.parent.parent)), "data/extract/cmip6_sw_zonal/*__piControl.nc"]},
                 {"seed": SEED, "nsim": NSIM})


def obs_belts_raw_S():
    d, _ = g20.load_obs()
    ym = pd.PeriodIndex.from_fields(year=d["year"], month=d["month"], freq="M")
    sel = (ym >= pd.Period(P0, "M")) & (ym <= pd.Period(P1, "M"))
    return g20.band_mean((d["rsutcs"] - d["rsut"])[sel], d["latb"], BELTS[SBELT])


if __name__ == "__main__":
    main()
