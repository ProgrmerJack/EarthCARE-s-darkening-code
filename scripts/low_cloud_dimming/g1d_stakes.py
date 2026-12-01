"""G1d (pre-registered in docs/analysis_plan.md, 2026-10-30 16:20 UTC, commit b56302e): what a radiance-dependent
CERES error delta(L) = c (1 - L/L_DCC) (the only G1g candidate not rejected) would do to the darkening record.

1. c per satellite and per bootstrap draw, refitted from outputs/g1g/<sat>_draws.npz with the weighted fit of
   g1g_shape_test.py posthoc (the point value must reproduce outputs/g1g/posthoc.json).
2. Predicted artefact in the P1-C budget terms (absorbed-SW sign, W m-2 dec-1, 60S-60N, global-scaled): with
   L_b = alpha_b S mu0_ovp / pi per FBCT type b and cell-month (alpha_b = sw_b / insol, calendar-month climatology
   Jul 2003 - Apr 2022), brightness_g,art = -sum_b fbar_b Rbar_b delta_b, clear_art = -(1 - Fbar) Rbar_clr delta_clr.
   S = sum(predicted) / sum(observed brightness + clear-sky trend), the observed sum recomputed with P1-C's budget().
3. Energy closure: EBAF global net trend minus total_art, against the NCEI 0-2000 m heating-rate trend (quadratic
   fit to the 3-month OHC series, moving-block bootstrap), mid-2005 to mid-2019 and Jul 2005 - Dec 2022.
Checks fixed by the pre-registration: the L formula must reproduce the footprint radiances (anisotropy factor,
pi L / F, within 10 % for DCC); within-cell <L^2>/<L>^2 of the G1g low cells bounds the bin-mean approximation.
Usage: .venv/bin/python scripts/low_cloud_dimming/g1d_stakes.py      Output: outputs/g1d/stakes.json (+ run_log)
"""
import json, sys
from pathlib import Path

import numpy as np
import xarray as xr

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_d) for _d in sorted((ROOT / "scripts").iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
from darkening.config import RAW, OUT
from darkening.stats import area_mean, deseasonalize, linear_trend, zone_weights
from darkening import runlog

T0, T1 = "2003-07", "2022-04"
GROUPS = {"low": [0, 1], "mid": [2, 3], "high": [4, 5, 6]}
SATS = ("aqua", "terra")
SEED, NB = 20261029, 1000
S0, A_EARTH, YR = 1361.0, 5.10e14, 3.15576e7
OUTD = OUT / "g1d"


def c_draws(sat):
    """H2 amplitude per bootstrap draw, same weighted fit as g1g_shape_test.posthoc."""
    tr = json.loads((OUT / "g1g" / f"{sat}_trends.json").read_text()); dr = np.load(OUT / "g1g" / f"{sat}_draws.npz")
    sh = json.loads((OUT / "g1g" / "shapes.json").read_text())[sat]
    keys = [f"delta_{n}_{m}" for n in tr["cells"] for m in ("A", "Q")]
    delta = np.array([tr[k]["pct_per_decade"] for k in keys]); D = np.stack([dr[k] for k in keys], 1)
    p = np.array([1.0 - sh[n]["L"] / sh["dcc"]["L"] for n in tr["cells"] for _ in ("A", "Q")])
    w = 1 / D.var(0)
    fit = lambda y: float((w * p * y).sum() / (w * p * p).sum())
    c0 = fit(delta); cb = np.array([fit(d) for d in D])
    ref = json.loads((OUT / "g1g" / "posthoc.json").read_text())[sat]["single"]["H2_nonlin"]["amplitude"]
    assert abs(c0 - ref) < 1e-9, (sat, c0, ref)
    return c0 / 100.0, cb / 100.0, sh["dcc"]["L"]                      # fraction per decade


def sun(month):
    """Declination (rad) and inverse-square distance factor on the 15th (Spencer 1971 series)."""
    doy = np.array([15, 46, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349])[month - 1]
    g = 2 * np.pi * (doy - 1) / 365.0
    dec = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g) + 0.000907 * np.sin(2 * g)
           - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    e0 = 1.000110 + 0.034221 * np.cos(g) + 0.001280 * np.sin(g) + 0.000719 * np.cos(2 * g) + 0.000077 * np.sin(2 * g)
    return dec, e0


def mu0_ovp(lat, month):
    """Mean cos SZA at 10:30 and 13:30 local solar time (hour angle -/+22.5 deg: same cosine)."""
    dec, _ = sun(month); phi = np.deg2rad(lat)
    return np.sin(phi) * np.sin(dec) + np.cos(phi) * np.cos(dec) * np.cos(np.deg2rad(22.5))


def footprint_checks():
    """Anisotropy factor pi L / F (DCC and the G1g cells) and within-cell <L^2>/<L>^2, Aqua and Terra."""
    from p1e_ssf_test import load, TAU_EDGES
    from g1g_shape_test import cells, SZA_T
    out = {}
    for sat in SATS:
        d, _ = load(f"ssf_{sat}", ["time", "sw_rad", "sw_flux", "insol", "tau", "cls", "sza"])
        d = d[(d.sw_rad > 0) & (d.sw_flux > 0) & (d.insol > 0) & (d.tau > 0)]
        aniso = np.pi * d.sw_rad / d.sw_flux
        med = json.loads((OUT / "g1g" / "cell_medians.json").read_text())[sat]["dcc"]
        alpha = float((d.sw_flux / d.insol)[d.cls == 2].median())
        L_formula = alpha * S0 * med["mu0"] / np.pi                     # the pre-registered check (spec): formula vs L_DCC
        r = {"dcc_alpha_median": alpha, "dcc_L_formula": L_formula, "dcc_L_median": med["L"],
             "dcc_L_formula_over_median": L_formula / med["L"],
             "dcc_aniso_median": float(aniso[d.cls == 2].median()), "low_aniso_median": float(aniso[d.cls == 1].median())}
        ratio = {}
        for name, cls, t, si in cells():
            if cls != 1:
                continue
            lo, hi = SZA_T[si]
            L = d.sw_rad[(d.cls == 1) & (d.sza >= lo) & (d.sza < hi) & (np.digitize(d.tau, TAU_EDGES) == t)].to_numpy()
            if len(L):
                ratio[name] = float((L ** 2).mean() / L.mean() ** 2)
        r["low_cells_L2_over_Lbar2"] = ratio
        out[sat] = r
        print(sat, {k: (round(v, 3) if isinstance(v, float) else {a: round(b, 3) for a, b in v.items()}) for k, v in r.items()}, flush=True)
        del d
    return out


def fbct_climatology():
    fb = xr.open_mfdataset(sorted((ROOT / "data" / "extract" / "fbct42_ta_4a").glob("*.nc")), combine="by_coords")[["amount", "sw", "clr_sw", "insol", "sza"]].sel(time=slice(T0, T1))
    w = zone_weights(fb.lat); frac = float(w.where(abs(fb.lat) <= 60).sum() / w.sum())
    fb = fb.sel(lat=slice(-60, 60))
    f = (fb.amount / 100).fillna(0)
    R = fb.sw.where(f > 0)
    clim = lambda x: x.groupby("time.month").mean("time")
    c = xr.Dataset({"f": clim(f), "R": clim(R), "clr": clim(fb.clr_sw), "insol": clim(fb.insol), "sza": clim(fb.sza)}).compute()
    return c, frac


def artefact_terms(cl, frac, S_ebaf, c, L_dcc, clip=False, mask=None):
    """Predicted P1-C terms (W m-2 dec-1) for one amplitude c (fraction per decade)."""
    month = cl.month.values
    dec_e0 = [sun(m) for m in month]
    mu = xr.DataArray(np.array([mu0_ovp(cl.lat.values, m) for m in month]), coords={"month": month, "lat": cl.lat})
    Sm = xr.DataArray(S0 * np.array([e for _, e in dec_e0]), coords={"month": month})
    ok = (mu > 0.05) & (cl.insol > 0) & cl.clr.notnull()

    def delta(alpha):
        d = c * (1 - alpha * Sm * mu / np.pi / L_dcc)
        return np.minimum(d, 0.0) if (clip and c < 0) else d

    terms = {}
    R = cl.R.fillna(0)
    for g, idx in GROUPS.items():
        sel = dict(press_layer=cl.press_layer[idx])
        alpha = (cl.R / cl.insol).sel(**sel)
        terms[f"brightness_{g}"] = -(cl.f.sel(**sel) * R.sel(**sel) * delta(alpha).fillna(0)).sum(("od_bin", "press_layer"))
    F = cl.f.sum(("od_bin", "press_layer"))
    terms["clear_sky"] = -(1 - F) * cl.clr * delta(cl.clr / cl.insol)
    lat60 = (abs(cl.lat) <= 60).broadcast_like(cl.clr.isel(month=0, drop=True))
    if mask is not None:                                                # variants: area restricted, still divided by the
        lat60 = lat60 & mask                                             # full-domain weight (contribution to the 60S-60N mean)
    res = {}
    for k, v in terms.items():
        a = (v / cl.insol).where(ok)                                   # albedo units per cell-month, as P1-C
        w = zone_weights(cl.lat).broadcast_like(a.isel(month=0, drop=True)).where(lat60).fillna(0)
        w_all = zone_weights(cl.lat).broadcast_like(a.isel(month=0, drop=True)).where(abs(cl.lat) <= 60).fillna(0)
        res[k] = float(((a.fillna(0) * w).sum(("lat", "lon")) / (w_all * a.notnull()).sum(("lat", "lon"))).mean("month")) * S_ebaf * frac
    res["total"] = sum(res.values())
    return res


def observed_sum(S_ebaf):
    """Observed brightness (low+mid+high) + clear-sky trend from P1-C's budget(), as one series (proper CI)."""
    from p1c_sw_budget import budget
    fb = xr.open_mfdataset(sorted((ROOT / "data" / "extract" / "fbct42_ta_4a").glob("*.nc")), combine="by_coords").sel(time=slice(T0, T1))
    w = zone_weights(fb.lat); frac = float(w.where(abs(fb.lat) <= 60).sum() / w.sum())
    fb = fb.sel(lat=slice(-60, 60))
    lat60 = (abs(fb.lat) <= 60).broadcast_like(fb.clr_sw.isel(time=0, drop=True))
    t = budget(fb)
    s = sum(t[k] for k in ("brightness_low", "brightness_mid", "brightness_high", "clear_sky"))
    s = (area_mean(s.where(lat60), lat60) * S_ebaf * frac).compute()
    return linear_trend(deseasonalize(s).values)


def ncei_heating_trend(t0, t1, rng):
    rows = []
    for q in ("1-3", "4-6", "7-9", "10-12"):
        a = np.loadtxt(RAW / "ncei_ohc" / f"3month_h22-w0-2000m{q}.dat", skiprows=1, usecols=(0, 1))
        rows.append(a)
    a = np.unique(np.concatenate(rows), axis=0)                        # sorted by time; exact duplicate rows dropped
    a = a[(a[:, 0] >= t0) & (a[:, 0] <= t1)]
    if len(a) < 16:
        raise ValueError(f"only {len(a)} quarters of NCEI OHC in {t0}-{t1}")
    t, y = a[:, 0] - a[:, 0].mean(), a[:, 1]
    assert np.all(np.diff(a[:, 0]) > 0.2) and np.allclose(np.diff(a[:, 0]), 0.25), "quarterly series has gaps"
    X = np.column_stack([np.ones_like(t), t, t ** 2])
    conv = lambda q: 2 * q * 1e22 / YR / A_EARTH * 10                   # W m-2 per decade
    beta = np.linalg.lstsq(X, y, rcond=None)[0]; res = y - X @ beta
    blk, n = 8, len(y); nb = int(np.ceil(n / blk)); qb = []
    for _ in range(NB):
        starts = rng.integers(0, n - blk + 1, nb)
        e = np.concatenate([res[s:s + blk] for s in starts])[:n]
        qb.append(np.linalg.lstsq(X, X @ beta + e, rcond=None)[0][2])
    qb = conv(np.array(qb))
    return {"trend": conv(beta[2]), "ci95": [float(np.percentile(qb, 2.5)), float(np.percentile(qb, 97.5))],
            "n_quarters": int(n), "window": [float(a[0, 0]), float(a[-1, 0])]}


def main():
    rng = np.random.default_rng(SEED)
    OUTD.mkdir(parents=True, exist_ok=True)
    eb = xr.open_dataset(RAW / "ceres_ebaf_ed4.2.1" / "CERES_EBAF_Edition4.2.1_200003-202605.nc")
    S_ebaf = float(area_mean(eb.solar_mon.sel(time=slice(T0, T1)).where(abs(eb.lat) <= 60)).mean())
    res = {"ebaf_mean_insolation_60S60N": S_ebaf, "checks": footprint_checks()}
    for sat in SATS:                                                    # pre-registered check, gates the run: within 10 %
        a = res["checks"][sat]["dcc_L_formula_over_median"]
        if abs(a - 1) > 0.10:
            raise SystemExit(f"{sat}: L formula gives {a:.3f} x the DCC median radiance; outside 10 %, stop (pre-registered)")
    cl, frac = fbct_climatology()
    from darkening.grids import land_fraction_1deg
    ocean_mask = (land_fraction_1deg().reindex(lat=cl.lat, lon=cl.lon, method="nearest", tolerance=0.01) < 0.5)
    lat_sza = float(np.rad2deg(np.arccos(mu0_ovp(0.5, 7)))), float(cl.sza.sel(month=7, lat=0.5).mean())
    res["checks"]["sza_formula_vs_fbct_eq_july"] = lat_sza
    obs = json.loads((OUT / "p1c" / "sw_budget.json").read_text())
    osum = observed_sum(S_ebaf)
    res["observed"] = {k: obs[k] for k in ("brightness_low", "brightness_mid", "brightness_high", "clear_sky", "total")}
    res["observed"]["sum_brightness_clear"] = {"slope": osum["slope"], "ci95": osum["ci95"], "se": osum["se"], "n_eff": osum["n_eff"]}
    # EEI: EBAF global net and NCEI heating rate
    net = area_mean(eb.toa_net_all_mon)
    windows = {"2005-07_2019-06": ("2005-07", "2019-06", 2005.5, 2019.5), "2005-07_2022-12": ("2005-07", "2022-12", 2005.5, 2023.0)}
    eei = {}
    for wk, (a0, a1, q0, q1) in windows.items():
        tr = linear_trend(deseasonalize(net.sel(time=slice(a0, a1))).values)
        eei[wk] = {"ceres_net": {"slope": tr["slope"], "ci95": tr["ci95"], "se": tr["se"], "n_eff": tr["n_eff"]}, "ncei_0_2000m": ncei_heating_trend(q0, q1, rng)}
    for sat in SATS:
        c0, cb, L_dcc = c_draws(sat)
        point = artefact_terms(cl, frac, S_ebaf, c0, L_dcc)
        clipped = artefact_terms(cl, frac, S_ebaf, c0, L_dcc, clip=True)
        ocean = artefact_terms(cl, frac, S_ebaf, c0, L_dcc, mask=ocean_mask)
        fitted_scenes = {"brightness_low_ocean": ocean["brightness_low"], "clear_sky_ocean": ocean["clear_sky"],
                         "sum": ocean["brightness_low"] + ocean["clear_sky"]}  # the scenes c was fitted on
        # the terms are linear in c: draws by scaling (exact, since delta is proportional to c)
        draws = {k: v * cb / c0 for k, v in point.items()}
        ci = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in draws.items()}
        r = {"c_pct_per_decade": 100 * c0, "c_ci95": [100 * float(np.percentile(cb, 2.5)), 100 * float(np.percentile(cb, 97.5))],
             "L_dcc": L_dcc, "predicted": point, "predicted_ci95": ci, "predicted_clipped": clipped, "predicted_ocean": ocean,
             "predicted_fitted_scenes_only": fitted_scenes, "budget": {}}
        for k in ("brightness_low", "brightness_mid", "brightness_high", "clear_sky"):
            o = obs[k]; Dd = o["slope"] - draws[k]
            half = np.sqrt(o["ci95"] ** 2 + ((ci[k][1] - ci[k][0]) / 2) ** 2)
            r["budget"][k] = {"observed": o["slope"], "observed_ci95_half": o["ci95"], "predicted": point[k],
                              "residual_D": float(o["slope"] - point[k]), "residual_ci95_half": float(half)}
        pred_sum = sum(draws[k] for k in ("brightness_low", "brightness_mid", "brightness_high", "clear_sky"))
        obs_draws = osum["slope"] + osum["se"] * rng.standard_t(osum["n_eff"] - 2, NB)   # matches linear_trend's t CI
        Sd = pred_sum / obs_draws
        S_pt = float(sum(point[k] for k in ("brightness_low", "brightness_mid", "brightness_high", "clear_sky")) / osum["slope"])
        S_ci = [float(np.percentile(Sd, 2.5)), float(np.percentile(Sd, 97.5))]
        r["S"] = {"value": S_pt, "ci95": S_ci,
                  "decision": "artefact could carry the whole term" if S_ci[0] <= 1 <= S_ci[1] else ("strained" if S_ci[0] > 1 else "partial")}
        r["energy"] = {}
        for wk, e in eei.items():
            corr = e["ceres_net"]["slope"] + e["ceres_net"]["se"] * rng.standard_t(e["ceres_net"]["n_eff"] - 2, NB) - draws["total"]
            cc = [float(np.percentile(corr, 2.5)), float(np.percentile(corr, 97.5))]
            n_ci = e["ncei_0_2000m"]["ci95"]
            r["energy"][wk] = {"ceres_net": e["ceres_net"]["slope"], "ceres_corrected": float(e["ceres_net"]["slope"] - point["total"]),
                               "ceres_corrected_ci95": cc, "ncei": e["ncei_0_2000m"]["trend"], "ncei_ci95": n_ci,
                               "decision": "excluded by this product" if (cc[1] < n_ci[0] or cc[0] > n_ci[1]) else "not excluded"}
        res[sat] = r
        print(sat, json.dumps({k: r[k] for k in ("c_pct_per_decade", "predicted", "S")}, default=float), flush=True)
        print(sat, "energy", json.dumps(r["energy"], default=float), flush=True)
    res["eei"] = eei
    res["context_published"] = {"hakuba2024_ohu_trend_range_2005_2019": [-0.03, 1.1],
                                "loeb2021_eei_trend_2005_2019": {"value": 0.50, "ci90_half": 0.47}}
    (OUTD / "stakes.json").write_text(json.dumps(res, indent=1, default=float))
    runlog.write(OUTD / "run_log", {"g1g": "outputs/g1g", "fbct": "data/extract/fbct42_ta_4a", "p1c": "outputs/p1c/sw_budget.json",
                                     "ebaf": "data/raw/ceres_ebaf_ed4.2.1", "ncei": "data/raw/ncei_ohc", "ssf": "data/extract/ssf_{aqua,terra}"},
                 {"seed": SEED, "n_boot": NB, "period": [T0, T1]})


if __name__ == "__main__":
    main()
