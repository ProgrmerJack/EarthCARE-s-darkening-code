"""G104 (docs/analysis_plan.md, pre-registered 2026-11-28T10:13:29Z; sha256 in docs/prereg_hashes.txt): is the common offset between
EBAF and the SW-free CERES estimate (G101e) made in the geostationary diurnal construction (SYN1deg)?
SYN24 = 24-hour mean of SYN1deg-MHour Ed4B obs_all_toa_lw (cell-months with all 24 hours); C = N + 0.5 K from the every-day
SSF1deg-Hour extracts (streamed construction of scripts/radiometry/g101d_ebaf_transfer.py); D_SYN = trend(SYN24 - C), O = D - P.
.venv/bin/python scripts/radiometry/g104_ebaf_offset.py -> outputs/g104/result.json (+ run_log.json)
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
from g101d_ebaf_transfer import series_stream, regions_of, W, W1, W2, BASE  # noqa: E402
from g101_lw_leak import lsm_on, wmean  # noqa: E402
from g101b_lw_leak_aqua import trend_ci  # noqa: E402
from darkening.config import OUT, ROOT, RAW  # noqa: E402
from darkening import runlog  # noqa: E402

OD = OUT / "g104"


def syn24(grid):
    fs = sorted((ROOT / "data" / "extract" / "syn1deg_mhour_lw").glob("syn1deg_mhour_lw_*.nc"))
    out, full = [], []
    for f in fs:
        d = xr.open_dataset(f).obs_all_toa_lw.sel(lat=grid.lat, lon=grid.lon)
        ok = d.notnull().all("hour"); full.append(float(ok.mean()))
        out.append(d.mean("hour").where(ok))
    s = xr.concat(out, "time")
    s = s.assign_coords(time=pd.DatetimeIndex(s.time.values).to_period("M").to_timestamp())
    return s.sel(time=slice("2003-01", "2021-12")), float(np.mean(full))


def main():
    OD.mkdir(parents=True, exist_ok=True)
    mask_fn = lambda g: regions_of(lsm_on(g), g.lat)
    SA, grid, reg = series_stream("ssf1deg_hour_aqua_lwwn", mask_fn)
    ST, _, _ = series_stream("ssf1deg_hour_terra_lwwn", mask_fn)
    eb = xr.open_dataset(RAW / "ceres_ebaf_ed4.2.1" / "CERES_EBAF_Edition4.2.1_200003-202605.nc").toa_lw_all_mon.sel(time=slice("2003-01", "2021-12"))
    eb = eb.sel(lat=grid.lat, lon=grid.lon)
    eidx = pd.DatetimeIndex(eb.time.values).to_period("M").to_timestamp()
    E = {r: pd.Series(wmean(eb, m).values, index=eidx) for r, m in reg.items()}
    sy, frac_full = syn24(grid)
    sidx = pd.DatetimeIndex(sy.time.values)
    SY = {r: pd.Series(wmean(sy, m).values, index=sidx) for r, m in reg.items()}
    reg_res = json.loads((OUT / "g101e" / "result.json").read_text())
    ver = {"v3_frac_cell_months_all_24h": frac_full, "v3_pass": frac_full >= 0.95}
    y10 = slice("2010-01", "2010-12")
    ver["v2_syn24_minus_ebaf_2010_all60"] = float(SY["all_60"].loc[y10].mean() - E["all_60"].loc[y10].mean())
    ver["v2_pass"] = abs(ver["v2_syn24_minus_ebaf_2010_all60"]) <= 5
    out = {}; dmax = 0.0
    for r in reg:
        a, t = SA[r]["df"], ST[r]["df"]
        idx = a.index.intersection(t.index).intersection(E[r].index).intersection(SY[r].index)
        N = (a.ln.reindex(idx) + t.ln.reindex(idx)) / 2; K = (a.K.reindex(idx) + t.K.reindex(idx)) / 2; C = N + W * K
        o = {}
        for wn_, win in (("W1", W1), ("W2", W2)):
            Lw = float(np.mean([trend_ci(a.R, a.index, win)["trend"], trend_ci(t.R, t.index, win)["trend"]])); P = W * Lw
            D_E = trend_ci(E[r].reindex(idx) - C, idx, win); D_S = trend_ci(SY[r].reindex(idx) - C, idx, win)
            dmax = max(dmax, abs(D_E["trend"] - reg_res["partB"][r][f"{wn_}_w0.5"]["D"]["trend"]), abs(P - reg_res["partB"][r][f"{wn_}_w0.5"]["P"]))
            o[wn_] = {"P": P, "D_EBAF": D_E, "D_SYN": D_S, "O_EBAF": D_E["trend"] - P, "O_SYN": D_S["trend"] - P,
                      "EBAF_minus_SYN24": trend_ci(E[r].reindex(idx) - SY[r].reindex(idx), idx, win)}
        out[r] = o
    ver["v1_max_abs_diff_D_P_vs_G101e"] = dmax; ver["v1_pass"] = dmax <= 1e-6
    res = {"registration": "G104", "verification": ver}
    if not (ver["v1_pass"] and ver["v2_pass"] and ver["v3_pass"]):
        res["stopped"] = "verification failed"; res["regions"] = out
        (OD / "result.json").write_text(json.dumps(res, indent=1, default=float)); print(json.dumps(ver, indent=1, default=float)); return
    w2 = {r: out[r]["W2"] for r in out}
    n_same = sum(abs(v["O_SYN"] - v["O_EBAF"]) <= 0.02 for v in w2.values())
    n_ebaf = sum(abs(v["O_SYN"]) <= 0.02 and abs(v["O_EBAF"]) > 0.02 for v in w2.values())
    dec = ("Offset made in the SYN1deg (geostationary/diurnal) construction" if n_same >= 4 else
           "Offset made in EBAF's own adjustment" if n_ebaf >= 4 else "not located")
    res.update({"regions": out, "n_regions_O_SYN_within_0p02_of_O_EBAF": n_same, "n_regions_EBAF_only": n_ebaf, "decision": dec})
    (OD / "result.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({"verification": ver, "decision": dec, "n_same": n_same, "n_ebaf": n_ebaf}, indent=1, default=float))
    for r, v in w2.items():
        print(f"{r:13s} P {v['P']:+.3f} O_EBAF {v['O_EBAF']:+.3f} O_SYN {v['O_SYN']:+.3f} EBAF-SYN24 {v['EBAF_minus_SYN24']['trend']:+.3f} "
              f"[{v['EBAF_minus_SYN24']['ci95'][0]:+.3f},{v['EBAF_minus_SYN24']['ci95'][1]:+.3f}]")
    runlog.write(OD, {"inputs": ["SYN1deg-MHour Ed4B obs_all_toa_lw (24 GMT hours)", "SSF1deg-Hour Aqua/Terra Ed4A LW+WN every day",
                                 "EBAF Ed4.2.1 toa_lw_all_mon", "ERA5 LSM"]}, {"w": W})


def posthoc_night():
    """Post-hoc (2026-11-28, external-audit response; not registered): Aqua - Terra night-time LW trend by region over W1 and W2, the
    disagreement of the two instruments in the night-time term N of the shortwave-free estimate C (descriptive)."""
    mask_fn = lambda g: regions_of(lsm_on(g), g.lat)
    SA, _, reg = series_stream("ssf1deg_hour_aqua_lwwn", mask_fn)
    ST, _, _ = series_stream("ssf1deg_hour_terra_lwwn", mask_fn)
    out = {"label": "post hoc, not registered (2026-11-28)"}
    for r in reg:
        a, t = SA[r]["df"], ST[r]["df"]; idx = a.index.intersection(t.index)
        d = a.ln.reindex(idx) - t.ln.reindex(idx)
        out[r] = {wn_: trend_ci(d, idx, win) for wn_, win in (("W1", W1), ("W2", W2))}
        print(r, {k: (round(v["trend"], 3), [round(x, 3) for x in v["ci95"]]) for k, v in out[r].items()}, flush=True)
    (OD / "posthoc_night_aqua_minus_terra.json").write_text(json.dumps(out, indent=1, default=float))


def posthoc_identity():
    """Post-hoc (2026-11-29, second external audit; not registered). (1) Algebraic identity: with C = N + wK and P = w trend(dLW - K),
    D - P = trend(E - N - w dLW) up to the month sets used; the window term cancels. Compute that directly per region on common months.
    (2) Aggregation: CERES regional means use the cells valid each day, EBAF the fixed region. Rebuild the 60S-60N two-overpass series
    from the ocean and land series with fixed cos-lat area weights, and report the effective land weight implied by night LW."""
    mask_fn = lambda g: regions_of(lsm_on(g), g.lat)
    SA, grid, reg = series_stream("ssf1deg_hour_aqua_lwwn", mask_fn)
    ST, _, _ = series_stream("ssf1deg_hour_terra_lwwn", mask_fn)
    eb = xr.open_dataset(RAW / "ceres_ebaf_ed4.2.1" / "CERES_EBAF_Edition4.2.1_200003-202605.nc").toa_lw_all_mon.sel(time=slice("2003-01", "2021-12"))
    eb = eb.sel(lat=grid.lat, lon=grid.lon); eidx = pd.DatetimeIndex(eb.time.values).to_period("M").to_timestamp()
    E = {r: pd.Series(wmean(eb, m).values, index=eidx) for r, m in reg.items()}
    g104 = json.loads((OD / "result.json").read_text())["regions"]
    out = {"label": "post hoc, not registered (2026-11-29)", "regions": {}}
    two = {}
    for r in reg:
        a, t = SA[r]["df"], ST[r]["df"]; idx = a.index.intersection(t.index).intersection(E[r].index)
        N = (a.ln.reindex(idx) + t.ln.reindex(idx)) / 2; dL = (a.dLW.reindex(idx) + t.dLW.reindex(idx)) / 2
        two[r] = N + W * dL
        o = {}
        for wn_, win in (("W1", W1), ("W2", W2)):
            o[wn_] = {"O_direct": trend_ci(E[r].reindex(idx) - two[r], idx, win), "O_EBAF_registered_construction": g104[r][wn_]["O_EBAF"]}
        out["regions"][r] = o
    w = np.cos(np.deg2rad(grid.lat.values))[:, None] * np.ones((1, grid.sizes["lon"]))
    m_o, m_l = reg["ocean_60"].values.astype(bool), reg["land_60"].values.astype(bool)
    f_l = float((w * m_l).sum() / (w * (m_o | m_l)).sum())
    idx = two["ocean_60"].index.intersection(two["land_60"].index).intersection(E["all_60"].index)
    fixed = (1 - f_l) * two["ocean_60"].reindex(idx) + f_l * two["land_60"].reindex(idx)
    Efix = (1 - f_l) * E["ocean_60"].reindex(idx) + f_l * E["land_60"].reindex(idx)
    na = lambda k: (SA["all_60"]["df"][k] + ST["all_60"]["df"][k]) / 2
    no = lambda k: (SA["ocean_60"]["df"][k] + ST["ocean_60"]["df"][k]) / 2
    nl = lambda k: (SA["land_60"]["df"][k] + ST["land_60"]["df"][k]) / 2
    f_eff = ((na("ln") - no("ln")) / (nl("ln") - no("ln"))).reindex(idx)
    out["aggregation_all_60"] = {"area_land_fraction": f_l,
                                 "W2_O_fixed_weights": trend_ci(Efix - fixed, idx, W2), "W2_O_all60_direct": out["regions"]["all_60"]["W2"]["O_direct"],
                                 "W2_E_all60_minus_E_fixed": trend_ci(E["all_60"].reindex(idx) - Efix, idx, W2),
                                 "effective_land_weight_night": {"mean": float(f_eff.mean()), "trend_per_decade": trend_ci(f_eff, idx, W2)}}
    (OD / "posthoc_identity.json").write_text(json.dumps(out, indent=1, default=float))
    for r, o in out["regions"].items():
        print(r, {k: (round(v["O_direct"]["trend"], 4), round(v["O_EBAF_registered_construction"], 4)) for k, v in o.items()}, flush=True)
    print(json.dumps(out["aggregation_all_60"], indent=1, default=float))


def posthoc_syn_overpass():
    """Post-hoc (2026-11-29, third audit; not registered). Edition- and cell-controlled split of the offset O: within SYN1deg-MHour
    Ed4B alone, trend(SYN24 - A2_syn), where A2_syn mimics the CERES two-overpass average: per cell, SYN sampled at local solar times
    10:30/22:30 (Terra) and 13:30/01:30 (Aqua) by cyclic linear interpolation between GMT-hour bin centres (h + 0.5), averaged as
    0.5*(day + night) per instrument and then over instruments. Local time = GMT + lon/15 (solar time approximated by longitude).
    If this reproduces O (about -0.068), the offset is the diurnal sampling of two overpasses; if near 0, it lies in the edition or cells."""
    from g101_lw_leak import lsm_on as _lsm
    fs = sorted((ROOT / "data" / "extract" / "syn1deg_mhour_lw").glob("syn1deg_mhour_lw_*.nc"))
    g0 = xr.open_dataset(fs[0]).obs_all_toa_lw.isel(time=0, hour=0, drop=True)
    reg = regions_of(_lsm(g0), g0.lat)
    lon = g0.lon.values
    def at_local(x, tau):                      # x: (hour, lat, lon) -> (lat, lon) at local time tau
        gmt = (tau - lon / 15.0) % 24.0         # per lon
        pos = (gmt - 0.5) % 24.0; i0 = np.floor(pos).astype(int); f = pos - i0; i1 = (i0 + 1) % 24
        cols = np.arange(len(lon))
        return x[i0, :, cols].T * (1 - f) + x[i1, :, cols].T * f
    rows = {r: {"t": [], "s24": [], "a2": []} for r in reg}
    for f_ in fs:
        d = xr.open_dataset(f_).obs_all_toa_lw.isel(time=0)
        t = pd.Timestamp(d.time.values).to_period("M").to_timestamp()
        x = d.values.astype(np.float64); full = np.isfinite(x).all(0)
        s24 = np.where(full, x.mean(0), np.nan)
        terra = 0.5 * (at_local(x, 10.5) + at_local(x, 22.5)); aqua = 0.5 * (at_local(x, 13.5) + at_local(x, 1.5))
        a2 = np.where(full, 0.5 * (terra + aqua), np.nan)
        S = xr.DataArray(s24, coords={"lat": d.lat, "lon": d.lon}, dims=("lat", "lon")); A = S.copy(data=a2)
        for r, m in reg.items():
            rows[r]["t"].append(t); rows[r]["s24"].append(float(wmean(S, m))); rows[r]["a2"].append(float(wmean(A, m)))
    g104 = json.loads((OD / "result.json").read_text())["regions"]
    out = {"label": "post hoc, not registered (2026-11-29)", "regions": {}}
    for r, v in rows.items():
        idx = pd.DatetimeIndex(v["t"]); dser = pd.Series(np.array(v["s24"]) - np.array(v["a2"]), index=idx)
        out["regions"][r] = {wn_: {"O_syn_overpass": trend_ci(dser, idx, win), "O_EBAF_registered": g104[r][wn_]["O_EBAF"]}
                             for wn_, win in (("W1", W1), ("W2", W2))}
        print(r, {k: (round(x["O_syn_overpass"]["trend"], 3), [round(y, 3) for y in x["O_syn_overpass"]["ci95"]], round(x["O_EBAF_registered"], 3))
                  for k, x in out["regions"][r].items()}, flush=True)
    (OD / "posthoc_syn_overpass.json").write_text(json.dumps(out, indent=1, default=float))


def posthoc_mask_dayb():
    """Post-hoc (2026-11-29, third audit; not registered). One streaming pass per instrument: (1) EBAF averaged over exactly the CERES
    cells valid each day (daily mask and cos-lat weights, monthly mean of daily means), giving O with matched cells; (2) the day-time
    LW-on-WN slope b_day over BASE (same estimator as the night slope) per region and L with b_day, including Terra over land."""
    mask_fn = lambda g: regions_of(lsm_on(g), g.lat)
    eb = xr.open_dataset(RAW / "ceres_ebaf_ed4.2.1" / "CERES_EBAF_Edition4.2.1_200003-202605.nc").toa_lw_all_mon.sel(time=slice("2003-01", "2021-12"))
    ebm = {pd.Timestamp(t).to_period("M").to_timestamp(): i for i, t in enumerate(eb.time.values)}
    res = {}
    for inst in ("aqua", "terra"):
        root = ROOT / "data" / "extract" / f"ssf1deg_hour_{inst}_lwwn"
        years = sorted(p.name for p in root.iterdir() if p.is_dir())
        keep = ["lw_day", "lw_night", "wnr_day", "wnr_night"]; R = None
        for y in years:
            c = xr.open_mfdataset(sorted((root / y).glob("*.nc")), combine="by_coords", data_vars="minimal")[keep].load()
            if R is None:
                grid = c.lw_day.isel(time=0, drop=True); regions = mask_fn(grid)
                E = eb.sel(lat=grid.lat, lon=grid.lon).values.astype(np.float64)
                w = np.cos(np.deg2rad(grid.lat.values))[:, None] * np.ones((1, grid.sizes["lon"]))
                R = {r: m.values.astype(bool) for r, m in regions.items()}
                acc = {r: {"t": [], "e": [], "ld": [], "ln": [], "wd": [], "wn": []} for r in R}; sums = {r: np.zeros(6) for r in R}; sumsn = {r: np.zeros(6) for r in R}
            A = {k: c[k].values.astype(np.float64) for k in keep}; t = c.time.values
            common = np.isfinite(A["lw_day"]) & np.isfinite(A["lw_night"]) & np.isfinite(A["wnr_day"]) & np.isfinite(A["wnr_night"])
            months = pd.DatetimeIndex(t).to_period("M").to_timestamp()
            Ed = np.stack([E[ebm[m]] for m in months])
            inb = (t >= np.datetime64(BASE[0])) & (t <= np.datetime64(BASE[1] + "T23:59:59"))
            for r, m in R.items():
                mm = common & m[None] & np.isfinite(Ed); W_ = np.where(mm, w[None], 0.0); den = W_.sum((1, 2))
                acc[r]["t"].append(t)
                with np.errstate(invalid="ignore", divide="ignore"):
                    acc[r]["e"].append(np.where(den > 0, np.nansum(np.where(mm, Ed, 0.0) * W_, (1, 2)) / den, np.nan))
                    for k, f in (("ld", "lw_day"), ("ln", "lw_night"), ("wd", "wnr_day"), ("wn", "wnr_night")):
                        acc[r][k].append(np.where(den > 0, np.nansum(np.where(mm, A[f], 0.0) * W_, (1, 2)) / den, np.nan))
                if inb.any():
                    x = A["wnr_day"][inb][mm[inb]]; yv = A["lw_day"][inb][mm[inb]]
                    sums[r] += [x.size, x.sum(), yv.sum(), (x * x).sum(), (x * yv).sum(), (yv * yv).sum()]
                    x = A["wnr_night"][inb][mm[inb]]; yv = A["lw_night"][inb][mm[inb]]
                    sumsn[r] += [x.size, x.sum(), yv.sum(), (x * x).sum(), (x * yv).sum(), (yv * yv).sum()]
            del c, A
        out = {}
        for r in acc:
            n, sx, sy, sxx, sxy, syy = sums[r]; bd = (n * sxy - sx * sy) / (n * sxx - sx * sx)
            tt = np.concatenate(acc[r]["t"]); mo = pd.DatetimeIndex(tt).to_period("M").to_timestamp()
            df = pd.DataFrame({k: pd.Series(np.concatenate(acc[r][k]), index=mo).groupby(level=0).mean() for k in ("e", "ld", "ln", "wd", "wn")})
            n, sx, sy, sxx, sxy, syy = sumsn[r]; bn = (n * sxy - sx * sy) / (n * sxx - sx * sx)
            out[r] = {"df": df, "b_day": float(bd), "b_night": float(bn)}
        res[inst] = out
        print(inst, "done", flush=True)
    g104 = json.loads((OD / "result.json").read_text())["regions"]
    ebaf_res = json.loads((OUT / "g101e" / "result.json").read_text())
    out = {"label": "post hoc, not registered (2026-11-29)", "regions": {}}
    for r in res["aqua"]:
        a, t = res["aqua"][r]["df"], res["terra"][r]["df"]; idx = a.index.intersection(t.index)
        Em = (a.e.reindex(idx) + t.e.reindex(idx)) / 2
        N = (a.ln.reindex(idx) + t.ln.reindex(idx)) / 2; dL = ((a.ld - a.ln).reindex(idx) + (t.ld - t.ln).reindex(idx)) / 2
        o = {"b_day": {i: res[i][r]["b_day"] for i in res}, "b_night": {i: res[i][r]["b_night"] for i in res}}
        K = (res["aqua"][r]["b_night"] * (a.wd - a.wn).reindex(idx) + res["terra"][r]["b_night"] * (t.wd - t.wn).reindex(idx)) / 2
        o["series"] = {"months": [m.strftime("%Y-%m") for m in idx], "E_matched": Em.tolist(), "N": N.tolist(), "dLW": dL.tolist(), "K": K.tolist()}
        for wn_, win in (("W1", W1), ("W2", W2)):
            o[wn_] = {"O_matched_cells": trend_ci(Em - N - W * dL, idx, win), "O_EBAF_registered": g104[r][wn_]["O_EBAF"],
                      "D_matched_cells": trend_ci(Em - N - W * K, idx, win), "D_registered": g104[r][wn_]["D_EBAF"]["trend"], "P_registered": g104[r][wn_]["P"]}
            for inst, df in (("aqua", a), ("terra", t)):
                o[wn_][f"L_dayb_{inst}"] = trend_ci((df.ld - df.ln) - res[inst][r]["b_day"] * (df.wd - df.wn), df.index, win)
                o[wn_][f"L_nightb_registered_{inst}"] = ebaf_res["partA"][r].get(f"{inst}_{'2003_2014' if wn_ == 'W1' else '2003_2019'}", {}).get("trend")
        out["regions"][r] = o
        w2 = o["W2"]; print(r, "D matched", round(w2["D_matched_cells"]["trend"], 4), [round(x, 3) for x in w2["D_matched_cells"]["ci95"]], "D reg", round(w2["D_registered"], 4), "P", round(w2["P_registered"], 4), "| O matched", round(w2["O_matched_cells"]["trend"], 4), "registered", round(w2["O_EBAF_registered"], 4),
                            "| b_day", {i: round(v, 3) for i, v in o["b_day"].items()},
                            "| L dayb A/T", round(w2["L_dayb_aqua"]["trend"], 3), round(w2["L_dayb_terra"]["trend"], 3),
                            "nightb A/T", w2["L_nightb_registered_aqua"], w2["L_nightb_registered_terra"], flush=True)
    (OD / "posthoc_mask_dayb.json").write_text(json.dumps(out, indent=1, default=float))


def block_ci(y, idx, win, L=24, B=2000, seed=104):
    """24-month moving-block bootstrap of trend residuals (as G96 temporal), on the window; returns [lo, hi] per decade."""
    s = pd.Series(np.asarray(y, float), index=idx).loc[win[0]:win[1]].dropna()
    t = (np.arange(len(s)) / 120.0); yy = s.values - s.groupby(s.index.month).transform("mean").values
    b = np.polyfit(t, yy, 1); fit = np.polyval(b, t); r = yy - fit; n = len(r); nb = int(np.ceil(n / L))
    rng = np.random.default_rng(seed); out = np.empty(B)
    for i in range(B):
        st_ = rng.integers(0, n - L + 1, nb); out[i] = np.polyfit(t, fit + np.concatenate([r[a:a + L] for a in st_])[:n], 1)[0]
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def posthoc_fixed_cells():
    """Post-hoc (2026-11-29, fourth audit; not registered). Composition-free version of the transfer comparison: per instrument,
    cell-month means of day/night LW and WN over the days where all four are present (>= 3 such days), then regional means over a
    FIXED set of cells (cells with a valid cell-month for both instruments in every month of 2003-2019) with constant cos-lat weights;
    EBAF over the same fixed cells. K uses the registered per-region night slopes. Reports L (per instrument), P, D, O for W1, W2 and
    2006-2019, with AR(1) and 24-month block-bootstrap intervals; also block intervals for the matched-cell series of
    posthoc_mask_dayb.json."""
    mask_fn = lambda g: regions_of(lsm_on(g), g.lat)
    reg101 = json.loads((OUT / "g101e" / "result.json").read_text())["partA"]
    eb = xr.open_dataset(RAW / "ceres_ebaf_ed4.2.1" / "CERES_EBAF_Edition4.2.1_200003-202605.nc").toa_lw_all_mon.sel(time=slice("2003-01", "2019-12"))
    months = pd.date_range("2003-01", "2019-12", freq="MS"); mi = {m: i for i, m in enumerate(months)}
    cm = {}
    for inst in ("aqua", "terra"):
        root = ROOT / "data" / "extract" / f"ssf1deg_hour_{inst}_lwwn"
        years = [y for y in sorted(p.name for p in root.iterdir() if p.is_dir()) if int(y) <= 2019]
        keep = ["lw_day", "lw_night", "wnr_day", "wnr_night"]; S = None
        for y in years:
            c = xr.open_mfdataset(sorted((root / y).glob("*.nc")), combine="by_coords", data_vars="minimal")[keep].load()
            if S is None:
                grid = c.lw_day.isel(time=0, drop=True); nl, no = grid.shape
                S = {k: np.zeros((len(months), nl, no)) for k in keep}; Cn = np.zeros((len(months), nl, no))
            A = {k: c[k].values.astype(np.float64) for k in keep}
            com = np.isfinite(A["lw_day"]) & np.isfinite(A["lw_night"]) & np.isfinite(A["wnr_day"]) & np.isfinite(A["wnr_night"])
            mo = pd.DatetimeIndex(c.time.values).to_period("M").to_timestamp()
            for m in np.unique(mo):
                sel = mo == m; i = mi[pd.Timestamp(m)]; cc = com[sel]
                Cn[i] += cc.sum(0)
                for k in keep:
                    S[k][i] += np.where(cc, A[k][sel], 0.0).sum(0)
            del c, A
        with np.errstate(invalid="ignore", divide="ignore"):
            cm[inst] = {k: np.where(Cn >= 3, S[k] / Cn, np.nan) for k in keep}
        print(inst, "streamed", flush=True)
    regions = mask_fn(grid); E = eb.sel(lat=grid.lat, lon=grid.lon).values.astype(np.float64)
    valid = np.isfinite(cm["aqua"]["lw_day"]).all(0) & np.isfinite(cm["terra"]["lw_day"]).all(0) & np.isfinite(E).all(0)
    w = np.cos(np.deg2rad(grid.lat.values))[:, None] * np.ones((1, grid.shape[1]))
    out = {"label": "post hoc, not registered (2026-11-29)", "fixed_cells_fraction_by_region": {}, "regions": {}}
    for r, m in regions.items():
        mk = m.values.astype(bool) & valid; ww = np.where(mk, w, 0.0); den = ww.sum()
        out["fixed_cells_fraction_by_region"][r] = float(mk.sum() / m.values.sum())
        rm = lambda x: pd.Series(np.nansum(np.where(mk[None], x, 0.0) * ww[None], (1, 2)) / den, index=months)
        Ef = rm(E); ser = {}
        for inst in ("aqua", "terra"):
            b = reg101[r][f"b_{inst}"]; d = cm[inst]
            ser[inst] = {"N": rm(d["lw_night"]), "dL": rm(d["lw_day"] - d["lw_night"]), "K": rm(b * (d["wnr_day"] - d["wnr_night"]))}
        N = (ser["aqua"]["N"] + ser["terra"]["N"]) / 2; dL = (ser["aqua"]["dL"] + ser["terra"]["dL"]) / 2; K = (ser["aqua"]["K"] + ser["terra"]["K"]) / 2
        o = {}
        for wn_, win in (("W1", W1), ("W2", W2), ("W2006", ("2006-01", "2019-12"))):
            La = trend_ci(ser["aqua"]["dL"] - ser["aqua"]["K"], months, win); Lt = trend_ci(ser["terra"]["dL"] - ser["terra"]["K"], months, win)
            Dd = Ef - N - W * K
            o[wn_] = {"L_aqua": La, "L_terra": Lt, "P": W * (La["trend"] + Lt["trend"]) / 2,
                      "D": trend_ci(Dd, months, win), "D_block_ci95": block_ci(Dd, months, win),
                      "O": trend_ci(Ef - N - W * dL, months, win)}
        out["regions"][r] = o
        x = o["W2"]; print(r, "fixed-cell frac", round(out["fixed_cells_fraction_by_region"][r], 3), "| W2 D", round(x["D"]["trend"], 3),
                          [round(v, 3) for v in x["D"]["ci95"]], "block", [round(v, 3) for v in x["D_block_ci95"]], "P", round(x["P"], 3),
                          "O", round(x["O"]["trend"], 3), "| L A/T", round(x["L_aqua"]["trend"], 3), round(x["L_terra"]["trend"], 3),
                          "| 2006-19 D", round(o["W2006"]["D"]["trend"], 3), "P", round(o["W2006"]["P"], 3), flush=True)
    M = json.loads((OD / "posthoc_mask_dayb.json").read_text())["regions"]; out["matched_cell_block_ci95"] = {}
    for r, v in M.items():
        sr = v["series"]; idx = pd.DatetimeIndex(pd.to_datetime([m + "-01" for m in sr["months"]]))
        Dm = np.array(sr["E_matched"]) - np.array(sr["N"]) - W * np.array(sr["K"])
        out["matched_cell_block_ci95"][r] = {wn_: block_ci(Dm, idx, win) for wn_, win in (("W1", W1), ("W2", W2))}
        print(r, "matched-cell D block CI", out["matched_cell_block_ci95"][r], flush=True)
    (OD / "posthoc_fixed_cells.json").write_text(json.dumps(out, indent=1, default=float))


def _cell_months(inst, months):
    """Cell-month means of the four fields over days where all four are present (>= 3 days); NaN otherwise."""
    root = ROOT / "data" / "extract" / f"ssf1deg_hour_{inst}_lwwn"; keep = ["lw_day", "lw_night", "wnr_day", "wnr_night"]
    mi = {m: i for i, m in enumerate(months)}; S = None
    for y in sorted(p.name for p in root.iterdir() if p.is_dir()):
        if pd.Timestamp(f"{y}-01-01") > months[-1]:
            continue
        c = xr.open_mfdataset(sorted((root / y).glob("*.nc")), combine="by_coords", data_vars="minimal")[keep].load()
        if S is None:
            grid = c.lw_day.isel(time=0, drop=True); S = {k: np.zeros((len(months),) + grid.shape) for k in keep}; Cn = np.zeros((len(months),) + grid.shape)
        A = {k: c[k].values.astype(np.float64) for k in keep}
        com = np.isfinite(A["lw_day"]) & np.isfinite(A["lw_night"]) & np.isfinite(A["wnr_day"]) & np.isfinite(A["wnr_night"])
        mo = pd.DatetimeIndex(c.time.values).to_period("M").to_timestamp()
        for m in np.unique(mo):
            if pd.Timestamp(m) not in mi:
                continue
            sel = mo == m; i = mi[pd.Timestamp(m)]; cc = com[sel]; Cn[i] += cc.sum(0)
            for k in keep:
                S[k][i] += np.where(cc, A[k][sel], 0.0).sum(0)
        del c, A
    with np.errstate(invalid="ignore", divide="ignore"):
        return {k: np.where(Cn >= 3, S[k] / Cn, np.nan) for k in keep}, grid


def posthoc_wn_check():
    """Post-hoc (2026-11-29, fifth audit; not registered). On fixed cells (cell-month means):
    (1) window-channel stability: trend of LW_night - b WN_night per instrument and region (no shortwave at night; a relative gain drift
        of the window channel against the total channel shows here with leverage WN_night/dWN over the daytime artefact), with the
        implied bound on the daytime artefact L;
    (2) land split into tropical (|lat| < 30) and extratropical land; L per instrument and window;
    (3) Aqua alone on fixed cells to 2021 (L, and D_A = EBAF - N_A - 0.5 K_A);
    (4) step at 2005-04 (Aqua crosstrack change) in Aqua L and in D: OLS step with trend, white-noise t (autocorrelation ignored);
    (5) annual means of D (60S-60N). Its 2001-2023 projection here anchors on single-year means and is superseded by posthoc_projection()."""
    from g95_sounder_bias import fit_step
    reg101 = json.loads((OUT / "g101e" / "result.json").read_text())["partA"]
    mA = pd.date_range("2003-01", "2021-12", freq="MS"); mT = pd.date_range("2003-01", "2019-12", freq="MS")
    A, grid = _cell_months("aqua", mA); T, _ = _cell_months("terra", mT); print("streamed", flush=True)
    eb = xr.open_dataset(RAW / "ceres_ebaf_ed4.2.1" / "CERES_EBAF_Edition4.2.1_200003-202605.nc").toa_lw_all_mon.sel(time=slice("2003-01", "2021-12"))
    E = eb.sel(lat=grid.lat, lon=grid.lon).values.astype(np.float64)
    lsm = lsm_on(grid); lat = grid.lat
    regions = {**regions_of(lsm, lat), "land_trop": (lsm >= 0.5) & (abs(lat) < 30), "land_extrop": (lsm >= 0.5) & (abs(lat) >= 30)}
    bkey = {"land_trop": "land_60", "land_extrop": "land_60"}
    w = np.cos(np.deg2rad(grid.lat.values))[:, None] * np.ones((1, grid.shape[1]))
    validA = np.isfinite(A["lw_day"]).all(0); validT = np.isfinite(T["lw_day"]).all(0) & validA
    def rm(x, mk, idx):
        ww = np.where(mk, w, 0.0); return pd.Series(np.nansum(np.where(mk[None], x, 0.0) * ww[None], (1, 2)) / ww.sum(), index=idx)
    wins = {"W1": W1, "2015-2019": ("2015-01", "2019-12"), "W2": W2}
    out = {"label": "post hoc, not registered (2026-11-29)", "regions": {}, "fixed_fraction": {}}
    series_all = None
    for r, m in regions.items():
        mk = m.values.astype(bool) & validT; mkA = m.values.astype(bool) & validA
        out["fixed_fraction"][r] = [float(mk.sum() / m.values.sum()), float(mkA.sum() / m.values.sum())]
        br = reg101[bkey.get(r, r)]; o = {}
        for inst, X, idx, mask in (("aqua", A, mA, mkA), ("terra", T, mT, mk)):
            b = br[f"b_{inst}"]
            nres = rm(X["lw_night"] - b * X["wnr_night"], mask, idx); R = rm((X["lw_day"] - X["lw_night"]) - b * (X["wnr_day"] - X["wnr_night"]), mask, idx)
            wnn = float(rm(X["wnr_night"], mask, idx).mean()); dwn = float(rm(X["wnr_day"] - X["wnr_night"], mask, idx).mean())
            o[inst] = {"b": b, "mean_WN_night": wnn, "mean_dWN": dwn, "leverage_dWN_over_WNnight": dwn / wnn, "windows": {}}
            for wn_, win in {**wins, **({"2003-2021": ("2003-01", "2021-12")} if inst == "aqua" else {})}.items():
                ntr = trend_ci(nres, idx, win); ltr = trend_ci(R, idx, win)
                o[inst]["windows"][wn_] = {"night_residual": ntr, "L": ltr,
                                           "implied_bound_on_L_from_WN_drift": [x * dwn / wnn for x in ntr["ci95"]]}
            if inst == "aqua":
                k05 = list(idx.strftime("%Y-%m")).index("2005-04"); Rv = R.values - R.groupby(R.index.month).transform("mean").values
                o["aqua"]["step_2005_04_in_R"] = dict(zip(("step", "t"), fit_step(Rv, k05)))
        # Aqua alone to 2021: D_A
        NA = rm(A["lw_night"], mkA, mA); KA = rm(br["b_aqua"] * (A["wnr_day"] - A["wnr_night"]), mkA, mA); EA = rm(E, mkA, mA)
        DA = EA - NA - W * KA
        o["aqua_alone_D"] = {wn_: trend_ci(DA, mA, win) for wn_, win in (("W2", W2), ("2003-2021", ("2003-01", "2021-12")))}
        if r == "all_60":
            N = (rm(A["lw_night"], mk, mA).reindex(mT) + rm(T["lw_night"], mk, mT)) / 2
            K = (rm(br["b_aqua"] * (A["wnr_day"] - A["wnr_night"]), mk, mA).reindex(mT) + rm(br["b_terra"] * (T["wnr_day"] - T["wnr_night"]), mk, mT)) / 2
            D = rm(E[:len(mT)], mk, mT) - N - W * K
            Dd = D - D.groupby(D.index.month).transform("mean")
            out["annual_D_all60"] = {str(y): float(v) for y, v in Dd.groupby(Dd.index.year).mean().items()}
            k05 = list(mT.strftime("%Y-%m")).index("2005-04"); out["step_2005_04_in_D_all60"] = dict(zip(("step", "t"), fit_step(Dd.values, k05)))
            # projection to 2001-2023: monthly anomaly series extended by end members; OLS slope per decade
            yrs = pd.date_range("2001-01", "2023-12", freq="MS"); t = np.arange(len(yrs)) / 120.0
            base = pd.Series(np.nan, index=yrs); base.loc[Dd.index] = Dd.values
            first, last = Dd.loc["2003-01":"2003-12"].mean(), Dd.loc["2019-01":"2019-12"].mean()
            slope19 = np.polyfit(np.arange(len(Dd)) / 120.0, Dd.values, 1)[0]
            ends = {}
            for pre in ("flat_at_2003", "continue_trend"):
                for post in ("plateau_at_2019", "continue_trend_to_2022-03", "continue_trend_to_2023"):
                    x = base.copy()
                    pre_idx = x.index < "2003-01"; post_idx = x.index > "2019-12"
                    x[pre_idx] = first if pre == "flat_at_2003" else first + slope19 * (np.arange(pre_idx.sum()) - pre_idx.sum()) / 120.0
                    if post == "plateau_at_2019":
                        x[post_idx] = last
                    else:
                        stop = "2022-03" if post.endswith("2022-03") else "2023-12"
                        tt = (np.arange(post_idx.sum()) + 1) / 120.0; vals = last + slope19 * tt
                        if stop == "2022-03":
                            cut = (x.index[post_idx] > "2022-03"); vals = np.where(cut, last + slope19 * ((x.index[post_idx] <= "2022-03").sum()) / 120.0, vals)
                        x[post_idx] = vals
                    ends[f"{pre}|{post}"] = float(np.polyfit(t, x.values, 1)[0])
            out["projection_2001_2023_60S60N"] = {"slope_2003_2019": float(slope19), "end_members": ends,
                                                   "global_factor_if_poles_unbiased": 0.866}
            series_all = {"months": list(mT.strftime("%Y-%m")), "D_anom": Dd.tolist()}
        out["regions"][r] = o
        x = o["terra"]["windows"]; y_ = o["aqua"]["windows"]
        print(r, "fixed", [round(v, 3) for v in out["fixed_fraction"][r]], "| night resid A W2", round(y_["W2"]["night_residual"]["trend"], 3), [round(v, 3) for v in y_["W2"]["night_residual"]["ci95"]],
              "T W2", round(x["W2"]["night_residual"]["trend"], 3), [round(v, 3) for v in x["W2"]["night_residual"]["ci95"]],
              "| 15-19 A/T", round(y_["2015-2019"]["night_residual"]["trend"], 3), round(x["2015-2019"]["night_residual"]["trend"], 3),
              "| lev A", round(o["aqua"]["leverage_dWN_over_WNnight"], 4), "| L W2 A/T", round(y_["W2"]["L"]["trend"], 3), round(x["W2"]["L"]["trend"], 3),
              "| L 15-19 A/T", round(y_["2015-2019"]["L"]["trend"], 3), round(x["2015-2019"]["L"]["trend"], 3),
              "| bound L(A,W2)", [round(v, 3) for v in y_["W2"]["implied_bound_on_L_from_WN_drift"]], flush=True)
    out["series_all60"] = series_all
    print(json.dumps({k: out[k] for k in ("annual_D_all60", "step_2005_04_in_D_all60", "projection_2001_2023_60S60N")}, indent=1, default=float))
    print("aqua-alone D all_60", {k: round(v["trend"], 3) for k, v in out["regions"]["all_60"]["aqua_alone_D"].items()},
          "| Aqua step 2005-04 in R (all_60)", out["regions"]["all_60"]["aqua"]["step_2005_04_in_R"])
    (OD / "posthoc_wn_check.json").write_text(json.dumps(out, indent=1, default=float))


def posthoc_projection():
    """Post-hoc (2026-11-29, fifth review fix): projection of the fixed-cell 60S-60N D series (posthoc_wn_check.json, deseasonalised
    monthly) onto 2001-2023, with the extensions anchored on the fitted 2003-2019 line (not on single-year means). End members: before
    2003 the fitted line held flat at its Jan 2003 value or continued backwards; after 2019 held flat at its Dec 2019 value, continued to
    2022-03 (the merged record's NOAA-20 transition) then flat, or continued to 2023. Check: continuing at both ends reproduces the
    2003-2019 slope exactly. Global factor 0.866 if the polar caps carry no bias. Point projections (no intervals)."""
    sr = json.loads((OD / "posthoc_wn_check.json").read_text())["series_all60"]
    y = np.array(sr["D_anom"]); n = len(y); t = np.arange(n) / 120.0
    b1, b0 = np.polyfit(t, y, 1); fit = b0 + b1 * t
    yrs = pd.date_range("2001-01", "2023-12", freq="MS"); i0 = list(yrs.strftime("%Y-%m")).index(sr["months"][0])
    T = (np.arange(len(yrs)) - i0) / 120.0                     # decades from Jan 2003
    ends = {}
    for pre in ("flat", "continue"):
        for post in ("flat", "continue_to_2022-03", "continue_to_2023"):
            x = np.empty(len(yrs)); x[i0:i0 + n] = y
            pre_t = T[:i0]; x[:i0] = b0 if pre == "flat" else b0 + b1 * pre_t
            post_t = T[i0 + n:]; tend = (n - 1) / 120.0
            if post == "flat":
                x[i0 + n:] = b0 + b1 * tend
            elif post == "continue_to_2023":
                x[i0 + n:] = b0 + b1 * post_t
            else:
                tcap = (list(yrs.strftime("%Y-%m")).index("2022-03") - i0) / 120.0
                x[i0 + n:] = b0 + b1 * np.minimum(post_t, tcap)
            ends[f"{pre}_before_2003|{post}_after_2019"] = float(np.polyfit(T, x, 1)[0])
    chk = ends["continue_before_2003|continue_to_2023_after_2019"]
    out = {"label": "post hoc, not registered (2026-11-29)", "slope_2003_2019": float(b1), "end_members_60S60N": ends,
           "check_continue_both_reproduces_slope": abs(chk - b1) < 1e-9, "range_60S60N": [min(ends.values()), max(ends.values())],
           "range_global_poles_unbiased": [0.866 * min(ends.values()), 0.866 * max(ends.values())],
           "range_flat_before_2003_60S60N": [min(v for k, v in ends.items() if k.startswith("flat")), max(v for k, v in ends.items() if k.startswith("flat"))]}
    (OD / "posthoc_projection.json").write_text(json.dumps(out, indent=1, default=float)); print(json.dumps(out, indent=1, default=float))


def posthoc_projection_ci():
    """Post-hoc (2026-12-01; plan entry "G104 post hoc: intervals for the 2001-2023 projection"): 24-month moving-block bootstrap
    intervals for every end member of posthoc_projection(), drawn exactly as block_ci() (B 2000, seed 104), each draw extended as the
    projection extends the observed series. Check: the continue-both member reproduces block_ci of the 2003-2019 series."""
    sr = json.loads((OD / "posthoc_wn_check.json").read_text())["series_all60"]
    y = np.array(sr["D_anom"]); n = len(y); t = np.arange(n) / 120.0
    yrs = pd.date_range("2001-01", "2023-12", freq="MS"); ym = list(yrs.strftime("%Y-%m")); i0 = ym.index(sr["months"][0])
    T = (np.arange(len(yrs)) - i0) / 120.0; tcap = (ym.index("2022-03") - i0) / 120.0; tend = (n - 1) / 120.0

    def project(yy, pre, post):
        b1, b0 = np.polyfit(t, yy, 1); x = np.empty(len(yrs)); x[i0:i0 + n] = yy
        x[:i0] = b0 if pre == "flat" else b0 + b1 * T[:i0]
        pt = T[i0 + n:]
        x[i0 + n:] = (b0 + b1 * tend if post == "flat" else b0 + b1 * pt if post == "continue_to_2023" else b0 + b1 * np.minimum(pt, tcap))
        return float(np.polyfit(T, x, 1)[0])
    members = [(pre, post) for pre in ("flat", "continue") for post in ("flat", "continue_to_2022-03", "continue_to_2023")]
    # draws exactly as block_ci (same deseasonalising is not needed: D_anom is already deseasonalised; block_ci's month-mean removal
    # on it changes nothing beyond rounding, checked below)
    b = np.polyfit(t, y, 1); fit = np.polyval(b, t); r = y - fit; L, B = 24, 2000; nb = int(np.ceil(n / L))
    rng = np.random.default_rng(104); draws = {m: np.empty(B) for m in members}
    for i in range(B):
        st_ = rng.integers(0, n - L + 1, nb); yb = fit + np.concatenate([r[a:a + L] for a in st_])[:n]
        for m in members:
            draws[m][i] = project(yb, *m)
    months = pd.to_datetime(sr["months"]); ref = block_ci(y, months, (sr["months"][0], sr["months"][-1]))
    out = {"label": "post hoc, not registered (2026-12-01)", "B": B, "block_months": L, "seed": 104, "members": {}}
    for (pre, post), d in draws.items():
        pt_ = project(y, pre, post); lo, hi = np.percentile(d, [2.5, 97.5])
        out["members"][f"{pre}_before_2003|{post}_after_2019"] = {
            "point_60S60N": pt_, "ci95_60S60N": [float(lo), float(hi)], "share_above_0p040_60S60N": float(np.mean(d > 0.040)),
            "point_global": 0.866 * pt_, "ci95_global": [0.866 * float(lo), 0.866 * float(hi)],
            "share_above_0p040_global": float(np.mean(0.866 * d > 0.040))}
    cb = out["members"]["continue_before_2003|continue_to_2023_after_2019"]["ci95_60S60N"]
    out["check_block_ci_reproduced"] = {"block_ci": ref, "continue_both": cb, "pass": bool(np.allclose(ref, cb, atol=2e-3))}
    lo_all = min(v["ci95_60S60N"][0] for v in out["members"].values()); hi_all = max(v["ci95_60S60N"][1] for v in out["members"].values())
    out["envelope_60S60N"] = [lo_all, hi_all]; out["envelope_global"] = [0.866 * lo_all, 0.866 * hi_all]
    (OD / "posthoc_projection_ci.json").write_text(json.dumps(out, indent=1, default=float)); print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    posthoc_night() if "--posthoc-night" in sys.argv else posthoc_identity() if "--posthoc-identity" in sys.argv else posthoc_syn_overpass() if "--posthoc-syn-overpass" in sys.argv else posthoc_mask_dayb() if "--posthoc-mask-dayb" in sys.argv else posthoc_fixed_cells() if "--posthoc-fixed-cells" in sys.argv else posthoc_wn_check() if "--posthoc-wn-check" in sys.argv else posthoc_projection() if "--posthoc-projection" in sys.argv else posthoc_projection_ci() if "--posthoc-projection-ci" in sys.argv else main()
