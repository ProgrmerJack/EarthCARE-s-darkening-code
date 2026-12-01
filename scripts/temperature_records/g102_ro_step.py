"""G102 (docs/analysis_plan.md, pre-registered 2026-11-28T10:12:40Z; sha256 in docs/prereg_hashes.txt): is the late-2017
free-tropospheric step in the reanalyses, judged against GNSS radio occultation (UCAR CDAAC gridded CDR, release 2026-08), and does
occultation density drop at the step?
RO dry temperature at 9.2 / 11.8 / 16.2 km paired with 300 / 200 / 100 hPa; RO boxes 10 deg lon x 5 deg lat (lon values = west edges;
sensitivity: centres); reanalyses (G99 loaders) averaged over each box with cos-lat weights. Fixed box mask (valid, count >= 10, in
>= 80 % of months). Step at 2017-11 with G95 fit_step and AR(1) surrogates as G99.
.venv/bin/python scripts/temperature_records/g102_ro_step.py -> outputs/g102/result.json (+ run_log.json)
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g99_step_fingerprint as g99  # noqa: E402
from g95_sounder_bias import fit_step  # noqa: E402
from darkening.config import OUT, ROOT, RAW  # noqa: E402
from darkening import runlog  # noqa: E402

OD = OUT / "g102"; SEED = 102
PAIRS = {300: 9.2, 200: 11.8, 100: 16.2}
MINCOUNT, MINFRAC = 10, 0.80
MONTHS = g99.MONTHS; K17 = g99.K17
BANDS = g99.BANDS


def ro_load():
    d = xr.open_dataset(ROOT / "data" / "raw" / "ucar_ro_cdr" / "unpacked" / "GNSS_atmPrf_data_10x5_200m_20260807_Temp.nc", decode_times=False)
    ym = [f"{int(v) // 100:04d}-{int(v) % 100:02d}" for v in d.yearmonth.values]
    tsel = [ym.index(m) for m in MONTHS.strftime("%Y-%m")]
    lat = d.lat.values; lsel = np.where(np.abs(lat) < 60)[0]
    out = {}
    for L, z in PAIRS.items():
        a = int(np.argmin(np.abs(d.alt.values - z)))
        T = d.Temp.isel(time=tsel, alt=a, lat=lsel).values.astype(float)          # (t, lat, lon), deg C
        C = d.counts.isel(variables=0, time=tsel, alt=a, lat=lsel).values.astype(float)
        T[~np.isfinite(T)] = np.nan
        out[L] = (T, C)
    return out, lat[lsel], d.lon.values


def box_index(grid_lat, grid_lon, ro_lat, ro_lon, centres=False):
    """Map each reanalysis cell to an RO box: lat bins of 5 deg around ro_lat centres; lon boxes [w, w+10) (or centred)."""
    lat_edges = np.concatenate([ro_lat - 2.5, [ro_lat[-1] + 2.5]])
    li = np.clip(np.searchsorted(lat_edges, grid_lat, side="right") - 1, 0, len(ro_lat) - 1)
    lon180 = ((np.asarray(grid_lon) + 180.0) % 360.0) - 180.0
    off = 185.0 if centres else 180.0
    lo = np.floor(((lon180 + off) % 360.0) / 10.0).astype(int) % len(ro_lon)
    return li, lo


def box_mean(field, li, lo, nlat, nlon):
    """Cos-lat weighted box means of a (time, lat, lon) array."""
    w = np.cos(np.deg2rad(field.lat.values))[:, None] * np.ones((1, field.sizes["lon"]))
    x = field.transpose("time", "lat", "lon").values.astype(float)
    ok = np.isfinite(x); xw = np.where(ok, x, 0.0) * w[None]; ww = ok * w[None]
    key = (li[:, None] * nlon + lo[None, :]).ravel()
    S = np.zeros((x.shape[0], nlat * nlon)); W = np.zeros_like(S)
    for t in range(x.shape[0]):
        S[t] = np.bincount(key, weights=xw[t].ravel(), minlength=nlat * nlon)
        W[t] = np.bincount(key, weights=ww[t].ravel(), minlength=nlat * nlon)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (S / W).reshape(x.shape[0], nlat, nlon)


def deseason_valid(a, valid):
    """Deseasonalise each box series over its valid months (calendar-month means of valid months)."""
    a = np.where(valid, a, np.nan); mo = np.array(MONTHS.month)
    out = np.full_like(a, np.nan)
    for m in range(1, 13):
        s = mo == m
        out[s] = a[s] - np.nanmean(a[s], axis=0)
    return out


def network(D, mask, wlat):
    """cos-lat weighted mean over masked boxes valid in each month."""
    W = np.where(mask[None] & np.isfinite(D), wlat[None], 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(W.sum((1, 2)) > 0, np.nansum(np.where(W > 0, D, 0.0) * W, (1, 2)) / W.sum((1, 2)), np.nan)


def main():
    OD.mkdir(parents=True, exist_ok=True)
    E = g99.era5(); M = g99.stack(ROOT / "data" / "extract" / "m2_tlev", "m2_tlev_*.nc"); J = g99.stack(ROOT / "data" / "extract" / "jra3q_tlev", "jra3q_tlev_*.nc")
    P = {"era5": E, "merra2": M, "jra3q": J}
    ver = {}
    # v1: G99's MERRA-2 - ERA5 200 hPa 60S-60N step through the imported loaders
    lsmE, lsmM = g99.lsm_on(E[700]), g99.lsm_on(M[700])
    y = g99.regional(M[200], lsmM)["all"] - g99.regional(E[200], lsmE)["all"]
    ver["v1_merra2_minus_era5_200_step"] = fit_step(y, K17)[0]
    ver["v1_pass"] = abs(ver["v1_merra2_minus_era5_200_step"] - 0.2352) <= 0.001
    S_ME = ver["v1_merra2_minus_era5_200_step"]
    RO, rlat, rlon = ro_load(); nlat, nlon = len(rlat), len(rlon); wlat = np.cos(np.deg2rad(rlat))[:, None] * np.ones((1, nlon))
    lsm_box = {}
    res = {"registration": "G102", "verification": ver, "S_merra2_minus_era5_200": S_ME, "levels": {}, "sensitivity_lon_centres": {}}
    rng = np.random.default_rng(SEED)
    for centres in (False, True):
        for L, z in PAIRS.items():
            T, C = RO[L]; valid = (C >= MINCOUNT) & np.isfinite(T)
            mask = valid.mean(0) >= MINFRAC
            if L == 200 and not centres:
                ver["v3_frac_boxes_masked_11p8km"] = float(mask.mean()); ver["v3_pass"] = ver["v3_frac_boxes_masked_11p8km"] >= 0.60
            ro_an = deseason_valid(T, valid)
            lev = {"z_km": z, "n_boxes": int(mask.sum())}
            for p, d in P.items():
                f = d[L]; li, lo = box_index(f.lat.values, f.lon.values, rlat, rlon, centres)
                rb = box_mean(f.reindex(time=MONTHS).compute(), li, lo, nlat, nlon)
                if centres not in lsm_box and p == "era5":        # box land fraction per box convention (review fix 2026-11-28)
                    lm = g99.lsm_on(f); lsm_box[centres] = box_mean(lm.expand_dims(time=[0]), li, lo, nlat, nlon)[0]
                D = deseason_valid(rb, valid) - ro_an
                lb = lsm_box[centres]
                regs = {"all": mask, "ocean": mask & (lb < 0.5), "land": mask & (lb >= 0.5)}
                for b, (lo_, hi_) in BANDS.items():
                    regs[b] = mask & (rlat[:, None] >= lo_) & (rlat[:, None] < hi_)
                lev[p] = {r: g99.step_test(network(D, m, wlat), rng) for r, m in regs.items()}
                if L == 200 and p == "era5" and not centres:      # v2: injected +0.1 K RO step recovered in ERA5 - RO
                    T2 = T.copy(); T2[K17:] += 0.1
                    D2 = deseason_valid(rb, valid) - deseason_valid(T2, valid)
                    ver["v2_recovered"] = fit_step(network(D2, mask, wlat), K17)[0] - fit_step(network(D, mask, wlat), K17)[0]
                    ver["v2_pass"] = abs(ver["v2_recovered"] + 0.1) <= 0.02
            if not centres and L == 200:
                Nt = np.nansum(np.where(np.isfinite(C), C, 0.0), (1, 2))
                ym = list(MONTHS.strftime("%Y-%m"))
                a, b = ym.index("2017-08"), ym.index("2017-11")
                Q = float(Nt[b:b + 3].mean() / Nt[a:a + 3].mean())
                drops = [(float(Nt[i:i + 3].mean() / Nt[i - 3:i].mean()), ym[i]) for i in range(ym.index("2015-01"), ym.index("2020-10"))]
                res["ro_density"] = {"Q": Q, "label": "Coincides with a loss of RO density" if Q <= 0.75 else "No loss of RO density at the step",
                                     "largest_3month_drop_2015_2020": {"ratio": min(drops)[0], "month": min(drops)[1]},
                                     "counts_11p8km_60S60N": {m: float(v) for m, v in zip(ym, Nt)}}
            (res["levels"] if not centres else res["sensitivity_lon_centres"])[str(L)] = lev
    if not all(ver.get(k) for k in ("v1_pass", "v2_pass", "v3_pass")):
        res["stopped"] = "verification failed"
        (OD / "result.json").write_text(json.dumps(res, indent=1, default=float)); print(json.dumps(ver, indent=1, default=float)); return
    l2 = res["levels"]["200"]; st = {p: l2[p]["all"] for p in P}
    same = all(np.sign(v["step_K"]) == np.sign(st["era5"]["step_K"]) and v["p_surrogate"] < 0.05 for v in st.values())
    spread = max(v["step_K"] for v in st.values()) - min(v["step_K"] for v in st.values())
    if same and spread < 0.05:
        dec = "RO record suspected (falsifier)"
    elif st["merra2"]["step_K"] >= 0.5 * S_ME and st["merra2"]["p_surrogate"] < 0.05 and abs(st["era5"]["step_K"]) < 0.5 * S_ME:
        dec = "The step is in MERRA-2"
    elif st["era5"]["step_K"] <= -0.5 * S_ME and st["era5"]["p_surrogate"] < 0.05 and abs(st["merra2"]["step_K"]) < 0.5 * S_ME:
        dec = "The step is in ERA5"
    else:
        dec = "shared or unresolved"
    labels = {str(L): {p: ("steps against RO" if res["levels"][str(L)][p]["all"]["p_surrogate"] < 0.05 else "no step against RO") for p in P} for L in PAIRS}
    res.update({"decision": dec, "falsifier_same_sign_spread": {"same_sign_all_significant": bool(same), "spread_K": spread}, "labels_all": labels})
    (OD / "result.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({"verification": ver, "decision": dec, "ro_density": {k: v for k, v in res["ro_density"].items() if k != "counts_11p8km_60S60N"},
                      "labels": labels}, indent=1, default=float))
    for L in PAIRS:
        for p in P:
            v = res["levels"][str(L)][p]
            print(L, p, {r: (round(x["step_K"], 3), x["p_surrogate"]) for r, x in v.items() if isinstance(x, dict)})
    runlog.write(OD, {"inputs": ["UCAR CDAAC gridded RO CDR 2026-08 (Temp, counts)", "ERA5/MERRA-2/JRA-3Q T 300/200/100 hPa (G99 loaders)", "ERA5 LSM"]},
                 {"pairs": PAIRS, "mincount": MINCOUNT, "minfrac": MINFRAC, "seed": SEED})


def posthoc_sonde_ro():
    """Post-hoc (2026-11-29; listed in SI N4 as a follow-up, not registered): raw radiosonde minus GNSS-RO dry temperature at 300 and 200 hPa
    (9.2 / 11.8 km), no reanalysis involved. Each G6 station takes the RO box that contains it (box-months with >= 10 profiles), anomalies
    deseasonalised per station over valid months (G6 rule), network mean with the G99 5-degree box weights; full-record trend (AR(1)
    n_eff) and the 2017-11 step (AR(1) surrogates, G99). Caveat: RO is on fixed height, sondes on pressure; a column warming raises the
    200 hPa surface and shifts the comparison by roughly the lapse rate times the height change."""
    from darkening.stats import linear_trend
    RO, rlat, rlon = ro_load()
    centres = ((np.asarray(rlon) + 5.0) % 360.0); order = np.argsort(centres)
    g6j = json.loads((OUT / "g6" / "sonde_t700.json").read_text()); st = pd.DataFrame(g6j["stations"]).set_index("id")
    bl = np.floor(st.lat.values / 5) * 5 + 2.5; bo = np.floor((st.lon.values % 360) / 5) * 5 + 2.5
    boxes = np.array([f"{a:+.1f}_{b:.1f}" for a, b in zip(bl, bo)])
    wts = pd.Series({k: float(np.cos(np.deg2rad(float(k.split("_")[0])))) for k in np.unique(boxes)})
    rng = np.random.default_rng(SEED + 1); out = {"label": "post hoc, not registered (2026-11-29)", "levels": {}}
    for L in (300, 200):
        T, C = RO[L]; T = np.where(C >= MINCOUNT, T, np.nan)[:, :, order]
        f = xr.DataArray(T + 273.15, dims=("time", "lat", "lon"), coords={"time": MONTHS, "lat": rlat, "lon": centres[order]})
        net, nst = g99.station_level({"ro": f}, L, st, boxes, wts)
        y = -np.asarray(net["ro"], float)                                   # sonde - RO
        ok = np.isfinite(y); lt = linear_trend(y)
        k07 = list(MONTHS.strftime("%Y-%m")).index("2007-01"); lt07 = linear_trend(y[k07:])
        # RO coverage at the stations: share of station-months with sonde data whose RO box-month is valid (>= 10 profiles)
        sv = g99.igra(L); an = pd.concat([sv[h].reindex(columns=st.index) for h in sv]).groupby(level=0).mean().reindex(MONTHS)
        lat_ = xr.DataArray(st.lat.values, dims="s"); lon_ = xr.DataArray(st.lon.values % 360, dims="s")
        rv = pd.DataFrame(f.sel(lat=lat_, lon=lon_, method="nearest").values, index=MONTHS, columns=st.index)
        cov = (rv.notna() & an.notna()).groupby(MONTHS.year).sum().sum(1) / an.notna().groupby(MONTHS.year).sum().sum(1)
        out["levels"][str(L)] = {"n_stations": nst, "trend_sonde_minus_ro": {k: lt[k] for k in ("slope", "ci95", "r1", "n_eff")},
                                 "trend_sonde_minus_ro_2007_2024": {k: lt07[k] for k in ("slope", "ci95", "r1", "n_eff")},
                                 "ro_coverage_of_sonde_months_by_year": {str(int(k)): float(v) for k, v in cov.items()},
                                 "step_2017_11_sonde_minus_ro": g99.step_test(y, rng), "months_valid": int(ok.sum())}
        o = out["levels"][str(L)]; print(L, "hPa: stations", nst, "| trend", round(lt["slope"], 3), "+-", round(lt["ci95"], 3),
                                          "| 2007-24", round(lt07["slope"], 3), "+-", round(lt07["ci95"], 3), "| step", round(o["step_2017_11_sonde_minus_ro"]["step_K"], 3),
                                          "p", o["step_2017_11_sonde_minus_ro"]["p_surrogate"], "| coverage 2003-07", [round(cov[y_], 2) for y_ in range(2003, 2008)], flush=True)
    (OD / "posthoc_sonde_ro.json").write_text(json.dumps(out, indent=1, default=float))


def posthoc_hypsometric():
    """Post-hoc (2026-11-29, answers the seventh audit; not registered): how much of the raw-sonde minus RO trend is the fixed-height /
    pressure-level mismatch? In ERA5, T at 300 / 200 hPa minus T interpolated to the RO heights 9.2 / 11.8 km, with the heights of the
    pressure levels from the hypsometric equation (ERA5 z at 1000 hPa; virtual T from RH at 1000-700 hPa, dry above; trapezoid in ln p
    over 1000, 850, 700, 500, 300, 200, 100 hPa; geopotential converted to geometric height). Both are box-averaged on the RO grid, masked
    where the RO box-month is invalid, and taken through the same station sampling as posthoc_sonde_ro (sonde months, G99 box weights).
    The result is the trend the comparison would show from the height mismatch alone if ERA5's vertical structure were right."""
    from darkening.stats import linear_trend
    RD, G0, RE = 287.05, 9.80665, 6371.0e3
    E = g99.era5()
    lowf = sorted((RAW / "era5_monthly").glob("era5_pl_*.nc"))
    low = xr.concat([g99.norm(g99.to_month_index(xr.open_dataset(f)[["t", "z", "r"]].drop_vars(
        [c for c in xr.open_dataset(f).coords if c not in ("valid_time", "pressure_level", "latitude", "longitude")])))
        for f in lowf], "time").sortby("time")
    low = low.sel(time=~low.get_index("time").duplicated()).reindex(time=MONTHS)
    levs = [1000, 850, 700, 500, 300, 200, 100]
    T = {1000: low.t.sel(lev=1000.0, drop=True)}
    for L in levs[1:]:
        T[L] = E[L].reindex(time=MONTHS)
    GL, GO = E[200].lat, E[200].lon
    for L in levs:
        T[L] = T[L].sel(lat=GL, lon=GO).transpose("time", "lat", "lon").values.astype(float)
    def tv(Tk, rh, p):                                                    # virtual temperature from RH (Bolton e_s over water)
        es = 6.112 * np.exp(17.67 * (Tk - 273.15) / (Tk - 29.65)); e = np.clip(rh, 0, 100) / 100.0 * es
        q = 0.622 * e / (p - 0.378 * e); return Tk * (1 + 0.608 * q)
    TV = {}
    for L in levs:
        if L in (1000, 850, 700):
            rh = low.r.sel(lev=float(L), drop=True).sel(lat=E[200].lat, lon=E[200].lon).transpose("time", "lat", "lon").values.astype(float)
            TV[L] = tv(T[L], rh, float(L))
        else:
            TV[L] = T[L]
    Z = {1000: low.z.sel(lev=1000.0, drop=True).sel(lat=E[200].lat, lon=E[200].lon).transpose("time", "lat", "lon").values.astype(float) / G0}
    for a, b in zip(levs[:-1], levs[1:]):
        Z[b] = Z[a] + RD / G0 * 0.5 * (TV[a] + TV[b]) * np.log(a / b)
    H = {L: RE * Z[L] / (RE - Z[L]) for L in levs}                        # geometric height
    zs = np.stack([H[L] for L in levs], -1); ts = np.stack([T[L] for L in levs], -1)
    def t_at(hm):                                                         # linear interpolation in height, per cell-month
        k = np.clip((zs < hm).sum(-1), 1, len(levs) - 1)                  # heights increase with index
        z0 = np.take_along_axis(zs, (k - 1)[..., None], -1)[..., 0]; z1 = np.take_along_axis(zs, k[..., None], -1)[..., 0]
        t0 = np.take_along_axis(ts, (k - 1)[..., None], -1)[..., 0]; t1 = np.take_along_axis(ts, k[..., None], -1)[..., 0]
        return t0 + (t1 - t0) * (hm - z0) / (z1 - z0)
    RO, rlat, rlon = ro_load(); nlat, nlon = len(rlat), len(rlon)
    ALT = xr.open_dataset(ROOT / "data" / "raw" / "ucar_ro_cdr" / "unpacked" / "GNSS_atmPrf_data_10x5_200m_20260807_Temp.nc", decode_times=False).alt.values
    centres = ((np.asarray(rlon) + 5.0) % 360.0); order = np.argsort(centres)
    g6j = json.loads((OUT / "g6" / "sonde_t700.json").read_text()); st = pd.DataFrame(g6j["stations"]).set_index("id")
    bl = np.floor(st.lat.values / 5) * 5 + 2.5; bo = np.floor((st.lon.values % 360) / 5) * 5 + 2.5
    boxes = np.array([f"{a:+.1f}_{b:.1f}" for a, b in zip(bl, bo)])
    wts = pd.Series({k: float(np.cos(np.deg2rad(float(k.split("_")[0])))) for k in np.unique(boxes)})
    lat0, lon0 = E[200].lat, E[200].lon; li, lo = box_index(lat0.values, lon0.values, rlat, rlon, False)
    def boxed(a, valid):
        da = xr.DataArray(a, dims=("time", "lat", "lon"), coords={"time": MONTHS, "lat": lat0, "lon": lon0})
        b = np.where(valid, box_mean(da, li, lo, nlat, nlon), np.nan)[:, :, order]
        return xr.DataArray(b, dims=("time", "lat", "lon"), coords={"time": MONTHS, "lat": rlat, "lon": centres[order]})
    k07 = list(MONTHS.strftime("%Y-%m")).index("2007-01"); rng = np.random.default_rng(SEED + 2)
    obs = json.loads((OD / "posthoc_sonde_ro.json").read_text())["levels"]
    out = {"label": "post hoc, not registered (2026-11-29)", "method": posthoc_hypsometric.__doc__.split("\n")[0], "levels": {}}
    for L, zk in ((300, 9.2), (200, 11.8)):
        Tr, C = RO[L]; valid = (C >= MINCOUNT) & np.isfinite(Tr)
        hm = 1000.0 * float(ALT[int(np.argmin(np.abs(ALT - zk)))])
        fp, fh, fz = boxed(T[L], valid), boxed(t_at(hm), valid), boxed(H[L], valid)
        # second estimate: RO's own lapse rate at the RO height (+-200 m), box climatology, times the ERA5 level-height anomaly
        ia = int(np.argmin(np.abs(ALT - zk))); dro = xr.open_dataset(ROOT / "data" / "raw" / "ucar_ro_cdr" / "unpacked" / "GNSS_atmPrf_data_10x5_200m_20260807_Temp.nc", decode_times=False)
        ym = [f"{int(v) // 100:04d}-{int(v) % 100:02d}" for v in dro.yearmonth.values]; tsel = [ym.index(m) for m in MONTHS.strftime("%Y-%m")]
        lsel = np.where(np.abs(dro.lat.values) < 60)[0]
        Tu = dro.Temp.isel(time=tsel, alt=ia + 1, lat=lsel).values.astype(float); Td = dro.Temp.isel(time=tsel, alt=ia - 1, lat=lsel).values.astype(float)
        gam = np.nanmean(np.where(valid, (Tu - Td) / ((ALT[ia + 1] - ALT[ia - 1]) * 1000.0), np.nan), 0)[:, order]   # K m-1, (lat, lon sorted)
        fg = fz * xr.DataArray(gam, dims=("lat", "lon"), coords={"lat": fz.lat, "lon": fz.lon})
        net, nst = g99.station_level({"p": fp, "h": fh, "z": fz, "zero": fz * 0.0, "g": fg}, L, st, boxes, wts)
        yg = np.asarray(net["g"], float) - np.asarray(net["zero"], float)
        y = np.asarray(net["p"], float) - np.asarray(net["h"], float)       # ERA5 'sonde-like' minus 'RO-like' (sonde anomaly cancels)
        dz = np.asarray(net["z"], float) - np.asarray(net["zero"], float)   # level-height anomaly (m), same sampling
        lt, lt07 = linear_trend(y), linear_trend(y[k07:])
        out["levels"][str(L)] = {"ro_height_m": hm, "n_stations": nst,
                                 "trend_expected_from_height_mismatch": {k: lt[k] for k in ("slope", "ci95")},
                                 "trend_expected_from_height_mismatch_2007_2024": {k: lt07[k] for k in ("slope", "ci95")},
                                 "trend_level_height_m_per_decade_2007_2024": linear_trend(dz[k07:])["slope"],
                                 "trend_expected_ro_lapse_rate_2007_2024": {k: linear_trend(yg[k07:])[k] for k in ("slope", "ci95")},
                                 "trend_expected_ro_lapse_rate_full": {k: linear_trend(yg)[k] for k in ("slope", "ci95")},
                                 "ro_lapse_rate_K_per_km_network_mean": float(np.nanmean(gam) * 1000.0),
                                 "step_2017_11_expected": g99.step_test(y, rng),
                                 "observed_sonde_minus_ro_2007_2024": obs[str(L)]["trend_sonde_minus_ro_2007_2024"]["slope"],
                                 "observed_sonde_minus_ro_full": obs[str(L)]["trend_sonde_minus_ro"]["slope"]}
        o = out["levels"][str(L)]
        print(L, "hPa: expected", round(lt["slope"], 3), "+-", round(lt["ci95"], 3), "| 2007-24", round(lt07["slope"], 3), "+-", round(lt07["ci95"], 3),
              "| dz", round(o["trend_level_height_m_per_decade_2007_2024"], 1), "m/dec | step", round(o["step_2017_11_expected"]["step_K"], 3),
              "| observed 2007-24", round(o["observed_sonde_minus_ro_2007_2024"], 3), "| RO-lapse estimate 2007-24", round(o["trend_expected_ro_lapse_rate_2007_2024"]["slope"], 3), flush=True)
    (OD / "posthoc_hypsometric.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    if "--posthoc-sonde-ro" in sys.argv:
        posthoc_sonde_ro()
    elif "--posthoc-hypsometric" in sys.argv:
        posthoc_hypsometric()
    else:
        main()
