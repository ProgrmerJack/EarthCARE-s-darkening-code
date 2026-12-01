"""G6: arbitrate the 700 hPa temperature trends of the G5 EIS sources with IGRA v2.2 radiosonde monthly means.

Pre-registered in docs/analysis_plan.md (2026-10-31 04:20 UTC, commit 6704e11). Stations: 60 S-60 N, elevation <
1500 m, >= 80 % of Jul 2003 - Jun 2024 and >= 60 % in each third. Per station and product, the OLS trend of the
deseasonalised difference T700_product - T700_sonde (product masked to the sonde's months); stations averaged in 5-degree
boxes, boxes with equal-area weights (D_p); 95 % CI by bootstrap over boxes (2000 draws, seed 20261031).
Samples: all (primary), marine (1-degree land fraction < 0.5 or 5-degree box >= 50 % ocean), |lat| <= 35.
Usage: python scripts/temperature_records/g6_sonde_t700.py [--allow-missing jra3q]   (the pre-registered result needs all five products)
Output: outputs/g6/sonde_t700.json
"""
import io, json, sys, zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
from g5_ccf_ensemble import month_index, regrid, ext, T0, T1
from darkening.config import RAW, OUT
from darkening.ccf import load_era5, load_merra2_met
from darkening.grids import land_fraction_1deg
from darkening.stats import zone_weights
from darkening import runlog

TT0, TT1 = "2003-07", "2024-06"
MONTHS = pd.date_range(TT0, TT1, freq="MS")
THIRDS = [("2003-07", "2010-06"), ("2010-07", "2017-06"), ("2017-07", "2024-06")]
PRODUCTS = ["era5", "merra2", "jra3q", "airs", "climcaps"]
SEED, NBOOT = 20261031, 2000
OD = OUT / "g6"


def stations():
    rows = []
    for line in (RAW / "igra2" / "igra2-station-list.txt").read_text().splitlines():
        if not line[12:20].strip():                                   # mobile platforms have no fixed position
            continue
        rows.append((line[0:11], float(line[12:20]), float(line[21:30]), float(line[31:37]), line[41:71].strip()))
    return pd.DataFrame(rows, columns=["id", "lat", "lon", "elev", "name"]).set_index("id")


def sonde_t700():
    """Monthly T700 (K) at 00 and 12 UTC: DataFrame index month, columns MultiIndex (hour, station)."""
    out = {}
    for h in ("00", "12"):
        with zipfile.ZipFile(RAW / "igra2" / f"temp_{h}z-mly.txt.zip") as z:
            txt = z.read(z.namelist()[0]).decode("ascii", "replace")
        recs = [(l[0:11], int(l[12:16]), int(l[17:19]), int(l[25:31])) for l in txt.splitlines()
                if l[20:24] == " 700" and 2003 <= int(l[12:16]) <= 2024]
        df = pd.DataFrame(recs, columns=["id", "y", "m", "v"])
        df = df[df.v > -9000]
        df["t"] = pd.to_datetime(dict(year=df.y, month=df.m, day=1))
        out[h] = df.pivot_table(index="t", columns="id", values="v").reindex(MONTHS) / 10.0 + 273.15
    return out


def deseason(df):
    return df - df.groupby(df.index.month).transform("mean")


def ols_trend(y):
    """OLS slope per decade of a monthly series on MONTHS with NaNs."""
    t = np.arange(len(MONTHS)) / 120.0
    ok = np.isfinite(y)
    if ok.sum() < 24:
        return np.nan
    tt = t[ok] - t[ok].mean()
    return float(np.sum(tt * (y[ok] - y[ok].mean())) / np.sum(tt ** 2))


def product_t700():
    """1-degree T700 fields (K), Jan 2003 - Jul 2024, as in scripts/reproductions/g5_ccf_ensemble.py prep."""
    sl, pl = load_era5(T0, T1)
    grid = xr.Dataset(coords={"lat": np.arange(-89.5, 90), "lon": np.arange(0.5, 360)})
    sel = lambda x: month_index(x).sel(time=slice(T0, T1))
    f = {"era5": sel(pl.t.sel(pressure_level=700).reindex(lat=grid.lat, lon=grid.lon, method="nearest", tolerance=0.01))}
    _, mpl = load_merra2_met(T0, T1, grid)
    f["merra2"] = sel(mpl.t.sel(pressure_level=700))
    f["jra3q"] = sel(regrid(ext("jra3q_mon").t700, grid))
    a = ext("airs3stm").sel(plev=700)
    at = xr.where(a.Temperature_A.notnull() & a.Temperature_D.notnull(), (a.Temperature_A + a.Temperature_D) / 2,
                  a.Temperature_A.where(a.Temperature_A.notnull(), a.Temperature_D))
    f["airs"] = sel(regrid(at, grid))
    c = ext("climcaps_aqua").air_temp.mean("orbit_pass")
    lp = np.log(c.plev)
    lo, hi = c.plev.sel(plev=683.6675, method="nearest"), c.plev.sel(plev=706.5656, method="nearest")
    w = float((np.log(700) - np.log(lo)) / (np.log(hi) - np.log(lo)))
    ct = c.sel(plev=float(lo), drop=True) * (1 - w) + c.sel(plev=float(hi), drop=True) * w
    f["climcaps"] = sel(regrid(ct, grid))
    return {k: v.drop_vars([c for c in v.coords if c not in ("time", "lat", "lon")]).sel(time=slice(TT0, TT1)).reindex(time=MONTHS)
            for k, v in f.items()}


def box_stats(vals, boxes, wts, rng):
    """Equal-area mean over 5-degree boxes of per-station values, with a bootstrap over boxes."""
    df = pd.DataFrame({"v": vals, "b": boxes}).dropna()
    bm = df.groupby("b").v.mean()
    w = wts.reindex(bm.index).values
    est = float(np.sum(bm.values * w) / w.sum())
    idx = rng.integers(0, len(bm), (NBOOT, len(bm)))
    bs = np.sum(bm.values[idx] * w[idx], 1) / w[idx].sum(1)
    return {"mean": est, "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "n_boxes": int(len(bm)),
            "n_stations": int(len(df))}


def station_diffs(st, anom, fields, prods, window=None):
    """Per-station sonde trend, product trends and product - sonde trends (K dec-1) on the sonde months (used by main and G96).
    window: optional (t0, t1) month strings; months outside are dropped before the trends (deseasonalisation stays full-record)."""
    lat1 = np.floor(st.lat.values) + 0.5; lon1 = np.floor(st.lon.values % 360) + 0.5
    pick = {p: fields[p].sel(lat=xr.DataArray(lat1, dims="s"), lon=xr.DataArray(lon1, dims="s"), method="nearest").compute()
            for p in prods}
    wmask = np.ones(len(MONTHS), bool) if window is None else np.asarray((MONTHS >= pd.Timestamp(window[0])) & (MONTHS <= pd.Timestamp(window[1])))
    cut = lambda y: np.where(wmask, y, np.nan)
    per = {"sonde": np.array([ols_trend(cut(anom[c].values)) for c in st.index])}
    diffs, dropped = {}, {}
    for p in prods:
        v = pd.DataFrame(pick[p].transpose("time", "s").values, index=MONTHS, columns=st.index)
        v = v.where(anom.notnull())
        va = deseason(v)
        # coverage rule (FAILURES.md 2026-11-24, Urumqi): a product counts at a station only if it is finite in >= 90 % of the
        # months where the sonde is; otherwise its trend there is NaN (the station stays for the other products)
        cov = (va.notnull() & anom.notnull()).sum() / anom.notnull().sum().clip(lower=1)
        okc = (cov >= 0.9).reindex(st.index).values
        dropped[p] = [str(c) for c, o in zip(st.index, okc) if not o]
        per[p] = np.array([ols_trend(cut(va[c].values)) if o else np.nan for c, o in zip(st.index, okc)])
        diffs[p] = np.array([ols_trend(cut((va[c] - anom[c]).values)) if o else np.nan for c, o in zip(st.index, okc)])
    return per, diffs, dropped


def main():
    missing_ok = sys.argv[sys.argv.index("--allow-missing") + 1].split(",") if "--allow-missing" in sys.argv else []
    prods = [p for p in PRODUCTS if p not in missing_ok]
    st = stations()
    s = sonde_t700()
    ids = sorted(set(s["00"].columns) | set(s["12"].columns))
    st = st.reindex(ids)
    st = st[st.lat.abs() <= 60]
    # elevation < 1500 m. Deviation (review, 2026-10-31): stations whose elevation is missing (-999.9) are admitted when
    # the ERA5 mean surface pressure of their 1-degree cell exceeds 850 hPa (about 1500 m); "known_elevation" is the
    # sensitivity sample without them.
    sl_, _ = load_era5("2003-01", "2003-12")
    sp = sl_.sp.mean("time").reindex(lat=np.arange(-89.5, 90), lon=np.arange(0.5, 360), method="nearest", tolerance=0.01).compute()
    sp_cell = sp.sel(lat=xr.DataArray(np.floor(st.lat.values) + 0.5), lon=xr.DataArray(np.floor(st.lon.values % 360) + 0.5)).values / 100
    st["elev_known"] = st.elev > -999
    st["sp_era5_hPa"] = sp_cell
    st = st[(st.elev_known & (st.elev < 1500)) | (~st.elev_known & (st.sp_era5_hPa > 850))]
    # per-hour anomalies, then the mean of the available hours
    an = {h: deseason(s[h].reindex(columns=st.index)) for h in s}
    raw = pd.concat([s[h].reindex(columns=st.index) for h in s]).groupby(level=0).mean()
    anom = pd.concat([an[h] for h in an]).groupby(level=0).mean().reindex(MONTHS)
    have = anom.notnull()
    frac = have.mean()
    ok = frac >= 0.8
    for a, b in THIRDS:
        ok &= have.loc[a:b].mean() >= 0.6
    st = st[ok.reindex(st.index).fillna(False)]
    anom = anom[st.index]
    h00, h12 = an["00"][st.index].notnull(), an["12"][st.index].notnull()      # hour indicator (fractions of months)
    st["frac_both_hours"] = (h00 & h12).mean().values
    st["frac_00_only"] = (h00 & ~h12).mean().values
    st["frac_12_only"] = (~h00 & h12).mean().values
    print(f"qualifying stations: {len(st)}", flush=True)
    lf = land_fraction_1deg()
    lat1 = np.floor(st.lat.values) + 0.5; lon1 = np.floor(st.lon.values % 360) + 0.5
    st["landfrac"] = lf.sel(lat=xr.DataArray(lat1), lon=xr.DataArray(lon1), method="nearest").values
    bl = np.floor(st.lat.values / 5) * 5 + 2.5; bo = np.floor((st.lon.values % 360) / 5) * 5 + 2.5
    st["box"] = [f"{a:+.1f}_{b:.1f}" for a, b in zip(bl, bo)]
    boxocean = {}
    for k, a, b in zip(st.box, bl, bo):
        cell = lf.sel(lat=slice(a - 2.5, a + 2.5), lon=slice(b - 2.5, b + 2.5))
        boxocean[k] = float((cell < 0.5).mean())
    st["box_ocean"] = st.box.map(boxocean)
    wts = pd.Series({k: float(np.cos(np.deg2rad(float(k.split("_")[0])))) for k in st.box.unique()})
    samples = {"all": np.ones(len(st), bool), "marine": ((st.landfrac < 0.5) | (st.box_ocean >= 0.5)).values,
               "lat35": (st.lat.abs() <= 35).values, "known_elevation": st.elev_known.values}
    fields = product_t700()
    res = {"n_stations": int(len(st)), "products": prods, "missing_products": missing_ok, "samples": {}}
    per, diffs, res["coverage_rule_dropped"] = station_diffs(st, anom, fields, prods)
    for name, m in samples.items():
        rng = np.random.default_rng(SEED)
        r = {"sonde_trend": box_stats(per["sonde"][m], st.box.values[m], wts, rng)}
        for p in prods:
            r[f"{p}_trend"] = box_stats(per[p][m], st.box.values[m], wts, np.random.default_rng(SEED))
            r[f"D_{p}"] = box_stats(diffs[p][m], st.box.values[m], wts, np.random.default_rng(SEED))
            r[f"D_{p}"]["consistent"] = r[f"D_{p}"]["ci95"][0] <= 0 <= r[f"D_{p}"]["ci95"][1]
        res["samples"][name] = r
        print(name, f"n={m.sum()} sonde {r['sonde_trend']['mean']:+.3f} | " +
              " ".join(f"D_{p} {r[f'D_{p}']['mean']:+.3f} [{r[f'D_{p}']['ci95'][0]:+.3f},{r[f'D_{p}']['ci95'][1]:+.3f}]" for p in prods), flush=True)
    # decision (primary sample)
    c = {p: res["samples"]["all"][f"D_{p}"]["consistent"] for p in prods}
    sounders, reans = [p for p in ("airs", "climcaps") if p in c], [p for p in ("era5", "merra2") if p in c]
    if all(c[p] for p in sounders) and not any(c[p] for p in reans):
        verdict = "sondes favour the sounders"
    elif all(c[p] for p in reans) and not any(c[p] for p in sounders):
        verdict = "sondes favour the reanalyses"
    else:
        verdict = "undecided"
    # sonde-consistent G5 reconstruction
    g5f = OUT / "g5" / "ensemble.json"
    g5 = json.loads((g5f if g5f.exists() else OUT / "g5" / "ensemble_without_jra3q.json").read_text())
    rec = g5["ensemble"]["by_eis_source"]
    cons = [p for p in prods if c[p] and p in rec]
    if cons:
        sc = {"sources": cons, "reconstruction": float(np.mean([rec[p] for p in cons])), "extrapolated": False}
    else:
        xs = np.array([res["samples"]["all"][f"D_{p}"]["mean"] for p in prods if p in rec]); ys = np.array([rec[p] for p in prods if p in rec])
        b = np.polyfit(xs, ys, 1)
        sc = {"sources": [], "reconstruction": float(np.polyval(b, 0.0)), "extrapolated": True, "fit": b.tolist()}
    sc["g5_file"] = g5f.name if g5f.exists() else "ensemble_without_jra3q.json (interim)"
    # representativeness: sounder - ERA5 trend difference over all 60S-60N ocean cells vs at the stations
    ocean = (lf < 0.5) & (abs(lf.lat) <= 60)
    w2 = zone_weights(fields["era5"].lat).broadcast_like(fields["era5"].isel(time=0, drop=True)).where(ocean)
    rep = {}
    for p in ("airs", "climcaps"):
        if p not in prods:
            continue
        dd = (fields[p] - fields["era5"]).where(ocean)
        dd = (dd.groupby("time.month") - dd.groupby("time.month").mean("time")).drop_vars("month")
        series = (dd * w2).sum(("lat", "lon")) / w2.where(dd.isel(time=0).notnull()).sum()
        ocean_tr = ols_trend(series.compute().values)
        stat_tr = res["samples"]["all"][f"D_{p}"]["mean"] - res["samples"]["all"]["D_era5"]["mean"]
        rep[p] = {"ocean_trend_diff_vs_era5": ocean_tr, "station_trend_diff_vs_era5": stat_tr,
                  "ratio": stat_tr / ocean_tr if ocean_tr else None,
                  "transferable": bool(ocean_tr) and stat_tr / ocean_tr >= 0.5}            # signed (review fix)
    res["decision"] = {"consistent": c, "verdict": verdict, "sonde_consistent_g5_reconstruction": sc, "representativeness": rep}
    print(json.dumps(res["decision"], indent=1, default=float), flush=True)
    for k, v in per.items():
        st[f"trend_{k}"] = v
    for k, v in diffs.items():
        st[f"D_{k}"] = v
    res["stations"] = st.drop(columns=["box"]).reset_index().to_dict("records")
    OD.mkdir(parents=True, exist_ok=True)
    tag = "" if not missing_ok else "_without_" + "_".join(missing_ok)
    (OD / f"sonde_t700{tag}.json").write_text(json.dumps(res, indent=1, default=float))
    runlog.write(OD / f"log{tag}", {"inputs": ["data/raw/igra2", "data/raw/era5_monthly", "data/extract/m2imnpasm",
                                               "data/extract/jra3q_mon", "data/extract/airs3stm", "data/extract/climcaps_aqua"]})


def moist_t700(ts, p0=1000.0, rh=0.8):
    """T at 700 hPa of a surface parcel (ts K, p0 hPa, relative humidity rh) lifted dry to its LCL, then moist."""
    eps, rd, cp, lv = 0.622, 287.04, 1005.7, 2.501e6
    es = lambda t: 6.112 * np.exp(17.67 * (t - 273.15) / (t - 29.65))
    e = rh * es(ts)
    tl = 2840.0 / (3.5 * np.log(ts) - np.log(e) - 4.805) + 55.0                    # Bolton (1980) eq. 21
    pl = p0 * (tl / ts) ** (cp / rd)
    t, p = tl, pl
    for p_next in np.linspace(pl, 700.0, 400)[1:]:
        rs = eps * es(t) / (p - es(t))
        dtdp = (rd * t + lv * rs) / (p * (cp + lv ** 2 * rs * eps / (rd * t ** 2)))
        t, p = t + dtdp * (p_next - p), p_next
    return t


def posthoc():
    """Labelled post-hoc robustness checks (2026-10-31, after the interim result): 00 and 12 UTC separately; median of
    5-degree boxes; tropical T700 / near-surface warming ratio against the moist-adiabatic expectation."""
    missing_ok = sys.argv[sys.argv.index("--allow-missing") + 1].split(",") if "--allow-missing" in sys.argv else []
    prods = [p for p in PRODUCTS if p not in missing_ok]
    tag = "" if not missing_ok else "_without_" + "_".join(missing_ok)
    main_res = json.loads((OD / f"sonde_t700{tag}.json").read_text())
    st = pd.DataFrame(main_res["stations"]).set_index("id")
    s = sonde_t700()
    fields = product_t700()
    sl, _ = load_era5(T0, T1)
    t2m = month_index(sl.t2m.reindex(lat=fields["era5"].lat, lon=fields["era5"].lon, method="nearest", tolerance=0.01)).sel(time=slice(TT0, TT1)).reindex(time=MONTHS)
    lat1 = np.floor(st.lat.values) + 0.5; lon1 = np.floor(st.lon.values % 360) + 0.5
    pt = lambda f: pd.DataFrame(f.sel(lat=xr.DataArray(lat1, dims="s"), lon=xr.DataArray(lon1, dims="s"), method="nearest")
                                .compute().transpose("time", "s").values, index=MONTHS, columns=st.index)
    pick = {p: pt(fields[p]) for p in prods}
    t2 = pt(t2m)
    bl = np.floor(st.lat.values / 5) * 5 + 2.5; bo = np.floor((st.lon.values % 360) / 5) * 5 + 2.5
    boxes = np.array([f"{a:+.1f}_{b:.1f}" for a, b in zip(bl, bo)])
    wts = pd.Series({k: float(np.cos(np.deg2rad(float(k.split("_")[0])))) for k in np.unique(boxes)})
    dropped = main_res.get("coverage_rule_dropped", {})                 # same station-products as main (coverage rule, 2026-11-24)
    def cov(p, va):
        cols = [c for c in dropped.get(p, []) if c in va.columns]
        if cols:
            va = va.copy(); va.loc[:, cols] = np.nan
        return va
    out = {"label": "post-hoc (after the interim G6 result)", "by_hour": {}}
    for h in ("00", "12"):
        an = deseason(s[h].reindex(columns=st.index))
        r = {}
        for p in prods:
            va = cov(p, deseason(pick[p].where(an.notnull())))
            d = np.array([ols_trend((va[c] - an[c]).values) for c in st.index])
            r[f"D_{p}"] = box_stats(d, boxes, wts, np.random.default_rng(SEED))
        out["by_hour"][h] = r
        print(h, "UTC", " ".join(f"D_{p} {r[f'D_{p}']['mean']:+.3f} [{r[f'D_{p}']['ci95'][0]:+.3f},{r[f'D_{p}']['ci95'][1]:+.3f}] n={r[f'D_{p}']['n_stations']}" for p in prods), flush=True)
    # combined anomalies (as main) for the median and the ratio
    an = pd.concat([deseason(s[h].reindex(columns=st.index)) for h in s]).groupby(level=0).mean().reindex(MONTHS)
    med = {}
    for p in prods:
        va = cov(p, deseason(pick[p].where(an.notnull())))
        d = pd.Series([ols_trend((va[c] - an[c]).values) for c in st.index], index=st.index)
        bm = d.groupby(boxes).mean().dropna()
        rng = np.random.default_rng(SEED)
        bs = [np.median(bm.values[rng.integers(0, len(bm), len(bm))]) for _ in range(NBOOT)]
        med[f"D_{p}"] = {"median_of_boxes": float(np.median(bm.values)), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
    out["median_of_boxes"] = med
    print("median:", {k: round(v["median_of_boxes"], 3) for k, v in med.items()}, flush=True)
    trop = (st.lat.abs() <= 30).values
    t2a = deseason(t2.where(an.notnull()))
    ts_tr = np.array([ols_trend(t2a[c].values) for c in st.index])
    sonde_tr = np.array([ols_trend(an[c].values) for c in st.index])
    ratio = {"t2m_trend_era5": box_stats(ts_tr[trop], boxes[trop], wts, np.random.default_rng(SEED)),
             "sonde_t700_trend": box_stats(sonde_tr[trop], boxes[trop], wts, np.random.default_rng(SEED))}
    for p in prods:
        va = cov(p, deseason(pick[p].where(an.notnull())))
        ratio[f"{p}_t700_trend"] = box_stats(np.array([ols_trend(va[c].values) for c in st.index])[trop], boxes[trop], wts, np.random.default_rng(SEED))
    tclim = float(np.nanmean(t2.where(an.notnull()).values[:, trop]))
    ratio["moist_adiabatic_dT700_dTs"] = float(moist_t700(tclim + 0.5) - moist_t700(tclim - 0.5))
    ratio["station_mean_t2m_K"] = tclim
    ts = ratio["t2m_trend_era5"]["mean"]
    ratio["observed_ratios"] = {k.replace("_trend", ""): ratio[k]["mean"] / ts for k in ratio if k.endswith("t700_trend")}
    out["tropical_amplification_lat30"] = ratio
    print("tropical ratios:", {k: round(v, 2) for k, v in ratio["observed_ratios"].items()}, "moist adiabat", round(ratio["moist_adiabatic_dT700_dTs"], 2), flush=True)
    (OD / f"sonde_t700_posthoc{tag}.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    posthoc() if "--posthoc" in sys.argv else main()
