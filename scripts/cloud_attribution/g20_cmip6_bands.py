"""G20: is the observed mid-latitude SW cloud darkening inside the CMIP6 forced-plus-internal range?
(pre-registered in docs/analysis_plan.md, "G20", 2026-11-10 08:45 UTC; sha256 in docs/prereg_hashes.txt)

Observed: CERES EBAF Ed4.2.1 zonal means. C = toa_sw_clr_t_mon - toa_sw_all_mon (= toa_cre_sw_mon, total-region clear sky;
positive trend = darkening), A = -toa_sw_all_mon (all-sky term), K = toa_sw_clr_t_mon (clear-sky term); C = K + A.
Models: CMIP6 rsutcs - rsut, -rsut, rsutcs from data/extract/cmip6_sw_zonal (scripts/acquisition/fetch_cmip6_zonal.py); historical joined to
the scenario (same member). Observations and models go through the same functions: band mean with sin-latitude overlap weights of
each latitude cell, monthly-climatology removal over the window, OLS slope per decade with the lag-1 CI of
darkening.stats.linear_trend. Window Jul 2003-Jun 2024 (252 months).
Statistics, decision rules and verification: see the G20 section of docs/analysis_plan.md.

Output: outputs/g20/cmip6_bands.json (+ run_log.json). Usage: python scripts/cloud_attribution/g20_cmip6_bands.py [--skip-2d]
(--skip-2d skips verification (ii), which re-reads two models' full 2-D fields from the Pangeo archive.)

--with-esgf (added 2026-11-10): the ssp245 one-member-per-model sample is extended by the models fetched from ESGF
(data/extract/cmip6_sw_zonal/SELECTION_ESGF.json, "added_models"; scripts/acquisition/fetch_cmip6_zonal.py --source esgf). Writes
outputs/g20/cmip6_bands_esgf.json and outputs/g20/esgf/run_log.json and leaves the default outputs untouched. sigma_int (the
Pangeo large ensembles), ssp370, ssp585 and piControl stay on the Pangeo sample; verification (ii) is run on the Pangeo models.
"""
import argparse, hashlib, json, sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats as sps

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
from g5_ccf_ensemble import TT0, TT1
from darkening.config import RAW, OUT, ROOT
from darkening.stats import linear_trend, deseasonalize, zone_weights
from darkening import runlog

ED = ROOT / "data" / "extract" / "cmip6_sw_zonal"
OD = OUT / "g20"
DECISION = {"40-60S": (-60.0, -40.0), "40-60N": (40.0, 60.0)}
DESCRIPTIVE = {"20S-20N": (-20.0, 20.0), "60S-60N": (-60.0, 60.0)}
BANDS = {**DECISION, **DESCRIPTIVE}
PROFILE = {f"{a}..{a + 10}": (float(a), float(a + 10)) for a in range(-90, 90, 10)}
NWIN = 252
START, END = pd.Period(TT0, "M"), pd.Period(TT1, "M")
COMPONENTS = ("C", "A", "K")
MIN_N = 15


# ------------------------------------------------------------------------------------------ shared numerics
def band_weights(latb, lo, hi):
    """Weight of each latitude cell in the band [lo, hi]: overlap of the cell with the band, in sin(latitude)."""
    a = np.maximum(np.deg2rad(latb[:, 0]), np.deg2rad(lo)); b = np.minimum(np.deg2rad(latb[:, 1]), np.deg2rad(hi))
    return np.clip(np.sin(b) - np.sin(a), 0.0, None)


def band_mean(z, latb, band):
    """z (time, lat) -> (time,) band mean; raises on non-finite input (FAILURES.md 2026-10-30)."""
    w = band_weights(latb, *band)
    if w.sum() <= 0:
        raise ValueError(f"band {band} not covered")
    sel = w > 0
    if not np.isfinite(z[:, sel]).all():
        raise ValueError("non-finite values inside band")
    return (z[:, sel].astype(np.float64) * w[sel]).sum(1) / w[sel].sum()


def window_index(year, month):
    ym = pd.PeriodIndex.from_fields(year=year, month=month, freq="M")
    return ym, (ym >= START) & (ym <= END)


def trend(series, year, month):
    """Deseasonalised OLS trend (per decade) of a monthly band-mean series over the window, via the repo's functions."""
    ym, w = window_index(year, month)
    if w.sum() != NWIN:
        raise ValueError(f"window has {w.sum()} of {NWIN} months")
    s = xr.DataArray(series[w], dims="time", coords={"time": ym[w].to_timestamp()})
    t = linear_trend(deseasonalize(s).values)
    return {"slope": float(t["slope"]), "ci95": float(t["ci95"])}


def slope_only(series, year, month):
    """OLS slope per decade of the deseasonalised window series; same as trend()["slope"] but without the lag-1 SE, which raises
    for a series with residual lag-1 autocorrelation near 1 (e.g. a tropical insolation series with a prescribed solar cycle:
    CMCC-CM2-SR5, CMCC-ESM2, FGOALS-f3-L in the 20S-20N and 60S-60N bands). Returns (slope, used_fallback)."""
    try:
        return trend(series, year, month)["slope"], False
    except ValueError as e:
        if "n_eff" not in str(e):
            raise
        ym, w = window_index(year, month)
        s = xr.DataArray(series[w], dims="time", coords={"time": ym[w].to_timestamp()})
        y = deseasonalize(s).values
        t = np.arange(y.size, dtype=float)
        return float(np.polyfit(t - t.mean(), y, 1)[0] * 120.0), True


def window_mean(series, year, month):
    ym, w = window_index(year, month)
    return float(series[w].mean())


def fields_of(d, normalised):
    """Dict of component zonal-mean fields (time, lat): C, A, K (optionally S-bar/S normalised, per latitude)."""
    rsut, rcs, rsdt = d["rsut"], d["rsutcs"], d["rsdt"]
    f = {"C": rcs - rsut, "A": -rsut, "K": rcs}
    if normalised:
        ym, w = window_index(d["year"], d["month"])
        mean_ins = rsdt[w].mean(0)
        with np.errstate(divide="ignore", invalid="ignore"):
            fac = np.where(rsdt > 0, mean_ins[None, :] / rsdt, np.nan)
        f = {k: v * fac for k, v in f.items()}
    return f


def band_results(d, bands, normalised=False):
    """{band: {comp: {slope, ci95, clim}}} for one dataset dict d (year, month, latb, rsut, rsutcs, rsdt)."""
    f = fields_of(d, normalised)
    out = {}
    for bn, b in bands.items():
        out[bn] = {}
        for c in COMPONENTS:
            s = band_mean(f[c], d["latb"], b)
            r = trend(s, d["year"], d["month"]); r["clim"] = window_mean(s, d["year"], d["month"])
            out[bn][c] = r
    return out


# ------------------------------------------------------------------------------------------ data access
def load_obs():
    f = sorted((RAW / "ceres_ebaf_ed4.2.1").glob("CERES_EBAF_Edition4.2.1_*.nc"))[0]
    eb = xr.open_dataset(f)
    t = pd.to_datetime(eb.time.values)
    lat = eb.lat.values.astype(float)
    assert np.allclose(np.diff(lat), 1.0) and abs(lat[0] + 89.5) < 1e-6
    zm = lambda v: eb[v].mean("lon").values.astype(np.float64)
    d = {"year": t.year.values, "month": t.month.values, "lat": lat, "latb": np.column_stack([lat - 0.5, lat + 0.5]),
         "rsut": zm("toa_sw_all_mon"), "rsutcs": zm("toa_sw_clr_t_mon"), "rsdt": zm("solar_mon"), "cre": zm("toa_cre_sw_mon"),
         "file": f.name}
    return d, eb


def load_member(model, member, scn):
    """Join historical + scenario files of one member. Returns (dict | None, defects list)."""
    defects, notes = [], []
    ph, ps = ED / f"{model}__{member}__historical.nc", ED / f"{model}__{member}__{scn}.nc"
    for p in (ph, ps):
        if not p.exists():
            return None, [f"file missing: {p.name}"]
    h, s = xr.open_dataset(ph), xr.open_dataset(ps)
    if not np.allclose(h.lat.values, s.lat.values):
        return None, ["latitudes differ between historical and scenario files"]
    if not np.allclose(h.lat_bnds.values, s.lat_bnds.values, atol=1e-3):
        notes.append("lat_bnds differ between historical and scenario stores (one lacks usable bounds); historical file's used")
    year = np.concatenate([h.year.values, s.year.values]).astype(int)
    month = np.concatenate([h.month.values, s.month.values]).astype(int)
    d = {"year": year, "month": month, "lat": h.lat.values, "latb": h.lat_bnds.values.astype(float),
         "lat_bnds_source": h.attrs["lat_bnds_source"], "notes": notes, "calendar": h.attrs["calendar"], "grid": h.attrs["grid_label"],
         "n_lon": int(h.attrs["n_lon"]), "attrs": {"hist": dict(h.attrs), "scn": dict(s.attrs)}}
    for v in ("rsut", "rsutcs", "rsdt"):
        d[v] = np.concatenate([h[v].values, s[v].values]).astype(np.float64)
    ym = year * 12 + month - 1
    if not np.all(np.diff(ym) >= 1):
        defects.append("time not monotonic after joining historical and scenario")
    pi = pd.PeriodIndex.from_fields(year=year, month=month, freq="M")
    need = pd.period_range("2003-01", TT1, freq="M")
    missing = need.difference(pi)
    if len(missing):
        defects.append(f"{len(missing)} months missing in Jan 2003-Jun 2024 (first {missing[0]}, last {missing[-1]})")
    nf = {v: int((~np.isfinite(d[v])).sum()) for v in ("rsut", "rsutcs", "rsdt")}
    if any(nf.values()):
        defects.append(f"non-finite zonal means {nf}")
    if not defects:
        for bn, b in DECISION.items():
            for v in ("rsut", "rsutcs"):  # reflected fluxes only: band-mean insolation legitimately exceeds 500 (40-60S, December)
                x = band_mean(d[v], d["latb"], b)
                if x.min() < 0 or x.max() > 500:
                    defects.append(f"band mean of {v} in {bn} outside 0-500 W m-2 ({x.min():.1f}..{x.max():.1f})")
    return d, defects


# ------------------------------------------------------------------------------------------ statistics
def describe(tm, tobs, sig_int):
    """Statistics of the one-member-per-model trends tm (dict model -> slope) against the observed slope."""
    v = np.array(list(tm.values()))
    n = v.size
    mmm, sd = float(v.mean()), float(v.std(ddof=1))
    r = {"N": n, "T_obs": tobs, "MMM": mmm, "SD": sd, "min": float(v.min()), "max": float(v.max()),
         "min_model": min(tm, key=tm.get), "max_model": max(tm, key=tm.get),
         "p90": float(np.percentile(v, 90)),
         "rank_from_top": int(1 + (v > tobs).sum()), "percentile_of_obs": float(100 * (v < tobs).mean()),
         "n_models_ge_obs": int((v >= tobs).sum()),
         "MMM_ci95": [mmm - 1.96 * sd / np.sqrt(n), mmm + 1.96 * sd / np.sqrt(n)]}
    r["sigma_int"] = sig_int["median"] if sig_int else None
    r["z"] = (tobs - mmm) / sig_int["median"] if sig_int and sig_int["median"] > 0 else None
    return r


def sigma_int(ens):
    """ens: {model: [member trends]} for large ensembles -> {per_model: {sd, n}, median}."""
    per = {m: {"sd": float(np.std(v, ddof=1)), "n": len(v), "mean": float(np.mean(v))} for m, v in ens.items() if len(v) >= 2}
    if not per:
        return None
    return {"per_model": per, "median": float(np.median([p["sd"] for p in per.values()])), "models": sorted(per)}


def pooled_share(ens, tobs):
    allv = np.array([x for v in ens.values() for x in v])
    return {"n_trends": int(allv.size), "n_ge_obs": int((allv >= tobs).sum()), "share_ge_obs": float((allv >= tobs).mean())} if allv.size else None


def decide(desc, n_ok):
    """Pre-registered verdicts (primary component C, raw, one member per model)."""
    if desc["N"] < MIN_N:
        return {"outside_range": "underpowered", "forced": "underpowered"}
    z, tobs = desc["z"], desc["T_obs"]
    if z is None:
        out = "undetermined (no large ensemble: sigma_int unavailable)"
    else:
        outside = tobs > desc["max"] and z > 2
        tail = tobs > desc["p90"] or z > 2
        out = "outside CMIP6" if outside else ("upper tail" if tail else "within CMIP6")
    lo, hi = desc["MMM_ci95"]
    if lo <= 0 <= hi or desc["MMM"] <= 0:
        forced = "no forced darkening"
    elif desc["MMM"] >= 0.5 * tobs:
        forced = "models simulate a forced darkening"
    else:
        forced = "weak forced darkening"
    return {"outside_range": out, "forced": forced}


def corr(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 5:
        return None
    pr, pp = sps.pearsonr(x[ok], y[ok]); sr, sp = sps.spearmanr(x[ok], y[ok])
    return {"n": int(ok.sum()), "pearson_r": float(pr), "pearson_p": float(pp), "spearman_rho": float(sr), "spearman_p": float(sp)}


# ------------------------------------------------------------------------------------------ scenario analysis
def analyse_scenario(scn, sel, obs, obs_res, obs_res_norm, log):
    """Everything for one scenario. Returns a result dict."""
    models = sel["scenarios"][scn]
    prim, ens, drops, mem_res = {}, {}, [], {}
    primary_data = {}
    for model, v in sorted(models.items()):
        d, defects = load_member(model, v["primary"], scn)
        if defects:
            drops.append({"model": model, "member": v["primary"], "reasons": defects}); continue
        try:
            r = band_results(d, {**BANDS, **PROFILE})
            rn = band_results(d, DECISION, normalised=True)
        except ValueError as e:
            drops.append({"model": model, "member": v["primary"], "reasons": [str(e)]}); continue
        prim[model] = {"member": v["primary"], "res": r, "res_norm": rn, "calendar": d["calendar"], "grid": d["grid"],
                       "lat_bnds_source": d["lat_bnds_source"], "n_lat": int(d["lat"].size)}
        # verification (iii): global-mean rsdt and rsdt trends
        ym, w = window_index(d["year"], d["month"])
        wl = band_weights(d["latb"], -90, 90)
        g = float(((d["rsdt"][w] * wl).sum(1) / wl.sum()).mean())
        rt = {bn: slope_only(band_mean(d["rsdt"], d["latb"], b), d["year"], d["month"]) for bn, b in BANDS.items()}
        prim[model]["rsdt_check"] = {"global_mean_rsdt": g, "global_ok": bool(340.0 <= g <= 341.5),
                                     "band_trend": {bn: x[0] for bn, x in rt.items()}}
        if any(x[1] for x in rt.values()):  # key present only when the fallback was needed (never on the Pangeo sample)
            prim[model]["rsdt_check"]["slope_without_se_bands"] = [bn for bn, x in rt.items() if x[1]]
        prim[model]["rsdt_check"]["trend_ok"] = {bn: bool(abs(x) < 0.05) for bn, x in prim[model]["rsdt_check"]["band_trend"].items()
                                                  if bn in DECISION}
    # large ensembles: every common member passing the defect checks
    ens_drops, ens_trends = [], {}
    for model, v in sorted(models.items()):
        if not v["large"]:
            continue
        ens_trends[model] = {}
        for mem in v["common"]:
            d, defects = load_member(model, mem, scn)
            if defects:
                ens_drops.append({"model": model, "member": mem, "reasons": defects}); continue
            try:
                ens_trends[model][mem] = {"raw": band_results(d, BANDS), "norm": band_results(d, DECISION, normalised=True)}
            except ValueError as e:
                ens_drops.append({"model": model, "member": mem, "reasons": [str(e)]})
    res = {"scenario": scn, "models_in_selection": sorted(models), "models_used": sorted(prim), "N": len(prim),
           "dropped_models": drops, "dropped_ensemble_members": ens_drops,
           "per_model": {m: {"member": p["member"], "calendar": p["calendar"], "grid": p["grid"], "lat_bnds_source": p["lat_bnds_source"],
                             "n_lat": p["n_lat"],
                             **{bn: {c: p["res"][bn][c] for c in COMPONENTS} for bn in BANDS}} for m, p in prim.items()},
           "ensembles": {m: {"members": sorted(t), "n": len(t)} for m, t in ens_trends.items()},
           "bands": {}, "bands_normalised": {}, "verification_iii": {}}
    for mode, key, rkey, orr in (("raw", "bands", "res", obs_res), ("normalised", "bands_normalised", "res_norm", obs_res_norm)):
        bset = BANDS if mode == "raw" else DECISION
        for bn in bset:
            res[key][bn] = {}
            for c in COMPONENTS:
                tm = {m: p[rkey][bn][c]["slope"] for m, p in prim.items()}
                if not tm:
                    continue
                tobs = orr[bn][c]["slope"]
                ensv = {m: [t["raw" if mode == "raw" else "norm"][bn][c]["slope"] for t in tt.values()] for m, tt in ens_trends.items()}
                sig = sigma_int(ensv)
                dsc = describe(tm, tobs, sig)
                dsc["T_obs_ci95"] = orr[bn][c]["ci95"]
                dsc["per_model"] = tm
                dsc["sigma_int_detail"] = sig
                dsc["pooled_large_ensemble"] = pooled_share(ensv, tobs)
                if bn in DECISION and c == "C":
                    dsc["decision"] = decide(dsc, len(tm))
                res[key][bn][c] = dsc
    res["verification_iii"] = {"models_failing": {m: p["rsdt_check"] for m, p in prim.items()
                                                  if not p["rsdt_check"]["global_ok"] or not all(p["rsdt_check"]["trend_ok"].values())},
                               "all": {m: p["rsdt_check"] for m, p in prim.items()}}
    # not pre-registered: the decision again without the models that fail verification (iii)
    fail = set(res["verification_iii"]["models_failing"])
    res["sensitivity_excluding_check_iii_failures"] = {"excluded": sorted(fail), "bands": {}}
    for bn in DECISION:
        tm = {m: p["res"][bn]["C"]["slope"] for m, p in prim.items() if m not in fail}
        if len(tm) >= 2:
            sig = res["bands"][bn]["C"]["sigma_int_detail"]
            dsc = describe(tm, obs_res[bn]["C"]["slope"], sig)
            dsc["decision"] = decide(dsc, len(tm))
            res["sensitivity_excluding_check_iii_failures"]["bands"][bn] = dsc
    return res, prim, ens_trends


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-2d", action="store_true")
    ap.add_argument("--with-esgf", action="store_true", help="extend the ssp245 sample by the ESGF-fetched models (writes cmip6_bands_esgf.json)")
    a = ap.parse_args()
    od = OD / "esgf" if a.with_esgf else OD  # run-log directory
    od.mkdir(parents=True, exist_ok=True)
    sel = json.loads((ED / "SELECTION.json").read_text())
    sel245 = sel
    esgf_models = {}
    if a.with_esgf:
        esgf_sel_p = ED / "SELECTION_ESGF.json"
        esgf_models = json.loads(esgf_sel_p.read_text())["added_models"]
        sel245 = json.loads(json.dumps(sel))
        for m, v in esgf_models.items():
            if m in sel245["scenarios"]["ssp245"]:
                raise SystemExit(f"{m} is already in the Pangeo ssp245 sample")
            sel245["scenarios"]["ssp245"][m] = {"common": [v["member"]], "primary": v["member"], "large": False, "source": "esgf"}
    obs, eb = load_obs()
    obs_res = band_results(obs, {**BANDS, **PROFILE}); obs_res_norm = band_results(obs, DECISION, normalised=True)
    out = {"window": [TT0, TT1], "n_months": NWIN, "observed": {"source": obs["file"], "raw": obs_res, "normalised": obs_res_norm}}
    if a.with_esgf:
        out["esgf_extension"] = {
            "added_models_ssp245": esgf_models, "selection_file": "data/extract/cmip6_sw_zonal/SELECTION_ESGF.json",
            "selection_file_sha256": hashlib.sha256(esgf_sel_p.read_bytes()).hexdigest(),
            "scope": "ssp245 one-member-per-model sample = Pangeo models + ESGF models (one member each, large=False). sigma_int is the "
                     "median SD of the Pangeo large ensembles, unchanged; ssp370, ssp585 and piControl are the Pangeo sample only.",
            "decision_rules": "as registered, applied by the unchanged code to the larger N"}
    # verification (i): C two ways
    chk = {}
    for bn, b in BANDS.items():
        s1 = trend(band_mean(obs["cre"], obs["latb"], b), obs["year"], obs["month"])["slope"]
        s2 = trend(band_mean(obs["rsutcs"] - obs["rsut"], obs["latb"], b), obs["year"], obs["month"])["slope"]
        zw = zone_weights(xr.DataArray(obs["lat"], dims="lat"))
        sel_b = (obs["lat"] >= b[0]) & (obs["lat"] <= b[1])
        s3 = trend(((obs["rsutcs"] - obs["rsut"])[:, sel_b] * zw.values[sel_b]).sum(1) / zw.values[sel_b].sum(), obs["year"], obs["month"])["slope"]
        chk[bn] = {"from_toa_cre_sw_mon": s1, "from_clr_t_minus_all": s2, "abs_diff": abs(s1 - s2), "ok_lt_0.01": bool(abs(s1 - s2) < 0.01),
                   "with_repo_WGS84_zone_weights": s3, "abs_diff_sinlat_vs_WGS84": abs(s2 - s3)}
    out["verification_i"] = chk
    wl = band_weights(obs["latb"], -90, 90)
    ym_o, w_o = window_index(obs["year"], obs["month"])
    out["verification_iii_observed_solar"] = {  # EBAF solar_mon, for comparison with the model rsdt checks
        "global_mean": float(((obs["rsdt"][w_o] * wl).sum(1) / wl.sum()).mean()),
        "band_trend": {bn: trend(band_mean(obs["rsdt"], obs["latb"], b), obs["year"], obs["month"])["slope"] for bn, b in BANDS.items()}}
    out["scenarios"] = {}
    prim245 = ens245 = None
    for scn in ("ssp245", "ssp370", "ssp585"):
        if not (ED / "SELECTION.json").exists():
            continue
        ssel = sel245 if scn == "ssp245" else sel
        have = [m for m in ssel["scenarios"][scn] if (ED / f"{m}__{ssel['scenarios'][scn][m]['primary']}__{scn}.nc").exists()]
        if not have:
            out["scenarios"][scn] = {"status": "no files fetched"}; continue
        r, prim, ens = analyse_scenario(scn, ssel, obs, obs_res, obs_res_norm, None)
        out["scenarios"][scn] = r
        if scn == "ssp245":
            prim245, ens245 = prim, ens
    # secondary: CanESM5 physics versions separately (not pre-registered; sigma_int sensitivity)
    if ens245:
        sub = {}
        for model, tt in ens245.items():
            for bn in DECISION:
                for c in COMPONENTS:
                    for ph in ("p1", "p2"):
                        v = [t[bn][c]["slope"] for mem, t0 in tt.items() if f"{ph}f" in mem for t in [t0["raw"]]]
                        if len(v) >= 2:
                            sub.setdefault(model, {}).setdefault(bn, {}).setdefault(c, {})[ph] = {"n": len(v), "sd": float(np.std(v, ddof=1)), "mean": float(np.mean(v))}
        out["ssp245_ensemble_by_physics_version"] = sub
    # piControl, descriptive tables, correlations, verification (ii)
    out["piControl"] = analyse_picontrol(sel, obs_res)
    if "summary" in out["piControl"] and out["scenarios"].get("ssp245", {}).get("bands"):
        for bn, cc in out["piControl"]["summary"].items():  # derived, not pre-registered: z with the piControl SD in place of sigma_int
            for c, r in cc.items():
                b = out["scenarios"]["ssp245"]["bands"][bn][c]
                r["z_obs_minus_MMM_over_median_piControl_sd"] = (b["T_obs"] - b["MMM"]) / r["median_sd"]
    if prim245:
        out["descriptive"] = descriptive(out, prim245, obs_res)
        out["exploratory_correlations"] = correlations(prim245)
    if not a.skip_2d and prim245:
        out["verification_ii"] = verify_2d({m: p for m, p in prim245.items() if m not in esgf_models}, sel)
    if a.with_esgf and prim245:
        out["posthoc_joint_counts_C_raw"] = joint_counts(prim245, obs_res, esgf_models)
    name = "cmip6_bands_esgf.json" if a.with_esgf else "cmip6_bands.json"
    (OD / name).write_text(json.dumps(out, indent=1, default=float))
    runlog.write(od, {"cmip6_zonal": str(ED.relative_to(ROOT)), "ebaf": obs["file"], "zelinka_ecs": "data/raw/zelinka_ecs/cmip56_forcing_feedback_ecs.json"})
    print("wrote", OD / name)


def analyse_picontrol(sel, obs_res):
    """SD of 252-month trends in segments starting every 120 months, first 500 years per model (secondary)."""
    per = {}
    files = sorted(ED.glob("*__piControl.nc"))
    if not files:
        return {"status": "not run (no piControl files)"}
    for p in files:
        d = xr.open_dataset(p)
        year, month = d.year.values.astype(int), d.month.values.astype(int)
        ym = year * 12 + month - 1
        defects = []
        if not np.all(np.diff(ym) == 1):
            defects.append("piControl months not consecutive")
        if d.sizes["time"] < 400 * 12:  # first 500 years requested; a store with 499 years (CESM2-WACCM) is used, < 400 is dropped
            defects.append(f"only {d.sizes['time']} months")
        latb = d.lat_bnds.values.astype(float)
        rsut, rcs = d.rsut.values.astype(np.float64), d.rsutcs.values.astype(np.float64)
        if not (np.isfinite(rsut).all() and np.isfinite(rcs).all()):
            defects.append("non-finite values")
        if defects:
            per[d.attrs["model"]] = {"dropped": defects}; continue
        n = d.sizes["time"]
        fake_y = 1700 + np.arange(n) // 12; fake_m = np.arange(n) % 12 + 1  # arbitrary pandas-safe dates; only month-of-year matters
        r = {}
        for bn in DECISION:
            for c, series in (("C", rcs - rsut), ("A", -rsut), ("K", rcs)):
                s = band_mean(series, latb, DECISION[bn])
                tr = []
                for s0 in range(0, n - NWIN + 1, 120):
                    seg = xr.DataArray(s[s0:s0 + NWIN], dims="time", coords={"time": pd.PeriodIndex.from_fields(year=fake_y[s0:s0 + NWIN], month=fake_m[s0:s0 + NWIN], freq="M").to_timestamp()})
                    tr.append(float(linear_trend(deseasonalize(seg).values)["slope"]))
                r.setdefault(bn, {})[c] = {"n_segments": len(tr), "sd": float(np.std(tr, ddof=1)), "mean": float(np.mean(tr)), "trends": tr}
        per[d.attrs["model"]] = {"member": d.attrs["member"], "bands": r, "months": int(n)}
    ok = {m: v for m, v in per.items() if "bands" in v}
    summ = {}
    for bn in DECISION:
        for c in COMPONENTS:
            sds = [v["bands"][bn][c]["sd"] for v in ok.values()]
            allt = np.concatenate([v["bands"][bn][c]["trends"] for v in ok.values()]) if ok else np.array([])
            tobs = obs_res[bn][c]["slope"]
            if ok:
                summ.setdefault(bn, {})[c] = {"median_sd": float(np.median(sds)), "n_models": len(ok), "pooled_n_segments": int(allt.size),
                                              "pooled_sd": float(np.std(allt, ddof=1)), "pooled_share_abs_ge_obs": float((np.abs(allt) >= abs(tobs)).mean()),
                                              "pooled_share_ge_obs": float((allt >= tobs).mean())}
    return {"status": f"{len(ok)} models", "per_model": {m: ({"member": v["member"], "months": v["months"], **{bn: {c: {k: x for k, x in vv.items() if k != "trends"} for c, vv in v["bands"][bn].items()} for bn in v["bands"]}} if "bands" in v else v) for m, v in per.items()},
            "summary": summ}


def joint_counts(prim, obs_res, esgf_models):
    """POST-HOC (not pre-registered): models whose C trends (raw, ssp245, one member) are at or above the observed ones in both
    decision bands, and models whose two-band mean is at or above the observed two-band mean. All models and Pangeo-only."""
    bs = list(DECISION)
    to = {b: obs_res[b]["C"]["slope"] for b in bs}
    mo = float(np.mean(list(to.values())))
    res = {"label": "post-hoc, not pre-registered", "observed_C_trend": to, "observed_two_band_mean": mo}
    for lab, keep in (("all_models", lambda m: True), ("pangeo_models_only", lambda m: m not in esgf_models),
                      ("esgf_models_only", lambda m: m in esgf_models)):
        ms = sorted(m for m in prim if keep(m))
        t = {m: {b: prim[m]["res"][b]["C"]["slope"] for b in bs} for m in ms}
        both = [m for m in ms if all(t[m][b] >= to[b] for b in bs)]
        mean2 = {m: float(np.mean(list(t[m].values()))) for m in ms}
        ge = [m for m in ms if mean2[m] >= mo]
        res[lab] = {"N": len(ms), "n_both_bands_ge_obs": len(both), "models_both_bands_ge_obs": both,
                    "n_two_band_mean_ge_obs_mean": len(ge), "models_two_band_mean_ge_obs_mean": ge,
                    "n_ge_obs_by_band": {b: int(sum(t[m][b] >= to[b] for m in ms)) for b in bs},
                    "two_band_mean_per_model": mean2}
    return res


def descriptive(out, prim, obs_res):
    """Zonal profile of C trends (10 deg bands) and climatological band-mean C against EBAF."""
    prof = {}
    for pn in PROFILE:
        v = np.array([p["res"][pn]["C"]["slope"] for p in prim.values()])
        prof[pn] = {"obs": obs_res[pn]["C"]["slope"], "obs_ci95": obs_res[pn]["C"]["ci95"], "MMM": float(v.mean()), "min": float(v.min()),
                    "max": float(v.max()), "sd": float(v.std(ddof=1)), "N": int(v.size)}
    clim = {}
    for bn in BANDS:
        c = {m: p["res"][bn]["C"]["clim"] for m, p in prim.items()}
        o = obs_res[bn]["C"]["clim"]
        clim[bn] = {"EBAF": o, "per_model": c, "model_minus_EBAF": {m: x - o for m, x in c.items()},
                    "MMM_minus_EBAF": float(np.mean(list(c.values())) - o)}
    return {"zonal_profile_C_trend_by_10deg": prof, "climatological_band_mean_C": clim}


def correlations(prim):
    """Exploratory: across-model correlation of T_m with Zelinka's ECS and SW cloud feedback."""
    p = RAW / "zelinka_ecs" / "cmip56_forcing_feedback_ecs.json"
    if not p.exists():
        return {"status": "not run: Zelinka table not downloaded"}
    z = json.loads(p.read_text())
    tab, unmatched, variant_used = {}, [], {}
    for m, pr in prim.items():
        v = z["CMIP6"].get(m)
        if not v:
            unmatched.append(m); continue
        mem = pr["member"] if pr["member"] in v else sorted(v)[0]
        variant_used[m] = {"used": mem, "primary_member": pr["member"], "same_variant": mem == pr["member"]}
        tab[m] = v[mem]
    res = {"status": "exploratory, not pre-registered as a test", "table_version": z["metadata"]["version"],
           "table_date_modified": z["metadata"]["date_modified"], "unmatched_models": unmatched, "variant_used": variant_used, "bands": {}}
    for bn in DECISION:
        res["bands"][bn] = {}
        for c in COMPONENTS:
            ms = [m for m in prim if m in tab]
            t = [prim[m]["res"][bn][c]["slope"] for m in ms]
            res["bands"][bn][c] = {"ECS": corr(t, [tab[m]["ECS"] for m in ms]), "SWCLD": corr(t, [tab[m]["SWCLD"] for m in ms]),
                                   "ERF2x": corr(t, [tab[m]["ERF2x"] for m in ms])}
    return res


def verify_2d(prim, sel):
    """Verification (ii): for two models, band means (and the C trend) re-derived from the full 2-D fields with explicit areas."""
    from fetch_cmip6_zonal import _open, _year_month, WIN
    R = 6.371e6
    picks, seen = [], set()
    for want in ("360_day", "noleap"):  # one of each non-standard calendar, if present, else the first models
        for m, p in sorted(prim.items()):
            if p["calendar"] == want and m not in seen:
                picks.append(m); seen.add(m); break
    for m in sorted(prim):
        if len(picks) >= 2:
            break
        if m not in seen:
            picks.append(m); seen.add(m)
    result = {}
    for m in picks:
        d, _ = load_member(m, prim[m]["member"], "ssp245")
        stores = {}
        for part, exp in (("hist", "historical"), ("scn", "ssp245")):
            at = d["attrs"][part]
            stores[exp] = json.loads(at["source_stores"])
        full = {v: [] for v in ("rsut", "rsutcs", "rsdt")}; ys, ms = [], []
        for exp, urls in stores.items():
            dss = {v: _open(u) for v, u in urls.items()}
            y, mo, cal, _ = _year_month(dss["rsut"])
            ym = y * 12 + mo - 1
            y0, m0, y1, m1 = WIN["historical" if exp == "historical" else "scenario"]
            idx = np.where((ym >= y0 * 12 + m0 - 1) & (ym <= y1 * 12 + m1 - 1))[0]
            i0, i1 = int(idx[0]), int(idx[-1]) + 1
            for v in full:
                full[v].append(np.asarray(dss[v][v].isel(time=slice(i0, i1)).values, np.float64))
            ys.append(y[i0:i1]); ms.append(mo[i0:i1])
            lat = dss["rsut"]["lat"].values.astype(float); lonb = None
            if "lon_bnds" in dss["rsut"]:
                lonb = np.asarray(dss["rsut"]["lon_bnds"].values, float)
            lon = dss["rsut"]["lon"].values.astype(float)
        year, month = np.concatenate(ys), np.concatenate(ms)
        order = np.argsort(lat)
        latb = d["latb"]                                   # ascending, identical to the stored zonal file
        dlon = np.abs(lonb[:, 1] - lonb[:, 0]) if lonb is not None else np.full(lon.size, 360.0 / lon.size)
        dlon = np.where(dlon > 180, 360 - dlon, dlon)
        fld = {v: np.concatenate(full[v])[:, order, :] for v in full}
        assert fld["rsut"].shape[0] == d["year"].size and np.array_equal(year, d["year"]) and np.array_equal(month, d["month"])
        cmp_ = {}
        for bn, b in {**DECISION, "global": (-90.0, 90.0)}.items():
            wlat = band_weights(latb, *b)                                  # sin-lat overlap per latitude cell
            area = R ** 2 * np.deg2rad(dlon)[None, :] * wlat[:, None]     # m2 of each cell inside the band
            bm = lambda x: (x * area[None]).sum((1, 2)) / area.sum()
            two = {"rsut": bm(fld["rsut"]), "rsutcs": bm(fld["rsutcs"]), "rsdt": bm(fld["rsdt"])}
            zon = {v: band_mean(d[v], d["latb"], b) for v in two}
            cmp_[bn] = {v: {"max_abs_diff": float(np.abs(two[v] - zon[v]).max())} for v in two}
            if bn in DECISION:
                t2 = trend(two["rsutcs"] - two["rsut"], d["year"], d["month"])["slope"]
                t1 = trend(zon["rsutcs"] - zon["rsut"], d["year"], d["month"])["slope"]
                cmp_[bn]["C_trend_2d"] = t2; cmp_[bn]["C_trend_zonal_file"] = t1; cmp_[bn]["C_trend_abs_diff"] = abs(t2 - t1)
        result[m] = {"member": prim[m]["member"], "calendar": prim[m]["calendar"], "n_months": int(year.size), "comparison": cmp_}
    return result


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    main()
