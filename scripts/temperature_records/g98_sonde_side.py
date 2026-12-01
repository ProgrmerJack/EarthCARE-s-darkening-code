"""G98 (docs/analysis_plan.md, pre-registered 2026-11-27T12:08:10Z; sha256 in docs/prereg_hashes.txt): is the late-2017 product -
radiosonde T700 step a change in the radiosondes? Arms A (day vs night) and B (warm vs cold stations); arm C (sonde type) and D
(RHARM) run only if their data exist (see the registration).
.venv/bin/python scripts/temperature_records/g98_sonde_side.py -> outputs/g98/result.json (+ run_log.json)
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g6_sonde_t700 as g6  # noqa: E402
from g95_sounder_bias import setup, prod_anom, network, fit_step  # noqa: E402
from darkening.config import OUT  # noqa: E402
from darkening import runlog  # noqa: E402

OD = OUT / "g98"; NSUR, SEED = 2000, 98
PRODS = ("era5", "merra2", "jra3q", "airs", "climcaps")
K17 = list(g6.MONTHS.strftime("%Y-%m")).index("2017-11")


def sur_p(y, rng):
    t = np.arange(len(y)) / 120.0; ok = np.isfinite(y)
    r = y[ok] - np.polyval(np.polyfit(t[ok], y[ok], 1), t[ok])
    r1 = float(np.corrcoef(r[:-1], r[1:])[0, 1]); sd = float(r.std())
    s, tt = fit_step(y, K17)
    e = np.empty((NSUR, len(y))); e[:, 0] = rng.standard_normal(NSUR)
    for i in range(1, len(y)):
        e[:, i] = r1 * e[:, i - 1] + np.sqrt(1 - r1 ** 2) * rng.standard_normal(NSUR)
    sur = np.where(ok, e * sd, np.nan)
    p = float(np.mean([abs(fit_step(x, K17)[1]) >= abs(tt) for x in sur]))
    return {"step_K": s, "t": tt, "p_surrogate": p, "lag1": r1}


def class_anom(s, st, cls):
    """Sonde anomaly frame using only the station-hours whose class is True (per-hour deseasonalised, averaged over hours)."""
    parts = []
    for h in s:
        a = g6.deseason(s[h].reindex(columns=st.index))
        parts.append(a.loc[:, cls[h]].reindex(columns=st.index))
    return pd.concat(parts).groupby(level=0).mean().reindex(g6.MONTHS)


def main():
    OD.mkdir(parents=True, exist_ok=True)
    st, boxes, wts, an, fields = setup()
    s = g6.sonde_t700()
    rng = np.random.default_rng(SEED)
    res = {"registration": "G98", "verification": {}}
    e5 = network(prod_anom(fields, "era5", st, an) - an, boxes, wts)
    s_e5 = fit_step(e5, K17)[0]
    res["verification"]["v1_era5_all_step"] = s_e5; res["verification"]["v1_pass"] = abs(s_e5 - 0.073) <= 0.005
    # arm A classes
    lon = st.lon.values % 360
    loc = {h: (int(h) + lon / 15.0) % 24 for h in s}
    day = {h: (loc[h] >= 9) & (loc[h] <= 15) for h in s}
    night = {h: (loc[h] >= 21) | (loc[h] <= 3) for h in s}
    an_d, an_n = class_anom(s, st, day), class_anom(s, st, night)
    has = lambda a: a.notna().sum() >= 24
    cnt = {k: {"stations": int(has(a).sum()), "boxes": int(len(np.unique(boxes[has(a).values])))} for k, a in (("day", an_d), ("night", an_n))}
    res["verification"]["v3_counts"] = cnt
    res["verification"]["v3_pass"] = all(v["stations"] >= 100 and v["boxes"] >= 50 for v in cnt.values())
    # v2: injected +0.1 K day-only sonde step
    inj = {}
    for h in s:
        x = s[h].copy(); x.loc[x.index >= g6.MONTHS[K17]] += 0.1; inj[h] = x
    an_d_inj = class_anom(inj, st, day)
    dn = lambda ad, p: network(prod_anom(fields, p, st, ad) - ad, boxes, wts) - network(prod_anom(fields, p, st, an_n) - an_n, boxes, wts)
    v2 = fit_step(dn(an_d_inj, "era5"), K17)[0] - fit_step(dn(an_d, "era5"), K17)[0]
    res["verification"]["v2_injected_recovered"] = v2; res["verification"]["v2_pass"] = abs(v2 + 0.1) <= 0.02
    if not all(v for k, v in res["verification"].items() if k.endswith("_pass")):
        res["stopped"] = "verification failed"; (OD / "result.json").write_text(json.dumps(res, indent=1, default=float))
        print(json.dumps(res, indent=1, default=float)); return
    A = {}
    for p in PRODS:
        sd = network(prod_anom(fields, p, st, an_d) - an_d, boxes, wts); sn = network(prod_anom(fields, p, st, an_n) - an_n, boxes, wts)
        A[p] = {"day": sur_p(sd, rng), "night": sur_p(sn, rng), "day_minus_night": sur_p(sd - sn, rng)}
    dmn = A["era5"]["day_minus_night"]
    A["signature"] = bool(abs(dmn["step_K"]) >= 0.5 * abs(s_e5) and dmn["p_surrogate"] < 0.05)
    A["signature_sign_creates_positive_step"] = bool(dmn["step_K"] > 0)
    # arm B
    clim = pd.concat([s[h].reindex(columns=st.index) for h in s]).mean() - 273.15
    warm, cold = (clim > 2).values, (clim < -2).values
    B = {"n_warm": int(warm.sum()), "n_cold": int(cold.sum())}
    for p in PRODS:
        D = prod_anom(fields, p, st, an) - an
        w, c = network(D, boxes, wts, warm), network(D, boxes, wts, cold)
        B[p] = {"warm": sur_p(w, rng), "cold": sur_p(c, rng), "cold_minus_warm": sur_p(c - w, rng)}
    cmw = B["era5"]["cold_minus_warm"]
    B["signature"] = bool(cmw["step_K"] <= -0.5 * abs(s_e5) and cmw["p_surrogate"] < 0.05)
    B["any_significant_cold_minus_warm_step_era5"] = bool(cmw["p_surrogate"] < 0.05)
    res.update({"era5_all_step": s_e5, "A_day_night": A, "B_temperature_class": B})
    c_path = OD / "arm_c.json"
    res["C_sonde_type"] = json.loads(c_path.read_text()) if c_path.exists() else "not available (see registration)"
    res["D_rharm"] = "not available: CDS licence for insitu-observations-igra-baseline-network not accepted"
    sig = [A["signature"] and A["signature_sign_creates_positive_step"], B["signature"] and False]
    # B's predicted signature (cold-class step down) would make product - sonde step negative there: it can mask, not create, a positive step
    res["decision"] = "A sonde-side change explains the step" if any(sig) else "No sonde-side signature"
    res["notes"] = {"A_masks_not_creates": bool(A["signature"] and not A["signature_sign_creates_positive_step"]),
                    "B_masks_not_creates": bool(B["signature"])}
    (OD / "result.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))
    runlog.write(OD, {"inputs": ["outputs/g6/sonde_t700.json", "IGRA2 700 hPa 00/12 UTC", "G6 product T700"]}, {"seed": SEED})



def posthoc():
    """Post hoc (after the G98 review, 2026-11-27): the day - night contrast on a common station-month mask, so that the product
    cancels exactly and the contrast is purely sonde-side; plus the product-only part of the registered contrast, and power."""
    st, boxes, wts, an, fields = setup()
    s = g6.sonde_t700(); rng = np.random.default_rng(SEED + 1)
    lon = st.lon.values % 360; loc = {h: (int(h) + lon / 15.0) % 24 for h in s}
    an_d = class_anom(s, st, {h: (loc[h] >= 9) & (loc[h] <= 15) for h in s})
    an_n = class_anom(s, st, {h: (loc[h] >= 21) | (loc[h] <= 3) for h in s})
    both = an_d.notna() & an_n.notna()
    keep = both.sum() >= 24
    sonde_only = network((an_n - an_d).where(both), boxes, wts, keep.values)
    pe = prod_anom(fields, "era5", st, an)
    prod_only = network(pe.where(an_d.notna()), boxes, wts) - network(pe.where(an_n.notna()), boxes, wts)
    r = {"label": "post hoc", "n_stations_common": int(keep.sum()), "n_boxes_common": int(len(np.unique(boxes[keep.values]))),
         "sonde_only_day_minus_night_common_mask": sur_p(sonde_only, rng),
         "product_only_part_of_registered_contrast_era5": sur_p(prod_only, rng)}
    se = abs(r["sonde_only_day_minus_night_common_mask"]["step_K"] / r["sonde_only_day_minus_night_common_mask"]["t"])
    r["mde_80pct_power_K"] = 2.8 * se
    (OD / "posthoc.json").write_text(json.dumps(r, indent=1, default=float)); print(json.dumps(r, indent=1, default=float))


def arm_c():
    """Arm C: stations classed by the WMO radiosonde type (CUON sensor_id) in 2016-11..2017-04 vs 2018-05..2018-10 (modal non-NA
    code per window); changed vs unchanged; product - raw sonde steps at 2017-11 per class (ERA5 primary)."""
    import collections, xarray as xr
    st, boxes, wts, an, fields = setup(); rng = np.random.default_rng(SEED + 2)
    src = OUT.parent / "data" / "extract" / "cuon_t700_sensor"
    def modal(months):
        c = collections.defaultdict(collections.Counter)
        for m in months:
            d = xr.open_dataset(src / f"cuon_t700_{m}.nc")
            for sid, code in zip(d.primary_station_id.values, d.sensor_id.values):
                if code != "NA":
                    c[str(sid)[-5:]][str(code)] += 1
        return {k: v.most_common(1)[0][0] for k, v in c.items()}
    w1 = modal([f"2016-{m}" for m in ("11", "12")] + [f"2017-{m:02d}" for m in range(1, 5)])
    w2 = modal([f"2018-{m:02d}" for m in range(5, 11)])
    wmo = np.array([i[-5:] for i in st.index])
    t1 = np.array([w1.get(k) for k in wmo], dtype=object); t2 = np.array([w2.get(k) for k in wmo], dtype=object)
    both = np.array([a is not None and b is not None for a, b in zip(t1, t2)])
    changed = both & (t1 != t2); unchanged = both & (t1 == t2)
    trans = collections.Counter(f"{a}->{b}" for a, b, c in zip(t1, t2, changed) if c)
    s_all = fit_step(network(prod_anom(fields, "era5", st, an) - an, boxes, wts), K17)[0]
    r = {"n_changed": int(changed.sum()), "n_unchanged": int(unchanged.sum()), "n_untyped": int((~both).sum()),
         "top_transitions": trans.most_common(12), "era5_all_step": s_all}
    for p_ in PRODS:
        D = prod_anom(fields, p_, st, an) - an
        c, u = network(D, boxes, wts, changed), network(D, boxes, wts, unchanged)
        r[p_] = {"changed": sur_p(c, rng), "unchanged": sur_p(u, rng), "changed_minus_unchanged": sur_p(c - u, rng)}
    e = r["era5"]
    r["signature"] = bool(e["changed_minus_unchanged"]["step_K"] >= 0.5 * abs(s_all) and e["changed_minus_unchanged"]["p_surrogate"] < 0.05
                          and e["unchanged"]["p_surrogate"] >= 0.05)
    r["unchanged_era5_step_significant"] = bool(e["unchanged"]["p_surrogate"] < 0.05)
    (OD / "arm_c.json").write_text(json.dumps(r, indent=1, default=float)); print(json.dumps(r, indent=1, default=float))


def rharm_monthly():
    """RHARM (Zenodo 5524729) 700 hPa homogenised temperature (temp_h) -> monthly mean per station and hour (00/12 UTC),
    at least 10 soundings per month; written to data/extract/rharm_t700/monthly.parquet."""
    import zipfile, io
    dst = OUT.parent / "data" / "extract" / "rharm_t700"; dst.mkdir(parents=True, exist_ok=True)
    out = dst / "monthly.parquet"
    if out.exists():
        return pd.read_parquet(out)
    z = zipfile.ZipFile(OUT.parent / "data" / "raw" / "rharm_zenodo" / "climate_zones_2021.zip")
    parts = []
    for zone in ("NH", "SH", "EQUATOR", "NORTH_POLE", "SOUTH_POLE"):
        with z.open(f"climate_zones_2021/{zone}/{zone}_70000.0.csv") as f:
            for ch in pd.read_csv(f, usecols=["date_of_observation", "temp_h", "idstation"], chunksize=2_000_000, dtype=str):
                ch = ch[ch.date_of_observation.str[:4] >= "2003"]
                if ch.empty:
                    continue
                t = pd.to_numeric(ch.temp_h, errors="coerce")
                df = pd.DataFrame({"id": ch.idstation.str.strip(), "month": ch.date_of_observation.str[:7],
                                   "hour": ch.date_of_observation.str[11:13], "t": t}).dropna()
                parts.append(df.groupby(["id", "month", "hour"]).t.agg(["sum", "count"]))
    g = pd.concat(parts).groupby(level=[0, 1, 2]).sum()
    g = g[g["count"] >= 10]; g["t"] = g["sum"] / g["count"]
    g = g.reset_index()[["id", "month", "hour", "t", "count"]]; g.to_parquet(out); return g


def arm_d():
    """Arm D: product - RHARM network series at the G6 stations (per-hour deseasonalised, averaged over hours), step at 2017-11."""
    st, boxes, wts, an, fields = setup(); rng = np.random.default_rng(SEED + 3)
    g = rharm_monthly()
    g = g[g.hour.isin(["00", "12"])]
    out = {}
    for h in ("00", "12"):
        x = g[g.hour == h].pivot_table(index="month", columns="id", values="t")
        x.index = pd.to_datetime(x.index + "-01"); out[h] = x.reindex(g6.MONTHS).reindex(columns=st.index)
    anr = pd.concat([g6.deseason(out[h]) for h in out]).groupby(level=0).mean().reindex(g6.MONTHS)
    last = anr.notna().any(axis=1); last_month = str(anr.index[last.values][-1])[:7]
    r = {"n_stations": int(anr.notna().any().sum()), "last_month": last_month, "source": "Zenodo 5524729 (CDS copy broken, 2026-11-27)"}
    for p_ in PRODS:
        D = prod_anom(fields, p_, st, anr) - anr
        r[p_] = sur_p(network(D, boxes, wts), rng)
    # the same network and months with raw IGRA, for comparison
    an_cut = an.where(anr.notna())
    r["era5_raw_igra_same_months"] = sur_p(network(prod_anom(fields, "era5", st, an_cut) - an_cut, boxes, wts), rng)
    r["merra2_raw_igra_same_months"] = sur_p(network(prod_anom(fields, "merra2", st, an_cut) - an_cut, boxes, wts), rng)
    (OD / "arm_d.json").write_text(json.dumps(r, indent=1, default=float)); print(json.dumps(r, indent=1, default=float))


def arm_c_posthoc():
    """Post hoc (after the arm C review, 2026-11-27): the same split with every code normalised to its TEMP figure via WMO common
    code table C-2 (data/raw/wmo_cct/C02.csv, github.com/wmo-im/CCT): BUFR codes >= 100 map to their TEMP figure (182->82, 152->52,
    141->41, 123->23 ...), so a TEMP-to-BUFR format change of the same sonde is not a type change. Code 90 (unknown) is dropped."""
    import collections, xarray as xr
    st, boxes, wts, an, fields = setup(); rng = np.random.default_rng(SEED + 4)
    cct = pd.read_csv(OUT.parent / "data" / "raw" / "wmo_cct" / "C02.csv", dtype=str, keep_default_na=False)
    b2t = {int(b): int(t) for b, t in zip(cct.CodeFigureForBUFR, cct.CodeFigureForrara) if b.isdigit() and t.isdigit() and int(b) >= 100}
    norm = lambda c: b2t.get(int(c), int(c)) if int(c) >= 100 else int(c)
    src = OUT.parent / "data" / "extract" / "cuon_t700_sensor"
    def modal(months):
        c = collections.defaultdict(collections.Counter)
        for m in months:
            d = xr.open_dataset(src / f"cuon_t700_{m}.nc")
            for sid, code in zip(d.primary_station_id.values, d.sensor_id.values):
                if code != "NA" and str(code).isdigit() and norm(code) != 90:
                    c[str(sid)[-5:]][norm(code)] += 1
        return {k: v.most_common(1)[0][0] for k, v in c.items()}
    w1 = modal(["2016-11", "2016-12"] + [f"2017-{m:02d}" for m in range(1, 5)]); w2 = modal([f"2018-{m:02d}" for m in range(5, 11)])
    wmo = np.array([i[-5:] for i in st.index])
    t1 = np.array([w1.get(k) for k in wmo], dtype=object); t2 = np.array([w2.get(k) for k in wmo], dtype=object)
    both = np.array([a is not None and b is not None for a, b in zip(t1, t2)])
    changed, unchanged = both & (t1 != t2), both & (t1 == t2)
    us = np.array([i.startswith("USM") for i in st.index])
    s_all = fit_step(network(prod_anom(fields, "era5", st, an) - an, boxes, wts), K17)[0]
    r = {"label": "post hoc", "n_changed": int(changed.sum()), "n_unchanged": int(unchanged.sum()),
         "top_transitions": collections.Counter(f"{a}->{b}" for a, b, c in zip(t1, t2, changed) if c).most_common(12), "era5_all_step": s_all}
    for p_ in PRODS:
        D = prod_anom(fields, p_, st, an) - an
        c, u = network(D, boxes, wts, changed), network(D, boxes, wts, unchanged)
        r[p_] = {"changed": sur_p(c, rng), "unchanged": sur_p(u, rng), "changed_minus_unchanged": sur_p(c - u, rng)}
    D = prod_anom(fields, "era5", st, an) - an
    r["era5_us_stations"] = sur_p(network(D, boxes, wts, us), rng); r["era5_non_us"] = sur_p(network(D, boxes, wts, ~us), rng)
    r["n_us"] = int(us.sum())
    e = r["era5"]
    r["signature"] = bool(e["changed_minus_unchanged"]["step_K"] >= 0.5 * abs(s_all) and e["changed_minus_unchanged"]["p_surrogate"] < 0.05
                          and e["unchanged"]["p_surrogate"] >= 0.05)
    (OD / "arm_c_posthoc.json").write_text(json.dumps(r, indent=1, default=float)); print(json.dumps(r, indent=1, default=float))


if __name__ == "__main__":
    {"--posthoc": posthoc, "--arm-c": arm_c, "--arm-d": arm_d, "--arm-c-posthoc": arm_c_posthoc}.get(next((a for a in sys.argv[1:] if a.startswith("--")), ""), main)()
