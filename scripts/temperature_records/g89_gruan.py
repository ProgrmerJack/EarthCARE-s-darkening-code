"""G89 (docs/analysis_plan.md, pre-registered 2026-11-25; sha256 in docs/prereg_hashes.txt): GRUAN reference profiles against the
homogenised IGRA reference of G6b and against the 700 hPa temperature products.
Stages: `gate` prints only the pooled half-width of trend(AIRS - GRUAN); `run` computes everything (refuses to start before `gate`).
Input: data/extract/gruan_t/gruan_YYYYMM.parquet (scripts/acquisition/fetch_gruan.py), ERA5 z700/t700 (darkening.ccf.load_era5), G6/G6b station data.
.venv/bin/python scripts/temperature_records/g89_gruan.py gate|run  -> outputs/g89/{gate,result}.json
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g6_sonde_t700 as g6  # noqa: E402
import g6b_cuon as g6b  # noqa: E402
from darkening.config import OUT, ROOT  # noqa: E402
from darkening.ccf import load_era5  # noqa: E402
from darkening import runlog  # noqa: E402

OD = OUT / "g89"; GD = ROOT / "data" / "extract" / "gruan_t"
HALF, MINM, MINY, MINS = 0.074, 60, 5.0, 8
G = 9.80665


def deseason(s):
    return s - s.groupby(s.index.month).transform("mean")


def trend_dec(s):
    s = s.dropna(); x = (s.index.year + (s.index.month - 0.5) / 12).values
    return float(np.polyfit(x, s.values, 1)[0] * 10)


def pooled(vals):
    v = np.asarray([x for x in vals if np.isfinite(x)]); n = v.size
    if n < 2:
        return {"mean": float(v.mean()) if n else float("nan"), "ci95": float("nan"), "n": int(n)}
    h = float(stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n))
    return {"mean": float(v.mean()), "ci95": h, "lo": float(v.mean() - h), "hi": float(v.mean() + h), "n": int(n)}


def gruan_monthly():
    """Per site-month mean T at the ERA5 z700 height; returns (DataFrame month x site, site positions, v1 z700 range)."""
    d = pd.concat([pd.read_parquet(p) for p in sorted(GD.glob("gruan_*.parquet"))], ignore_index=True)
    d["time"] = pd.to_datetime(d.time); d["month"] = d.time.dt.to_period("M").dt.to_timestamp()
    pos = d.groupby("station")[["lat", "lon"]].median()
    sl, pl = load_era5("2006-01", "2020-03")
    z = pl.z.sel(pressure_level=700) / G if "pressure_level" in pl.z.dims else pl.z / G
    z = z.assign_coords(lon=(z.lon % 360)).sortby("lon")
    zsite = {}
    for s_, r in pos.iterrows():
        zs = z.sel(lat=r.lat, lon=r.lon % 360, method="nearest").to_series()
        zs.index = pd.DatetimeIndex(zs.index).to_period("M").to_timestamp(); zsite[s_] = zs
    rows = []
    for (s_, rid), g in d.groupby(["station", "report_id"]):
        m = g.month.iloc[0]; zt = zsite[s_].get(m, np.nan)
        if not np.isfinite(zt):
            continue
        g = g.dropna(subset=["z_m", "T_K"]).sort_values("z_m")
        lo, hi = g[g.z_m <= zt], g[g.z_m >= zt]
        if lo.empty or hi.empty or zt - lo.z_m.iloc[-1] > 200 or hi.z_m.iloc[0] - zt > 200:
            continue
        z0, z1, t0, t1 = lo.z_m.iloc[-1], hi.z_m.iloc[0], lo.T_K.iloc[-1], hi.T_K.iloc[0]
        rows.append((s_, m, t0 if z1 == z0 else t0 + (t1 - t0) * (zt - z0) / (z1 - z0)))
    t = pd.DataFrame(rows, columns=["station", "month", "T"])
    cnt = t.groupby(["month", "station"]).T.count(); mean = t.groupby(["month", "station"]).T.mean()
    M = mean[cnt >= MINS].unstack()
    zr = [float(np.nanmin([zs.min() for zs in zsite.values()])), float(np.nanmax([zs.max() for zs in zsite.values()]))]
    return M, pos, zr


def igra_hom(pos):
    """Matched IGRA station (nearest within 50 km of the G6 list) per GRUAN site: monthly combined-hour T700 and CUON adjustment."""
    g6j = json.loads((OUT / "g6" / "sonde_t700.json").read_text())
    st = pd.DataFrame(g6j["stations"]).set_index("id")
    s = g6.sonde_t700()
    cu = g6b.load_cuon()
    out = {}
    for site, r in pos.iterrows():
        dkm = 111.2 * np.hypot(st.lat - r.lat, (((st.lon - r.lon + 180) % 360) - 180) * np.cos(np.deg2rad(r.lat)))
        k = dkm.idxmin()
        if dkm[k] > 50:
            continue
        raw = pd.concat([s[h][k] for h in s if k in s[h].columns], axis=1).mean(axis=1)          # s: {hour: DataFrame month x station}
        m, _ = g6b.match(st.loc[[k]], cu)
        ids = m.get(k)
        A = cu[cu.sid.isin(ids)].groupby("month").adj.mean() if ids else pd.Series(dtype=float)
        out[site] = {"igra_id": k, "km": float(dkm[k]), "raw": raw, "adj": A}
    return out


def products(pos):
    f = g6.product_t700(); out = {}
    for p, fld in f.items():
        fld = fld.assign_coords(lon=fld.lon % 360).sortby("lon")
        out[p] = {}
        for site, r in pos.iterrows():
            ser = fld.sel(lat=r.lat, lon=r.lon % 360, method="nearest").to_series()
            ser.index = pd.DatetimeIndex(ser.index).to_period("M").to_timestamp(); out[p][site] = ser
    return out


def site_trends(M, other):
    """Per site trend of deseasonalised (other - GRUAN) over common months meeting the span rules."""
    res = {}
    for site in M.columns:
        if site not in other:
            continue
        a = pd.concat([M[site], other[site]], axis=1, keys=["g", "o"]).dropna()
        if len(a) < MINM or (a.index.max() - a.index.min()).days / 365.25 < MINY:
            continue
        d = deseason(a.o - a.g)
        res[site] = trend_dec(d)
    return res


def main():
    stage = sys.argv[1]
    OD.mkdir(parents=True, exist_ok=True)
    M, pos, zr = gruan_monthly()
    P = products(pos)
    if stage == "gate":
        tr = site_trends(M, P["airs"])
        p = pooled(list(tr.values()))
        out = {"sites": len(tr), "pooled_halfwidth": p["ci95"], "gate": HALF, "pass": bool(np.isfinite(p["ci95"]) and p["ci95"] <= HALF),
               "v1_z700_range_m": zr, "v1_pass": bool(1000 <= zr[0] and zr[1] <= 3500)}
        (OD / "gate.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1)); return
    gate = json.loads((OD / "gate.json").read_text())
    I = igra_hom(pos)
    res = {"registration": "G89", "gate": gate, "matched": {s: {"igra_id": v["igra_id"], "km": v["km"]} for s, v in I.items()}, "verification": {}}
    # v2: GRUAN vs IGRA monthly anomaly correlation per matched site
    v2 = {}
    hom = {}
    for site, v in I.items():
        if site not in M.columns:                       # no site-month with >= 8 soundings
            continue
        a = pd.concat([M[site], v["raw"]], axis=1, keys=["g", "i"]).dropna()
        if len(a) >= 24:
            v2[site] = float(np.corrcoef(deseason(a.g), deseason(a.i))[0, 1])
        hom[site] = (v["raw"] - v["adj"].reindex(v["raw"].index).fillna(0.0)) if len(v["adj"]) else v["raw"]
    res["verification"]["v2_gruan_igra_r"] = {"values": v2, "pass": bool(v2 and all(r >= 0.8 for r in v2.values()))}
    # v3 synthetic drift
    tr0 = site_trends(M, P["era5"]); Ms = M.copy()
    yrs = np.asarray(Ms.index.year + (Ms.index.month - 0.5) / 12, float)
    Ms = Ms.add(-0.1 * (yrs - yrs.mean()) / 10, axis=0)             # GRUAN drifts -0.1 K/dec -> ERA5 - GRUAN rises +0.1
    tr1 = site_trends(Ms, P["era5"])
    rec = pooled([tr1[s] - tr0[s] for s in tr0 if s in tr1])
    res["verification"]["v3_injection"] = {"recovered": rec["mean"], "pass": bool(abs(rec["mean"] - 0.1) <= 0.01)}
    ok = all(v["pass"] for v in res["verification"].values()) and gate["v1_pass"]
    print(json.dumps(res["verification"], indent=1, default=float), flush=True)
    if not ok:
        (OD / "result.json").write_text(json.dumps(res, indent=1, default=float)); print("verification failed; stopping"); return
    dref = site_trends(M, hom); res["delta_ref"] = {"per_site": dref, "pooled": pooled(list(dref.values()))}
    sec = {}
    for p in ("airs", "climcaps", "era5", "merra2", "jra3q"):
        t = site_trends(M, P[p]); sec[p] = {"per_site": t, "pooled": pooled(list(t.values()))}
    res["secondary"] = sec
    d = res["delta_ref"]["pooled"]
    res["decision_primary"] = ("the IGRA reference agrees with GRUAN" if d["lo"] <= 0 <= d["hi"] and -HALF <= d["lo"] and d["hi"] <= HALF else
                               "they disagree" if not (d["lo"] <= 0 <= d["hi"]) else "undetermined")
    if gate["pass"]:
        a = sec["airs"]["pooled"]
        res["decision_secondary"] = "GRUAN confirms the AIRS cold trend" if a["hi"] < 0 else "does not" if a["lo"] <= 0 <= a["hi"] else "AIRS warm against GRUAN"
    else:
        res["decision_secondary"] = "not made (power gate failed)"
    (OD / "result.json").write_text(json.dumps(res, indent=1, default=float))
    print("delta_ref", d, "|", res["decision_primary"])
    for p, v in sec.items():
        print(p, {k: round(x, 4) for k, x in v["pooled"].items() if isinstance(x, float)}, "n", v["pooled"]["n"])
    print("secondary:", res["decision_secondary"])
    runlog.write(OD, {"inputs": ["data/extract/gruan_t", "data/raw/igra2", "data/extract/cuon_t700", "ERA5 z700"]}, {})


if __name__ == "__main__":
    main()
