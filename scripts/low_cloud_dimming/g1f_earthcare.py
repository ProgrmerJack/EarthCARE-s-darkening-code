"""G1f: is CERES FM6's low - DCC radiance contrast confirmed by EarthCARE's BBR? (pre-registered in
docs/analysis_plan.md, 2026-11-04 08:12 UTC; text sha256 in outputs/logs/prereg_hashes.txt)

Pairs: CERES SSF NOAA-20 footprints of the stored classes (1 low overcast liquid ocean, 2 DCC) and BBR nadir pixels
(BM-RAD L2B, unfiltered solar radiance, quality status 0) with centres <= 10 km and times <= 10 min apart, CERES
VZA <= 15 deg and |dSZA| <= 2 deg; the nearest qualifying BBR pixel per CERES footprint.
r = ln(L_CERES / L_BBR); Delta = median r(low) - median r(DCC), 95 % CI by bootstrap over days (2000, seed 20261104).
Decision: < 100 pairs in a class -> not informative; CI inside +-1 % -> contrast confirmed; CI excludes 0 and
|Delta| >= 1 % -> scene-dependent difference; else undecided.
Output: outputs/g1f/earthcare.json
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy.spatial import cKDTree

from darkening.config import ROOT, OUT
from darkening import runlog

EC = ROOT / "data" / "extract" / "earthcare_bmrad"
SSF = ROOT / "data" / "extract" / "ssf_n20"
OD = OUT / "g1f"
R_E = 6371.0
EPOCH2000 = pd.Timestamp("2000-01-01T00:00:00")


def xyz(lat, lon):
    la, lo = np.deg2rad(lat), np.deg2rad(lon)
    return np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


def ssf_day(day):
    files = sorted(SSF.glob(f"*{day.replace('-', '')}*.nc"))
    if not files:
        return None
    ds = xr.concat([xr.open_dataset(f) for f in files], "fp")
    df = pd.DataFrame({k: ds[k].values for k in ("time", "lat", "lon", "sza", "vza", "sw_rad", "cls")})
    df["t"] = pd.to_datetime(df.time - 2440587.5, unit="D")
    return df


def pairs_for_day(day):
    ef = EC / f"bmrad_{day}.nc"
    cf = ssf_day(day)
    if not ef.exists() or cf is None:
        return None
    e = xr.open_dataset(ef).sel(view="nadir")
    ed = pd.DataFrame({"lat": e.latitude.values, "lon": e.longitude.values, "L": e.solar_radiance.values,
                       "q": e.solar_radiance_quality_status.values, "sza": e.solar_zenith_angle.values, "s": e.time.values})
    ed = ed[(ed.q == 0) & np.isfinite(ed.L) & np.isfinite(ed.lat) & (ed.L > 0)].reset_index(drop=True)
    ed["t"] = EPOCH2000 + pd.to_timedelta(ed.s, unit="s")
    c = cf[(cf.vza <= 15) & np.isfinite(cf.sw_rad)].reset_index(drop=True)
    if ed.empty or c.empty:
        return pd.DataFrame()
    tree = cKDTree(xyz(ed.lat.values, ed.lon.values))
    cand = tree.query_ball_point(xyz(c.lat.values, c.lon.values), r=10.0 / R_E)
    rows = []
    for i, js in enumerate(cand):
        if not js:
            continue
        js = np.array(js)
        dt = np.abs((ed.t.values[js] - c.t.values[i]) / np.timedelta64(1, "s"))
        ok = (dt <= 600) & (np.abs(ed.sza.values[js] - c.sza.values[i]) <= 2)
        if not ok.any():
            continue
        js = js[ok]
        d = np.linalg.norm(xyz(ed.lat.values[js], ed.lon.values[js]) - xyz([c.lat.values[i]], [c.lon.values[i]]), axis=1)
        j = js[int(np.argmin(d))]
        rows.append({"day": day, "cls": int(c.cls.values[i]), "L_ceres": float(c.sw_rad.values[i]), "L_bbr": float(ed.L.values[j]),
                     "dt_s": float(np.abs((ed.t.values[j] - c.t.values[i]) / np.timedelta64(1, "s"))), "dist_km": float(d.min() * R_E),
                     "lat": float(c.lat.values[i])})
    return pd.DataFrame(rows)


def main():
    days = [f"{p.year:04d}-{p.month:02d}-15" for p in pd.period_range("2024-08", "2025-12", freq="M")]
    dfs = [d for d in (pairs_for_day(x) for x in days) if d is not None and not d.empty]
    P = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame(columns=["day", "cls", "L_ceres", "L_bbr"])
    out = {"days_considered": days, "n_pairs": {int(k): int(v) for k, v in P.cls.value_counts().items()} if len(P) else {}}
    if len(P) == 0 or min(out["n_pairs"].get(1, 0), out["n_pairs"].get(2, 0)) < 100:
        out["verdict"] = "not informative"
    else:
        P["r"] = np.log(P.L_ceres / P.L_bbr)
        stat = lambda q: np.median(q[q.cls == 1].r) - np.median(q[q.cls == 2].r)
        delta = float(stat(P))
        ud = P.day.unique(); rng = np.random.default_rng(20261104)
        bs = []
        for _ in range(2000):
            pick = rng.choice(ud, ud.size, replace=True)
            q = pd.concat([P[P.day == d] for d in pick])
            if (q.cls == 1).any() and (q.cls == 2).any():
                bs.append(stat(q))
        lo, hi = np.percentile(bs, [2.5, 97.5])
        out.update({"delta_ln": delta, "ci95": [float(lo), float(hi)], "median_r": {int(k): float(np.median(g.r)) for k, g in P.groupby("cls")},
                    "n_days_with_pairs": int(ud.size)})
        if -0.01 <= lo and hi <= 0.01:
            out["verdict"] = "contrast confirmed"
        elif (lo > 0 or hi < 0) and abs(delta) >= 0.01:
            out["verdict"] = "scene-dependent difference"
        else:
            out["verdict"] = "undecided"
        Ld = np.median(P[P.cls == 2].L_bbr)
        P["Lrel"] = P.L_bbr / Ld
        bins = np.array([0, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9, 1.1, 2])
        out["r_by_relative_radiance"] = {f"{a:.1f}-{b:.1f}": {"median_r": float(np.median(g.r)), "n": int(len(g))}
                                         for (a, b), g in ((ab, P[(P.Lrel >= ab[0]) & (P.Lrel < ab[1])]) for ab in zip(bins[:-1], bins[1:])) if len(g)}
    print(json.dumps(out, indent=1, default=float), flush=True)
    OD.mkdir(parents=True, exist_ok=True)
    (OD / "earthcare.json").write_text(json.dumps(out, indent=1, default=float))
    if len(P):
        P.to_csv(OD / "pairs.csv.gz", index=False)
    runlog.write(OD / "log", {"inputs": ["data/extract/earthcare_bmrad", "data/extract/ssf_n20"]})


if __name__ == "__main__":
    main()
