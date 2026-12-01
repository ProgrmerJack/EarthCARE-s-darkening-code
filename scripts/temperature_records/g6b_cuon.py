"""G6b-CUON: does radiosonde homogenisation change the G6 verdict? (pre-registered in docs/analysis_plan.md,
2026-11-04 08:01 UTC; text sha256 in outputs/logs/prereg_hashes.txt)

For each G6 station (outputs/g6/sonde_t700.json, the committed pre-registered G6 result):
  A_s(t) = monthly mean CUON 700 hPa homogenisation adjustment over the sampled soundings (1st and 15th, 00/12 UTC
  pooled); adjusted = observation - adjustment, so D_p^hom = D_p + trend(A_s).
Matching: every CUON primary_station_id ending in the station's 5-digit WMO number within 0.5 deg (pooled: some WMO
numbers carry two ids, e.g. 0-20000-0-x and 0-20666-0-x, one of them nearly empty; review fix 2026-11-05), else the
nearest CUON station within 0.1 deg. Soundings: report hour within 3 h of 00 or 12 UTC (the pre-registered 00/12
pooling); a missing adjustment is skipped, not set to 0. Box/equal-area averaging, bootstrap (2000, seed 20261031), samples and the decision rule are
G6's. Cross-check (descriptive): per-station trend of CUON's own adjusted values on the sampled days.
Output: outputs/g6b/cuon.json
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
from g6_sonde_t700 import MONTHS, ols_trend, box_stats, deseason, SEED, PRODUCTS
from darkening.config import ROOT, OUT
from darkening import runlog

EX = ROOT / "data" / "extract" / "cuon_t700"
OD = OUT / "g6b"


def load_cuon():
    files = sorted(EX.glob("cuon_t700_????-??.nc"))
    need = pd.period_range("2003-07", "2024-06", freq="M")
    have = {f.stem[-7:] for f in files}
    miss = [str(p) for p in need if str(p) not in have]
    if miss:
        raise SystemExit(f"CUON extract incomplete: {len(miss)} months missing, e.g. {miss[:5]}")
    dfs = []
    for f in files:
        with xr.open_dataset(f) as d:
            dfs.append(pd.DataFrame({"sid": d.primary_station_id.values.astype(str), "lat": d.latitude.values, "lon": d.longitude.values,
                                     "t": pd.to_datetime(d.report_timestamp.values), "obs": d.observation_value.values,
                                     "adj": d.homogenisation_adjustment.values}))
    df = pd.concat(dfs, ignore_index=True)
    df["month"] = df.t.dt.to_period("M").dt.to_timestamp()
    h = df.t.dt.hour + df.t.dt.minute / 60.0
    near = np.minimum(np.abs(((h + 12) % 24) - 12), np.abs(h - 12)) <= 3.0          # within 3 h of 00 or 12 UTC
    return df[near].reset_index(drop=True)


def match(st, cu):
    """{G6 station id: CUON primary_station_id or None}, with the rule used."""
    pos = cu.groupby("sid")[["lat", "lon"]].median()
    wmo = pos.index.str.extract(r"-(\d{5})$")[0].values
    by_wmo = {}
    for sid, w in zip(pos.index, wmo):
        if isinstance(w, str):
            by_wmo.setdefault(w, []).append(sid)
    out, how = {}, {}
    for sid_g, r in st.iterrows():
        ids = [c for c in by_wmo.get(sid_g[-5:], [])
               if np.hypot(pos.loc[c, "lat"] - r.lat, ((pos.loc[c, "lon"] - r.lon + 180) % 360) - 180) <= 0.5]
        if ids:
            out[sid_g], how[sid_g] = ids, ("wmo" if len(ids) == 1 else "wmo_pooled")
            continue
        d = np.hypot(pos.lat.values - r.lat, ((pos.lon.values - r.lon + 180) % 360) - 180)
        k = int(np.argmin(d))
        out[sid_g], how[sid_g] = ([pos.index[k]], "nearest") if d[k] <= 0.1 else (None, "none")
    return out, how


def adj_trends(cu, m, window=None):
    """Per station: trend of the deseasonalised CUON adjustment (stations with >= 50 % adjustment coverage; a missing adjustment
    is skipped), trend of CUON's own adjusted values, and coverage (used by main and G96). window: optional (t0, t1); coverage and
    trends are then taken over the window only (deseasonalisation stays full-record)."""
    wm = np.ones(len(MONTHS), bool) if window is None else np.asarray((MONTHS >= pd.Timestamp(window[0])) & (MONTHS <= pd.Timestamp(window[1])))
    trA, trC, nA = {}, {}, {}
    wanted = {c for v in m.values() if v for c in v}
    sub = cu[cu.sid.isin(wanted)]
    for sid_g, ids in m.items():
        if ids is None:
            continue
        g = sub[sub.sid.isin(ids)]
        A = g.groupby("month").adj.mean().reindex(MONTHS)
        nA[sid_g] = float(A.notnull()[wm].mean())
        if A.notnull()[wm].mean() >= 0.5:
            trA[sid_g] = ols_trend(np.where(wm, deseason(A.to_frame()).iloc[:, 0].values, np.nan))
            ok = g.adj.notnull()
            C = (g.obs[ok] - g.adj[ok]).groupby(g.month[ok]).mean().reindex(MONTHS)
            trC[sid_g] = ols_trend(np.where(wm, deseason(C.to_frame()).iloc[:, 0].values, np.nan))
    return trA, trC, nA


def main():
    g6 = json.loads((OUT / "g6" / "sonde_t700.json").read_text())
    st = pd.DataFrame(g6["stations"]).set_index("id")
    prods = g6["products"]
    cu = load_cuon()
    m, how = match(st, cu)
    print("matched:", pd.Series(how).value_counts().to_dict(), flush=True)
    trA, trC, nA = adj_trends(cu, m)
    st["trend_adj"] = pd.Series(trA)
    st["trend_cuon_adjusted_sampled"] = pd.Series(trC)
    st["frac_months_adj"] = pd.Series(nA)
    used = st.trend_adj.notnull()
    print(f"stations with an adjustment trend: {int(used.sum())} of {len(st)}", flush=True)
    bl = np.floor(st.lat.values / 5) * 5 + 2.5; bo = np.floor((st.lon.values % 360) / 5) * 5 + 2.5
    st["box"] = [f"{a:+.1f}_{b:.1f}" for a, b in zip(bl, bo)]
    wts = pd.Series({k: float(np.cos(np.deg2rad(float(k.split("_")[0])))) for k in st.box.unique()})
    samples = {"all": np.ones(len(st), bool), "marine": ((st.landfrac < 0.5) | (st.box_ocean >= 0.5)).values,
               "lat35": (st.lat.abs() <= 35).values, "known_elevation": st.elev_known.values.astype(bool)}
    res = {"label": "pre-registered G6b-CUON", "match_rule_counts": pd.Series(how).value_counts().to_dict(),
           "n_stations_with_adjustment_trend": int(used.sum()), "n_g6_stations": int(len(st)), "samples": {}}
    for name, mk in samples.items():
        mk = mk & used.values
        r = {"trend_adjustment": box_stats(st.trend_adj.values[mk], st.box.values[mk], wts, np.random.default_rng(SEED)),
             "sonde_trend_raw": box_stats(st.trend_sonde.values[mk], st.box.values[mk], wts, np.random.default_rng(SEED)),
             "sonde_trend_hom": box_stats((st.trend_sonde - st.trend_adj).values[mk], st.box.values[mk], wts, np.random.default_rng(SEED)),
             "cuon_adjusted_sampled_trend": box_stats(st.trend_cuon_adjusted_sampled.values[mk], st.box.values[mk], wts, np.random.default_rng(SEED))}
        for p in prods:
            r[f"D_{p}_raw_same_stations"] = box_stats(st[f"D_{p}"].values[mk], st.box.values[mk], wts, np.random.default_rng(SEED))
            r[f"D_{p}_hom"] = box_stats((st[f"D_{p}"] + st.trend_adj).values[mk], st.box.values[mk], wts, np.random.default_rng(SEED))
            r[f"D_{p}_hom"]["consistent"] = r[f"D_{p}_hom"]["ci95"][0] <= 0 <= r[f"D_{p}_hom"]["ci95"][1]
        res["samples"][name] = r
        print(name, f"n={int(mk.sum())} trend(A) {r['trend_adjustment']['mean']:+.3f} sonde raw {r['sonde_trend_raw']['mean']:+.3f} hom {r['sonde_trend_hom']['mean']:+.3f} | " +
              " ".join(f"D_{p} {r[f'D_{p}_hom']['mean']:+.3f} [{r[f'D_{p}_hom']['ci95'][0]:+.3f},{r[f'D_{p}_hom']['ci95'][1]:+.3f}]" for p in prods), flush=True)
    c = {p: res["samples"]["all"][f"D_{p}_hom"]["consistent"] for p in prods}
    sounders, reans = ["airs", "climcaps"], ["era5", "merra2"]
    if all(c[p] for p in sounders) and not any(c[p] for p in reans):
        verdict = "sondes favour the sounders"
    elif all(c[p] for p in reans) and not any(c[p] for p in sounders):
        verdict = "sondes favour the reanalyses"
    else:
        verdict = "undecided"
    rec = json.loads((OUT / "g5" / "ensemble.json").read_text())["ensemble"]["by_eis_source"]
    cons = [p for p in prods if c[p] and p in rec]
    if cons:
        sc = {"sources": cons, "reconstruction": float(np.mean([rec[p] for p in cons])), "extrapolated": False}
    else:
        xs = np.array([res["samples"]["all"][f"D_{p}_hom"]["mean"] for p in prods]); ys = np.array([rec[p] for p in prods])
        b = np.polyfit(xs, ys, 1)
        sc = {"sources": [], "reconstruction": float(np.polyval(b, 0.0)), "extrapolated": True, "fit": b.tolist()}
    tA = res["samples"]["all"]["trend_adjustment"]["mean"]
    res["decision"] = {"consistent": c, "verdict": verdict, "g6_verdict": g6["decision"]["verdict"],
                       "sonde_consistent_g5_reconstruction": sc,
                       "headline_changes": bool(c.get("airs") or c.get("climcaps") or abs(tA) >= 0.05),
                       "mean_trend_adjustment": tA}
    print(json.dumps(res["decision"], indent=1, default=float), flush=True)
    res["stations"] = st.drop(columns=["box"]).reset_index()[["id", "lat", "lon", "trend_sonde", "trend_adj", "trend_cuon_adjusted_sampled", "frac_months_adj"]].to_dict("records")
    OD.mkdir(parents=True, exist_ok=True)
    (OD / "cuon.json").write_text(json.dumps(res, indent=1, default=float))
    runlog.write(OD / "log", {"inputs": ["data/extract/cuon_t700", "outputs/g6/sonde_t700.json", "outputs/g5/ensemble.json"]})


if __name__ == "__main__":
    main()
