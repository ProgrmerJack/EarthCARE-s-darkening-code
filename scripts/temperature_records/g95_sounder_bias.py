"""G95 (docs/analysis_plan.md, pre-registered 2026-11-25T05:56:38Z; registration committed in 5733f5b before this script): dated tests of
the IR-sounder T700 bias against radiosondes: AIRS step at the Aqua AMSU-A2 failure (2016-10), and whether CLIMCAPS's late-2017 step is
shared by its MERRA-2 a priori (MERRA-2 - sonde step at 2017-11); AIRS bias vs surface specific-humidity trend.
.venv/bin/python scripts/temperature_records/g95_sounder_bias.py -> outputs/g95/result.json (+ run_log.json)
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g6_sonde_t700 as g6  # noqa: E402
from g91_stabilisation import trend_months  # noqa: E402
from darkening.config import OUT  # noqa: E402
from darkening.ccf import load_era5  # noqa: E402
from darkening import runlog  # noqa: E402

OD = OUT / "g95"; NSUR, SEED = 2000, 95


def fit_step(y, k):
    t = np.arange(len(y)) / 120.0; ok = np.isfinite(y); st = (np.arange(len(y)) >= k).astype(float)
    X = np.column_stack([np.ones(ok.sum()), t[ok], st[ok]]); b, *_ = np.linalg.lstsq(X, y[ok], rcond=None)
    r = y[ok] - X @ b; s2 = r @ r / (ok.sum() - 3); se = np.sqrt(s2 * np.linalg.inv(X.T @ X)[2, 2])
    return float(b[2]), float(b[2] / se)


def surrogate_p(y, k, rng):
    t = np.arange(len(y)) / 120.0; ok = np.isfinite(y)
    b = np.polyfit(t[ok], y[ok], 1); r = y[ok] - np.polyval(b, t[ok])
    r1 = float(np.corrcoef(r[:-1], r[1:])[0, 1]); sd = float(r.std())
    step, tt = fit_step(y, k)
    n = len(y); cnt = 0
    for _ in range(NSUR):
        e = np.empty(n); e[0] = rng.standard_normal()
        for i in range(1, n):
            e[i] = r1 * e[i - 1] + np.sqrt(1 - r1 ** 2) * rng.standard_normal()
        ys = np.where(ok, e * sd, np.nan)
        cnt += abs(fit_step(ys, k)[1]) >= abs(tt)
    return {"step_K": step, "t": tt, "p_surrogate": cnt / NSUR, "lag1": r1, "trend_only_per_decade": float(b[0] * 10 / 10 * 1)}


def setup():
    """G6 stations, their 5-degree boxes and weights, sonde anomalies (per hour, then averaged) and product T700 fields."""
    g6j = json.loads((OUT / "g6" / "sonde_t700.json").read_text()); st = pd.DataFrame(g6j["stations"]).set_index("id")
    bl = np.floor(st.lat.values / 5) * 5 + 2.5; bo = np.floor((st.lon.values % 360) / 5) * 5 + 2.5
    boxes = np.array([f"{a:+.1f}_{b:.1f}" for a, b in zip(bl, bo)])
    wts = pd.Series({k: float(np.cos(np.deg2rad(float(k.split("_")[0])))) for k in np.unique(boxes)})
    s = g6.sonde_t700()
    an = pd.concat([g6.deseason(s[h].reindex(columns=st.index)) for h in s]).groupby(level=0).mean().reindex(g6.MONTHS)
    return st, boxes, wts, an, g6.product_t700()


def prod_anom(fields, p, st, an):
    """Product T700 anomalies at the stations' 1-degree cells, on the sonde months."""
    lat1 = np.floor(st.lat.values) + 0.5; lon1 = np.floor(st.lon.values % 360) + 0.5
    v = pd.DataFrame(fields[p].sel(lat=xr.DataArray(lat1, dims="s"), lon=xr.DataArray(lon1, dims="s"), method="nearest").compute().transpose("time", "s").values,
                     index=g6.MONTHS, columns=st.index)
    return g6.deseason(v.where(an.notnull()))


def network(D, boxes, wts, sel=None):
    """Box-weighted network-mean monthly series of a [month, station] frame."""
    sel = np.ones(D.shape[1], bool) if sel is None else sel
    bm = D.loc[:, sel].T.groupby(boxes[sel]).mean().T; wb = wts.reindex(bm.columns).values
    return ((bm * wb).sum(axis=1) / (bm.notna() * wb).sum(axis=1)).values


def main():
    OD.mkdir(parents=True, exist_ok=True)
    st, boxes, wts, an, fields = setup()
    lat1 = np.floor(st.lat.values) + 0.5; lon1 = np.floor(st.lon.values % 360) + 0.5
    net = {p: network(prod_anom(fields, p, st, an) - an, boxes, wts) for p in ("airs", "climcaps", "merra2", "era5")}
    tr = lambda y: float(np.polyfit(np.arange(len(y))[np.isfinite(y)] / 120.0, y[np.isfinite(y)], 1)[0])
    res = {"registration": "G95", "verification": {}}
    res["verification"]["v1_reproduces_g91"] = {"airs": tr(net["airs"]), "climcaps": tr(net["climcaps"]),
                                                "pass": bool(abs(tr(net["airs"]) + 0.121) <= 0.002 and abs(tr(net["climcaps"]) + 0.036) <= 0.002)}
    months = [m.strftime("%Y-%m") for m in g6.MONTHS]
    k16, k17 = months.index("2016-10"), months.index("2017-11")
    rng = np.random.default_rng(SEED)
    inj = net["airs"] + 0.1 * (np.arange(len(months)) >= k16)
    vi = surrogate_p(inj, k16, rng)
    res["verification"]["v2_injected_step"] = {**vi, "pass": bool(vi["p_surrogate"] < 0.05)}
    ok = all(v["pass"] for v in res["verification"].values())
    print(json.dumps(res["verification"], indent=1, default=float), flush=True)
    if not ok:
        (OD / "result.json").write_text(json.dumps(res, indent=1, default=float)); print("verification failed; stopping"); return
    a = surrogate_p(net["airs"], k16, rng)
    m2 = surrogate_p(net["merra2"], k17, rng); e5 = surrogate_p(net["era5"], k17, rng); cc = surrogate_p(net["climcaps"], k17, rng)
    res["a_airs_step_2016_10"] = a; res["b_merra2_step_2017_11"] = m2; res["b_era5_step_2017_11"] = e5
    res["b_climcaps_step_2017_11_descriptive"] = cc
    res["decision_airs"] = "AIRS bias steps at the AMSU-A2 failure" if a["p_surrogate"] < 0.05 else "no step at the AMSU-A2 failure"
    res["decision_climcaps"] = ("CLIMCAPS's step is shared by its a priori" if (m2["p_surrogate"] < 0.05 and np.sign(m2["step_K"]) == np.sign(cc["step_K"]))
                                else "not shared")
    # (c) humidity and latitude (descriptive)
    sl, _ = load_era5("2003-07", "2024-06")
    td = sl.d2m - 273.15; e = 6.112 * np.exp(17.67 * td / (td + 243.5)); q = 0.622 * e / (sl.sp / 100.0 - 0.378 * e)
    qs = q.assign_coords(lon=q.lon % 360).sortby("lon").sel(lat=xr.DataArray(lat1, dims="s"), lon=xr.DataArray(lon1, dims="s"), method="nearest").load()
    qidx = pd.DatetimeIndex(qs.time.values).to_period("M").to_timestamp()
    qt = np.array([trend_months(pd.Series(qs.values[:, k] * 1000, index=qidx)) for k in range(qs.shape[1])])   # g/kg per decade
    da = st.D_airs.values; okc = np.isfinite(da) & np.isfinite(qt)
    rho = float(stats.spearmanr(da[okc], qt[okc])[0]); ub = np.unique(boxes[okc]); rr = np.random.default_rng(SEED); bs = []
    for _ in range(1000):
        pick = rr.choice(ub, ub.size); idx = np.concatenate([np.where((boxes == b) & okc)[0] for b in pick]); bs.append(stats.spearmanr(da[idx], qt[idx])[0])
    res["c_spearman_airs_D_vs_q_trend"] = {"rho": rho, "ci95": [float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))], "n": int(okc.sum())}
    lat_b = {}
    for lo, hi in ((-60, -30), (-30, 30), (30, 60)):
        m = (st.lat.values >= lo) & (st.lat.values < hi)
        lat_b[f"{lo}..{hi}"] = g6.box_stats(da[m], boxes[m], wts, np.random.default_rng(g6.SEED))
    res["c_airs_D_by_latitude"] = lat_b
    (OD / "result.json").write_text(json.dumps(res, indent=1, default=float))
    print("AIRS step 2016-10:", {k: round(v, 4) for k, v in a.items()}); print("MERRA-2 step 2017-11:", {k: round(v, 4) for k, v in m2.items()})
    print("ERA5 step 2017-11:", {k: round(v, 4) for k, v in e5.items()}); print("CLIMCAPS step 2017-11 (descriptive):", {k: round(v, 4) for k, v in cc.items()})
    print("Spearman AIRS D vs q trend:", res["c_spearman_airs_D_vs_q_trend"])
    print("AIRS D by latitude:", {k: (round(v["mean"], 3), [round(x, 3) for x in v["ci95"]]) for k, v in lat_b.items()})
    print("DECISIONS:", res["decision_airs"], "|", res["decision_climcaps"])
    runlog.write(OD, {"inputs": ["outputs/g6/sonde_t700.json", "IGRA2", "AIRS/CLIMCAPS/MERRA-2/ERA5 T700", "ERA5 d2m, sp"]}, {"seed": SEED})


if __name__ == "__main__":
    main()
