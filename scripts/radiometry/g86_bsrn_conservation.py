"""G86 (docs/analysis_plan.md, pre-registered 2026-11-24T13:58:32Z; sha256 in docs/prereg_hashes.txt): BSRN ground pyranometers against
CERES EBAF top-of-atmosphere reflected SW at the station's 1-degree cell; weather-cancelling sum S = r + beta g; uniform-drift bound.
.venv/bin/python scripts/radiometry/g86_bsrn_conservation.py -> outputs/g86/result.json (+ run_log.json)
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
from darkening.config import OUT, RAW, ROOT  # noqa: E402
from darkening import runlog  # noqa: E402

OD = OUT / "g86"
EBAF = RAW / "ceres_ebaf_ed4.2.1" / "CERES_EBAF_Edition4.2.1_200003-202605.nc"
SITES = {"COC": (-12.193, 96.835, "ocean"), "MNM": (24.288, 153.983, "ocean"), "ISH": (24.337, 124.164, "ocean"), "KWA": (8.720, 167.731, "ocean"),
         "LAU": (-45.045, 169.689, "land"), "TAM": (22.790, 5.529, "land"), "DRA": (36.626, -116.018, "land"), "BON": (40.067, -88.367, "land"),
         "LIN": (52.210, 14.122, "land"), "FPE": (48.317, -105.100, "land")}
T0, T1 = "2003-01", "2024-12"
INFL, GATE = 1.5, 0.46
O_S, CBAR_S, RESID, CBAR_N = 0.6350316548907342, -68.67845348095805, 1.0804605211836629, -67.93188785557936


def deseason(s):
    return s - s.groupby(s.index.month).transform("mean")


def station(code, eb, t, inject=0.0, t1=None):
    lat, lon, kind = SITES[code]
    p = ROOT / "data" / "extract" / "bsrn_monthly" / f"{code}.csv"
    if not p.exists():
        return None
    b = pd.read_csv(p)
    cal = np.array([pd.Period(m, "M").days_in_month * 1440 for m in b.month])      # coverage against calendar minutes
    b = b[np.isfinite(b.swd_mean) & (b.minutes_valid / cal >= 0.8)]
    g = pd.Series(b.swd_mean.values, index=pd.PeriodIndex(b.month, freq="M"))
    lo = lon % 360
    R = pd.Series(eb.toa_sw_all_mon.sel(lat=lat, lon=lo, method="nearest").values, index=t)
    Fs = pd.Series(eb.sfc_sw_down_all_mon.sel(lat=lat, lon=lo, method="nearest").values, index=t)
    end = pd.Period(t1 or T1, "M")
    idx = g.index[(g.index >= pd.Period(T0, "M")) & (g.index <= end)].intersection(R.index)
    if len(idx) < 96:
        return {"code": code, "kind": kind, "n_months": int(len(idx)), "used": False}
    g, R, Fs = g[idx], R[idx].copy(), Fs[idx]
    if inject:
        yrs = np.array([p.year + (p.month - 0.5) / 12 for p in idx])
        R = R * (1 + inject / 100 * (yrs - yrs.mean()) / 10)      # inject in % per decade (fix 2026-11-24: was /10, i.e. % per year x10)
    yrs_all = sorted(set(p.year for p in idx))
    if len(yrs_all) < 8:
        return {"code": code, "kind": kind, "n_months": int(len(idx)), "used": False}
    r, gg = deseason(R.to_timestamp()), deseason(g.to_timestamp())
    x = np.arange(len(r), dtype=float)
    rd = r.values - np.polyval(np.polyfit(x, r.values, 1), x); gd = gg.values - np.polyval(np.polyfit(x, gg.values, 1), x)
    beta = float(-np.cov(rd, gd)[0, 1] / np.var(gd, ddof=1))
    S = pd.Series(r.values + beta * gg.values, index=r.index)
    a = S.groupby(S.index.year).agg(["mean", "count"]); a = a[a["count"] >= 6]["mean"]
    sl = stats.linregress(a.index.values.astype(float), a.values)
    h = INFL * stats.t.ppf(0.975, len(a) - 2) * sl.stderr * 10
    Rbar = float(R.mean())
    clim_bsrn = g.groupby(g.index.month).mean(); clim_ebaf = Fs.groupby(Fs.index.month).mean()
    return {"code": code, "kind": kind, "used": True, "n_months": int(len(idx)), "years": [int(a.index.min()), int(a.index.max())],
            "beta": beta, "Rbar": Rbar, "gamma_pct": 100 * sl.slope * 10 / Rbar, "gamma_h_pct": 100 * h / Rbar,
            "span_years": float(a.index.max() - a.index.min()), "v1_bsrn_over_ebafsfc": float(clim_bsrn.mean() / clim_ebaf.mean())}


def pool(rows):
    rows = [r for r in rows if r and r.get("used")]
    if not rows:
        return None
    w = np.array([1 / (r["gamma_h_pct"] / 1.96) ** 2 for r in rows]); gmm = np.array([r["gamma_pct"] for r in rows])
    m = float((w * gmm).sum() / w.sum()); se = float(1 / np.sqrt(w.sum()))
    loo = [float(np.delete(w * gmm, i).sum() / np.delete(w, i).sum()) for i in range(len(rows))] if len(rows) > 1 else [m]
    return {"n": len(rows), "codes": [r["code"] for r in rows], "gamma_pct": m, "h_pct": 1.96 * se, "lo": m - 1.96 * se, "hi": m + 1.96 * se,
            "median": float(np.median(gmm)), "loo_range": [min(loo), max(loo)]}


def main():
    OD.mkdir(parents=True, exist_ok=True)
    eb = xr.open_dataset(EBAF); t = pd.DatetimeIndex(eb.time.values).to_period("M")
    rows = {c: station(c, eb, t) for c in SITES}
    res = {"stations": rows, "verification": {}}
    used = [r for r in rows.values() if r and r.get("used")]
    v1 = {r["code"]: r["v1_bsrn_over_ebafsfc"] for r in used}
    res["verification"]["v1_site_level"] = {"values": v1, "pass": bool(all(abs(v - 1) <= 0.15 for v in v1.values()))}
    v2 = {r["code"]: r["beta"] for r in used}
    res["verification"]["v2_beta_range"] = {"values": v2, "pass": bool(all(0.2 <= v <= 1.2 for v in v2.values()))}
    inj = {c: station(c, eb, t, inject=-1.0) for c in SITES}
    pi_ = pool(list(inj.values())); p0 = pool(used)
    rec = pi_["gamma_pct"] - p0["gamma_pct"]
    res["verification"]["v3_injection"] = {"recovered_shift_pct": rec, "pass": bool(abs(rec + 1.0) <= p0["h_pct"])}
    ok = all(v["pass"] for v in res["verification"].values())
    print(json.dumps(res["verification"], indent=1, default=float), flush=True)
    if not ok:
        (OD / "result.json").write_text(json.dumps(res, indent=1, default=float)); print("verification failed; stopping"); return
    # power gate on 2003-2015 only
    pre = {c: station(c, eb, t, t1="2015-12") for c in SITES}
    def proj(group):
        rr = []
        for c, r in pre.items():
            f = rows.get(c)
            if r and r.get("used") and f and f.get("used") and (group == "all" or SITES[c][2] == "ocean"):
                q = dict(r); q["gamma_h_pct"] = r["gamma_h_pct"] * (r["span_years"] / max(f["span_years"], 1e-9)) ** 1.5; rr.append(q)
        p = pool(rr)
        return None if p is None else p["h_pct"]
    gp = {"ocean": proj("ocean"), "all": proj("all")}
    res["power"] = {"projected_halfwidth_pct": gp, "gate": GATE}
    primary = "ocean" if (gp["ocean"] is not None and gp["ocean"] <= GATE) else ("all" if (gp["all"] is not None and gp["all"] <= GATE) else None)
    res["power"]["primary_pool"] = primary
    print("power", res["power"], flush=True)
    if primary is None:
        (OD / "result.json").write_text(json.dumps(res, indent=1, default=float)); print("power gate failed; not run"); return
    P = {"ocean": pool([r for r in used if r["kind"] == "ocean"]), "all": pool(used), "land": pool([r for r in used if r["kind"] == "land"])}
    res["pools"] = P
    pr = P[primary]
    neg_mag = abs(pr["lo"]) if pr["lo"] < 0 else 0.0
    res["decision"] = ("a uniform CERES drift large enough to carry most of the observed southern darkening is excluded by the ground network"
                       if neg_mag < GATE else "a CERES drift against the ground is present" if pr["hi"] < 0 else "undetermined")
    g = neg_mag / 100
    res["propagation"] = {"max_negative_drift_pct": neg_mag, "A_max": g * abs(CBAR_S), "share_observed": g * abs(CBAR_S) / O_S,
                          "share_residual": g * abs(CBAR_N) / RESID}
    (OD / "result.json").write_text(json.dumps(res, indent=1, default=float))
    for r in used:
        print(f"{r['code']} {r['kind']:5s} {r['years']} n {r['n_months']} beta {r['beta']:.2f} gamma {r['gamma_pct']:+.2f} ± {r['gamma_h_pct']:.2f} %/dec")
    for k, v in P.items():
        if v:
            print(k, {q: (round(x, 3) if isinstance(x, float) else x) for q, x in v.items()})
    print("decision:", res["decision"], res["propagation"])
    runlog.write(OD, {"inputs": ["data/extract/bsrn_monthly", str(EBAF.relative_to(RAW.parent.parent))]}, {"inflation": INFL})


if __name__ == "__main__":
    main()
