"""G74 (docs/analysis_plan.md, pre-registered 2026-11-24T07:44:26Z; sha256 in docs/prereg_hashes.txt): does the mid-latitude residual
(observed minus sonde-consistent CCF reconstruction) survive in the months when 40-60 S / N are seen at the overpass sun angles of the
tropics, where the reconstruction closes the trend? Tests a sun-angle-dependent CERES calibration error (G73b excluded a uniform one).

.venv/bin/python scripts/radiometry/g74_matched_sun_angle.py --workers 4 -> outputs/g74/result.json (+ run_log.json)
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):   # one BLAS thread per pool worker, before numpy (FAILURES.md)
    os.environ.setdefault(_v, "1")
import json, sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g21_structural as g21  # noqa: E402
from g5_ccf_ensemble import TT0, TT1  # noqa: E402
from darkening.config import OUT  # noqa: E402
from darkening import runlog  # noqa: E402

OD = OUT / "g74"
INFL = 1.5
GAMMA_T_MAX = 0.004581   # G73b, fraction per decade (0.4581 % dec-1)
ROWS = [0, 1, 2, 3] + list(range(8, 16)) + [20, 21, 22, 23]


def declination(doy):
    g = 2 * np.pi * (doy - 1) / 365.0
    return (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g) + 0.000907 * np.sin(2 * g)
            - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))


def sza(lat_deg, doy, hour):
    d = declination(doy); phi = np.deg2rad(lat_deg); h = np.deg2rad((hour - 12.0) * 15.0)
    c = np.sin(phi) * np.sin(d) + np.cos(phi) * np.cos(d) * np.cos(h)
    return np.rad2deg(np.arccos(np.clip(c, -1, 1)))


def doy15(m):
    return pd.Timestamp(2015, m, 15).day_of_year


def season_means(e, times, months):
    """Mean of e over `months` per season-year (Jul-Dec months labelled by their year, Jan-Jun by year - 1 when the set spans New
    Year; otherwise by calendar year); complete seasons only, inside the trend window."""
    spans = 12 in months and 1 in months          # season wraps New Year only if it holds both December and January (fix 2026-11-24)
    w = (times >= pd.Timestamp(TT0 + "-01")) & (times <= pd.Timestamp(TT1 + "-01"))
    lab = np.array([(t.year if t.month >= 7 else t.year - 1) if spans else t.year for t in times])
    sel = w & np.isin(times.month, list(months)) & np.isfinite(e)
    df = pd.DataFrame({"y": lab[sel], "e": e[sel]})
    g = df.groupby("y")["e"]
    m = g.mean()[g.count() == len(months)]
    return m.index.values.astype(float), m.values


def slope_t(x, y):
    n = x.size; b, c = np.polyfit(x, y, 1); r = y - (b * x + c)
    se = np.sqrt(np.sum(r ** 2) / (n - 2) / np.sum((x - x.mean()) ** 2))
    return float(b * 10), float(stats.t.ppf(0.975, n - 2) * se * 10), int(n)


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    OD.mkdir(parents=True, exist_ok=True)
    res = {"verification": {}}
    # sun angles
    v3 = float(sza(0.0, pd.Timestamp(2015, 3, 21).day_of_year, 10.5))
    res["verification"]["v3_sza_equator_equinox_1030"] = {"value": v3, "pass": bool(abs(v3 - 22.5) <= 0.6)}
    N = g21.Norm([(i, j) for i in ROWS for j in range(72)], g21.WORKERS)
    v = N.verify(); res["verification"]["v1_norm_verify"] = {"pass": bool(v["passed"])}
    la = N.lat.values; wl = N.wlat; one = np.ones((la.size, 72), bool)
    masks = {"T": (np.abs(la) < 20)[:, None] & one, "S": (la < -40)[:, None] & one, "N": (la > 40)[:, None] & one}
    rows = {"T": np.abs(la) < 20, "S": la < -40, "N": la > 40}
    th = {b: {m: float(np.average([np.mean([sza(l, doy15(m), 10.5), sza(l, doy15(m), 13.5)]) for l in la[r]], weights=wl[r]))
              for m in range(1, 13)} for b, r in rows.items()}
    tr = [sza(l, doy15(m), h) for l in la[rows["T"]] for m in range(1, 13) for h in (10.5, 13.5)]
    TH = (float(min(tr)), float(max(tr)))
    matched = {b: [m for m in range(1, 13) if TH[0] <= th[b][m] <= TH[1]] for b in ("S", "N")}
    res["theta_band_month"] = th; res["theta_tropics_range"] = TH; res["matched_months"] = matched
    # residual series
    yh = N.Y_mean("E", N.names_w); e_box = np.where(np.isfinite(N.ya), N.ya - yh, np.nan)
    tgt = N.tgt.transpose("time", "lat", "lon").values.astype(np.float64)
    times = N.times
    w = (times >= pd.Timestamp(TT0 + "-01")) & (times <= pd.Timestamp(TT1 + "-01"))
    full = json.loads((OUT / "g73" / "result_g73b.json").read_text())["bands"]
    v2 = {}
    E = {}; Ym = {}; C = {}
    for b, mk in masks.items():
        fm = mk & N.fitted
        E[b] = g21.band_series(e_box, fm, wl)
        Ym[b] = [g21.band_series(N.Y[f"E|{m}"], fm, wl) for m in N.names_w]
        C[b] = g21.band_series(tgt, fm, wl)
        v2[b] = float(g21.trend_ci(E[b], times)["slope"] - full[b]["r"])
    res["verification"]["v2_full_year_vs_g73b"] = {"diff": v2, "pass": bool(all(abs(x) <= 1e-6 for x in v2.values()))}
    ok = all(x["pass"] for x in res["verification"].values())
    print(json.dumps(res["verification"], indent=1, default=float), flush=True)
    print("theta range tropics", TH, "matched", matched, flush=True)
    if not ok:
        (OD / "result.json").write_text(json.dumps(res, indent=1, default=float)); print("verification failed; stopping"); return

    def stat(b, months):
        x, y = season_means(E[b], times, months)
        r, hres, n = slope_t(x, y); hres *= INFL
        sl = []
        for ym in Ym[b]:
            xx, yy = season_means(ym, times, months); sl.append(slope_t(xx, yy)[0])
        sd = float(np.std(sl, ddof=1)); h = float(np.hypot(hres, 2 * sd))
        cb = float(np.nanmean(C[b][w & np.isin(times.month, months)]))
        return {"months": months, "n_seasons": n, "r": r, "h_res": hres, "sd_rec": sd, "h": h, "Cbar": cb,
                "gamma_pct": 100 * r / abs(cb), "gamma_lo_pct": 100 * (r - h) / abs(cb),
                "r_distinguishable_from_zero": bool(r - h > 0)}

    out = {}
    for b in ("S", "N"):
        mm = matched[b]; un = [m for m in range(1, 13) if m not in mm]
        out[b] = {"matched": stat(b, mm), "unmatched": stat(b, un), "tropics_same_months": stat("T", mm)}
    res["bands"] = out
    lows = {b: out[b]["matched"]["gamma_lo_pct"] / 100 for b in ("S", "N")}
    pts = {b: out[b]["matched"]["gamma_pct"] / 100 for b in ("S", "N")}
    res["decision"] = ("a sun-angle-dependent calibration error cannot carry the matched-theta mid-latitude residuals"
                       if all(x > GAMMA_T_MAX for x in lows.values()) else
                       "it could carry them" if all(x <= GAMMA_T_MAX for x in pts.values()) else "undetermined")
    res["gamma_T_max_pct"] = 100 * GAMMA_T_MAX
    (OD / "result.json").write_text(json.dumps(res, indent=1, default=float))
    for b in ("S", "N"):
        for k in ("matched", "unmatched", "tropics_same_months"):
            s = out[b][k]
            print(f"{b} {k:20s} months {s['months']} n {s['n_seasons']} r {s['r']:+.3f} h {s['h']:.3f} (res {s['h_res']:.3f}, sd {s['sd_rec']:.3f})"
                  f" Cbar {s['Cbar']:+.1f} gamma {s['gamma_pct']:+.2f} lo {s['gamma_lo_pct']:+.2f} %/dec")
    print("decision:", res["decision"])
    runlog.write(OD, {"inputs": ["outputs/g5/ccf5.nc", "outputs/g5/target5.nc", "data/extract/fbct42_ta_4a", "data/extract/fbct42_n20_1b",
                                 "outputs/g73/result_g73b.json"]}, {"inflation": INFL, "gamma_T_max": GAMMA_T_MAX})


if __name__ == "__main__":
    main()
