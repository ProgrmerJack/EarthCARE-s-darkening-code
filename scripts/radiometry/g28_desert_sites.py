"""G28: drift of the MISR albedo product (MIL3MAL) and of CERES EBAF at six pseudo-invariant desert sites (pre-registered
in docs/analysis_plan.md, 2026-11-12; sha256 in docs/prereg_hashes.txt).

Reuses g16_misr_pattern.load / deseason / trend (same cells and months for both instruments). Per site and pooled:
d_M (MISR), d_C (CERES all-sky), d_K (CERES clear-sky), D_site = d_M - d_C, in % per decade. Consequence for G27 Part A:
implied common CERES drift = d_M(pooled) - D(60S-60N, G27).
Usage: .venv/bin/python scripts/radiometry/g28_desert_sites.py      -> outputs/g28/desert_sites.json
"""
import json, sys
from pathlib import Path

import numpy as np
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
from g5_ccf_ensemble import month_index
import g16_misr_pattern as g16
from darkening.config import RAW, OUT
from darkening import runlog

OD = OUT / "g28"
SITES = {"Libya-4": (28.55, 23.39), "Libya-1": (24.42, 13.35), "Algeria-3": (30.32, 7.66), "Algeria-5": (31.02, 2.23),
         "Mauritania-1": (19.40, -9.30), "Mauritania-2": (20.85, -8.78)}
PERIODS = {"primary_2003-07_2019-12": ("2003-07", "2019-12"), "sens_2003-07_2022-09": ("2003-07", "2022-09")}
LIT = (-1.5, -0.9)                                                   # literature bracket of the MISR drift, % per decade
MIN_SITES = 4


def pct(t):
    return {"slope": 100.0 * t["slope"], "ci95": 100.0 * t["ci95"]}


def cell(lat, lon):
    return np.floor(lat) + 0.5, np.floor(lon % 360) + 0.5


def site_series(A, half):
    """ln of the albedo of the (2*half+1)^2 cells around each site (plain mean of the cells), dict site -> DataArray(time)."""
    out = {}
    for n, (la, lo) in SITES.items():
        y, x = cell(la, lo)
        ys = y + np.arange(-half, half + 1); xs = (x + np.arange(-half, half + 1)) % 360
        out[n] = np.log(A.sel(lat=ys, lon=xs).mean(("lat", "lon")))
    return out


def pooled(series):
    d = xr.concat([g16.deseason(s) for s in series.values()], "site")
    return d.mean("site").where(d.notnull().sum("site") >= MIN_SITES)


def verify(d):
    """Item 1: the committed G16 primary SH contrast is reproduced. Item 2: the site cells are deserts (clear-sky albedo > 0.25)."""
    com = json.loads((OUT / "g16" / "misr_pattern.json").read_text())
    a, b = g16.PERIODS["primary_2003-07_2019-12"]
    res, ok = {}, True
    for src, (A, S) in d.items():
        if src == "clear":
            continue
        t = g16.trend(g16.region_lnA(A, S, -60, -40) - g16.region_lnA(A, S, -20, 20), a, b)
        ref = com["primary_2003-07_2019-12"][src]["SH_minus_trop"]["slope"]
        res[f"g16_SH_contrast_{src}"] = {"here": t["slope"], "committed": ref, "pass": bool(abs(t["slope"] - ref) < 1e-6)}
        ok &= res[f"g16_SH_contrast_{src}"]["pass"]
        print(f"verify 1 [{src}] SH contrast {t['slope']:+.5f}  committed {ref:+.5f}  pass {res[f'g16_SH_contrast_{src}']['pass']}", flush=True)
    K = d["clear"][0]
    for n, (la, lo) in SITES.items():
        y, x = cell(la, lo)
        v = float(K.sel(lat=y, lon=x).mean())
        res[f"clear_albedo_{n}"] = {"cell": [float(y), float(x)], "mean_clear_sky_albedo": v, "pass": bool(v > 0.25)}
        ok &= v > 0.25
        print(f"verify 2 [{n}] cell {y:.1f} N {x:.1f} E  mean clear-sky albedo {v:.3f}  pass {v > 0.25}", flush=True)
    res["passed"] = bool(ok)
    return res


def load():
    d = g16.load()
    eb = xr.open_dataset(sorted((RAW / "ceres_ebaf_ed4.2.1").glob("CERES_EBAF_Edition4.2.1_*.nc"))[0])
    eb = eb.assign_coords(lon=eb.lon % 360).sortby("lon").sortby("lat").sel(lat=slice(-60, 60))
    eb = month_index(eb[["toa_sw_clr_t_mon", "solar_mon"]]).compute().sel(time=d["ceres"][0].time)
    ok = d["ceres"][0].notnull()                                       # the common MISR/CERES cell-months
    d["clear"] = ((eb.toa_sw_clr_t_mon / eb.solar_mon.where(eb.solar_mon > 0)).where(ok), eb.solar_mon.where(ok))
    return d


def main():
    OD.mkdir(parents=True, exist_ok=True)
    d = load()
    res = {"sites": {n: list(v) for n, v in SITES.items()}, "n_common_months": int(d["misr"][0].time.size), "verification": verify(d)}
    if not res["verification"]["passed"]:
        (OD / "desert_sites.json").write_text(json.dumps(res, indent=1, default=float))
        raise SystemExit("VERIFY FAILED: no site trend computed")
    print("VERIFY PASSED", flush=True)
    g27 = json.loads((OUT / "g27" / "outside_checks.json").read_text())
    res["g27_part_A_keys"] = list(g27["A"].keys())
    for half, tag in ((0, "cell"), (1, "cells_3x3")):
        ser = {k: site_series(d[k][0], half) for k in ("misr", "ceres", "clear")}
        r = {}
        for pname, (a, b) in PERIODS.items():
            rp = {"sites": {}}
            for n in SITES:
                m, c, k = ser["misr"][n], ser["ceres"][n], ser["clear"][n]
                rp["sites"][n] = {"d_M": pct(g16.trend(m, a, b)), "d_C": pct(g16.trend(c, a, b)), "d_K": pct(g16.trend(k, a, b)),
                                  "D_site": pct(g16.trend(m - c, a, b)), "D_site_clear": pct(g16.trend(m - k, a, b)),
                                  "n_months": int((m - c).sel(time=slice(a, b)).notnull().sum())}
            pm, pc, pk = pooled(ser["misr"]), pooled(ser["ceres"]), pooled(ser["clear"])
            pd_ = pooled({n: ser["misr"][n] - ser["ceres"][n] for n in SITES})
            pdk = pooled({n: ser["misr"][n] - ser["clear"][n] for n in SITES})
            P = {"d_M": pct(g16.trend(pm, a, b)), "d_C": pct(g16.trend(pc, a, b)), "d_K": pct(g16.trend(pk, a, b)),
                 "D_site": pct(g16.trend(pd_, a, b)), "D_site_clear": pct(g16.trend(pdk, a, b))}
            dm = [rp["sites"][n]["d_M"]["slope"] for n in SITES]
            P["site_spread_d_M_max_minus_min"] = float(max(dm) - min(dm))
            P["sites_invariant_enough"] = bool(P["site_spread_d_M_max_minus_min"] <= 1.0)
            lo, hi = P["d_M"]["slope"] - P["d_M"]["ci95"], P["d_M"]["slope"] + P["d_M"]["ci95"]
            P["misr_drift_verdict"] = ("smaller" if lo > LIT[1] else "larger" if hi < LIT[0] else "as in the literature")
            c_lo, c_hi = P["d_C"]["slope"] - P["d_C"]["ci95"], P["d_C"]["slope"] + P["d_C"]["ci95"]
            P["ceres_site_verdict"] = "no drift detected" if c_lo <= 0 <= c_hi else ("drifts downward" if c_hi < 0 else "drifts upward")
            ga = g27["A"].get(pname, {}).get("60S-60N")                       # consequence for G27 Part A (registered; added after the review found it missing)
            if ga is not None:
                imp = P["d_M"]["slope"] - ga["D_pct_per_dec"]; ici = float(np.hypot(P["d_M"]["ci95"], ga["ci95"]))
                P["implied_common_ceres_drift"] = {"slope": imp, "ci95": ici, "D_g27": ga["D_pct_per_dec"], "D_g27_ci95": ga["ci95"],
                                                   "verdict": ("no consequence drawn (sites not invariant enough)" if not P["sites_invariant_enough"] else
                                                               "no common CERES drift indicated" if abs(imp) <= ici else
                                                               "a common CERES drift is indicated" if imp + ici < 0 else "positive, not interpreted")}
                print(f"    implied common CERES drift {imp:+.3f}+-{ici:.3f}: {P['implied_common_ceres_drift']['verdict']}", flush=True)
            rp["pooled"] = P
            print(f"[{tag} {pname}] pooled d_M {P['d_M']['slope']:+.3f}+-{P['d_M']['ci95']:.3f} ({P['misr_drift_verdict']})  d_C {P['d_C']['slope']:+.3f}+-"
                  f"{P['d_C']['ci95']:.3f} ({P['ceres_site_verdict']})  d_K {P['d_K']['slope']:+.3f}+-{P['d_K']['ci95']:.3f}  D_site {P['D_site']['slope']:+.3f}+-"
                  f"{P['D_site']['ci95']:.3f}  spread {P['site_spread_d_M_max_minus_min']:.2f}", flush=True)
            for n in SITES:
                s = rp["sites"][n]
                print(f"    {n:13s} d_M {s['d_M']['slope']:+.3f}+-{s['d_M']['ci95']:.3f}  d_C {s['d_C']['slope']:+.3f}+-{s['d_C']['ci95']:.3f}  "
                      f"d_K {s['d_K']['slope']:+.3f}+-{s['d_K']['ci95']:.3f}  D {s['D_site']['slope']:+.3f}+-{s['D_site']['ci95']:.3f}  n {s['n_months']}", flush=True)
            r[pname] = rp
        res[tag] = r
    res["g27_part_A"] = g27["A"]
    (OD / "desert_sites.json").write_text(json.dumps(res, indent=1, default=float))
    runlog.write(OD, {"inputs": ["data/extract/misr_mal", "data/raw/ceres_ebaf_ed4.2.1", "outputs/g16/misr_pattern.json", "outputs/g27/outside_checks.json"]})
    print("wrote", OD / "desert_sites.json", flush=True)


if __name__ == "__main__":
    main()
