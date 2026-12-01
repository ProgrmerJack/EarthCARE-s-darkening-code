"""G30: MISR's drift from an ensemble of bright, nearly cloud-free desert cells, and the fraction f of the CERES ocean
darkening of Jul 2011-Dec 2019 that the MISR bands confirm (pre-registered in docs/analysis_plan.md, 2026-11-12; sha256
in docs/prereg_hashes.txt).

f_b = 1 - (pi_b - d_b) / (-s_b T_C):  pi_b = trend of ln A_b - s_b ln A_CERES over the ocean, d_b = trend of the desert
ensemble mean of ln A_b, s_b = anomaly slope of ln A_b on ln A_CERES (whole period), T_C = CERES ocean trend.
Usage: .venv/bin/python scripts/radiometry/g30_misr_desert_ensemble.py     (verification first; stops if it fails)
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
from g5_ccf_ensemble import month_index
import g16_misr_pattern as g16
import g28_desert_sites as g28
import g29_misr_bands as g29
from darkening.config import RAW, OUT
from darkening.grids import land_fraction_1deg
from darkening import runlog

OD = OUT / "g30"
WHOLE, H1, H2 = ("2003-07", "2019-12"), ("2003-07", "2011-06"), ("2011-07", "2019-12")
PERIODS = {"H2_2011-07_2019-12": H2, "whole_2003-07_2019-12": WHOLE, "H1_2003-07_2011-06": H1}
BANDS = ["infrared_865", "red_670", "broadband", "blue_443", "green_555"]
SEED = 20261112
REG = {"sahara_west_of_15E": lambda la, lo: (la > 10) & (la < 40) & ((lo >= 340) | (lo < 15)),
       "sahara_15_35E": lambda la, lo: (la > 10) & (la < 40) & (lo >= 15) & (lo < 35),
       "arabia_iran_35_65E": lambda la, lo: (la > 10) & (la < 40) & (lo >= 35) & (lo < 65)}


def pct(t):
    return {"slope": 100.0 * t["slope"], "ci95": 100.0 * t["ci95"]}


def ebaf_aux(tsel):
    eb = xr.open_dataset(sorted((RAW / "ceres_ebaf_ed4.2.1").glob("CERES_EBAF_Edition4.2.1_*.nc"))[0])
    eb = eb.assign_coords(lon=eb.lon % 360).sortby("lon").sortby("lat").sel(lat=slice(-60, 60))
    eb = month_index(eb[["toa_sw_clr_t_mon", "solar_mon", "cldarea_total_daynight_mon"]]).compute().sel(time=tsel)
    return (eb.toa_sw_clr_t_mon / eb.solar_mon.where(eb.solar_mon > 0)), eb.cldarea_total_daynight_mon


def ens_series(lnA, cells):
    """Mean over the ensemble cells of the deseasonalised ln A (a month needs half of the cells)."""
    x = lnA.sel(time=slice(*WHOLE)).stack(c=("lat", "lon")).isel(c=cells)
    x = x - x.groupby("time.month").mean("time").sel(month=x["time.month"]).drop_vars("month")
    return x.mean("c").where(x.notnull().mean("c") >= 0.5)


def frac(pi, d, s, TC):
    den = -s * TC["slope"]
    return {"slope": 1.0 - (pi["slope"] - d["slope"]) / den, "ci95": float(np.hypot(pi["ci95"], d["ci95"]) / abs(den))}


def verdict(f):
    return ("MISR confirms the darkening" if f["slope"] - f["ci95"] > 0.5 else
            "MISR does not show it" if f["slope"] + f["ci95"] < 0.5 else "does not discriminate")


def synthetic():
    """Common drift on desert and ocean series plus an ocean trend: f is returned within its interval (f_true 0.7 and 0.0)."""
    rng = np.random.default_rng(SEED)
    t = pd.date_range("2011-07-01", "2019-12-01", freq="MS"); n = t.size; dec = np.arange(n) / 120.0
    out, ok = {}, True
    for ftrue in (0.7, 0.0):
        s, TC, drift = 1.3, -0.019, -0.009
        x = np.zeros(n)
        for i in range(1, n):
            x[i] = 0.5 * x[i - 1] + rng.normal(0, 0.01)
        lnC = xr.DataArray(x + TC * dec, dims="time", coords={"time": t})
        lnB = xr.DataArray(s * (x + ftrue * TC * dec) + drift * dec + rng.normal(0, 0.002, n), dims="time", coords={"time": t})
        des = xr.DataArray(drift * dec + rng.normal(0, 0.004, n), dims="time", coords={"time": t})
        a, b = "2011-07", "2019-12"
        sfit = g29.anomaly_slope(lnC, lnB, a, b)["slope"]
        f = frac(pct(g16.trend(lnB - sfit * lnC, a, b)), pct(g16.trend(des, a, b)), sfit, pct(g16.trend(lnC, a, b)))
        # The weather series x has a trend of its own in a finite record, and the band shows all of it. What the band confirms of
        # the CERES trend is therefore trend(x + f TC t) / trend(x + TC t), not f (first run failed on this, 2026-11-12; FAILURES.md).
        shown = xr.DataArray(x + ftrue * TC * dec, dims="time", coords={"time": t})
        fexp = g16.trend(shown, a, b)["slope"] / g16.trend(lnC, a, b)["slope"]
        good = abs(f["slope"] - fexp) <= f["ci95"]
        out[f"f_true_{ftrue}"] = {"f": f, "f_expected_in_this_realisation": float(fexp), "s_fit": sfit, "pass": bool(good)}
        ok &= good
        print(f"verify 2 synthetic imposed {ftrue}: expected {fexp:+.3f}  f {f['slope']:+.3f} +- {f['ci95']:.3f}  s {sfit:.3f}  pass {good}", flush=True)
    out["passed"] = bool(ok)
    return out


def main():
    OD.mkdir(parents=True, exist_ok=True)
    d = g29.load_spec(True)
    lf = land_fraction_1deg().sel(lat=slice(-60, 60))
    oc = g29.region_series(d, lf, -60, 60, "ocean")
    res = {"periods": {k: list(v) for k, v in PERIODS.items()}}
    # ---- verification item 1 (numbers of the G29 review, own code there) and item 2, before the ensemble is used
    v = {}
    TC2 = pct(g16.trend(oc["ceres"], *H2)); Tn2 = pct(g16.trend(oc["infrared_865"], *H2))
    six = g28.pooled(g28.site_series(d["infrared_865"][0], 0)); dn6 = pct(g16.trend(six, *H2))
    for name, got, ref in (("T_C_H2", TC2, (-1.88, 0.75)), ("T_nir_H2", Tn2, (-2.63, 1.13)), ("six_site_d_nir_H2", dn6, (-0.88, 1.19))):
        p = bool(abs(got["slope"] - ref[0]) <= 0.02 and abs(got["ci95"] - ref[1]) <= 0.02)
        v[name] = {"here": got, "review": list(ref), "pass": p}
        print(f"verify 1 {name}: {got['slope']:+.3f} +- {got['ci95']:.3f}  review {ref[0]:+.2f} +- {ref[1]:.2f}  pass {p}", flush=True)
    v["synthetic"] = synthetic()
    v["passed"] = bool(all(v[k]["pass"] for k in ("T_C_H2", "T_nir_H2", "six_site_d_nir_H2")) and v["synthetic"]["passed"])
    res["verification"] = v
    if not v["passed"]:
        (OD / "misr_desert_ensemble.json").write_text(json.dumps(res, indent=1, default=float))
        raise SystemExit("VERIFY FAILED: the ensemble is not used")
    print("VERIFY PASSED", flush=True)
    # ---- desert ensemble, fixed from CERES climatologies and MISR coverage only
    A0 = d["infrared_865"][0]
    K, cld = ebaf_aux(A0.time)
    w = dict(time=slice(*WHOLE))
    kbar, cbar = K.sel(**w).mean("time"), cld.sel(**w).mean("time")
    cmax = float(cld.max())
    cthr = 30.0 if cmax > 1.5 else 0.30
    lfa = lf.reindex_like(kbar, method="nearest", tolerance=1e-6)
    cover = A0.sel(**w).notnull().mean("time")
    sel = (lfa > 0.9) & (kbar >= 0.30) & (cbar <= cthr) & (cover >= 0.95)
    st = sel.stack(c=("lat", "lon"))
    cells = np.flatnonzero(st.values)
    la, lo = st.lat.values[cells], st.lon.values[cells]
    regs = {k: f(la, lo) for k, f in REG.items()}
    regs["other"] = ~np.logical_or.reduce(list(regs.values()))
    res["ensemble"] = {"n_cells": int(cells.size), "cloud_threshold": cthr, "cloud_field_max": cmax,
                       "n_by_region": {k: int(m.sum()) for k, m in regs.items()},
                       "lat_range": [float(la.min()), float(la.max())] if cells.size else None,
                       "mean_clear_sky_albedo": float(kbar.stack(c=("lat", "lon")).isel(c=cells).mean()) if cells.size else None,
                       "mean_cloud_fraction": float(cbar.stack(c=("lat", "lon")).isel(c=cells).mean()) if cells.size else None}
    print("ensemble", json.dumps(res["ensemble"]), flush=True)
    res["falsifiers"] = {"fewer_than_100_cells": bool(cells.size < 100)}
    if cells.size < 100:
        (OD / "misr_desert_ensemble.json").write_text(json.dumps(res, indent=1, default=float))
        raise SystemExit("fewer than 100 ensemble cells")
    des = {b: ens_series(np.log(d[b][0]), cells) for b in BANDS}
    desK = ens_series(np.log(K.where(A0.notnull())), cells)
    s = {b: g29.anomaly_slope(oc["ceres"], oc[b], *WHOLE) for b in BANDS}
    out = {}
    for pname, (a, b_) in PERIODS.items():
        TC = pct(g16.trend(oc["ceres"], a, b_))
        dK = pct(g16.trend(desK, a, b_))
        r = {"T_C": TC, "ceres_clear_sky_ensemble_trend": dK, "bands": {}}
        for b in BANDS:
            sb = s[b]["slope"]
            dd = pct(g16.trend(des[b], a, b_))
            pi = pct(g16.trend(oc[b] - sb * oc["ceres"], a, b_))
            Tb = pct(g16.trend(oc[b], a, b_))
            f = frac(pi, dd, sb, TC)
            d_alt = {"slope": dd["slope"] - dK["slope"], "ci95": float(np.hypot(dd["ci95"], dK["ci95"]))}
            f_alt = frac(pi, d_alt, sb, TC)
            reg_d = {k: pct(g16.trend(ens_series(np.log(d[b][0]), cells[m]), a, b_)) for k, m in regs.items() if m.sum() >= 10}
            sp = [x["slope"] for x in reg_d.values()]
            r["bands"][b] = {"s_b": s[b], "T_b": Tb, "d_b": dd, "pi_b": pi, "f": f, "verdict": verdict(f),
                             "f_with_drift_minus_ceres_clear": f_alt, "verdict_alt": verdict(f_alt),
                             "d_b_by_region": reg_d, "regional_spread": float(max(sp) - min(sp)) if sp else None}
            print(f"[{pname}] {b:13s} T_C {TC['slope']:+.2f}+-{TC['ci95']:.2f}  T_b {Tb['slope']:+.2f}  d_b {dd['slope']:+.2f}+-{dd['ci95']:.2f} "
                  f"(regions {', '.join(f'{x:+.2f}' for x in sp)})  pi {pi['slope']:+.2f}+-{pi['ci95']:.2f}  f {f['slope']:+.2f}+-{f['ci95']:.2f} "
                  f"{verdict(f)} | alt f {f_alt['slope']:+.2f}+-{f_alt['ci95']:.2f}", flush=True)
        n, rd = r["bands"]["infrared_865"], r["bands"]["red_670"]
        opp = {n["verdict"], rd["verdict"]} == {"MISR confirms the darkening", "MISR does not show it"}
        r["registered_verdict_near_infrared"] = "bands disagree" if opp else n["verdict"]
        r["reference_not_stable"] = bool(n["regional_spread"] is not None and n["regional_spread"] > 1.0)
        r["ceres_clear_sky_changed"] = bool(abs(dK["slope"]) > 0.5 and abs(dK["slope"]) > dK["ci95"])
        print(f"[{pname}] verdict (near-infrared): {r['registered_verdict_near_infrared']}  reference_not_stable {r['reference_not_stable']}  "
              f"CERES clear-sky ensemble trend {dK['slope']:+.2f}+-{dK['ci95']:.2f} (changed: {r['ceres_clear_sky_changed']})", flush=True)
        out[pname] = r
    res["results"] = out
    (OD / "misr_desert_ensemble.json").write_text(json.dumps(res, indent=1, default=float))
    runlog.write(OD, {"inputs": ["data/extract/misr_mal_spec", "data/raw/ceres_ebaf_ed4.2.1"]})
    print("wrote", OD / "misr_desert_ensemble.json", flush=True)


if __name__ == "__main__":
    main()
