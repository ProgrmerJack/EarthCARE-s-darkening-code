"""G35: do two instruments that share nothing with CERES show the southern shift of 2016? (pre-registered in
docs/analysis_plan.md, "G35", 2026-11-12T15:42:32Z)

Part A  MISR bands vs CERES EBAF at ocean 40-60 S (primary), 40-60 N, 20 S-20 N, 60 S-60 N. Step = mean(Jan 2017-Dec 2019) -
        mean(Jan 2011-Dec 2015) of a deseasonalised monthly series. f_b = 1 - (dp_b - dd_b) / (-s_b dC), p_b = ln A_b - s_b ln A_CERES,
        dd_b the step of the 593-cell desert-ensemble series of the band (G30), s_b the G29 anomaly slope on CERES (Jul 2003-Dec 2019).
Part B  VIIRS (cldprop_snpp) and MODIS Aqua (cldprop_aqua) liquid x_tau = ln tau, x_r = ln r_e, x_N = ln N_d over the G24 ocean 5-degree
        boxes at 40-60 S and 40-60 N. Before Mar 2012-Dec 2015, after Jan 2017-Dec 2019.
Step interval: window means; se = sqrt(v1/n1eff + v2/n2eff), n_eff = n (1 - r1)/(1 + r1), r1 = lag-1 autocorrelation of the window (floored at 0),
        v = sample variance; interval = 1.96 se.

Stages (`python scripts/southern_shift/g35_independent_step.py verify a|b | a | b`): each of a, b refuses to start unless the stored verification of its part
passed. verify computes no step of any MISR band, desert series or VIIRS field.
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, sys, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g16_misr_pattern as g16
import g29_misr_bands as g29
import g30_misr_desert_ensemble as g30
import g24_property_budget as g24
from darkening.config import OUT
from darkening.grids import land_fraction_1deg
from darkening import runlog

warnings.filterwarnings("ignore", category=RuntimeWarning)
OD = OUT / "g35"
DEST = OD / "independent_step.json"
WHOLE = g30.WHOLE
BEFORE_A, AFTER_A = ("2011-01", "2015-12"), ("2017-01", "2019-12")
BEFORE_B, AFTER_B = ("2012-03", "2015-12"), ("2017-01", "2019-12")
BANDS = g30.BANDS
REGIONS = {"ocean_40-60S": (-60, -40), "ocean_40-60N": (40, 60), "ocean_20S-20N": (-20, 20), "ocean_60S-60N": (-60, 60)}
PRIMARY_REGION, PRIMARY_BAND = "ocean_40-60S", "infrared_865"
TOL = 0.01
SEED = 20261112


def jdump(o):
    return json.loads(json.dumps(o, default=float))


def load_json():
    return json.loads(DEST.read_text()) if DEST.exists() else {}


def save_json(d):
    OD.mkdir(parents=True, exist_ok=True)
    DEST.write_text(json.dumps(d, indent=1, default=float))


def require(item):
    if not load_json().get("verification", {}).get(item, {}).get("passed"):
        raise SystemExit(f"stored verification {item} has not passed: run `verify {item[-1]}` first")


# ------------------------------------------------------------------------------------------------ the step statistic
def _win(x):
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    v = x[ok]
    n = int(v.size)
    if n < 3:
        return {"n": n, "mean": float("nan"), "var_of_mean": float("nan"), "r1": float("nan"), "n_eff": float("nan")}
    pair = ok[:-1] & ok[1:]                                         # consecutive entries both present
    a, b = x[:-1][pair], x[1:][pair]
    r1 = float(np.corrcoef(a, b)[0, 1]) if a.size > 2 and a.std() > 0 and b.std() > 0 else 0.0
    r1 = max(r1, 0.0)
    n_eff = n * (1 - r1) / (1 + r1)
    return {"n": n, "mean": float(v.mean()), "var_of_mean": float(v.var(ddof=1) / n_eff), "r1": r1, "n_eff": float(n_eff)}


def step(before, after):
    """mean(after) - mean(before) and its 1.96 se interval (arrays of the window months, NaN = missing)."""
    wb, wa = _win(before), _win(after)
    se = float(np.sqrt(wb["var_of_mean"] + wa["var_of_mean"]))
    return {"step": wa["mean"] - wb["mean"], "se": se, "ci95": 1.96 * se, "n_before": wb["n"], "n_after": wa["n"],
            "r1_before": wb["r1"], "r1_after": wa["r1"], "n_eff_before": wb["n_eff"], "n_eff_after": wa["n_eff"],
            "mean_before": wb["mean"], "mean_after": wa["mean"]}


def synthetic_step():
    """Noiseless step is recovered exactly; AR(1) noise with an imposed step: coverage of the interval over 400 seeds (informational)."""
    t = pd.date_range("2011-01-01", "2019-12-01", freq="MS")
    imposed = np.where(t >= "2017-01-01", -0.02, 0.0)
    bm, am = (t >= "2011-01-01") & (t <= "2015-12-01"), t >= "2017-01-01"
    ex = step(imposed[bm], imposed[am])
    exact = bool(abs(ex["step"] + 0.02) < 1e-12)
    cov = 0
    for sd in range(400):
        rng = np.random.default_rng(SEED + sd)
        x = np.zeros(t.size)
        for i in range(1, t.size):
            x[i] = 0.5 * x[i - 1] + rng.normal(0, 0.01)
        r = step((x + imposed)[bm], (x + imposed)[am])
        cov += int(abs(r["step"] + 0.02) <= r["ci95"])
    return {"noiseless_exact": exact, "coverage_400_seeds_AR1_0.5": cov / 400.0, "passed": exact}


# ------------------------------------------------------------------------------------------------ Part A helpers
def select_cells(d, lf):
    """The G30 desert-ensemble selection, as in g30_misr_desert_ensemble.main (fixed from CERES climatologies and MISR coverage only)."""
    A0 = d["infrared_865"][0]
    K, cld = g30.ebaf_aux(A0.time)
    w = dict(time=slice(*WHOLE))
    kbar, cbar = K.sel(**w).mean("time"), cld.sel(**w).mean("time")
    cthr = 30.0 if float(cld.max()) > 1.5 else 0.30
    lfa = lf.reindex_like(kbar, method="nearest", tolerance=1e-6)
    cover = A0.sel(**w).notnull().mean("time")
    sel = (lfa > 0.9) & (kbar >= 0.30) & (cbar <= cthr) & (cover >= 0.95)
    return np.flatnonzero(sel.stack(c=("lat", "lon")).values)


def dse(s):
    """Deseasonalise a monthly series with the calendar-month means of Jul 2003-Dec 2019 (applied to every month of s)."""
    clim = s.sel(time=slice(*WHOLE)).groupby("time.month").mean("time")
    return s - clim.sel(month=s["time.month"]).drop_vars("month")


def ens_series_ext(lnA, cells):
    """g30.ens_series over every month of lnA (climatology from Jul 2003-Dec 2019); a month needs half of the cells."""
    x = lnA.stack(c=("lat", "lon")).isel(c=cells)
    clim = x.sel(time=slice(*WHOLE)).groupby("time.month").mean("time")
    x = x - clim.sel(month=x["time.month"]).drop_vars("month")
    return x.mean("c").where(x.notnull().mean("c") >= 0.5)


def monthly(s, a, b):
    """Series on the full monthly index a..b (NaN where absent) as a numpy array."""
    return s.reindex(time=pd.date_range(f"{a}-01", f"{b}-01", freq="MS")).values


def yearly_pct(s, y0=2009, y1=2021):
    s = s.sel(time=slice(f"{y0}-01", f"{y1}-12"))
    return {int(y): float(100.0 * s.sel(time=str(y)).mean()) for y in range(y0, y1 + 1)}


def frac_(dp, dd, s, dC):
    den = -s * dC["step"]
    dd = dd if dd is not None else {"step": 0.0, "ci95": 0.0}
    return {"f": 1.0 - (dp["step"] - dd["step"]) / den, "ci95": float(np.hypot(dp["ci95"], dd["ci95"]) / abs(den))}


def verdict_a(f, dC):
    if not (dC["step"] + dC["ci95"] < 0):
        return "no verdict (CERES step is not negative with its interval)"
    return ("MISR shows the shift" if f["f"] - f["ci95"] > 0.5 else "MISR does not show it" if f["f"] + f["ci95"] < 0.5 else "does not discriminate")


# ------------------------------------------------------------------------------------------------ verification
def verify_a():
    c = json.loads((OUT / "g30" / "misr_desert_ensemble.json").read_text())
    ref = c["results"]["H2_2011-07_2019-12"]
    out = {"ref_json": "outputs/g30/misr_desert_ensemble.json", "period": list(g30.H2)}
    d = g29.load_spec(True)
    lf = land_fraction_1deg().sel(lat=slice(-60, 60))
    oc = g29.region_series(d, lf, -60, 60, "ocean")
    cells = select_cells(d, lf)
    out["n_cells"] = {"here": int(cells.size), "committed": c["ensemble"]["n_cells"], "pass": bool(cells.size == c["ensemble"]["n_cells"])}
    a, b = g30.H2
    lnN = np.log(d["infrared_865"][0])
    dser = g30.ens_series(lnN, cells)
    ext = ens_series_ext(lnN, cells)
    same = bool(np.allclose(ext.sel(time=dser.time).values, dser.values, equal_nan=True, atol=1e-12))
    out["ext_series_equals_g30_ens_series"] = {"pass": same}
    sN = g29.anomaly_slope(oc["ceres"], oc["infrared_865"], *WHOLE)
    got = {"T_C": g30.pct(g16.trend(oc["ceres"], a, b)), "d_nir": g30.pct(g16.trend(dser, a, b)),
           "pi_nir": g30.pct(g16.trend(oc["infrared_865"] - sN["slope"] * oc["ceres"], a, b))}
    want = {"T_C": ref["T_C"], "d_nir": ref["bands"]["infrared_865"]["d_b"], "pi_nir": ref["bands"]["infrared_865"]["pi_b"]}
    reg = {"T_C": -1.88, "d_nir": -0.75, "pi_nir": -0.13}
    ok = out["n_cells"]["pass"] and same
    for k in got:
        p = bool(abs(got[k]["slope"] - reg[k]) <= TOL)
        out[k] = {"here": got[k], "committed": want[k], "registered_value": reg[k], "pass": p}
        print(f"verify A {k}: {got[k]['slope']:+.4f} +- {got[k]['ci95']:.4f}   registered {reg[k]:+.2f}  committed {want[k]['slope']:+.4f}  pass {p}", flush=True)
        ok &= p
    out["synthetic_step"] = synthetic_step()
    print(f"verify A step function: noiseless exact {out['synthetic_step']['noiseless_exact']}, interval coverage (informational) {out['synthetic_step']['coverage_400_seeds_AR1_0.5']:.3f}", flush=True)
    ok &= out["synthetic_step"]["passed"]
    print(f"verify A n_cells {cells.size} (committed {c['ensemble']['n_cells']}), extended desert series equals G30's: {same}", flush=True)
    out["passed"] = bool(ok)
    return out


def verify_b():
    ref = json.loads((OUT / "g24" / "property_budget.json").read_text())["instrument_check"]["40-60S"]["trend_aqua_minus_snpp_pct_per_dec"]
    r = g24.instrument_check("40-60S")
    t = r["trend_aqua_minus_snpp_pct_per_dec"]
    out = {"here": t, "committed": ref, "registered": [2.218, 1.528], "n_boxes": r["n_boxes"], "n_sample_months": r["n_sample_months"]}
    ok = bool(abs(t["slope"] - 2.218) <= TOL and abs(t["ci95"] - 1.528) <= TOL)
    out["passed"] = ok
    print(f"verify B Aqua - SNPP x_N (S): {t['slope']:+.4f} +- {t['ci95']:.4f}   registered +2.218 +- 1.528  pass {ok}", flush=True)
    return out


# ------------------------------------------------------------------------------------------------ Part A
def part_a():
    d = g29.load_spec(True)
    lf = land_fraction_1deg().sel(lat=slice(-60, 60))
    cells = select_cells(d, lf)
    desert = {b: ens_series_ext(np.log(d[b][0]), cells) for b in BANDS}
    res = {"windows": {"before": list(BEFORE_A), "after": list(AFTER_A)}, "n_desert_cells": int(cells.size), "regions": {}}
    ya, yb = BEFORE_A[0], AFTER_A[1]
    slice_ = lambda arr_s: (monthly(arr_s, *BEFORE_A), monthly(arr_s, *AFTER_A))
    dd = {b: step(*slice_(desert[b])) for b in BANDS}
    res["desert_steps_pct"] = {b: {k: (100 * v if k in ("step", "se", "ci95", "mean_before", "mean_after") else v) for k, v in dd[b].items()} for b in BANDS}
    res["desert_yearly_means_2009_2021_pct"] = {b: yearly_pct(desert[b]) for b in BANDS}
    for rname, (la0, la1) in REGIONS.items():
        oc = g29.region_series(d, lf, la0, la1, "ocean")
        lnC = dse(oc["ceres"])
        dC = step(*slice_(lnC))
        R = {"delta_C_pct": {k: (100 * v if k in ("step", "se", "ci95", "mean_before", "mean_after") else v) for k, v in dC.items()},
             "ceres_yearly_means_2009_2021_pct": yearly_pct(lnC), "bands": {}}
        dCs = dC  # ln units for f
        for b in BANDS:
            sb = g29.anomaly_slope(oc["ceres"], oc[b], *WHOLE)
            s = sb["slope"]
            lnB = dse(oc[b])
            p = lnB - s * lnC
            dp, dB = step(*slice_(p)), step(*slice_(lnB))
            f = frac_(dp, dd[b], s, dCs)
            f0 = frac_(dp, None, s, dCs)
            pc = lambda r: {k: (100 * v if k in ("step", "se", "ci95", "mean_before", "mean_after") else v) for k, v in r.items()}
            R["bands"][b] = {"s_b": sb, "delta_p_b_pct": pc(dp), "delta_d_b_pct": res["desert_steps_pct"][b], "delta_band_pct": pc(dB),
                             "f_b": f, "verdict": verdict_a(f, dCs), "f_b_no_drift_correction": f0, "verdict_no_drift_correction": verdict_a(f0, dCs),
                             "n_valid_months": {"ceres": [dC["n_before"], dC["n_after"]], "band": [dB["n_before"], dB["n_after"]],
                                                "p_b": [dp["n_before"], dp["n_after"]], "desert": [dd[b]["n_before"], dd[b]["n_after"]]},
                             "band_yearly_means_2009_2021_pct": yearly_pct(lnB)}
            print(f"[{rname}] {b:13s} dC {R['delta_C_pct']['step']:+.3f}+-{R['delta_C_pct']['ci95']:.3f}  s {s:.3f}  dp {100*dp['step']:+.3f}+-{100*dp['ci95']:.3f}  "
                  f"dd {100*dd[b]['step']:+.3f}+-{100*dd[b]['ci95']:.3f}  f {f['f']:+.2f}+-{f['ci95']:.2f} {R['bands'][b]['verdict']} | no-corr f {f0['f']:+.2f}+-{f0['ci95']:.2f}", flush=True)
        res["regions"][rname] = R
    pr = res["regions"][PRIMARY_REGION]
    nv = pr["bands"][PRIMARY_BAND]["n_valid_months"]
    res["falsifiers"] = {"delta_C_primary_not_negative_with_interval": bool(not (dCs_neg(pr))),
                         "fewer_than_30_valid_months_in_a_window_primary": bool(min(min(v) for v in nv.values()) < 30), "valid_months_primary": nv}
    res["primary"] = {"region": PRIMARY_REGION, "band": PRIMARY_BAND, "prior": "MISR shows the shift", "verdict": pr["bands"][PRIMARY_BAND]["verdict"],
                      "f_b": pr["bands"][PRIMARY_BAND]["f_b"], "f_b_no_drift_correction": pr["bands"][PRIMARY_BAND]["f_b_no_drift_correction"]}
    print("PRIMARY", json.dumps(res["primary"], default=float), "FALSIFIERS", json.dumps(res["falsifiers"], default=float), flush=True)
    return res


def dCs_neg(R):
    c = R["delta_C_pct"]
    return c["step"] + c["ci95"] < 0


# ------------------------------------------------------------------------------------------------ Part B
def part_b():
    EB = None
    tm = g24.tmask
    res = {"windows": {"before": list(BEFORE_B), "after": list(AFTER_B)}, "samples": {}}
    F = {"viirs": g24.get_feat("snpp"), "aqua": g24.get_feat("aqua")}
    Q = {"x_tau": "xtau", "x_r": "xr", "x_N": "xN"}
    for sample in ("all_months", "sunlit_months_sensitivity"):
        S = {}
        for band in g24.BANDS:
            months = None if sample == "all_months" else list(g24.SUN[band])
            inm = np.ones(g24.NT, bool) if months is None else np.isin(g24.MON, months)
            bef, aft = tm(*BEFORE_B) & inm, tm(*AFTER_B) & inm
            win, ext = bef | aft, tm("2012-03", "2021-12") & inm
            cand = g24.cand_boxes(g24.LAND_OCEAN) & g24.BAND2D[band]
            boxes = {k: g24.box_set(F[k]["valid5"], win, cand) for k in F}
            inter = boxes["viirs"] & boxes["aqua"]
            union = boxes["viirs"] | boxes["aqua"]
            B = {"n_boxes": {k: int(v.sum()) for k, v in boxes.items()} | {"intersection": int(inter.sum()), "union": int(union.sum())},
                 "box_set_difference_fraction": float((boxes["viirs"] ^ boxes["aqua"]).sum() / max(boxes["viirs"].sum(), boxes["aqua"].sum())),
                 "n_window_months": {"before": int(bef.sum()), "after": int(aft.sum())}, "instruments": {}, "difference_viirs_minus_aqua": {}}
            ser = {}
            for k in F:
                I = {}
                for qn, qk in Q.items():
                    an = g24.anomaly(F[k][qk], ext, boxes[k], clim_mask=win)
                    s = g24.bseries(an, boxes[k], band)
                    ser[(k, qn)] = s
                    st = step(s[bef], s[aft])
                    yr = {int(y): float(np.nanmean(s[ext & (g24.YR == y)])) for y in range(2012, 2022)}
                    I[qn] = st | {"yearly_means_2012_2021_ln": yr}
                B["instruments"][k] = I
            for qn, qk in Q.items():
                xa = g24.anomaly(F["aqua"][qk], ext, inter, clim_mask=win); xv = g24.anomaly(F["viirs"][qk], ext, inter, clim_mask=win)
                both = np.isfinite(xa) & np.isfinite(xv)
                dif = np.where(both, xv - xa, np.nan)
                s = g24.bseries(dif, inter, band)
                B["difference_viirs_minus_aqua"][qn] = step(s[bef], s[aft])
            B["cloud_fraction_or_ice_fields"] = "not in the CLDPROP extracts (variables: liquid tau and r_e at 2.1, 3.7 and 1.6 um only)"
            v = B["instruments"]["viirs"]["x_tau"]
            B["verdict_viirs_x_tau"] = ("VIIRS shows a thinning at the shift" if v["step"] + v["ci95"] < 0 else
                                        "VIIRS excludes a thinning of the size needed" if v["step"] - v["ci95"] > -0.02 else "does not discriminate")
            B["falsifiers"] = {"fewer_than_40_valid_months_before": {k: bool(B["instruments"][k]["x_tau"]["n_before"] < 40) for k in F},
                               "box_sets_differ_by_more_than_10pct": bool(B["box_set_difference_fraction"] > 0.10)}
            S[band] = B
            for k in F:
                print(f"[{sample} {band}] {k:5s} boxes {B['n_boxes'][k]} n {B['instruments'][k]['x_tau']['n_before']}/{B['instruments'][k]['x_tau']['n_after']}  " +
                      "  ".join(f"{qn} {B['instruments'][k][qn]['step']:+.4f}+-{B['instruments'][k][qn]['ci95']:.4f}" for qn in Q), flush=True)
            print(f"[{sample} {band}] VIIRS-Aqua (intersection {int(inter.sum())} boxes) " +
                  "  ".join(f"{qn} {B['difference_viirs_minus_aqua'][qn]['step']:+.4f}+-{B['difference_viirs_minus_aqua'][qn]['ci95']:.4f}" for qn in Q) +
                  f"  box-set difference {B['box_set_difference_fraction']:.3f}  verdict {B['verdict_viirs_x_tau']}", flush=True)
        res["samples"][sample] = S
    res["registered_sample"] = "all_months"
    res["primary"] = {"band": "40-60S", "prior": "does not discriminate", "verdict": res["samples"]["all_months"]["40-60S"]["verdict_viirs_x_tau"]}
    return res


def main():
    args = sys.argv[1:]
    stage = args[0] if args else ""
    t0 = time.time()
    d = load_json()
    if stage == "verify" and len(args) == 2 and args[1] in ("a", "b"):
        it = args[1]
        v = d.get("verification", {})
        v[f"item_{it}"] = jdump({"a": verify_a, "b": verify_b}[it]())
        print(f"VERIFY {it.upper()}: {'PASS' if v[f'item_{it}']['passed'] else 'FAIL'}", flush=True)
        d["verification"] = v
        save_json(d)
        runlog.write(OD / "verify_log", {"inputs": ["outputs/g30/misr_desert_ensemble.json", "outputs/g24/property_budget.json", "data/extract/misr_mal_spec",
                                                     "data/raw/ceres_ebaf_ed4.2.1", "data/extract/cldprop_snpp", "data/extract/cldprop_aqua"]}, {"stage": "verify " + it})
        raise SystemExit(0 if v[f"item_{it}"]["passed"] else 1)
    if stage in ("a", "b"):
        require(f"item_{stage}")
        d[stage.upper()] = jdump({"a": part_a, "b": part_b}[stage]())
        d.setdefault("meta", {})[f"stage_{stage}_wall_seconds"] = time.time() - t0
        save_json(d)
        runlog.write(OD, {"inputs": ["data/extract/misr_mal_spec", "data/raw/ceres_ebaf_ed4.2.1", "data/extract/cldprop_snpp", "data/extract/cldprop_aqua"]}, {"stage": stage})
        return
    raise SystemExit("usage: g35_independent_step.py verify a|b | a | b")


if __name__ == "__main__":
    main()
