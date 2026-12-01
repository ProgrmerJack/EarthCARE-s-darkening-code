"""G27: is the mid-latitude darkening seen outside the combined CERES shortwave record, and does it have a longwave
counterpart? (pre-registered in docs/analysis_plan.md, "G27", 2026-11-12T05:14:29Z)

Part A  absolute MISR (MIL3MAL) minus CERES EBAF d ln A / dt, D in % per decade, with the G16 code (g16_misr_pattern).
Part B  Kramer kernel cloud terms (SW, LW), ratio rho of detrended deseasonalised monthly C_LW on C_SW, predicted LW
        trend P = rho dC_SW/dt, observed Lambda = dC_LW/dt; bands 40-60 S, 40-60 N and control 20 S-20 N. Secondary: the same
        with EBAF raw cloud effects, Jul 2003-Jun 2024.
Part C  CERES SSF1deg-Month Terra-only and Aqua-only: band trends of C and of reflected all-sky SW per instrument and of
        the Aqua - Terra difference (data/extract/ssf1deg_terra, ssf1deg_aqua from scripts/acquisition/fetch_extract.py SSF1DEG_TERRA / SSF1DEG_AQUA).

Stages (`python scripts/radiometry/g27_outside_checks.py verify [1 2 3] | a | b | c`):
  verify  verification items (default 1 and 2); item 3 needs the Part C extract. Writes "verification" of
          outputs/g27/outside_checks.json. Item 2 reads only the SW series and the sign of the SW/LW correlations with EBAF;
          no longwave cloud trend is computed.
  a, b, c each refuse to start unless the stored verification item of its part passed (1, 2, 3).
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, sys, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats as sps

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g16_misr_pattern as g16
import g24_property_budget as g24
from g5_ccf_ensemble import month_index
from g19_clearsky_split import band_mean
from p1a_t4_masking import kramer
from darkening.config import ROOT, RAW, OUT
from darkening.stats import linear_trend, deseasonalize
from darkening import runlog

warnings.filterwarnings("ignore", category=RuntimeWarning)
OD = OUT / "g27"
DEST = OD / "outside_checks.json"
EBAF_FILE = g24.EBAF_FILE
G16_JSON = OUT / "g16" / "misr_pattern.json"
TOL_A, TOL_B = 1e-4, 0.005
W_K = ("2003-07", "2023-06")             # kernel record window (240 months)
W_E = ("2003-07", "2024-06")             # EBAF window (252 months)
BANDS_B = {"40-60S": (-60.0, -40.0), "40-60N": (40.0, 60.0), "control_20S-20N": (-20.0, 20.0)}
REGIONS_A = {"60S-60N": (-60, 60), "40-60S": (-60, -40), "40-60N": (40, 60)}
PERIODS_A = {"primary_2003-07_2019-12": ("2003-07", "2019-12"), "sens_2003-07_2022-09": ("2003-07", "2022-09")}
MISR_DRIFT = (-1.5, -0.9)                # % per decade, Limbacher & Kahn 2017 Table A1; Geiss & Marchand 2018 (registration)


def jdump(o):
    return json.loads(json.dumps(o, default=float))


def load_json():
    return json.loads(DEST.read_text()) if DEST.exists() else {}


def save_json(d):
    OD.mkdir(parents=True, exist_ok=True)
    DEST.write_text(json.dumps(d, indent=1, default=float))


def require(item):
    v = load_json().get("verification", {})
    if not v.get(f"item{item}", {}).get("passed"):
        raise SystemExit(f"stored verification item {item} has not passed: run `verify {item}` first")


def tr(x):
    t = linear_trend(np.asarray(x, float))
    return {"slope": float(t["slope"]), "ci95": float(t["ci95"]), "n": int(t["n"]), "r1": float(t["r1"]), "n_eff": float(t["n_eff"])}


# ------------------------------------------------------------------------------------------------ Part A
def contrasts_g16(d, a, b):
    """The G16 T16a quantities, exactly as g16_misr_pattern.main computes them."""
    r = {}
    for src, (A, S) in d.items():
        trop = g16.region_lnA(A, S, -20, 20)
        r[src] = {"SH_minus_trop": g16.trend(g16.region_lnA(A, S, -60, -40) - trop, a, b),
                  "NH_minus_trop": g16.trend(g16.region_lnA(A, S, 40, 60) - trop, a, b)}
    return r


def verify_item1(d):
    ref = json.loads(G16_JSON.read_text())
    out, ok_all = {}, True
    for pname, (a, b) in g16.PERIODS.items():
        r = contrasts_g16(d, a, b)
        for src in ("misr", "ceres"):
            for c in ("SH_minus_trop", "NH_minus_trop"):
                for k in ("slope", "ci95"):
                    diff = r[src][c][k] - ref[pname][src][c][k]
                    ok = abs(diff) <= TOL_A
                    ok_all &= ok
                    out[f"{pname}/{src}/{c}/{k}"] = {"reproduced": r[src][c][k], "committed": ref[pname][src][c][k], "diff": diff, "pass": bool(ok)}
        print(f"item 1 [{pname}] max |diff| over 8 values = {max(abs(v['diff']) for k, v in out.items() if k.startswith(pname)):.2e}", flush=True)
    return {"tolerance": TOL_A, "n_values": len(out), "values": out, "passed": bool(ok_all)}


def part_a():
    d = g16.load()
    res = {"n_common_months": int(d["misr"][0].time.size), "misr_drift_bracket_pct_per_dec": list(MISR_DRIFT)}
    for pname, (a, b) in PERIODS_A.items():
        pr = {}
        for reg, (la0, la1) in REGIONS_A.items():
            lm = g16.region_lnA(*d["misr"], la0, la1)
            lc = g16.region_lnA(*d["ceres"], la0, la1)
            tm, tc, td = g16.trend(lm, a, b), g16.trend(lc, a, b), g16.trend(lm - lc, a, b)
            D, ci = 100 * td["slope"], 100 * td["ci95"]
            if D + ci < -0.8:
                v = "consistent with CERES"
            elif D - ci > -0.9:
                v = "consistent with a CERES drift of the size of the darkening"
            else:
                v = "does not discriminate"
            # CERES drift = MISR drift - D; MISR drift in the bracket, D in D +- ci
            lo, hi = MISR_DRIFT[0] - (D + ci), MISR_DRIFT[1] - (D - ci)
            pr[reg] = {"D_pct_per_dec": D, "ci95": ci, "misr_dlnA_pct_per_dec": 100 * tm["slope"], "misr_ci95": 100 * tm["ci95"],
                       "ceres_dlnA_pct_per_dec": 100 * tc["slope"], "ceres_ci95": 100 * tc["ci95"],
                       "verdict": v, "implied_common_ceres_drift_bound_pct_per_dec": [lo, hi]}
            print(f"A [{pname}] {reg}: D {D:+.3f} +- {ci:.3f}  (MISR {100*tm['slope']:+.3f}, CERES {100*tc['slope']:+.3f})  {v}  CERES common drift in [{lo:+.2f}, {hi:+.2f}]", flush=True)
        res[pname] = pr
    return res


# ------------------------------------------------------------------------------------------------ Part B
def ebaf_series():
    eb = xr.open_dataset(EBAF_FILE)
    eb = eb.assign_coords(lon=eb.lon % 360).sortby("lon").sortby("lat")
    sw = month_index(eb.toa_cre_sw_mon)                              # all - clr_t net SW = clr_t - all reflected (negative); + trend = darkening
    lw = month_index(eb.toa_cre_lw_mon)                              # clear - all OLR; + = trapping
    return sw, lw, month_index(eb.toa_sw_clr_t_mon - eb.toa_sw_all_mon)


def kramer_fields():
    kc = kramer("clouds")
    kc = kc.assign_coords(time=pd.DatetimeIndex(kc.time.values).to_period("M").to_timestamp())
    return kc


def dsn(s, w):
    return deseasonalize(month_index(s).sel(time=slice(*w))).values


def rho_fit(x, y):
    """Slope of y on x after removing a linear time trend from each; lag-1 (residual) adjusted 95 % interval as linear_trend."""
    t = np.arange(x.size, dtype=float)
    X = np.column_stack([np.ones(x.size), t - t.mean()])
    xd = x - X @ np.linalg.lstsq(X, x, rcond=None)[0]
    yd = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    n = x.size
    xd = xd - xd.mean(); yd = yd - yd.mean()
    sxx = xd @ xd
    rho = float(xd @ yd / sxx)
    res = yd - rho * xd
    r1 = float(np.corrcoef(res[:-1], res[1:])[0, 1])
    n_eff = n * (1 - r1) / (1 + r1)
    se = float(np.sqrt((res @ res) / (n_eff - 2) / sxx))
    ci = float(sps.t.ppf(0.975, n_eff - 2) * se)
    return {"rho": rho, "ci95": ci, "se": se, "r1": r1, "n_eff": float(n_eff), "corr": float(np.corrcoef(xd, yd)[0, 1])}


def verify_item2():
    kc = kramer_fields()
    ref = json.loads((OUT / "g21" / "structural.json").read_text())["T21f"]
    g20 = json.loads((OUT / "g20" / "cmip6_bands.json").read_text())["observed"]["raw"]
    out, ok_all = {"tolerance": TOL_B}, True
    reg_kernel = {"40-60S": (0.412, 0.313), "40-60N": (0.801, 0.390)}
    reg_ebaf = {"40-60S": 0.644, "40-60N": 0.617}
    for b in ("40-60S", "40-60N"):
        ks = band_mean(kc.fluxanom_sw_c, BANDS_B[b])
        t = tr(dsn(ks, W_K))
        r = ref[b]["kramer_sw_cloud"]
        e1 = {"slope": t["slope"], "ci95": t["ci95"], "committed_slope": r["slope"], "committed_ci95": r["ci95"],
              "registered_slope": reg_kernel[b][0], "registered_ci95": reg_kernel[b][1], "n": t["n"]}
        e1["pass"] = bool(abs(t["slope"] - r["slope"]) <= TOL_B and abs(t["ci95"] - r["ci95"]) <= TOL_B
                          and abs(t["slope"] - reg_kernel[b][0]) <= TOL_B and abs(t["ci95"] - reg_kernel[b][1]) <= TOL_B and t["n"] == 240)
        out[f"kernel_SW_{b}"] = e1
        print(f"item 2 kernel SW cloud [{b}] {t['slope']:+.4f} +- {t['ci95']:.4f} (n {t['n']})  committed {r['slope']:+.4f} +- {r['ci95']:.4f}  registered {reg_kernel[b][0]:+.3f} +- {reg_kernel[b][1]:.3f}  pass {e1['pass']}", flush=True)
        ok_all &= e1["pass"]
    EB = g24.ebaf5()
    sm = g24.tmask("2003-07", "2024-06"); assert sm.sum() == 252
    for b in ("40-60S", "40-60N"):
        boxes = g24.BAND2D[b]
        t = g24.tr(g24.bseries(g24.anomaly(EB["C"], sm, boxes), boxes, b)[sm])
        r = g20[b]["C"]
        e2 = {"slope": t["slope"], "ci95": t["ci95"], "g20_slope": r["slope"], "g20_ci95": r["ci95"], "registered_slope": reg_ebaf[b]}
        e2["pass"] = bool(abs(t["slope"] - r["slope"]) <= TOL_B and abs(t["ci95"] - r["ci95"]) <= TOL_B and abs(t["slope"] - reg_ebaf[b]) <= TOL_B)
        out[f"ebaf_C_{b}"] = e2
        print(f"item 2 EBAF C [{b}] {t['slope']:+.4f} +- {t['ci95']:.4f}  G20 {r['slope']:+.4f} +- {r['ci95']:.4f}  registered {reg_ebaf[b]:+.3f}  pass {e2['pass']}", flush=True)
        ok_all &= e2["pass"]
    # sign convention: correlation (deseasonalised monthly band means, Jul 2003-Jun 2023) of the Kramer terms with EBAF
    sw, lw, cre_sw = ebaf_series()
    d_id = float(np.nanmax(np.abs((sw - cre_sw).sel(time=slice("2003-07", "2024-06")).values)))
    out["ebaf_clr_t_minus_all_equals_toa_cre_sw_mon_max_abs_diff"] = d_id
    print(f"item 2 EBAF toa_sw_clr_t_mon - toa_sw_all_mon vs toa_cre_sw_mon: max |diff| {d_id:.2e}", flush=True)
    ok_all &= bool(d_id < 1e-3)
    signs = {}
    for name, bb in {**BANDS_B, "60S-60N": (-60.0, 60.0)}.items():
        cs = np.corrcoef(dsn(band_mean(kc.fluxanom_sw_c, bb), W_K), dsn(band_mean(sw.sel(lat=slice(-60, 60)), bb), W_K))[0, 1]
        cl = np.corrcoef(dsn(band_mean(kc.fluxanom_lw_c, bb), W_K), dsn(band_mean(lw.sel(lat=slice(-60, 60)), bb), W_K))[0, 1]
        signs[name] = {"corr_kramer_sw_c_vs_ebaf_clr_minus_all_sw": float(cs), "corr_kramer_lw_c_vs_ebaf_toa_cre_lw": float(cl)}
        print(f"item 2 sign check [{name}] corr SW {cs:+.3f}  corr LW {cl:+.3f}", flush=True)
    out["sign_check"] = signs
    sgn_sw = {int(np.sign(v["corr_kramer_sw_c_vs_ebaf_clr_minus_all_sw"])) for v in signs.values()}
    sgn_lw = {int(np.sign(v["corr_kramer_lw_c_vs_ebaf_toa_cre_lw"])) for v in signs.values()}
    ok_sign = len(sgn_sw) == 1 and len(sgn_lw) == 1 and min(abs(v[k]) for v in signs.values() for k in v) > 0.3
    out["sign_sw"] = sgn_sw.pop() if len(sgn_sw) == 1 else None
    out["sign_lw"] = sgn_lw.pop() if len(sgn_lw) == 1 else None
    out["sign_rule"] = ("C_SW = sign_sw * fluxanom_sw_c (+ trend = darkening, = EBAF toa_cre_sw_mon); C_LW = sign_lw * fluxanom_lw_c "
                        "(+ = more longwave trapping, = EBAF toa_cre_lw_mon); sign = sign of the band correlation, required equal in all four regions and |r| > 0.3")
    print(f"item 2 signs fixed: sign_sw {out['sign_sw']}  sign_lw {out['sign_lw']}  consistent {ok_sign}", flush=True)
    ok_all &= bool(ok_sign)
    out["passed"] = bool(ok_all)
    return out


def band_B(csw_all, clw_all, w):
    """csw_all, clw_all: callables band -> (monthly series) ; returns per-band results."""
    res = {}
    for b, bb in BANDS_B.items():
        x, y = dsn(csw_all(bb), w), dsn(clw_all(bb), w)
        assert x.size == y.size and np.isfinite(x).all() and np.isfinite(y).all()
        dsw, lam = tr(x), tr(y)
        rf = rho_fit(x, y)
        rho_ok = rf["rho"] < 0 and rf["rho"] + rf["ci95"] < 0
        P = rf["rho"] * dsw["slope"]
        present = bool(lam["slope"] + lam["ci95"] < 0)
        absent = bool(lam["slope"] - lam["ci95"] > P / 2)
        if not rho_ok:
            v = "undetermined (rho not negative with interval excluding zero: no prediction P)"
        elif present:
            v = "counterpart present"
        elif absent:
            v = "counterpart absent"
        else:
            v = "undetermined"
        res[b] = {"window": list(w), "n_months": int(x.size), "dC_SW_dt": dsw, "dC_LW_dt_Lambda": lam, "rho": rf, "rho_negative_and_excludes_zero": bool(rho_ok),
                  "P_predicted_LW_trend": float(P), "rule_present": present, "rule_absent_Lambda_minus_ci_gt_P_over_2": absent, "verdict": v}
        print(f"  [{b}] dC_SW {dsw['slope']:+.3f}+-{dsw['ci95']:.3f}  rho {rf['rho']:+.3f}+-{rf['ci95']:.3f} (corr {rf['corr']:+.2f})  P {P:+.3f}  "
              f"Lambda {lam['slope']:+.3f}+-{lam['ci95']:.3f}  present {present} absent {absent}  -> {v}", flush=True)
    return res


def part_b():
    v = load_json()["verification"]["item2"]
    ssw, slw = v["sign_sw"], v["sign_lw"]
    out = {"sign_sw": ssw, "sign_lw": slw}
    kc = kramer_fields()
    print("B primary: Kramer kernel cloud terms", W_K, flush=True)
    out["kernel"] = band_B(lambda bb: ssw * band_mean(kc.fluxanom_sw_c, bb), lambda bb: slw * band_mean(kc.fluxanom_lw_c, bb), W_K)
    sw, lw, _ = ebaf_series()
    sw, lw = sw.sel(lat=slice(-60, 60)), lw.sel(lat=slice(-60, 60))
    print("B secondary: EBAF raw cloud effects", W_E, flush=True)
    out["ebaf_raw"] = band_B(lambda bb: band_mean(sw, bb), lambda bb: band_mean(lw, bb), W_E)
    print("B secondary: EBAF raw cloud effects over the kernel window", W_K, flush=True)
    out["ebaf_raw_kernel_window"] = band_B(lambda bb: band_mean(sw, bb), lambda bb: band_mean(lw, bb), W_K)
    out["control_passed"] = bool(out["kernel"]["control_20S-20N"]["verdict"] == "counterpart present")
    return out


# ------------------------------------------------------------------------------------------------ Part C
C_EX = {"terra": ROOT / "data" / "extract" / "ssf1deg_terra", "aqua": ROOT / "data" / "extract" / "ssf1deg_aqua"}
C_BANDS = {"40-60S": (-60.0, -40.0), "40-60N": (40.0, 60.0)}
C_WIN = ("2003-07", "2019-12")
C_VARS = ("all_toa_sw_reg", "clr_toa_sw_reg", "toa_sw_insol_reg")


def c_stack(inst):
    """{var: (time, 120, 360) 60S-60N} from the extract files, plus the month index; checks month completeness and file names."""
    files = sorted(C_EX[inst].glob(f"ssf1deg_{inst}_*.nc"))
    mans = json.loads((C_EX[inst] / "MANIFEST.json").read_text())
    arr = {v: [] for v in C_VARS}; times = []
    for f in files:
        ds = xr.open_dataset(f)
        y, m = int(f.name[-9:-5]), int(f.name[-5:-3])
        t = pd.Timestamp(ds.time.values[0]); assert (t.year, t.month) == (y, m), f.name
        assert f.name in mans, f"{f.name} not in MANIFEST"
        for v in C_VARS:
            arr[v].append(ds[v].values[0] if ds[v].ndim == 3 else ds[v].values)
        times.append(pd.Timestamp(y, m, 1))
        lat, lon = ds.lat.values, ds.lon.values
        ds.close()
    ds = xr.Dataset({v: (("time", "lat", "lon"), np.stack(arr[v])) for v in C_VARS}, coords={"time": times, "lat": lat, "lon": lon})
    return ds.sortby("time")


def c_finite(ds):
    return ds.clr_toa_sw_reg.notnull() & ds.all_toa_sw_reg.notnull() & ds.toa_sw_insol_reg.notnull()


def c_series(ds, bb, w, common=None):
    """Band-mean series (equal-area weights, finite cells only, per month) of C = clr - all, reflected all-sky, insolation.
    `common`: an extra cell-month mask (review fix 2026-11-12: the same cells for both instruments and for EBAF)."""
    sub = ds.sel(lat=slice(*bb), time=slice(*w))
    C = sub.clr_toa_sw_reg - sub.all_toa_sw_reg
    ok = c_finite(sub)
    if common is not None:
        ok = ok & common.sel(lat=slice(*bb), time=slice(*w))
    out = {}
    for k, a in (("C", C), ("allsky_reflected", sub.all_toa_sw_reg), ("insolation", sub.toa_sw_insol_reg)):
        out[k] = band_mean(a.where(ok), bb)
    return out


def verify_item3():
    ebs = ebaf_all_1deg()
    out, ok_all = {"band_mean_tolerance_relative": 0.10}, True
    series = {}
    for inst in ("terra", "aqua"):
        ds = c_stack(inst)
        idx = pd.date_range(C_WIN[0] + "-01", C_WIN[1] + "-01", freq="MS")
        have = ds.time.sel(time=slice(*C_WIN))
        missing = [str(t.date()) for t in idx if t not in set(have.values)]
        e = {"n_files_total": int(ds.time.size), "first": str(ds.time.values[0])[:7], "last": str(ds.time.values[-1])[:7],
             "n_months_window": int(have.size), "n_expected_window": int(idx.size), "missing_months_window": missing}
        e["complete"] = len(missing) == 0
        fin = {v: float(np.isfinite(ds[v].sel(time=slice(*C_WIN)).values).mean()) for v in C_VARS}
        e["finite_fraction"] = fin
        e["units_ranges"] = {v: [float(np.nanmin(ds[v].values)), float(np.nanmax(ds[v].values))] for v in C_VARS}
        for bname, bb in C_BANDS.items():
            s = c_series(ds, bb, C_WIN)
            for k, ref in (("allsky_reflected", ebs["all"]), ("insolation", ebs["S"]), ("C", ebs["C"])):
                m = float(np.nanmean(s[k].values)); r = float(np.nanmean(band_mean(ref.sel(time=slice(*C_WIN)), bb).values))
                rel = (m - r) / r
                e[f"{bname}_{k}_mean"] = {"ssf1deg": m, "ebaf": r, "relative_diff": rel, "pass": bool(abs(rel) <= 0.10)}
                print(f"item 3 [{inst}] {bname} {k}: SSF1deg {m:.3f}  EBAF {r:.3f}  rel diff {rel:+.3f}", flush=True)
                ok_all &= abs(rel) <= 0.10
        e["pass_complete_and_finite"] = bool(e["complete"] and min(fin.values()) > 0.5)
        print(f"item 3 [{inst}] files {e['n_files_total']} window months {e['n_months_window']}/{e['n_expected_window']} missing {missing} finite {fin}", flush=True)
        ok_all &= e["pass_complete_and_finite"]
        out[inst] = e
    out["passed"] = bool(ok_all)
    return out


def ebaf_all_1deg():
    eb = xr.open_dataset(EBAF_FILE)
    eb = eb.assign_coords(lon=eb.lon % 360).sortby("lon").sortby("lat")
    ok = eb.solar_mon.notnull() & eb.toa_sw_all_mon.notnull() & eb.toa_sw_clr_t_mon.notnull()
    return {"all": month_index(eb.toa_sw_all_mon.where(ok)).sel(lat=slice(-60, 60)), "S": month_index(eb.solar_mon.where(ok)).sel(lat=slice(-60, 60)),
            "C": month_index((eb.toa_sw_clr_t_mon - eb.toa_sw_all_mon).where(ok)).sel(lat=slice(-60, 60))}


def part_c():
    out = {"window": list(C_WIN), "units": "W m-2 per decade"}
    ds = {inst: c_stack(inst) for inst in ("terra", "aqua")}
    t_common = np.intersect1d(ds["terra"].sel(time=slice(*C_WIN)).time.values, ds["aqua"].sel(time=slice(*C_WIN)).time.values)
    out["n_common_months"] = int(t_common.size)
    # EBAF reference: the C band trend over the same period, 1-degree band means (g21 convention) and the 5-degree-box version (G20/G24 convention)
    ebs = ebaf_all_1deg()
    EB = g24.EBAF_FILE
    for bname, bb in C_BANDS.items():
        r = {}
        ser = {inst: c_series(ds[inst].sel(time=t_common), bb, C_WIN) for inst in ds}
        for inst in ds:
            r[inst] = {k: tr(dsn(ser[inst][k], C_WIN)) for k in ("C", "allsky_reflected")}
        diff = {k: tr(dsn(ser["aqua"][k] - ser["terra"][k], C_WIN)) for k in ("C", "allsky_reflected")}
        mean_ct = {"C": tr(dsn(0.5 * (ser["aqua"]["C"] + ser["terra"]["C"]), C_WIN))}
        eb_c = tr(dsn(band_mean(ebs["C"].sel(time=t_common), bb), C_WIN))
        eb_a = tr(dsn(band_mean(ebs["all"].sel(time=t_common), bb), C_WIN))
        r["aqua_minus_terra"] = diff
        r["terra_aqua_mean_C"] = mean_ct["C"]
        r["ebaf_C_1deg_band"] = eb_c
        r["ebaf_allsky_reflected_1deg_band"] = eb_a
        r["closure_mean_minus_ebaf_C_slope"] = mean_ct["C"]["slope"] - eb_c["slope"]
        r["closure_within_0.15"] = bool(abs(r["closure_mean_minus_ebaf_C_slope"]) <= 0.15)
        a, t = r["aqua"]["C"], r["terra"]["C"]
        dC = diff["C"]
        both_pos = a["slope"] > 0 and t["slope"] > 0
        mean_tr = 0.5 * (a["slope"] + t["slope"])
        diff_incl0 = abs(dC["slope"]) <= dC["ci95"]
        diff_small = abs(dC["slope"]) < 0.5 * mean_tr
        r["rule"] = {"both_C_trends_positive": bool(both_pos), "difference_interval_includes_zero": bool(diff_incl0),
                     "abs_difference_below_half_mean_of_two": bool(diff_small)}
        r["verdict"] = "instrument-consistent" if both_pos and (diff_incl0 or diff_small) else "instrument-dependent"
        # --- review fix (2026-11-12, after the first result): the registered run above averaged each instrument over its own
        # finite cells and EBAF over all cells. Same quantities on the cell-months finite in both instruments, EBAF on those cells.
        cm = c_finite(ds["terra"].sel(time=t_common)) & c_finite(ds["aqua"].sel(time=t_common))
        sc = {inst: c_series(ds[inst].sel(time=t_common), bb, C_WIN, common=cm) for inst in ds}
        e0 = ebs["C"].sel(time=t_common)
        assert np.allclose(e0.lat.values, cm.lat.values) and np.allclose(e0.lon.values, cm.lon.values)
        cmv = cm.transpose("time", "lat", "lon").values
        ebc = {k: ebs[k].sel(time=t_common).transpose("time", "lat", "lon").where(cmv) for k in ("C", "all")}
        cc = {inst: {k: tr(dsn(sc[inst][k], C_WIN)) for k in ("C", "allsky_reflected")} for inst in ds}
        cc["aqua_minus_terra"] = {k: tr(dsn(sc["aqua"][k] - sc["terra"][k], C_WIN)) for k in ("C", "allsky_reflected")}
        cc["terra_aqua_mean_C"] = tr(dsn(0.5 * (sc["aqua"]["C"] + sc["terra"]["C"]), C_WIN))
        cc["ebaf_C_same_cells"] = tr(dsn(band_mean(ebc["C"], bb), C_WIN))
        cc["ebaf_allsky_reflected_same_cells"] = tr(dsn(band_mean(ebc["all"], bb), C_WIN))
        cc["closure_mean_minus_ebaf_C_slope"] = cc["terra_aqua_mean_C"]["slope"] - cc["ebaf_C_same_cells"]["slope"]
        cc["closure_within_0.15"] = bool(abs(cc["closure_mean_minus_ebaf_C_slope"]) <= 0.15)
        cc["allsky_minus_ebaf_slope"] = {inst: cc[inst]["allsky_reflected"]["slope"] - cc["ebaf_allsky_reflected_same_cells"]["slope"] for inst in ds}
        cc["common_cell_fraction"] = float(cm.sel(lat=slice(*bb)).mean())
        a2, t2, d2 = cc["aqua"]["C"], cc["terra"]["C"], cc["aqua_minus_terra"]["C"]
        bp = a2["slope"] > 0 and t2["slope"] > 0
        cc["verdict"] = "instrument-consistent" if bp and (abs(d2["slope"]) <= d2["ci95"] or abs(d2["slope"]) < 0.25 * (a2["slope"] + t2["slope"])) else "instrument-dependent"
        r["common_cells_review_fix"] = cc
        print(f"[{bname} common cells] C terra {t2['slope']:+.3f}+-{t2['ci95']:.3f} aqua {a2['slope']:+.3f}+-{a2['ci95']:.3f} diff {d2['slope']:+.3f}+-{d2['ci95']:.3f}  "
              f"all-sky terra {cc['terra']['allsky_reflected']['slope']:+.3f} aqua {cc['aqua']['allsky_reflected']['slope']:+.3f} diff "
              f"{cc['aqua_minus_terra']['allsky_reflected']['slope']:+.3f}+-{cc['aqua_minus_terra']['allsky_reflected']['ci95']:.3f}  EBAF C {cc['ebaf_C_same_cells']['slope']:+.3f} "
              f"all-sky {cc['ebaf_allsky_reflected_same_cells']['slope']:+.3f}  closure {cc['closure_mean_minus_ebaf_C_slope']:+.3f}  {cc['verdict']}", flush=True)
        out[bname] = r
        print(f"C [{bname}] C trend: Terra {t['slope']:+.3f}+-{t['ci95']:.3f}  Aqua {a['slope']:+.3f}+-{a['ci95']:.3f}  Aqua-Terra {dC['slope']:+.3f}+-{dC['ci95']:.3f}  "
              f"EBAF C {eb_c['slope']:+.3f}  mean-EBAF {r['closure_mean_minus_ebaf_C_slope']:+.3f}  -> {r['verdict']}", flush=True)
        print(f"  all-sky reflected: Terra {r['terra']['allsky_reflected']['slope']:+.3f}+-{r['terra']['allsky_reflected']['ci95']:.3f}  Aqua "
              f"{r['aqua']['allsky_reflected']['slope']:+.3f}+-{r['aqua']['allsky_reflected']['ci95']:.3f}  Aqua-Terra {diff['allsky_reflected']['slope']:+.3f}+-{diff['allsky_reflected']['ci95']:.3f}", flush=True)
    return out


# ------------------------------------------------------------------------------------------------ main
def main():
    args = sys.argv[1:]
    stage = args[0] if args else ""
    t0 = time.time()
    d = load_json()
    if stage == "verify":
        items = [int(x) for x in args[1:]] or [1, 2]
        v = d.get("verification", {})
        for it in items:
            if it == 1:
                v["item1"] = jdump(verify_item1(g16.load()))
            elif it == 2:
                v["item2"] = jdump(verify_item2())
            elif it == 3:
                v["item3"] = jdump(verify_item3())
            print(f"VERIFY item {it}: {'PASS' if v[f'item{it}']['passed'] else 'FAIL'}", flush=True)
        d["verification"] = v
        save_json(d)
        runlog.write(OD / "verify_log", {"inputs": ["outputs/g16/misr_pattern.json", "data/extract/misr_mal", "data/raw/ceres_ebaf_ed4.2.1", "data/raw/kramer_kernel_decomp",
                                                     "outputs/g21/structural.json", "outputs/g20/cmip6_bands.json"] + (["data/extract/ssf1deg_terra", "data/extract/ssf1deg_aqua"] if 3 in items else [])},
                     {"stage": "verify", "items": items, "passed": {f"item{i}": v[f"item{i}"]["passed"] for i in items}})
        raise SystemExit(0 if all(v[f"item{i}"]["passed"] for i in items) else 1)
    if stage in ("a", "b", "c"):
        require({"a": 1, "b": 2, "c": 3}[stage])
        d[stage.upper()] = jdump({"a": part_a, "b": part_b, "c": part_c}[stage]())
        d.setdefault("meta", {})[f"stage_{stage}_wall_seconds"] = time.time() - t0
        save_json(d)
        runlog.write(OD / "log", {"inputs": ["data/extract/misr_mal", "data/raw/ceres_ebaf_ed4.2.1", "data/raw/kramer_kernel_decomp", "data/extract/ssf1deg_terra", "data/extract/ssf1deg_aqua"]},
                     {"stage": stage})
        return
    raise SystemExit("usage: g27_outside_checks.py verify [1 2 3] | a | b | c")


if __name__ == "__main__":
    main()
