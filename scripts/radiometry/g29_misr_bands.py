"""G29: does the MISR blue band, whose calibration drift is small, confirm the size of the darkening CERES reports?
(pre-registered in docs/analysis_plan.md, "G29", 2026-11-12T05:44:57Z)

Extract data/extract/misr_mal_spec (MIL3MAL v006, five bands: blue 443, green 555, red 670, infrared 865, broadband;
scripts/acquisition/fetch_extract.py MISR_MAL_SPEC 2000-02 2022-09) vs CERES EBAF all-sky albedo. Region ln albedo = insolation-weighted
region mean, deseasonalised (g16_misr_pattern.region_lnA / deseason / trend). In % per decade:
  d_b  pooled trend of band b at the six G28 desert sites (single cell; 3 x 3 cells as a sensitivity), per site as well;
  T_b, T_C  trend of band b / of CERES in a region;  s_b  slope of the detrended monthly anomalies of ln A_b on those of ln A_CERES
  (rho_fit of g27_outside_checks);  I_b = (T_b - d_b) / s_b, interval = hypot(ci(T_b), ci(d_b)) / s_b.

Stages (`python scripts/radiometry/g29_misr_bands.py verify | run`):
  verify  items 1 and 2 of the registration; computes no single-band trend (item 1 uses only the broadband); writes
          "verification" of outputs/g29/misr_bands.json.
  run     refuses to start unless the stored verification passed; writes outputs/g29/misr_bands.json + run_log.json.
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
import g28_desert_sites as g28
from g27_outside_checks import rho_fit
from g5_ccf_ensemble import month_index
from darkening.config import ROOT, RAW, OUT
from darkening.grids import land_fraction_1deg
from darkening import runlog

warnings.filterwarnings("ignore", category=RuntimeWarning)
OD = OUT / "g29"
DEST = OD / "misr_bands.json"
EXTRACT = ROOT / "data" / "extract" / "misr_mal_spec"
BANDS = ["blue_443", "green_555", "red_670", "infrared_865"]
ALL = BANDS + ["broadband"]
LIT_DRIFT = {"blue_443": -0.22, "green_555": -1.34, "red_670": -1.51, "infrared_865": -1.49}   # % per decade, Limbacher & Kahn 2017 Table A1
PERIODS = {"primary_2003-07_2019-12": ("2003-07", "2019-12"), "sens_2003-07_2022-09": ("2003-07", "2022-09")}
REGIONS = {"ocean_60S-60N": (-60, 60, "ocean"), "ocean_40-60S": (-60, -40, "ocean"), "ocean_40-60N": (40, 60, "ocean"),
           "ocean_20S-20N": (-20, 20, "ocean"), "land_60S-60N": (-60, 60, "land")}
PRIMARY = ("primary_2003-07_2019-12", "ocean_60S-60N")
SEED = 20261112


def jdump(o):
    return json.loads(json.dumps(o, default=float))


def load_json():
    return json.loads(DEST.read_text()) if DEST.exists() else {}


def save_json(d):
    OD.mkdir(parents=True, exist_ok=True)
    DEST.write_text(json.dumps(d, indent=1, default=float))


# ------------------------------------------------------------------------------------------------ data
def load_spec(all_bands):
    """As g16_misr_pattern.load, from the five-band extract. all_bands=False: cell-months valid in the broadband (the G16 mask);
    True: valid in all five bands (so that every band and CERES are compared on the same cell-months)."""
    m = xr.open_mfdataset(sorted(EXTRACT.glob("misr_mal_spec_*.nc")), combine="by_coords")
    m = month_index(m.sel(lat=slice(-60, 60))).compute()
    eb = xr.open_dataset(sorted((RAW / "ceres_ebaf_ed4.2.1").glob("CERES_EBAF_Edition4.2.1_*.nc"))[0])
    eb = eb.assign_coords(lon=eb.lon % 360).sortby("lon").sortby("lat").sel(lat=slice(-60, 60))
    eb = month_index(eb[["toa_sw_all_mon", "solar_mon"]]).compute()
    t = np.intersect1d(m.time.values, eb.time.values)
    m, eb = m.sel(time=t), eb.sel(time=t)
    A = m.albedo.where(m.albedo <= 1.0)
    okb = A.notnull() & m.insol.notnull()
    ok = (okb.all("band") if all_bands else okb.sel(band="broadband")) & (eb.solar_mon > 0)
    d = {b: (A.sel(band=b, drop=True).where(ok), m.insol.sel(band=b, drop=True).where(ok)) for b in ALL}
    d["ceres"] = ((eb.toa_sw_all_mon / eb.solar_mon.where(eb.solar_mon > 0)).where(ok), eb.solar_mon.where(ok))
    return d


def masks():
    lf = land_fraction_1deg().sel(lat=slice(-60, 60))
    return lf


def region_series(d, lf, la0, la1, kind):
    msk = (lf < 0.1) if kind == "ocean" else (lf > 0.9)
    out = {}
    for k, (A, S) in d.items():
        m = msk.reindex_like(A.isel(time=0, drop=True), method="nearest", tolerance=1e-6)
        out[k] = g16.region_lnA(A.where(m), S.where(m), la0, la1)
    return out


# ------------------------------------------------------------------------------------------------ statistics
def pct(t):
    return {"slope": 100.0 * t["slope"], "ci95": 100.0 * t["ci95"]}


def anomalies(s, a, b):
    s = s.sel(time=slice(a, b)).reindex(time=pd.date_range(f"{a}-01", f"{b}-01", freq="MS"))
    return g16.deseason(s)


def anomaly_slope(lnC, lnB, a, b):
    xc, yb = anomalies(lnC, a, b).values, anomalies(lnB, a, b).values
    ok = np.isfinite(xc) & np.isfinite(yb)
    r = rho_fit(xc[ok], yb[ok])
    return {"slope": r["rho"], "ci95": r["ci95"], "corr": r["corr"], "r1": r["r1"], "n_eff": r["n_eff"], "n": int(ok.sum())}


def implied(T, d, s):
    """I = (T - d) / s with the interval of T and d in quadrature, divided by s (d interval 0 for a literature value)."""
    return {"slope": (T["slope"] - d["slope"]) / s["slope"], "ci95": float(np.hypot(T["ci95"], d["ci95"]) / abs(s["slope"]))}


def band_result(lnC, lnB, d, a, b):
    T = pct(g16.trend(lnB, a, b)); s = anomaly_slope(lnC, lnB, a, b)
    return T, s, implied(T, d, s)


def consistency(I):
    pairs = {}
    for i, bi in enumerate(BANDS):
        for bj in BANDS[i + 1:]:
            diff = abs(I[bi]["slope"] - I[bj]["slope"]); lim = float(np.hypot(I[bi]["ci95"], I[bj]["ci95"]))
            pairs[f"{bi}-{bj}"] = {"abs_diff": float(diff), "quadrature_ci": lim, "ok": bool(diff < lim)}
    return {"label": "consistent" if all(p["ok"] for p in pairs.values()) else "not consistent", "pairs": pairs}


def blue_verdict(I, TC):
    lo, hi = I["slope"] - I["ci95"], I["slope"] + I["ci95"]
    if lo <= TC <= hi and hi < 0.5 * TC:
        v = "CERES level confirmed"
    elif lo > TC:
        v = "CERES darkens faster than the blue band supports"
    else:
        v = "does not discriminate"
    return {"verdict": v, "I_over_T_C": float(I["slope"] / TC) if TC != 0 else None, "interval_includes_T_C": bool(lo <= TC <= hi),
            "I_plus_ci_below_half_T_C": bool(hi < 0.5 * TC), "I_minus_ci_above_T_C": bool(lo > TC)}


# ------------------------------------------------------------------------------------------------ verification
def synthetic(seed, nmon=198, noise=0.05):
    """Item 2: two bands with anomaly slopes and drifts imposed; the registered functions must return s and T_C."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2003-07-01", periods=nmon, freq="MS"); t = np.arange(nmon) / 120.0
    ar = lambda sd: np.convolve(rng.normal(0, sd, nmon + 50), [0.5 ** k for k in range(30)], "full")[50:50 + nmon] * np.sqrt(0.75)
    month = idx.month.values
    seas = lambda amp: amp * np.sin(2 * np.pi * month / 12 + rng.uniform(0, 6.28))
    TC = -0.005                                                    # ln units per decade (-0.5 % per decade)
    x = ar(0.02)
    lnC = xr.DataArray(seas(0.05) + x + TC * t, coords={"time": idx}, dims="time")
    out, ok = {}, True
    for name, s_true, drift in (("band1", 0.8, -0.0022), ("band2", 1.1, -0.015)):
        lnB = xr.DataArray(seas(0.04) + s_true * x + rng.normal(0, noise * x.std(), nmon) + (s_true * TC + drift) * t, coords={"time": idx}, dims="time")
        sites = {f"s{i}": xr.DataArray(seas(0.03) + rng.normal(0, 0.01, nmon) + drift * t + 0.003 * i * rng.normal(), coords={"time": idx}, dims="time") for i in range(6)}
        dpool = pct(g16.trend(g28.pooled(sites), "2003-07", "2019-12"))
        T, s, I = band_result(lnC, lnB, dpool, "2003-07", "2019-12")
        TCp = 100.0 * TC                                          # % per decade
        s_ok = abs(s["slope"] - s_true) / s_true < 0.02
        i_ok = abs(I["slope"] - TCp) <= I["ci95"]
        out[name] = {"s_true": s_true, "s_est": s["slope"], "s_rel_err": abs(s["slope"] - s_true) / s_true, "s_pass": bool(s_ok),
                     "T_C_true": TCp, "I": I, "I_pass": bool(i_ok), "d_pooled": dpool}
        ok &= s_ok and i_ok
    out["passed"] = bool(ok)
    return out


def verify_item1():
    ref = xr.open_mfdataset(sorted((ROOT / "data" / "extract" / "misr_mal").glob("misr_mal_*.nc")), combine="by_coords").compute()
    new = xr.open_mfdataset(sorted(EXTRACT.glob("misr_mal_spec_*.nc")), combine="by_coords").compute()
    out = {"n_months_new": int(new.time.size), "n_months_ref": int(ref.time.size), "band_dim": new.sizes["band"], "band_names": [str(b) for b in new.band.values]}
    t = np.intersect1d(ref.time.values, new.time.values)
    out["n_common_months"] = int(t.size)
    r, n = ref.sel(time=t), new.sel(time=t)
    ok = out["band_dim"] == 5 and out["band_names"][4] == "broadband"
    for rv, nv in (("albedo_bb", "albedo"), ("insol_bb", "insol")):
        a, b = r[rv].values, n[nv].sel(band="broadband").values
        same_nan = bool(np.array_equal(np.isnan(a), np.isnan(b)))
        mx = float(np.nanmax(np.abs(a - b)))
        out[f"{nv}_broadband_vs_misr_mal"] = {"nan_pattern_equal": same_nan, "max_abs_diff": mx, "pass": bool(same_nan and mx == 0.0)}
        ok &= same_nan and mx == 0.0
    # the loader reproduces g16.load for the broadband (same cells and months), and the G28 pooled numbers
    d_old, d_new = g16.load(), load_spec(all_bands=False)
    for (k1, k2) in (("misr", "broadband"), ("ceres", "ceres")):
        for j, nm in enumerate(("A", "S")):
            a, b = d_old[k1][j].values, d_new[k2][j].values
            eq = bool(np.array_equal(np.isnan(a), np.isnan(b))) and float(np.nanmax(np.abs(a - b))) == 0.0
            out[f"loader_{k1}_{nm}_equals_g16_load"] = eq
            ok &= eq
    g28j = json.loads((OUT / "g28" / "desert_sites.json").read_text())["cell"]["primary_2003-07_2019-12"]["pooled"]
    a, b = g28.PERIODS["primary_2003-07_2019-12"]
    sm = g28.site_series(d_new["broadband"][0], 0); sc = g28.site_series(d_new["ceres"][0], 0)
    dM = g28.pct(g16.trend(g28.pooled(sm), a, b)); D = g28.pct(g16.trend(g28.pooled({n: sm[n] - sc[n] for n in g28.SITES}), a, b))
    for nm, v, ref_, reg in (("d_M", dM, g28j["d_M"], (-1.376, 0.506)), ("D_site_MISR_minus_CERES", D, g28j["D_site"], (-0.948, 0.343))):
        p = bool(abs(v["slope"] - ref_["slope"]) < 1e-9 and abs(v["ci95"] - ref_["ci95"]) < 1e-9 and round(v["slope"], 3) == reg[0] and round(v["ci95"], 3) == reg[1])
        out[f"g28_pooled_{nm}"] = {"here": v, "committed": ref_, "registered": list(reg), "pass": p}
        ok &= p
    out["passed"] = bool(ok)
    return out


def verify_item2():
    r = synthetic(SEED)
    cover = {"s": 0, "I": 0, "n": 0}
    for sd in range(1, 101):                                      # informational: coverage over 100 further seeds
        q = synthetic(sd)
        cover["n"] += 2; cover["s"] += int(q["band1"]["s_pass"]) + int(q["band2"]["s_pass"]); cover["I"] += int(q["band1"]["I_pass"]) + int(q["band2"]["I_pass"])
    r["informational_100_seeds"] = cover
    return r


# ------------------------------------------------------------------------------------------------ run
def desert(d, a, b, half):
    out = {"pooled": {}, "sites": {}, "site_spread": {}}
    for k in BANDS + ["broadband"]:
        ser = g28.site_series(d[k][0], half)
        out["sites"][k] = {n: pct(g16.trend(ser[n], a, b)) for n in g28.SITES}
        out["pooled"][k] = pct(g16.trend(g28.pooled(ser), a, b))
        v = [out["sites"][k][n]["slope"] for n in g28.SITES]
        out["site_spread"][k] = float(max(v) - min(v))
    sizes = {k: abs(out["pooled"][k]["slope"]) for k in BANDS}
    out["blue_smallest_in_size"] = bool(min(sizes, key=sizes.get) == "blue_443")
    out["literature"] = LIT_DRIFT
    return out


def region_block(rs, des, a, b, TCref=None):
    lnC = rs["ceres"]
    TC = pct(g16.trend(lnC, a, b))
    r = {"T_C": TC, "bands": {}}
    I, Il = {}, {}
    for k in ALL:
        T, s, i = band_result(lnC, rs[k], des["pooled"][k], a, b)
        e = {"T_b": T, "s_b": s, "I_b": i, "I_b_over_T_C": float(i["slope"] / TC["slope"]), "d_b_used": des["pooled"][k]}
        if k in LIT_DRIFT:
            e["I_b_literature_drift"] = implied(T, {"slope": LIT_DRIFT[k], "ci95": 0.0}, s)
            e["I_b_literature_over_T_C"] = float(e["I_b_literature_drift"]["slope"] / TC["slope"])
            I[k], Il[k] = i, e["I_b_literature_drift"]
        r["bands"][k] = e
    r["band_consistency"] = consistency(I)
    r["band_consistency_literature_drift"] = consistency(Il)
    r["blue_verdict_desert_drift"] = blue_verdict(I["blue_443"], TC["slope"])
    r["blue_verdict_literature_drift"] = blue_verdict(Il["blue_443"], TC["slope"])
    return r


def run():
    d = load_spec(all_bands=True)
    lf = masks()
    res = {"n_common_months": int(d["ceres"][0].time.size), "mask": "cell-months valid (<= 1) in all five MISR bands, insolation present, EBAF solar > 0",
           "periods": {}}
    n5, nb = int(d["broadband"][0].notnull().sum()), int(load_spec(all_bands=False)["broadband"][0].notnull().sum())
    res["cell_months_all_five_bands_vs_broadband_only"] = [n5, nb]
    for pname, (a, b) in PERIODS.items():
        des = desert(d, a, b, 0); des3 = desert(d, a, b, 1)
        P = {"desert": des, "desert_3x3_cells": {"pooled": des3["pooled"], "site_spread": des3["site_spread"]}, "regions": {}}
        spread = des["site_spread"]["blue_443"]
        P["desert_checks"] = {"blue_smallest_in_size": des["blue_smallest_in_size"], "site_spread_d_blue": spread,
                              "spread_exceeds_1.0": bool(spread > 1.0), "label": "literature drift" if spread > 1.0 else "desert drift"}
        print(f"[{pname}] desert d_b pooled", {k: (round(v["slope"], 3), round(v["ci95"], 3)) for k, v in des["pooled"].items()},
              "spread", {k: round(v, 2) for k, v in des["site_spread"].items()}, "blue smallest", des["blue_smallest_in_size"], flush=True)
        for rname, (la0, la1, kind) in REGIONS.items():
            rs = region_series(d, lf, la0, la1, kind)
            blk = region_block(rs, des, a, b)
            P["regions"][rname] = blk
            bb = blk["bands"]
            print(f"  {rname}: T_C {blk['T_C']['slope']:+.3f}+-{blk['T_C']['ci95']:.3f} | " + " | ".join(
                f"{k[:5]} T {bb[k]['T_b']['slope']:+.3f} s {bb[k]['s_b']['slope']:.3f}+-{bb[k]['s_b']['ci95']:.3f} I {bb[k]['I_b']['slope']:+.3f}+-{bb[k]['I_b']['ci95']:.3f}"
                for k in ALL), f"| blue: {blk['blue_verdict_desert_drift']['verdict']} (lit: {blk['blue_verdict_literature_drift']['verdict']}); bands {blk['band_consistency']['label']}", flush=True)
        res["periods"][pname] = P
    pp, pr = PRIMARY
    prim = res["periods"][pp]["regions"][pr]
    sb = prim["bands"]["blue_443"]["s_b"]
    chk = res["periods"][pp]["desert_checks"]
    fals = {"s_blue_below_0.3": bool(sb["slope"] < 0.3), "s_blue_interval_includes_zero": bool(sb["slope"] - sb["ci95"] <= 0),
            "desert_drifts_blue_not_smallest": not chk["blue_smallest_in_size"], "site_spread_d_blue_exceeds_1.0": chk["spread_exceeds_1.0"],
            "extract_reproduces_broadband": load_json()["verification"]["item1"]["passed"]}
    fals["any_falsifier_tripped"] = bool(fals["s_blue_below_0.3"] or fals["s_blue_interval_includes_zero"] or fals["desert_drifts_blue_not_smallest"]
                                         or fals["site_spread_d_blue_exceeds_1.0"] or not fals["extract_reproduces_broadband"])
    use_lit = chk["spread_exceeds_1.0"]
    res["primary"] = {"period": pp, "region": pr, "prior": "CERES level confirmed", "drift_used": chk["label"],
                      "blue_verdict": prim["blue_verdict_literature_drift" if use_lit else "blue_verdict_desert_drift"],
                      "blue_verdict_desert_drift": prim["blue_verdict_desert_drift"], "blue_verdict_literature_drift": prim["blue_verdict_literature_drift"],
                      "I_blue_desert_drift": prim["bands"]["blue_443"]["I_b"], "I_blue_literature_drift": prim["bands"]["blue_443"]["I_b_literature_drift"],
                      "T_C": prim["T_C"], "band_consistency": prim["band_consistency"]["label"],
                      "band_consistency_flag": None if prim["band_consistency"]["label"] == "consistent" else
                      "desert-derived drifts do not transfer to ocean scenes for at least one band: verdict for the blue band only, flagged",
                      "falsifier_checks": fals}
    print("PRIMARY", json.dumps(res["primary"], indent=1, default=float), flush=True)
    return res


def main():
    args = sys.argv[1:]
    stage = args[0] if args else ""
    t0 = time.time()
    d = load_json()
    if stage == "verify":
        v = {}
        v["item1"] = jdump(verify_item1()); print(f"VERIFY item 1: {'PASS' if v['item1']['passed'] else 'FAIL'}", flush=True)
        v["item2"] = jdump(verify_item2()); print(f"VERIFY item 2: {'PASS' if v['item2']['passed'] else 'FAIL'}", flush=True)
        v["passed"] = bool(v["item1"]["passed"] and v["item2"]["passed"])
        d["verification"] = v
        save_json(d)
        runlog.write(OD / "verify_log", {"inputs": ["data/extract/misr_mal_spec", "data/extract/misr_mal", "data/raw/ceres_ebaf_ed4.2.1", "outputs/g28/desert_sites.json"]}, {"stage": "verify"})
        raise SystemExit(0 if v["passed"] else 1)
    if stage == "run":
        if not d.get("verification", {}).get("passed"):
            raise SystemExit("stored verification has not passed: run `verify` first")
        out = run()
        d.update(jdump(out)); d.setdefault("meta", {})["run_wall_seconds"] = time.time() - t0
        save_json(d)
        runlog.write(OD, {"inputs": ["data/extract/misr_mal_spec", "data/raw/ceres_ebaf_ed4.2.1", "outputs/g28/desert_sites.json"]}, {"stage": "run"})
        return
    raise SystemExit("usage: g29_misr_bands.py verify | run")


if __name__ == "__main__":
    main()
