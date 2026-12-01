"""G31 (pre-registered in docs/analysis_plan.md, 2026-11-12T06:04:41Z): absolute trends of MISR (four bands), CERES and
MODIS at deep convective clouds (class 2) on the G1b matched Terra footprint sample; does MISR drift at DCC as at the
deserts (G30), and does CERES drift there?

Stages (`python scripts/radiometry/g31_dcc_absolute.py verify | run`):
  verify  item 1: the committed G1b low - DCC contrasts (M1r, M2r, C_A; both periods) are reproduced from this script's loader
          and fixed-effects pipeline. Only contrasts are computed and printed; no absolute DCC trend is formed or printed.
  run     refuses to start unless the stored verification passed. Writes outputs/g31/dcc_absolute.json (+ run_log).
Choices, loader and fit follow scripts/low_cloud_dimming/g1b_misr_test.py (same filters, bins, ln tau covariate, by-year block bootstrap,
seed 20261029, 1000 shared draws); the unit-consistent (radiance / mu0) CERES and MODIS quantities of the 2026-10-31 correction.
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_d) for _d in sorted((ROOT / "scripts").iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
from p1e_ssf_test import TAU_EDGES, SEED, NB
from darkening.febootstrap import FEStats, FEMulti, T0
from darkening.config import OUT
from darkening import runlog
import g1b_misr_test as g1b

OD = OUT / "g31"
DEST = OD / "dcc_absolute.json"
PERIODS = g1b.PERIODS
BANDS = {"446": 0, "558": 1, "672": 2, "866": 3}
SSF = g1b.SSF
COLS = g1b.COLS
TOL = 1e-6
R1_NIR, R2_NIR = -1.17, -0.66                     # G30 desert values (registration), % per decade
R1_RED, R2_RED = -1.06, -0.55
C_DRIFT = -0.5
U_DESERT = 0.25
ABS_VARS = {"misr446": "ln_misr446", "misr558": "ln_misr558", "misr672": "ln_misr672", "misr866": "ln_misr866",
            "ceres_refl": "ln_ceres_refl", "ceres_albedo": "ln_A", "modis0645_refl": "ln_modis_refl"}


def jdump(o):
    return json.loads(json.dumps(o, default=float))


def load_json():
    return json.loads(DEST.read_text()) if DEST.exists() else {}


def save_json(d):
    OD.mkdir(parents=True, exist_ok=True)
    DEST.write_text(json.dumps(d, indent=1, default=float))


# ------------------------------------------------------------------------------------------------ loader
def load_joined():
    """g1b.load_joined with all four MISR An bands carried (same rows: the 672 nm filters are unchanged)."""
    misr = []
    for f in sorted((ROOT / "data" / "extract" / "misr_tc").glob("misr_tc_*.nc")):
        with xr.open_dataset(f) as d:
            if "fp" not in d.dims or d.sizes["fp"] == 0:
                continue
            c = {"ds": d.ds.values, "stamp": d.stamp.values, "fp_idx": d.fp_idx.values, "vza_an": d.vza_an.values}
            for b, i in BANDS.items():
                c[f"brf{b}"] = d.brf_an.values[:, i]; c[f"n{b}"] = d.brf_an_n.values[:, i]
            misr.append(pd.DataFrame(c))
    misr = pd.concat(misr, ignore_index=True)
    counts = {"misr_rows": int(len(misr))}
    misr = misr[(misr.n672 >= 25) & (misr.vza_an < 30) & np.isfinite(misr.brf672) & (misr.brf672 > 0)]
    counts["misr_rows_after_filters"] = int(len(misr))
    if misr.duplicated(["ds", "stamp", "fp_idx"]).any():
        raise RuntimeError("duplicate MISR rows for one footprint")
    for b in ("446", "558", "866"):                       # other bands: valid only with >= 25 pixels and BRF > 0 (as G1j for 866)
        ok = (misr[f"n{b}"] >= 25) & np.isfinite(misr[f"brf{b}"]) & (misr[f"brf{b}"] > 0)
        misr[f"brf{b}"] = misr[f"brf{b}"].where(ok)
    parts = []
    for ds_code, name in SSF.items():
        need = set(misr.stamp[misr.ds == ds_code])
        for f in sorted((ROOT / "data" / "extract" / name).glob(f"{name}_*.nc")):
            stamp = int(f.stem[-10:])
            if stamp not in need:
                continue
            with xr.open_dataset(f) as d:
                if "fp" not in d.dims:
                    continue
                x = d[[c for c in COLS if c in d]].to_dataframe().reset_index(drop=True)
            x["ds"], x["stamp"], x["fp_idx"] = ds_code, stamp, np.arange(len(x))
            parts.append(x)
    ssf = pd.concat(parts, ignore_index=True)
    df = ssf.merge(misr, on=["ds", "stamp", "fp_idx"], how="inner", validate="one_to_one")
    counts["joined"] = int(len(df))
    df = df[(df.sw_rad > 0) & (df.sw_flux > 0) & (df.insol > 0) & (df.img_0645 > 0)]
    df = df[(df.cls == 3) | (df.tau > 0)]
    counts["joined_valid"] = int(len(df)); counts["by_class"] = {int(k): int(v) for k, v in df.cls.value_counts().items()}
    return df, counts


def prepare(df):
    """Bin-day means as g1b.prepare (same bins), with the four MISR bands, sza and lat added and per-variable counts."""
    df = df.copy()
    df["dt"] = pd.to_datetime(df["time"] - 2440587.5, unit="D")
    df["year"] = df.dt.dt.year + (df.dt.dt.day_of_year - 0.5) / 365.25
    df["day"] = df.dt.dt.floor("D")
    df["ln_A"] = np.log(df.sw_flux / df.insol)
    df["ln_ceres_sw"] = np.log(df.sw_rad); df["ln_modis_0645"] = np.log(df.img_0645)
    for b in BANDS:
        df[f"ln_misr{b}"] = np.log(df[f"brf{b}"])
    mu = np.log(np.cos(np.deg2rad(df.sza)))
    df["ln_ceres_refl"] = df.ln_ceres_sw - mu; df["ln_modis_refl"] = df.ln_modis_0645 - mu
    tbin = np.where(df.cls == 3, 0, np.digitize(df.tau.fillna(1.0), TAU_EDGES))
    df["bin"] = (df.cls.astype(np.int64) * 10**9 + (df.sza // 10).astype(np.int64) * 10**7 + (df.vza // 10).astype(np.int64) * 10**5
                 + (df.raa // 30).astype(np.int64) * 10**3 + tbin * 10**2 + ((df.lat + 90) // 15).astype(np.int64))
    df["ln_tau"] = np.where(df.cls == 3, 0.0, np.log(df.tau.where(df.tau > 0)))
    df["sza_c"] = df.sza.astype(float); df["lat_c"] = df.lat.astype(float)
    names = ["ln_A", "ln_ceres_sw", "ln_modis_0645", "ln_ceres_refl", "ln_modis_refl", "ln_tau", "sza_c", "lat_c"] + [f"ln_misr{b}" for b in BANDS]
    g = df.groupby(["bin", "day", "cls"]).agg(**{n: (n, "mean") for n in names}, **{f"n_{n}": (n, "count") for n in names},
                                              year=("year", "mean"), n=("ln_A", "size")).reset_index()
    g["yr"] = g.year.astype(int)
    return g


def period_mask(df, y0, y1):
    t0 = (pd.Timestamp(f"{y0}-01-01") - pd.Timestamp("1970-01-01")).days + 2440587.5
    t1 = (pd.Timestamp(f"{y1 + 1}-01-01") - pd.Timestamp("1970-01-01")).days + 2440587.5
    return (df.time >= t0) & (df.time < t1)


def slope(g, v, cov, years, M):
    st = FEStats(g, v, cov, years=years)
    return 1000 * st.slope(), 1000 * np.array([st.slope(m) for m in M])


def summ(x):
    pt, bt = x
    return {"pct_per_decade": float(pt), "ci95": [float(np.percentile(bt, 2.5)), float(np.percentile(bt, 97.5))]}


def mults(g_dcc, years):
    return FEStats(g_dcc, "ln_A", "ln_tau", years=years).multiplicities(np.random.default_rng(SEED), NB)


# ------------------------------------------------------------------------------------------------ verify
def verify_item1():
    df, counts = load_joined()
    ref = json.loads((OUT / "g1b" / "misr_test.json").read_text())
    out = {"counts_new": counts, "counts_ref": ref["counts"], "periods": {}, "failures": []}
    for k in ("misr_rows", "misr_rows_after_filters", "joined", "joined_valid"):
        if counts[k] != ref["counts"][k]:
            out["failures"].append(f"count {k}: {counts[k]} vs {ref['counts'][k]}")
    if counts["by_class"] != {int(k): v for k, v in ref["counts"]["by_class"].items()}:
        out["failures"].append("by_class counts differ")
    for p, (y0, y1) in PERIODS.items():
        d = df[period_mask(df, y0, y1)]
        years = np.arange(y0, y1 + 1)
        glow, gdcc = prepare(d[d.cls == 1]), prepare(d[d.cls == 2])
        M = mults(gdcc, years)
        r = {}
        for name, (a, b) in {"M1r": ("ln_modis_refl", "ln_misr672"), "M2r": ("ln_ceres_refl", "ln_misr672"), "C_A": ("ln_A", None)}.items():
            def contrast(v):
                (a1, b1), (a2, b2) = slope(glow, v, "ln_tau", years, M), slope(gdcc, v, "ln_tau", years, M)
                return a1 - a2, b1 - b2
            pt, bt = contrast(a)
            if b:
                pt2, bt2 = contrast(b); pt, bt = pt - pt2, bt - bt2
            new = summ((pt, bt)); old = ref["periods"][p]["low_minus_dcc"][name]
            r[name] = {"new": new, "committed": old}
            dev = max(abs(new["pct_per_decade"] - old["pct_per_decade"]), *[abs(x - y) for x, y in zip(new["ci95"], old["ci95"])])
            r[name]["max_abs_dev"] = float(dev)
            if dev > TOL:
                out["failures"].append(f"{p} {name}: max abs deviation {dev:.3e} > {TOL}")
        n_ref = ref["periods"][p]["n_footprints"]
        r["n_footprints"] = {"low": int(glow.n.sum()), "dcc": int(gdcc.n.sum()), "ref_low": n_ref["low"], "ref_dcc": n_ref["dcc"]}
        if (int(glow.n.sum()), int(gdcc.n.sum())) != (n_ref["low"], n_ref["dcc"]):
            out["failures"].append(f"{p} footprint counts differ")
        out["periods"][p] = r
        print(p, json.dumps(r, default=float), flush=True)
        del d, glow, gdcc
    out["passed"] = not out["failures"]
    return out


# ------------------------------------------------------------------------------------------------ run
def drift_stat(d, x, years, M, scale):
    """OLS slope of footprint value x on decimal year (per decade = 10 x per year, times `scale`) with by-year block
    bootstrap through the same year multiplicities, from per-year sums."""
    t = (d.year.values - T0); v = d[x].values.astype(float)
    ok = np.isfinite(v)
    t, v, yr = t[ok], v[ok], d.yr.values[ok]
    S = np.zeros((5, len(years)))
    for i, y in enumerate(years):
        m = yr == y
        S[:, i] = [m.sum(), t[m].sum(), v[m].sum(), (t[m] ** 2).sum(), (t[m] * v[m]).sum()]

    def sl(m):
        n, st, sv, tt, tv = S @ m
        return 10 * scale * (tv - st * sv / n) / (tt - st ** 2 / n)
    return sl(np.ones(len(years))), np.array([sl(m) for m in M])


def sample_check(d, years, M):
    d = d.copy()
    d["dt"] = pd.to_datetime(d["time"] - 2440587.5, unit="D")
    d["year"] = d.dt.dt.year + (d.dt.dt.day_of_year - 0.5) / 365.25; d["yr"] = d.year.astype(int)
    d["abs_lat"] = d.lat.abs(); d["ln_tau"] = np.log(d.tau)
    g = d.groupby("yr")
    per_year = {"n_footprints": {int(k): int(v) for k, v in g.size().items()},
                "mean_sza": {int(k): float(v) for k, v in g.sza.mean().items()},
                "mean_lat": {int(k): float(v) for k, v in g.lat.mean().items()},
                "mean_abs_lat": {int(k): float(v) for k, v in g.abs_lat.mean().items()},
                "mean_tau": {int(k): float(v) for k, v in g.tau.mean().items()},
                "mean_ln_tau": {int(k): float(v) for k, v in g.ln_tau.mean().items()}}
    tr = {"sza_deg_per_decade": summ(drift_stat(d, "sza", years, M, 1.0)), "lat_deg_per_decade": summ(drift_stat(d, "lat", years, M, 1.0)),
          "abs_lat_deg_per_decade": summ(drift_stat(d, "abs_lat", years, M, 1.0)),
          "ln_tau_pct_per_decade": summ(drift_stat(d, "ln_tau", years, M, 100.0))}
    excl = lambda s: s["ci95"][0] > 0 or s["ci95"][1] < 0
    flags = {k: bool(excl(v)) for k, v in tr.items()}
    # the covariates of the registration: sza, latitude (signed) and optical depth
    need = bool(flags["sza_deg_per_decade"] or flags["lat_deg_per_decade"] or flags["ln_tau_pct_per_decade"])
    return {"per_year": per_year, "trends": tr, "ci_excludes_zero": flags, "trend_exceeds_interval": need,
            "mean_sza": float(d.sza.mean()), "mean_lat": float(d.lat.mean()), "mean_tau": float(d.tau.mean())}


def trend_block(g, cov, years, M, vars_=ABS_VARS):
    est = {k: slope(g, v, cov, years, M) for k, v in vars_.items()}
    out = {k: summ(v) for k, v in est.items()}
    diffs = {}
    for b in BANDS:
        a, c = est[f"misr{b}"], est["ceres_refl"]
        diffs[f"misr{b}_minus_ceres_refl"] = summ((a[0] - c[0], a[1] - c[1]))
    a, c = est["modis0645_refl"], est["ceres_refl"]
    diffs["modis0645_minus_ceres_refl"] = summ((a[0] - c[0], a[1] - c[1]))
    a, c = est["misr672"], est["ceres_refl"]
    return {"trends": out, "differences": diffs}


def covariate_block(g, years, M):
    """Fit with solar zenith angle, latitude and ln tau (bin-day means) as joint covariates (FEMulti, complete cases)."""
    out = {}
    for k, v in ABS_VARS.items():
        gg = g.copy(); gg["n"] = gg[f"n_{v}"]; gg = gg[gg.n > 0]
        fm = FEMulti(gg, [v, "year", "ln_tau", "sza_c", "lat_c"], years)
        pt = 1000 * fm.solve(v, ["year", "ln_tau", "sza_c", "lat_c"])[0]
        bt = 1000 * np.array([fm.solve(v, ["year", "ln_tau", "sza_c", "lat_c"], m)[0] for m in M])
        out[k] = (pt, bt)
    res = {k: summ(v) for k, v in out.items()}
    diffs = {f"misr{b}_minus_ceres_refl": summ((out[f"misr{b}"][0] - out["ceres_refl"][0], out[f"misr{b}"][1] - out["ceres_refl"][1])) for b in BANDS}
    diffs["modis0645_minus_ceres_refl"] = summ((out["modis0645_refl"][0] - out["ceres_refl"][0], out["modis0645_refl"][1] - out["ceres_refl"][1]))
    return {"trends": res, "differences": diffs}


def verdicts(tb, band_prefix="misr866", red="misr672"):
    def misr_rule(s, r1, r2):
        m = s["pct_per_decade"]; h = (s["ci95"][1] - s["ci95"][0]) / 2; u = float(np.hypot(h, U_DESERT))
        d1, d2 = abs(m - r1), abs(m - r2)
        v = "R1: MISR drifts at DCC as at the deserts" if (d1 <= u and d2 > u) else \
            "R2: MISR drifts less than at the deserts" if (d2 <= u and d1 > u) else "does not discriminate"
        return {"verdict": v, "m": m, "half_interval": h, "u": u, "delta1": d1, "delta2": d2}
    t = tb["trends"]
    mv = misr_rule(t["misr866"], R1_NIR, R2_NIR)
    rv = misr_rule(t["misr672"], R1_RED, R2_RED)
    ci = t["ceres_refl"]["ci95"]; inc = lambda x: ci[0] <= x <= ci[1]
    cv = "no drift at DCC" if (inc(0) and not inc(C_DRIFT)) else "drifts at DCC" if (inc(C_DRIFT) and not inc(0)) else "undetermined"
    if mv["verdict"].startswith("R1") and cv == "drifts at DCC":
        reading = "R1 with drifts at DCC: a drift of about -0.5 % dec-1 common to CERES scenes is indicated by two kinds of invariant target"
    elif mv["verdict"].startswith("R2") and cv == "no drift at DCC":
        reading = "R2 with no drift at DCC: the CERES level stands and the deserts darkened"
    else:
        reading = "no reading: pair (%s; %s) stated as it falls" % (mv["verdict"], cv)
    return {"misr_nir": mv, "misr_red_same_rule": rv, "ceres": {"verdict": cv, "ci95": ci, "includes_0": bool(inc(0)), "includes_minus0.5": bool(inc(C_DRIFT))},
            "reading": reading}


def approach_wrong(tb, samp):
    t = tb["trends"]
    h = (t["misr866"]["ci95"][1] - t["misr866"]["ci95"][0]) / 2
    mag = {b: abs(t[f"misr{b}"]["pct_per_decade"]) for b in BANDS}
    return {"nir_half_interval": float(h), "nir_interval_wider_than_0.5": bool(h > 0.5),
            "abs_trend_by_band": mag, "blue_smallest_in_size": bool(min(mag, key=mag.get) == "446"),
            "band_order_by_size_ascending": sorted(mag, key=mag.get),
            "sample_changes_over_time": samp["trend_exceeds_interval"], "sample_ci_excludes_zero": samp["ci_excludes_zero"]}


def run():
    t0 = time.time()
    df, counts = load_joined()
    print(json.dumps(counts), flush=True)
    res = {"counts": counts, "periods": {}}
    for p, (y0, y1) in PERIODS.items():
        d = df[period_mask(df, y0, y1)]
        years = np.arange(y0, y1 + 1)
        gd = prepare(d[d.cls == 2])
        M = mults(gd, years)
        samp = sample_check(d[d.cls == 2], years, M)
        r = {"n_footprints_dcc": int(gd.n.sum()), "sample": samp}
        r["dcc"] = trend_block(gd, "ln_tau", years, M)
        r["verdicts"] = verdicts(r["dcc"]); r["approach_wrong"] = approach_wrong(r["dcc"], samp)
        if samp["trend_exceeds_interval"]:
            r["dcc_with_covariates"] = covariate_block(gd, years, M)
            r["verdicts_with_covariates"] = verdicts(r["dcc_with_covariates"])
        del gd
        for k, c in (("low", 1), ("clear", 3)):
            g = prepare(d[d.cls == c])
            r[k] = {"n_footprints": int(g.n.sum()), **trend_block(g, None if k == "clear" else "ln_tau", years, M)}
            del g
        res["periods"][p] = r
        print(p, json.dumps({k: r[k] for k in ("n_footprints_dcc", "sample", "dcc", "verdicts", "approach_wrong")}, default=float), flush=True)
        del d
    res["meta"] = {"wall_seconds": time.time() - t0}
    return res


def main():
    stage = sys.argv[1] if sys.argv[1:] else ""
    d = load_json()
    if stage == "verify":
        d["verification"] = {"item1": jdump(verify_item1())}
        save_json(d)
        ok = d["verification"]["item1"]["passed"]
        print(f"VERIFY item 1: {'PASS' if ok else 'FAIL'}", d["verification"]["item1"]["failures"], flush=True)
        runlog.write(OD / "verify_log", {"inputs": ["data/extract/misr_tc", "data/extract/ssf_terra", "outputs/g1b/misr_test.json"]}, {"stage": "verify", "passed": ok})
        raise SystemExit(0 if ok else 1)
    if stage == "run":
        if not d.get("verification", {}).get("item1", {}).get("passed"):
            raise SystemExit("stored verification item 1 has not passed: run `verify` first")
        d.update(jdump(run()))
        save_json(d)
        runlog.write(OD / "run_log", {"inputs": ["data/extract/misr_tc", "data/extract/ssf_terra", "data/extract/ssf_terra_clr"]}, {"seed": SEED, "n_boot": NB, "stage": "run"})
        return
    raise SystemExit("usage: g31_dcc_absolute.py verify | run")


if __name__ == "__main__":
    main()
