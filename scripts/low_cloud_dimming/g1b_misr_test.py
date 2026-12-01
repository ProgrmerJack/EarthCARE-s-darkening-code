"""G1b and G1b-NH (pre-registered in docs/analysis_plan.md, 2026-10-30; G1b-NH 17:48 UTC, commit f7fc6b7): the MODIS
and CERES legs of the fixed-tau low-cloud dimming against MISR, an independently calibrated third instrument on Terra.

Join: misr_tc rows (ds 1 = ssf_terra, 3 = ssf_terra_clr) to the SSF footprints by (stamp = file hour, fp_idx).
Filters (pre-registered): >= 25 of 49 valid MISR 672 nm pixels; MISR An VZA < 30 deg; finite MODIS 0.645 radiance;
plus the P1-E/P1-F footprint selection already applied in the extracts.
Metrics: M1 = ln(MODIS 0.645 / MISR An 672 BRF), M2 = ln(CERES SW radiance / MISR An 672 BRF); for G1b-NH also
C_A = CERES-alone ln A and C_M = MISR-alone ln BRF672. FE bins as P1-E (class x SZA x VZA x RAA x tau bin x 15 deg
latitude), ln tau covariate for cloudy classes; by-year block bootstrap (seed 20261029, 1000 draws, shared by every
quantity of a period). Primary period 2003-2019 (Terra orbit drift), sensitivity 2003-2022.
G1b decision uses d* = the G1g post-hoc H1 amplitude for Terra (the pre-registered GLS value was found invalid).
Usage: .venv/bin/python scripts/low_cloud_dimming/g1b_misr_test.py [--check]   (--check: join/filter counts only, no trends)
Output: outputs/g1b/misr_test.json (+ run_log)
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_d) for _d in sorted((ROOT / "scripts").iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
from p1e_ssf_test import TAU_EDGES, SEED, NB
from darkening.febootstrap import FEStats
from darkening.config import OUT
from darkening import runlog

OUTD = OUT / "g1b"
B672 = 2                                                    # band order 446, 558, 672, 866 nm
SSF = {1: "ssf_terra", 3: "ssf_terra_clr"}
COLS = ["time", "sw_rad", "sw_flux", "insol", "img_0645", "tau", "cls", "sza", "vza", "raa", "lat"]
METRICS = {"M1": ("ln_modis_0645", "ln_misr672"), "M2": ("ln_ceres_sw", "ln_misr672"), "C_A": ("ln_A", None), "C_M": ("ln_misr672", None),
           "C_R": ("ln_ceres_sw", None),                    # C_R (CERES radiance alone): added post-hoc, for the radiance-unit split
           # CORRECTION 2026-10-31 (separate review): CERES and MODIS radiances scale with mu0, MISR BRF does not, so
           # the pre-registered M1/M2 carry a within-bin ln mu0 trend. Unit-consistent versions divide the radiance by mu0.
           "M2r": ("ln_ceres_refl", "ln_misr672"), "M1r": ("ln_modis_refl", "ln_misr672"), "C_Rr": ("ln_ceres_refl", None)}
PERIODS = {"2003-2019": (2003, 2019), "2003-2022": (2003, 2022)}


def load_joined():
    misr = []
    for f in sorted((ROOT / "data" / "extract" / "misr_tc").glob("misr_tc_*.nc")):
        with xr.open_dataset(f) as d:
            if "fp" not in d.dims or d.sizes["fp"] == 0:
                continue
            misr.append(pd.DataFrame({"ds": d.ds.values, "stamp": d.stamp.values, "fp_idx": d.fp_idx.values,
                                      "brf672": d.brf_an.values[:, B672], "n672": d.brf_an_n.values[:, B672],
                                      "brf866": d.brf_an.values[:, 3], "n866": d.brf_an_n.values[:, 3],          # used by G1j only
                                      "vza_an": d.vza_an.values}))
    misr = pd.concat(misr, ignore_index=True)
    counts = {"misr_rows": int(len(misr))}
    misr = misr[(misr.n672 >= 25) & (misr.vza_an < 30) & np.isfinite(misr.brf672) & (misr.brf672 > 0)]
    counts["misr_rows_after_filters"] = int(len(misr))
    if misr.duplicated(["ds", "stamp", "fp_idx"]).any():
        raise RuntimeError("duplicate MISR rows for one footprint")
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
                cols = [c for c in COLS if c in d]
                x = d[cols].to_dataframe().reset_index(drop=True)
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
    """Bin-day means as p1e_diag_components.prepare (same integer bin code), with the MISR band added."""
    df = df.copy()
    df["dt"] = pd.to_datetime(df["time"] - 2440587.5, unit="D")
    df["year"] = df.dt.dt.year + (df.dt.dt.day_of_year - 0.5) / 365.25
    df["day"] = df.dt.dt.floor("D")
    df["ln_A"] = np.log(df.sw_flux / df.insol)
    df["ln_ceres_sw"] = np.log(df.sw_rad); df["ln_modis_0645"] = np.log(df.img_0645); df["ln_misr672"] = np.log(df.brf672)
    mu = np.log(np.cos(np.deg2rad(df.sza)))
    df["ln_ceres_refl"] = df.ln_ceres_sw - mu; df["ln_modis_refl"] = df.ln_modis_0645 - mu
    tbin = np.where(df.cls == 3, 0, np.digitize(df.tau.fillna(1.0), TAU_EDGES))
    df["bin"] = (df.cls.astype(np.int64) * 10**9 + (df.sza // 10).astype(np.int64) * 10**7 + (df.vza // 10).astype(np.int64) * 10**5
                 + (df.raa // 30).astype(np.int64) * 10**3 + tbin * 10**2 + ((df.lat + 90) // 15).astype(np.int64))
    df["ln_tau"] = np.where(df.cls == 3, 0.0, np.log(df.tau.where(df.tau > 0)))   # clear: constant within bin, no effect
    names = ["ln_A", "ln_ceres_sw", "ln_modis_0645", "ln_misr672", "ln_ceres_refl", "ln_modis_refl", "ln_tau"]
    g = df.groupby(["bin", "day", "cls"]).agg(**{n: (n, "mean") for n in names}, year=("year", "mean"), n=("ln_A", "size")).reset_index()
    g["yr"] = g.year.astype(int)
    return g


def slopes(g, years, M, cov="ln_tau"):
    """cov = None for clear ocean: its ln tau is a constant 0, which makes the covariate system singular (the
    pre-registration uses the ln tau covariate for cloudy classes only)."""
    st = {v: FEStats(g, v, cov, years=years) for v in ("ln_A", "ln_ceres_sw", "ln_modis_0645", "ln_misr672", "ln_ceres_refl", "ln_modis_refl")}
    est = {v: s.slope() for v, s in st.items()}; boot = {v: np.array([s.slope(m) for m in M]) for v, s in st.items()}
    return {k: (1000 * (est[a] - (est[b] if b else 0.0)), 1000 * (boot[a] - (boot[b] if b else 0.0))) for k, (a, b) in METRICS.items()}


def summ(pt, bt):
    return {"pct_per_decade": float(pt), "ci95": [float(np.percentile(bt, 2.5)), float(np.percentile(bt, 97.5))]}


def run_period(df, y0, y1):
    d = df[(df.time - 2440587.5 >= (pd.Timestamp(f"{y0}-01-01") - pd.Timestamp("1970-01-01")).days)
           & (df.time - 2440587.5 < (pd.Timestamp(f"{y1 + 1}-01-01") - pd.Timestamp("1970-01-01")).days)]
    years = np.arange(y0, y1 + 1)
    groups = {"low": prepare(d[d.cls == 1]), "dcc": prepare(d[d.cls == 2]), "clear": prepare(d[d.cls == 3]),
              "low_NH": prepare(d[(d.cls == 1) & (d.lat >= 15) & (d.lat < 60)]),
              "low_SH": prepare(d[(d.cls == 1) & (d.lat >= -60) & (d.lat < -15)])}
    groups["pooled"] = pd.concat([groups["low"], groups["dcc"], groups["clear"]], ignore_index=True)
    M = FEStats(groups["dcc"], "ln_A", "ln_tau", years=years).multiplicities(np.random.default_rng(SEED), NB)
    S = {k: slopes(g, years, M, None if k == "clear" else "ln_tau") for k, g in groups.items()}
    out = {"n_footprints": {k: int(g.n.sum()) for k, g in groups.items()}}
    for k in groups:
        out[k] = {m: summ(*S[k][m]) for m in METRICS}
    for a, b, name in [("low", "dcc", "low_minus_dcc"), ("clear", "dcc", "clear_minus_dcc"),
                       ("low_NH", "dcc", "NH_minus_dcc"), ("low_SH", "dcc", "SH_minus_dcc"), ("low_NH", "low_SH", "NH_minus_SH")]:
        out[name] = {m: summ(S[a][m][0] - S[b][m][0], S[a][m][1] - S[b][m][1]) for m in METRICS}
    # POST-HOC (labelled; added 2026-10-31 after the pre-registered result; CORRECTED the same day): radiance-unit split of
    # the low - DCC contrast at fixed MODIS tau. tau is retrieved from MODIS 0.645, so the MODIS radiance at fixed
    # retrieved tau, M1 + C_M, is ~0 by construction; hence M1 ~ -C_M mechanically, and M1 does NOT isolate a MODIS drift.
    # (The first version labelled C_M + M1 as "physical seen by MISR"; that sum is the MODIS fixed-tau radiance, a
    # tautology.) What the data separate: CERES radiance C_R = M2 + C_M, i.e. a CERES-vs-MISR part on the same scenes (M2,
    # immune to the binning) and a part MISR sees too (C_M: a physical change at fixed true tau, a MODIS tau-retrieval
    # drift through the binning, or a MISR drift; not separable here).
    d = lambda m: (S["low"][m][0] - S["dcc"][m][0], S["low"][m][1] - S["dcc"][m][1])
    sh = d("M2")[1] / d("C_R")[1]
    out["posthoc_split_low_minus_dcc"] = {"ceres_radiance_C_R": summ(*d("C_R")), "ceres_vs_misr_M2": summ(*d("M2")),
                                          "seen_by_misr_too_C_M": summ(*d("C_M")),
                                          "modis_radiance_at_fixed_modis_tau_M1_plus_C_M": summ(d("M1")[0] + d("C_M")[0], d("M1")[1] + d("C_M")[1]),
                                          "ceres_share_M2_over_C_R": summ(d("M2")[0] / d("C_R")[0], sh),
                                          "closure_C_R_minus_M2_minus_C_M": summ(d("C_R")[0] - d("M2")[0] - d("C_M")[0],
                                                                                 d("C_R")[1] - d("M2")[1] - d("C_M")[1]),
                                          # unit-consistent (radiance / mu0) versions, correction 2026-10-31
                                          "ceres_reflectance_C_Rr": summ(*d("C_Rr")), "ceres_vs_misr_M2r": summ(*d("M2r")),
                                          "modis_vs_misr_M1r": summ(*d("M1r")),
                                          "ceres_share_M2r_over_C_Rr": summ(d("M2r")[0] / d("C_Rr")[0], d("M2r")[1] / d("C_Rr")[1])}
    return out


def decide_corrected(r, d_star):
    """The pre-registered G1b and G2 branch rules applied to the unit-consistent M1r / M2r (correction 2026-10-31)."""
    excl = lambda ci: ci[0] > 0 or ci[1] < 0
    m1 = r["pooled"]["M1r"]; up = max(abs(m1["ci95"][0]), abs(m1["ci95"][1]))
    g1b = ("imager route excluded" if up < abs(d_star) / 2 else
           "imager route supported" if (np.sign(m1["pct_per_decade"]) == np.sign(d_star) and m1["ci95"][0] <= d_star <= m1["ci95"][1])
           else "inconclusive")
    l = r["low_minus_dcc"]; M1, M2, CA = l["M1r"], l["M2r"], l["C_A"]
    if M2["pct_per_decade"] < 0 and excl(M2["ci95"]) and not excl(M1["ci95"]):
        br = "C"
    elif M1["pct_per_decade"] > 0 and excl(M1["ci95"]) and not excl(M2["ci95"]):
        br = "M"
    elif not excl(M1["ci95"]) and not excl(M2["ci95"]) and excl(CA["ci95"]):
        br = "P"
    else:
        br = "Mixed"
    return {"G1b_units_corrected": g1b, "M1r_pooled_upper_abs": up, "G2_branch_units_corrected": br,
            "weights": {"M2r_over_C_A": abs(M2["pct_per_decade"] / CA["pct_per_decade"]), "M1r_over_C_A": abs(M1["pct_per_decade"] / CA["pct_per_decade"])}}


def decide(r, d_star):
    excl = lambda ci: ci[0] > 0 or ci[1] < 0
    m1 = r["pooled"]["M1"]
    up = max(abs(m1["ci95"][0]), abs(m1["ci95"][1]))
    g1b = ("imager route excluded" if up < abs(d_star) / 2 else
           "imager route supported" if (np.sign(m1["pct_per_decade"]) == np.sign(d_star) and m1["ci95"][0] <= d_star <= m1["ci95"][1])
           else "inconclusive")
    nh = r["NH_minus_SH"]; dA, dM, d2 = nh["C_A"], nh["C_M"], nh["M2"]
    s = np.sign(dA["pct_per_decade"])
    if not excl(dA["ci95"]):
        g1bnh = "not informative"
    elif excl(dM["ci95"]) and np.sign(dM["pct_per_decade"]) == s and not excl(d2["ci95"]):
        g1bnh = "NH excess physical"
    elif excl(d2["ci95"]) and np.sign(d2["pct_per_decade"]) == s and not excl(dM["ci95"]):
        g1bnh = "NH excess instrumental (CERES)"
    else:
        g1bnh = "mixed"
    shares = {"dM_over_dA": dM["pct_per_decade"] / dA["pct_per_decade"], "d2_over_dA": d2["pct_per_decade"] / dA["pct_per_decade"]}
    return {"G1b": g1b, "d_star": d_star, "M1_pooled_upper_abs": up, "G1b_NH": g1bnh, "NH_shares": shares}


def main():
    df, counts = load_joined()
    print(json.dumps(counts), flush=True)
    if "--check" in sys.argv:
        return
    d_star = json.loads((OUT / "g1g" / "posthoc.json").read_text())["terra"]["single"]["H1_imager"]["amplitude"]
    res = {"counts": counts, "d_star_source": "outputs/g1g/posthoc.json terra H1_imager amplitude", "periods": {}}
    for p, (y0, y1) in PERIODS.items():
        r = run_period(df, y0, y1)
        r["decision"] = decide(r, d_star)
        r["decision_units_corrected"] = decide_corrected(r, d_star)
        res["periods"][p] = r
        print(p, json.dumps({k: r[k] for k in ("low_minus_dcc", "NH_minus_SH", "decision")}, default=float), flush=True)
        print(p, "pooled M1", r["pooled"]["M1"], flush=True)
    OUTD.mkdir(parents=True, exist_ok=True)
    (OUTD / "misr_test.json").write_text(json.dumps(res, indent=1, default=float))
    runlog.write(OUTD / "run_log", {"misr": "data/extract/misr_tc", "ssf": "data/extract/ssf_terra{,_clr}"}, {"seed": SEED, "n_boot": NB})


if __name__ == "__main__":
    main()
