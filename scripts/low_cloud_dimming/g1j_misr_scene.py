"""G1j (pre-registered in docs/analysis_plan.md, 2026-10-31 01:22 UTC, commit dfc394a): the two ambiguities G1b leaves.

(a) MISR-defined scenes: G1b's low and DCC fits with the tau bin and ln tau covariate replaced by an FBCT-style bin of
    the MISR An 672 nm BRF and the bin-day mean ln BRF672 as covariate. The BRF bin edges are the median BRF672 of the
    matched footprints whose MODIS tau lies within +-5 % of each FBCT tau edge (a mapping of the tau bins onto MISR
    brightness that uses no time information). At fixed MISR scene MISR 672 is constant by construction, so the
    MODIS tau-binning route is removed: C_R^MISR = CERES radiance, M1^MISR = MODIS 0.645 drift relative to MISR.
(b) N = ln(BRF866 / BRF672) low - DCC at fixed MODIS tau and at fixed MISR scene; expected value under physical
    near-IR absorption = (d ln R866 / d r_e) / (d ln A / d r_e) x M2, the ratio from RRTMG (outputs/g1j/rt_866.json,
    written by `.tools/rtenv/bin/python scripts/low_cloud_dimming/g1j_misr_scene.py rt`).
Same footprints, filters (plus >= 25 valid 866 nm pixels for N), geometry x latitude FE, by-year bootstrap (seed
20261029, 1000 shared draws), periods 2003-2019 (primary) and 2003-2022 as G1b.
Usage: .tools/rtenv/bin/python scripts/low_cloud_dimming/g1j_misr_scene.py rt ; .venv/bin/python scripts/low_cloud_dimming/g1j_misr_scene.py
Output: outputs/g1j/misr_scene.json (+ run_log), outputs/g1j/rt_866.json
"""
import json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_d) for _d in sorted((ROOT / "scripts").iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
OUTD = ROOT / "outputs" / "g1j"


def rt():
    """RRTMG d ln R / d r_e for the band holding 866 nm (8050-12850 cm-1, 0.78-1.24 um: it also includes the stronger
    0.94-1.24 um absorption, so the 866 nm sensitivity is overstated: an upper bound) and broadband, at the G1g low-cell medians (Aqua set-up
    of g1g_shape_test.rt: liquid cloud 900-800 hPa, r_e 14 um, analytic ozone)."""
    import climlab
    from climlab.radiation import RRTMG_SW
    from p1h_spectral_closure import BANDS, S0
    state = climlab.column_state(num_lev=50, water_depth=1.)
    lev = state.Tatm.domain.axes["lev"].points
    ab = {"CO2": 410e-6, "CH4": 1.9e-6, "N2O": 3.3e-7, "O2": 0.21, "CFC11": 0., "CFC12": 0., "CFC22": 0., "CCL4": 0.,
          "O3": 8e-6 * np.exp(-((np.log(lev) - np.log(10.)) / 1.2) ** 2) + 3e-8}
    dp = np.diff(state.Tatm.domain.axes["lev"].bounds) * 100.0
    q0 = climlab.radiation.ManabeWaterVapor(state=state).q
    pw0 = float(np.sum(q0 * np.abs(dp)) / 9.81 / 10.0)
    NIR = BANDS.index((8050, 12850)); VIS = BANDS.index((12850, 16000))   # RRTMG has no 866 nm-only band: 0.78-1.24 um (upper bound on 866 nm absorption)

    def up(tau, mu0, pw, re, band=None):
        q = q0 * pw / pw0
        cld = ((lev > 800) & (lev < 900)).astype(float); clwp = cld * tau * 2 * re / 3 / cld.sum()
        kw = {}
        if band is not None:
            b = np.zeros(14); b[band] = 1.0; kw = dict(isolvar=3, bndsolvar=b)
        rad = RRTMG_SW(state=state, specific_humidity=q, absorber_vmr=ab, cldfrac=cld, clwp=clwp, ciwp=np.zeros_like(lev),
                       r_liq=np.where(cld > 0, re, 10.), r_ice=np.full_like(lev, 30.), coszen=mu0, insolation=S0 * mu0,
                       aldif=.06, aldir=.06, asdif=.06, asdir=.06, icld=1, irng=0, **kw)
        rad.compute_diagnostics()
        return float(rad.SW_flux_up[0])

    med = json.loads((ROOT / "outputs" / "g1g" / "cell_medians.json").read_text())["terra"]
    out = {}
    for name, m in med.items():
        if not name.startswith("low"):
            continue
        d = lambda band: (np.log(up(m["tau"], m["mu0"], m["pw_cm"], 14.5, band)) - np.log(up(m["tau"], m["mu0"], m["pw_cm"], 13.5, band)))
        out[name] = {"n_fp": m["n_fp"], "dlnA_dre": d(None), "dlnR866_dre": d(NIR), "dlnR672_dre": d(VIS)}
        print(name, {k: round(v, 5) for k, v in out[name].items() if k != "n_fp"}, flush=True)
    w = np.array([v["n_fp"] for v in out.values()])
    # N and M2 are both ratios to the 672 nm band, so the consistent expected value uses 672-relative sensitivities:
    # dN = (dlnR866 - dlnR672) dre and M2 = (dlnA - dlnR672) dre (clarification of the pre-registered wording, fixed
    # before any MISR trend is computed); the raw 866/broadband ratio is stored as well
    ratio = float(np.sum(w * np.array([(v["dlnR866_dre"] - v["dlnR672_dre"]) / (v["dlnA_dre"] - v["dlnR672_dre"]) for v in out.values()])) / w.sum())
    raw = float(np.sum(w * np.array([v["dlnR866_dre"] / v["dlnA_dre"] for v in out.values()])) / w.sum())
    OUTD.mkdir(parents=True, exist_ok=True)
    (OUTD / "rt_866.json").write_text(json.dumps({"cells": out, "ratio_866_to_broadband_fp_weighted": ratio,
                                                   "raw_ratio_866_to_broadband": raw}, indent=1))
    print("ratio 866/broadband", ratio, flush=True)


def main():
    import pandas as pd
    import g1b_misr_test as g1b
    from p1e_ssf_test import TAU_EDGES, SEED, NB
    from darkening.febootstrap import FEStats
    from darkening import runlog
    df, counts = g1b.load_joined()
    df = df[df.cls != 3].copy()                                          # low and DCC only
    # BRF bin edges: median BRF672 at each FBCT tau edge (+-5 %), using all matched cloudy footprints, no time information
    edges = [0.0]
    for t in TAU_EDGES[1:-1]:
        sel = df[(df.tau > 0.95 * t) & (df.tau < 1.05 * t)]
        edges.append(float(sel.brf672.median()))
    edges.append(np.inf)
    if not np.all(np.diff(edges) > 0):
        raise RuntimeError(f"BRF edges not increasing: {edges}")

    def prep(d, scene):
        d = d.copy()
        d["dt"] = pd.to_datetime(d["time"] - 2440587.5, unit="D")
        d["year"] = d.dt.dt.year + (d.dt.dt.day_of_year - 0.5) / 365.25; d["day"] = d.dt.dt.floor("D")
        d["ln_A"] = np.log(d.sw_flux / d.insol); d["ln_ceres_sw"] = np.log(d.sw_rad); d["ln_modis_0645"] = np.log(d.img_0645)
        d["ln_misr672"] = np.log(d.brf672)
        mu = np.log(np.cos(np.deg2rad(d.sza)))                           # CORRECTION 2026-10-31: radiance / mu0 = reflectance units
        d["ln_ceres_refl"] = d.ln_ceres_sw - mu; d["ln_modis_refl"] = d.ln_modis_0645 - mu
        d["ln_misr866"] = np.log(d.brf866.where((d.brf866 > 0) & (d.n866 >= 25)))
        if scene == "modis":
            sbin = np.digitize(d.tau, TAU_EDGES); d["cov"] = np.log(d.tau)
        else:
            sbin = np.digitize(d.brf672, edges); d["cov"] = d.ln_misr672
        d["bin"] = (d.cls.astype(np.int64) * 10**9 + (d.sza // 10).astype(np.int64) * 10**7 + (d.vza // 10).astype(np.int64) * 10**5
                    + (d.raa // 30).astype(np.int64) * 10**3 + sbin * 10**2 + ((d.lat + 90) // 15).astype(np.int64))
        d["N"] = d.ln_misr866 - d.ln_misr672
        names = ["ln_A", "ln_ceres_sw", "ln_modis_0645", "ln_misr672", "ln_ceres_refl", "ln_modis_refl", "N", "cov"]
        g = d.groupby(["bin", "day", "cls"]).agg(**{n: (n, "mean") for n in names}, **{f"n_{n}": (n, "count") for n in names},
                                                 year=("year", "mean"), n=("ln_A", "size")).reset_index()
        g["yr"] = g.year.astype(int)
        return g

    rtf = OUTD / "rt_866.json"
    ratio = json.loads(rtf.read_text())["ratio_866_to_broadband_fp_weighted"] if rtf.exists() else None
    g1b_res = json.loads((ROOT / "outputs" / "g1b" / "misr_test.json").read_text())
    res = {"counts": counts, "brf_edges": edges, "ratio_866_to_broadband": ratio, "periods": {}}
    for p, (y0, y1) in g1b.PERIODS.items():
        t0 = (pd.Timestamp(f"{y0}-01-01") - pd.Timestamp("1970-01-01")).days + 2440587.5
        t1 = (pd.Timestamp(f"{y1 + 1}-01-01") - pd.Timestamp("1970-01-01")).days + 2440587.5
        d = df[(df.time >= t0) & (df.time < t1)]
        years = np.arange(y0, y1 + 1)
        G = {(sc, c): prep(d[d.cls == c], sc) for sc in ("modis", "misr") for c in (1, 2)}
        M = FEStats(G[("modis", 2)], "ln_A", "cov", years=years).multiplicities(np.random.default_rng(SEED), NB)
        def sl(g, v):
            st = FEStats(g, v, "cov", years=years)
            return 1000 * st.slope(), 1000 * np.array([st.slope(m) for m in M])
        out = {}
        for sc in ("modis", "misr"):
            for v in ("ln_ceres_sw", "ln_modis_0645", "ln_misr672", "N", "ln_A", "ln_ceres_refl", "ln_modis_refl"):
                (a, ab), (b, bb) = sl(G[(sc, 1)], v), sl(G[(sc, 2)], v)
                out[f"{sc}_{v}"] = (a - b, ab - bb)
        summ = lambda x: {"pct_per_decade": float(x[0]), "ci95": [float(np.percentile(x[1], 2.5)), float(np.percentile(x[1], 97.5))]}
        r = {k: summ(v) for k, v in out.items()}
        # (a) decision
        C_R, C_Rm = out["modis_ln_ceres_sw"], out["misr_ln_ceres_sw"]
        M1m = (out["misr_ln_modis_0645"][0] - out["misr_ln_misr672"][0], out["misr_ln_modis_0645"][1] - out["misr_ln_misr672"][1])
        M2 = (out["modis_ln_ceres_sw"][0] - out["modis_ln_misr672"][0], out["modis_ln_ceres_sw"][1] - out["modis_ln_misr672"][1])
        dif = (C_Rm[0] - M2[0], C_Rm[1] - M2[1]); dif2 = (C_Rm[0] - C_R[0], C_Rm[1] - C_R[1])
        r["M1_at_misr_scene"] = summ(M1m); r["M2_at_modis_tau"] = summ(M2)
        r["C_R_misr_minus_M2"] = summ(dif); r["C_R_misr_minus_C_R"] = summ(dif2)
        r["binning_share"] = summ(((C_R[0] - C_Rm[0]) / C_R[0], (C_R[1] - C_Rm[1]) / C_R[1]))
        inc0 = lambda x: np.percentile(x[1], 2.5) <= 0 <= np.percentile(x[1], 97.5)
        if (not inc0(M1m)) and M1m[0] > 0 and inc0(dif):
            da = "MODIS binning carries the C_M part"
        elif inc0(M1m) and inc0(dif2):
            da = "not MODIS binning"
        else:
            da = "partial"
        # (b) decision at fixed MODIS tau (primary) and at fixed MISR scene
        db = {}
        for sc in ("modis", "misr"):
            Nc = out[f"{sc}_N"]
            if ratio is None:
                db[sc] = "expected value unavailable (run the rt stage)"; continue
            exp = (ratio * M2[0], ratio * M2[1])
            lo, hi = np.percentile(Nc[1], [2.5, 97.5])
            excl_exp = not (lo <= exp[0] <= hi)
            r[f"N_expected_physical_{sc}"] = summ(exp)
            if lo <= 0 <= hi and excl_exp:
                db[sc] = "M2 is a CERES error"
            elif hi < 0 and not excl_exp:
                db[sc] = "M2 is physical near-IR"
            else:
                db[sc] = "inconclusive"
        # unit-consistent (reflectance) versions of (a) and of the (b) expected value (correction 2026-10-31)
        C_Rr, C_Rmr = out["modis_ln_ceres_refl"], out["misr_ln_ceres_refl"]
        M1mr = (out["misr_ln_modis_refl"][0] - out["misr_ln_misr672"][0], out["misr_ln_modis_refl"][1] - out["misr_ln_misr672"][1])
        M2r = (out["modis_ln_ceres_refl"][0] - out["modis_ln_misr672"][0], out["modis_ln_ceres_refl"][1] - out["modis_ln_misr672"][1])
        difr = (C_Rmr[0] - M2r[0], C_Rmr[1] - M2r[1]); dif2r = (C_Rmr[0] - C_Rr[0], C_Rmr[1] - C_Rr[1])
        r["units_corrected"] = {"C_Rr_modis_tau": summ(C_Rr), "C_Rr_misr_scene": summ(C_Rmr), "M1r_at_misr_scene": summ(M1mr),
                                "M2r_at_modis_tau": summ(M2r), "binning_share_r": summ(((C_Rr[0] - C_Rmr[0]) / C_Rr[0], (C_Rr[1] - C_Rmr[1]) / C_Rr[1]))}
        if (not inc0(M1mr)) and M1mr[0] > 0 and inc0(difr):
            dar = "MODIS binning carries the C_M part"
        elif inc0(M1mr) and inc0(dif2r):
            dar = "not MODIS binning"
        else:
            dar = "partial"
        dbr = "expected value unavailable"
        if ratio is not None:
            expr = (ratio * M2r[0], ratio * M2r[1]); Nc = out["modis_N"]; lo, hi = np.percentile(Nc[1], [2.5, 97.5])
            r["units_corrected"]["N_expected_physical_modis"] = summ(expr)
            excl_exp = not (lo <= expr[0] <= hi)
            dbr = "M2 is a CERES error" if (lo <= 0 <= hi and excl_exp) else ("M2 is physical near-IR" if (hi < 0 and not excl_exp) else "inconclusive")
        r["decision"] = {"a": da, "b": db, "a_units_corrected": dar, "b_units_corrected_modis": dbr}
        res["periods"][p] = r
        print(p, json.dumps({k: r[k] for k in ("M1_at_misr_scene", "M2_at_modis_tau", "C_R_misr_minus_M2", "binning_share",
                                                 "modis_N", "misr_N", "decision")}, default=float), flush=True)
        print(p, "C_R modis/misr", r["modis_ln_ceres_sw"], r["misr_ln_ceres_sw"], "| MISR672 at misr scene (~0):", r["misr_ln_misr672"], flush=True)
    OUTD.mkdir(parents=True, exist_ok=True)
    (OUTD / "misr_scene.json").write_text(json.dumps(res, indent=1, default=float))
    runlog.write(OUTD / "run_log", {"misr": "data/extract/misr_tc", "ssf": "data/extract/ssf_terra", "rt": "outputs/g1j/rt_866.json"},
                 {"seed": SEED, "n_boot": NB})


if __name__ == "__main__":
    rt() if sys.argv[1:2] == ["rt"] else main()
