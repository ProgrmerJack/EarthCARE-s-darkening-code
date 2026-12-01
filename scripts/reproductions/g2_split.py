"""G2 (pre-registered in docs/analysis_plan.md, 2026-10-30 18:16 UTC, commit d57e7d7): conditional forcing/feedback split
of the 2003-2022 absorbed-SW trend, and the change in a trend-energy-budget sensitivity per branch of the G1b outcome.

Part A: P1-C terms; the instrument artefact per branch (G1d: C full = mean of the Aqua and Terra c predictions,
C fitted-scenes lower case, M / P = 0); observational aerosol terms (Stage 0b T_A, T_B), the P1-B CCF reconstruction,
and the IGCC 2025 aerosol ERF trend (ari + aci) as the assessed reference. Part B: lambda = (dF/dt - dN/dt) / (dT/dt),
2003-2022 annual means (and 2001-2024), N from CERES, CERES minus the branch artefact, IAPv4.2 0-2000 m heating rate,
IGCC energy-inventory tendency; Monte Carlo (seed 20261029, 10,000 draws); result = ECS_branch / ECS_CERES.
Usage: .venv/bin/python scripts/reproductions/g2_split.py      Output: outputs/g2/split.json (+ run_log)
"""
import io, json, zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from darkening.config import ROOT, RAW, OUT
from darkening.stats import area_mean, linear_trend
from darkening import runlog

OUTD = OUT / "g2"
SEED, ND = 20261029, 10000
A_EARTH, YR = 5.10e14, 3.15576e7
IGCC = "ClimateIndicator-data-0f2765d/data/CDS/csv/"


def igcc_csv(name):
    with zipfile.ZipFile(RAW / "igcc2025" / "data-IGCC-2025a.zip") as z:
        return pd.read_csv(io.BytesIO(z.read(IGCC + name)))


def trend(years, y, floor_r1=False):
    """OLS trend per decade with the AR(1)-adjusted SE of darkening.stats.linear_trend (Santer et al. 2000), for annual
    data (linear_trend itself requires >= 24 points, i.e. monthly series)."""
    from scipy import stats
    y = np.asarray(y, float); t = np.asarray(years, float)
    if len(y) < 10 or not np.isfinite(y).all():
        raise ValueError("need >= 10 finite annual values")
    X = np.column_stack([np.ones_like(t), t - t.mean()]); beta = np.linalg.lstsq(X, y, rcond=None)[0]; res = y - X @ beta
    r1 = np.corrcoef(res[:-1], res[1:])[0, 1]
    if floor_r1:
        r1 = max(r1, 0.0)                                    # G47 review (2026-11-24): a negative lag-1 must not narrow the interval
    n = len(y); n_eff = n * (1 - r1) / (1 + r1)
    if n_eff <= 3:
        n_eff = 3.0                                          # floor: very red residuals; reported via n_eff
    se = np.sqrt((res @ res) / (n_eff - 2) / ((t - t.mean()) ** 2).sum())
    return {"slope": 10 * beta[1], "se": 10 * se, "ci95": 10 * se * stats.t.ppf(0.975, n_eff - 2), "n": n, "r1": float(r1), "n_eff": float(n_eff)}


def series(y0, y1):
    yrs = np.arange(y0, y1 + 1)
    erf = igcc_csv("effective-radiative-forcing_global_igcc-assessment_synthesis_annual-mean-timeseries_IGCC-2025a.csv")
    F = {p: erf[erf.percentile == p].set_index("time").loc[yrs, "total"].values for p in ("p05", "p50", "p95")}
    aer = {p: erf[erf.percentile == p].set_index("time").loc[yrs, ["aerosol_radiation_interactions", "aerosol_cloud_interactions"]].sum(1).values
           for p in ("p05", "p50", "p95")}
    had = pd.read_csv(RAW / "hadcrut5" / "HadCRUT.5.1.0.0.analysis.summary_series.global.annual.csv").set_index("Time")
    T = had.loc[yrs, "Anomaly (deg C)"].values
    eb = xr.open_dataset(RAW / "ceres_ebaf_ed4.2.1" / "CERES_EBAF_Edition4.2.1_200003-202605.nc")
    net = area_mean(eb.toa_net_all_mon).to_series(); net.index = pd.DatetimeIndex(net.index)
    cnt = net.groupby(net.index.year).count()
    if (cnt.loc[yrs] != 12).any():
        raise ValueError(f"incomplete EBAF years: {cnt.loc[yrs][cnt.loc[yrs] != 12].to_dict()}")
    N_ceres = net.groupby(net.index.year).mean().loc[yrs].values
    iap = xr.open_dataset(ROOT / "data" / "extract" / "iap_ohc" / "iap_ohc_global_monthly.nc").OHC2000.to_series()
    ann = iap.groupby(iap.index.year).mean()
    H_iap = np.array([(ann[y + 1] - ann[y - 1]) / 2 * 1e21 / YR / A_EARTH for y in yrs])      # central difference, W m-2
    eei = igcc_csv("earth-energy-imbalance_global_igcc-assessment_synthesis_annual-mean-timeseries_IGCC-2025a.csv").set_index("time")["total"]
    H_igcc = np.array([(eei.get(y + 1, np.nan) - eei.get(y - 1, np.nan)) / 2 * 1e21 / YR / A_EARTH for y in yrs])   # total is NaN after 2020
    return yrs, F, aer, T, {"ceres": N_ceres, "iap_0_2000m": H_iap, "igcc_inventory": H_igcc}


def part_b(y0, y1, artefacts, rng, floor_r1=False):
    yrs, F, aer, T, N = series(y0, y1)
    trend_ = lambda a, b: trend(a, b, floor_r1)
    tF = trend(yrs, F["p50"]); tF5, tF95 = trend(yrs, F["p05"])["slope"], trend(yrs, F["p95"])["slope"]
    sF = abs(tF95 - tF5) / (2 * 1.645)
    tT = trend_(yrs, T)
    unavailable = {k: f"{int((~np.isfinite(v)).sum())} of {len(v)} years missing" for k, v in N.items() if not np.isfinite(v).all()}
    N = {k: v for k, v in N.items() if k not in unavailable}
    tN = {k: trend_(yrs, v) for k, v in N.items()}
    Fd = tF["slope"] + sF * rng.standard_normal(ND)
    Td = tT["slope"] + tT["se"] * rng.standard_normal(ND)
    Nd = {k: v["slope"] + v["se"] * rng.standard_normal(ND) for k, v in tN.items()}
    lam = {k: (Fd - v) / Td for k, v in Nd.items()}
    for b, (a, sa) in artefacts.items():
        lam[f"ceres_minus_artefact_{b}"] = (Fd - (Nd["ceres"] - (a + sa * rng.standard_normal(ND)))) / Td
    q = lambda x: {"median": float(np.median(x)), "p05": float(np.percentile(x, 5)), "p95": float(np.percentile(x, 95)),
                   **({"p025": float(np.percentile(x, 2.5)), "p975": float(np.percentile(x, 97.5))} if floor_r1 else {})}
    out = {"years": [int(y0), int(y1)], "unavailable_N": unavailable, "dF_dt": {**tF, "se_from_percentiles": sF}, "dT_dt": tT, "dN_dt": tN,
           "ill_conditioned_T": bool(tT["slope"] - tT["ci95"] < 0.5 * tT["slope"]),
           "lambda": {k: q(v) for k, v in lam.items()},
           "ECS_ratio_vs_ceres": {k: q(lam["ceres"] / v) for k, v in lam.items() if k != "ceres"},
           "aerosol_ERF_trend_p05_p50_p95": [trend(yrs, aer[p])["slope"] for p in ("p05", "p50", "p95")]}
    return out


def main():
    OUTD.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    bud = json.loads((OUT / "p1c" / "sw_budget.json").read_text())
    g1d = json.loads((OUT / "g1d" / "stakes.json").read_text())
    swap = json.loads((OUT / "stage0" / "swap_merra2.json").read_text())["pooled_k"]
    ccf = {m: json.loads((OUT / "p1b" / f"ccf_components_{m}.json").read_text())["main_lnSAOD"] for m in ("era5", "merra2")}
    terms = ["clear_sky", "amount_low", "amount_mid", "amount_high", "brightness_low", "brightness_mid", "brightness_high", "total"]
    art_full = {k: float(np.mean([g1d[s]["predicted"][k] for s in ("aqua", "terra")])) for k in
                ("clear_sky", "brightness_low", "brightness_mid", "brightness_high", "total")}
    art_rng = {k: [min(g1d[s]["predicted"][k] for s in ("aqua", "terra")), max(g1d[s]["predicted"][k] for s in ("aqua", "terra"))] for k in art_full}
    fit = float(np.mean([g1d[s]["predicted_fitted_scenes_only"]["sum"] for s in ("aqua", "terra")]))
    # artefact uncertainty (1 sigma) for Part B, from the G1d 95 % CI of the total (mean of the two satellites' half-widths)
    hw = np.mean([(g1d[s]["predicted_ci95"]["total"][1] - g1d[s]["predicted_ci95"]["total"][0]) / 2 for s in ("aqua", "terra")]) / 1.96
    artefacts = {"C_full": (art_full["total"], hw), "C_fitted_scenes": (fit, hw * fit / art_full["total"]), "M": (0.0, 0.0), "P": (0.0, 0.0)}
    g1b_path = OUT / "g1b" / "misr_test.json"
    if g1b_path.exists():                          # pre-registered Mixed rule: the CERES share |M2/C_A| weights the CERES artefact
        g = json.loads(g1b_path.read_text())["periods"]
        lmd = g["2003-2019"]["low_minus_dcc"]
        w_ceres = abs(lmd["M2"]["pct_per_decade"] / lmd["C_A"]["pct_per_decade"])
        artefacts["Mixed"] = (w_ceres * art_full["total"], w_ceres * hw)            # pre-registered (mixed-unit) weight
        # unit-consistent rerun (correction 2026-10-31): primary period branch M (no CERES flux artefact); the 2003-2022
        # sensitivity is Mixed with CERES weight |M2r/C_A|
        w_r = g["2003-2022"]["decision_units_corrected"]["weights"]["M2r_over_C_A"]
        artefacts["Mixed_units_corrected_2003_2022"] = (w_r * art_full["total"], w_r * hw)
    part_a = {"observed_P1C": {k: {"slope": bud[k]["slope"], "ci95": bud[k]["ci95"]} for k in terms},
              "artefact_by_branch": {"C_full": {"terms": art_full, "range_aqua_terra": art_rng},
                                     "C_fitted_scenes": {"total": fit, "note": "ocean low-cloud brightness + clear ocean only"},
                                     "M": {"total": 0.0, "note": "CERES fluxes valid; brightness/amount partition not trusted"},
                                     "P": {"total": 0.0}},
              "mixed_branch_ceres_weight": artefacts.get("Mixed", (None, None))[0] / art_full["total"] if "Mixed" in artefacts else None,
              "physical_remainder_total": {b: bud["total"]["slope"] - a for b, (a, _) in artefacts.items()},
              "aerosol_low_cloud_terms_stage0b": {"T_A_ccf_camp": swap["T_A"], "T_B_nd_camp": swap["T_B"],
                                                  "domain": "low-cloud SW CRE, oceans 60S-60N, global-scaled"},
              "ccf_reconstruction_low_cloud_total": {m: {"observed": c["total"]["observed_trend"], "reconstructed": c["total"]["reconstructed_trend"],
                                                         "SST_contribution": c["total"]["contributions"]["SST"]} for m, c in ccf.items()}}
    res = {"part_A": part_a, "part_B": {f"{a}-{b}": part_b(a, b, artefacts, rng) for a, b in ((2003, 2022), (2001, 2024))}}
    # POST-HOC (G47 review correction, 2026-11-24): negative residual lag-1 floored at 0; own random stream so the registered
    # part_B is unchanged; 90 % (p05-p95) and 95 % (p025-p975) intervals.
    rng47 = np.random.default_rng(SEED + 47)
    res["part_B_g47_floored"] = {f"{a}-{b}": part_b(a, b, artefacts, rng47, floor_r1=True) for a, b in ((2003, 2022), (2001, 2024))}
    print(json.dumps(res["part_A"]["physical_remainder_total"]), flush=True)
    for k, v in res["part_B"].items():
        print(k, "dT/dt", round(v["dT_dt"]["slope"], 3), "dF/dt", round(v["dF_dt"]["slope"], 3), {n: round(x["slope"], 3) for n, x in v["dN_dt"].items()}, flush=True)
        print(k, "lambda", {n: round(x["median"], 2) for n, x in v["lambda"].items()}, flush=True)
        print(k, "ECS ratio", {n: [round(x["median"], 2), round(x["p05"], 2), round(x["p95"], 2)] for n, x in v["ECS_ratio_vs_ceres"].items()}, flush=True)
    (OUTD / "split.json").write_text(json.dumps(res, indent=1, default=float))
    runlog.write(OUTD / "run_log", {"p1c": "outputs/p1c/sw_budget.json", "g1d": "outputs/g1d/stakes.json", "stage0b": "outputs/stage0/swap_merra2.json",
                                     "p1b": "outputs/p1b", "igcc": "data/raw/igcc2025", "hadcrut": "data/raw/hadcrut5", "ebaf": "data/raw/ceres_ebaf_ed4.2.1",
                                     "iap": "data/extract/iap_ohc"}, {"seed": SEED, "n_draws": ND})


if __name__ == "__main__":
    main()
