"""G1c: is the fixed-tau low - DCC dimming seen by GERB, an independently calibrated broadband radiometer?
(pre-registered in docs/analysis_plan.md, 2026-10-30, commit ec58051, before any GERB trend was computed)

Same-scene pairs: GERB ARG values at the stored CERES SSF footprints (data/extract/gerb_*), joined back to the SSF
extracts by (ds, stamp, fp_idx). Metrics: R = ln(L_CERES / L_GERB) (primary), R_F = ln(F_CERES / F_GERB),
CERES alone ln A = ln(F_CERES / S), GERB alone ln(F_GERB / S_GERB). Fixed effects: CERES SZA 10 x VZA 10 x RAA 30 x GERB
VZA 10 x 15-deg latitude x class (x tau bin for low, with ln tau covariate for clouds) x GERB instrument, so slopes
come from time variation within an instrument segment only. By-year block bootstrap, seed 20261029, 1000 draws, shared.
Usage: python scripts/low_cloud_dimming/g1c_gerb_test.py [--sat aqua|terra]   Output: outputs/g1c/gerb_test[_<sat>].json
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
from darkening import runlog

OUTD = ROOT / "outputs" / "g1c"
INST = {"g2": 2, "g1": 1, "g4": 4}
DS = {0: "aqua", 1: "terra", 2: "aqua_clr", 3: "terra_clr"}
SSF_COLS = ["time", "sw_rad", "sw_flux", "insol", "sza", "vza", "raa", "lat", "tau"]
# filters fixed in the pre-registration
MAX_DT, MAX_DIST, MAX_GVZA = 600.0, 25.0, 70.0
CLD_MIN, CLR_MAX = 0.95, 0.05


def build(sat=None):
    rows = []
    for inst, code in INST.items():
        for f in sorted((ROOT / "data" / "extract" / f"gerb_{inst}").glob(f"gerb_{inst}_*.nc")):
            with xr.open_dataset(f) as g:
                if "fp" not in g.dims:
                    continue
                g = g.to_dataframe()
            g = g[(g.dt_s.abs() <= MAX_DT) & (g.dist_km <= MAX_DIST) & (g.gerb_vza < MAX_GVZA) & np.isfinite(g.rad)
                  & (g.rad > 0) & (g.l2_anomaly == 0)]
            g = g[g.ds.isin([k for k, v in DS.items() if sat is None or v.startswith(sat)])]
            for (ds, stamp), part in g.groupby(["ds", "stamp"]):
                name = DS[int(ds)]
                with xr.open_dataset(ROOT / "data" / "extract" / f"ssf_{name}" / f"ssf_{name}_{int(stamp)}.nc") as s:
                    cols = [c for c in SSF_COLS if c in s]
                    sv = s[cols].isel(fp=part.fp_idx.values.astype(int)).to_dataframe().reset_index(drop=True)
                p = part.reset_index(drop=True)
                rows.append(pd.concat([p[["ds", "cls", "rad", "flux", "insol", "gerb_vza", "cld_cover"]].rename(
                    columns={"insol": "g_insol"}), sv], axis=1).assign(inst=code))
    df = pd.concat(rows, ignore_index=True)
    homog = np.where(df.cls == 3, df.cld_cover <= CLR_MAX, df.cld_cover >= CLD_MIN)
    df = df[homog & (df.sw_rad > 0) & (df.sw_flux > 0) & (df.insol > 0) & (df.flux > 0) & (df.g_insol > 0)].copy()
    dt = pd.to_datetime(df.time - 2440587.5, unit="D")
    df["year"] = dt.dt.year + (dt.dt.day_of_year - 0.5) / 365.25; df["day"] = dt.dt.floor("D")
    df["R"] = np.log(df.sw_rad / df.rad); df["RF"] = np.log(df.sw_flux / df.flux)
    df["ln_A"] = np.log(df.sw_flux / df.insol); df["ln_AG"] = np.log(df.flux / df.g_insol)
    df["ln_tau"] = np.log(df.tau.where(df.tau > 0)) if "tau" in df else np.nan
    tb = np.where(df.cls == 1, np.digitize(df.tau.fillna(0), TAU_EDGES), 0)
    df["bin"] = (df.inst.astype(np.int64) * 10**12 + df.cls.astype(np.int64) * 10**11 + (df.sza // 10).astype(np.int64) * 10**9
                 + (df.vza // 10).astype(np.int64) * 10**7 + (df.raa // 30).astype(np.int64) * 10**5
                 + (df.gerb_vza // 10).astype(np.int64) * 10**3 + tb.astype(np.int64) * 10**2 + ((df.lat + 90) // 15).astype(np.int64))
    return df


def main():
    a = sys.argv[1:]
    sat = a[a.index("--sat") + 1] if "--sat" in a else None
    df = build(sat)
    names = ["R", "RF", "ln_A", "ln_AG", "ln_tau"]
    g = df.groupby(["bin", "day", "cls"]).agg(**{n: (n, "mean") for n in names}, year=("year", "mean"), n=("R", "size"),
                                              inst=("inst", "first")).reset_index()
    g["yr"] = g.year.astype(int)
    years = np.array(sorted(g.yr.unique()))
    M = FEStats(g, "R", years=years).multiplicities(np.random.default_rng(SEED), NB)
    est, boots = {}, {}
    for c, cn in [(1, "low"), (2, "dcc"), (3, "clear")]:
        gc = g[g.cls == c]
        cov = None if c == 3 else "ln_tau"
        for v in ("R", "RF", "ln_A", "ln_AG"):
            st = FEStats(gc, v, cov, years=years); est[f"{cn}_{v}"] = 1000 * st.slope(); boots[f"{cn}_{v}"] = 1000 * np.array([st.slope(m) for m in M])
    for a_, b_ in [("low", "dcc"), ("clear", "dcc")]:
        for v in ("R", "RF", "ln_A", "ln_AG"):
            k = f"{a_}-{b_}_{v}"; est[k] = est[f"{a_}_{v}"] - est[f"{b_}_{v}"]; boots[k] = boots[f"{a_}_{v}"] - boots[f"{b_}_{v}"]
    ci = lambda k: [float(np.percentile(boots[k], 2.5)), float(np.percentile(boots[k], 97.5))]
    res = {"sat": sat or "aqua+terra", "n_pairs": int(len(df)), "n_pairs_by_class": {int(k): int(v) for k, v in df.cls.value_counts().items()},
           "n_pairs_by_inst": {int(k): int(v) for k, v in df.inst.value_counts().items()}, "years": years.tolist()}
    for k in est:
        res[k] = {"pct_per_decade": est[k], "ci95": ci(k)}
    for contrast in ("low-dcc", "clear-dcc"):                         # pre-registered decision
        C, Rk, Gk = f"{contrast}_ln_A", f"{contrast}_R", f"{contrast}_ln_AG"
        dlt = boots[Rk] - boots[C]; share = boots[Rk] / np.where(np.abs(boots[C]) > 1e-9, boots[C], np.nan)
        cC, cR, cG = ci(C), ci(Rk), ci(Gk); dci = [float(np.percentile(dlt, 2.5)), float(np.percentile(dlt, 97.5))]
        half = (cR[1] - cR[0]) / 2
        if cC[0] <= 0 <= cC[1] or half > abs(est[C]):
            dec = "not informative"
        elif cR[1] < 0 and dci[0] <= 0 <= dci[1]:
            dec = "CERES artefact"
        elif cR[0] <= 0 <= cR[1] and not (dci[0] <= 0 <= dci[1]) and np.sign(est[Gk]) == np.sign(est[C]) and (cG[1] < 0 or cG[0] > 0):
            dec = "physical (seen by both)"
        else:
            dec = "partial"
        res[f"decision_{contrast}"] = {"decision": dec, "R_minus_CERES_ci95": dci,
                                       "share_of_CERES_contrast_in_R": float(np.nanmedian(share)),
                                       "share_ci95": [float(np.nanpercentile(share, 2.5)), float(np.nanpercentile(share, 97.5))]}
        print(contrast, res[f"decision_{contrast}"], flush=True)
    for k in est:
        print(f"{k:22s} {est[k]:+.3f} %/dec [{res[k]['ci95'][0]:+.3f}, {res[k]['ci95'][1]:+.3f}]", flush=True)
    OUTD.mkdir(parents=True, exist_ok=True)
    tag = f"_{sat}" if sat else ""
    (OUTD / f"gerb_test{tag}.json").write_text(json.dumps(res, indent=1))
    runlog.write(OUTD / f"gerb_test{tag}_log", {"gerb": "data/extract/gerb_{g2,g1,g4}", "ssf": "data/extract/ssf_*"},
                 {"seed": SEED, "n_boot": NB, "filters": {"max_dt_s": MAX_DT, "max_dist_km": MAX_DIST, "max_gerb_vza": MAX_GVZA,
                                                           "cloud_cover_min": CLD_MIN, "clear_cover_max": CLR_MAX}})


if __name__ == "__main__":
    main()
