"""P1-F: spectral-shape test of the CERES SW calibration (pre-registered in docs/analysis_plan.md, 2026-10-29 17:55 UTC).

Clear ocean (bluest scene) vs low liquid overcast vs DCC (the calibration anchor), same satellite, same years.
Q469 = ln(CERES SW radiance / MODIS 0.469 um radiance), Q645 likewise with 0.645 um.
Fixed effects: clear ocean -> SZA 10 x VZA 10 x RAA 30 x 15-deg latitude; low and DCC -> as in p1e (plus tau bin),
with ln tau held fixed. Slopes per decade from bin-day means weighted by footprint counts; 95 % CIs from the same
by-year block bootstrap draws for every class (seed 20261029, 1000 draws), so contrasts between classes are valid.
Decision (pre-registered):
  calibration residual  - clear - DCC (Q469) < 0 with CI excluding 0 AND |clear| > |low|, on Terra and Aqua
  physical dimming      - clear Q469 consistent with 0 on both satellites while low - DCC stays negative
  inconclusive          - otherwise
Usage: python scripts/low_cloud_dimming/p1f_clear_ocean.py aqua [terra] [--end YEAR] [--season]   Output: outputs/p1f/<sat>.json
--end YEAR: footprints up to the end of YEAR only (Terra orbit-drift sensitivity); output outputs/p1f/<sat>_to<YEAR>.json
"""
import json, sys
import numpy as np
import pandas as pd

sys.path[:0] = [str(_d) for _d in sorted(__import__("pathlib").Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
from p1e_ssf_test import load, SEED, NB
from p1e_diag_components import prepare as prepare_cloud, COLS as CLOUD_COLS
from darkening.config import OUT
from darkening.febootstrap import FEStats
from darkening import runlog

CLEAR_COLS = ["time", "sw_rad", "sw_flux", "insol", "img_0469", "img_0645", "img_0858", "sza", "vza", "raa", "lat", "cls"]


def prepare_clear(df, season=False):
    ok = (df.sw_rad > 0) & (df.img_0469 > 0) & (df.img_0645 > 0) & (df.sw_flux > 0) & (df.insol > 0)
    df = df[ok].copy()
    for k, v in {"ln_ceres_sw": "sw_rad", "ln_modis_0469": "img_0469", "ln_modis_0645": "img_0645"}.items():
        df[k] = np.log(df[v])
    df["ln_A"] = np.log(df.sw_flux / df.insol)
    df["bin"] = ((df.sza // 10).astype(np.int64) * 10**6 + (df.vza // 10).astype(np.int64) * 10**4
                 + (df.raa // 30).astype(np.int64) * 10**2 + ((df.lat + 90) // 15).astype(np.int64))
    if season:                                          # bin x calendar month (sensitivity added after review)
        df["bin"] = df["bin"] * 100 + df.dt.dt.month
    names = ["ln_ceres_sw", "ln_modis_0469", "ln_modis_0645", "ln_A"]
    g = df.groupby(["bin", "day"]).agg(**{n: (n, "mean") for n in names}, year=("year", "mean"), n=("ln_A", "size")).reset_index()
    g["yr"] = g.year.astype(int)
    return g


def main():
    args = sys.argv[1:]
    end = int(args.pop(args.index("--end") + 1)) if "--end" in args else None
    season = "--season" in args
    args = [a for a in args if a not in ("--end", "--season")]
    for sat in args or ["aqua"]:
        clr, nclr = load(f"ssf_{sat}_clr", CLEAR_COLS)
        cld, ncld = load(f"ssf_{sat}", CLOUD_COLS)
        if end:
            clr, cld = clr[clr.year < end + 1], cld[cld.year < end + 1]
        gclr = prepare_clear(clr, season); del clr
        gcld, _ = prepare_cloud(cld, season); del cld
        years = np.array(sorted(set(gclr.yr) | set(gcld.yr)))
        M = FEStats(gclr, "ln_ceres_sw", years=years).multiplicities(np.random.default_rng(SEED), NB)
        est, boots = {}, {}
        specs = [("clear", gclr, None)] + [(cn, gcld[gcld.cls == c], "ln_tau") for c, cn in [(1, "low"), (2, "dcc")]]
        for cn, g, cov in specs:
            for v in ("ln_ceres_sw", "ln_modis_0469", "ln_modis_0645", "ln_A"):
                st = FEStats(g, v, cov, years=years)
                est[f"{cn}_{v}"] = st.slope(); boots[f"{cn}_{v}"] = np.array([st.slope(m) for m in M])
            for w in ("0469", "0645"):
                est[f"{cn}_Q{w}"] = est[f"{cn}_ln_ceres_sw"] - est[f"{cn}_ln_modis_{w}"]
                boots[f"{cn}_Q{w}"] = boots[f"{cn}_ln_ceres_sw"] - boots[f"{cn}_ln_modis_{w}"]
        for a, b in [("clear", "dcc"), ("clear", "low"), ("low", "dcc")]:
            for w in ("Q0469", "Q0645", "ln_A"):
                est[f"{a}-{b}_{w}"] = est[f"{a}_{w}"] - est[f"{b}_{w}"]; boots[f"{a}-{b}_{w}"] = boots[f"{a}_{w}"] - boots[f"{b}_{w}"]
        res = {"n_clear_files": nclr, "n_cloud_files": ncld, "n_clear_bin_days": int(len(gclr))}
        for k, v in est.items():
            res[k] = {"pct_per_decade": 1000 * v, "ci95": [1000 * float(np.percentile(boots[k], 2.5)), 1000 * float(np.percentile(boots[k], 97.5))]}
            print(f"{sat} {k:22s} {1000 * v:+.3f} %/dec  [{res[k]['ci95'][0]:+.3f}, {res[k]['ci95'][1]:+.3f}]", flush=True)
        cd, cl = res["clear-dcc_Q0469"], res["clear_Q0469"]
        res["calibration_residual_signature"] = bool(cd["ci95"][1] < 0 and abs(cl["pct_per_decade"]) > abs(res["low_Q0469"]["pct_per_decade"]))
        res["clear_consistent_with_zero"] = bool(cl["ci95"][0] <= 0 <= cl["ci95"][1])
        print(sat, "calibration-residual signature:", res["calibration_residual_signature"],
              "| clear Q469 consistent with 0:", res["clear_consistent_with_zero"])
        out = OUT / "p1f"; out.mkdir(parents=True, exist_ok=True)
        res["end_year"] = end; res["bin_x_month"] = season
        tag = (f"_to{end}" if end else "") + ("_season" if season else "")
        (out / f"{sat}{tag}.json").write_text(json.dumps(res, indent=1))
        # bootstrap draws of the scene contrasts (shared year draws), for the P1-H spectral closure
        np.savez(out / f"{sat}{tag}_draws.npz", **{k: 1000 * v for k, v in boots.items() if "-" in k})
        runlog.write(out / f"{sat}_log", {"clear": f"data/extract/ssf_{sat}_clr", "cloud": f"data/extract/ssf_{sat}"},
                     {"seed": SEED, "n_boot": NB})


if __name__ == "__main__":
    main()
