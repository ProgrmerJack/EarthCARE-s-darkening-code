"""P1-E post-hoc (labelled post-hoc, 2026-10-29, after the NOAA-20 result): the same fixed-tau trends for Aqua, Terra and
NOAA-20 over their common months (May 2018 - Dec 2022), so the instruments are compared on the same period.

Metrics as scripts/low_cloud_dimming/p1e_diag_components.py (bin fixed effects incl. tau bin, ln tau held fixed, bin-day means
weighted by footprint counts); 95 % CIs from a by-year block bootstrap with the same draws for every satellite and
class (seed 20261029, 1000 draws). Only 5 calendar years: CIs are wide by construction.
Usage: python scripts/low_cloud_dimming/p1e_overlap.py   Output: outputs/p1e/overlap_2018-2022.json
"""
import json, sys
import numpy as np

sys.path[:0] = [str(_d) for _d in sorted(__import__("pathlib").Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
from p1e_ssf_test import load, SEED, NB
from p1e_diag_components import prepare, COLS
from darkening.config import OUT
from darkening.febootstrap import FEStats
from darkening import runlog

START, END = 2018 + 4 / 12, 2023.0            # 2018-05-01 .. 2022-12-31 in decimal years
SATS = ["ssf_aqua", "ssf_terra", "ssf_n20"]
VARS = ["ln_ceres_sw", "ln_modis_0645", "ln_A"]


def main():
    tables = {}
    for sat in SATS:
        df, _ = load(sat, COLS)
        df = df[(df.year >= START) & (df.year < END)]
        tables[sat], _ = prepare(df); del df
    years = np.array(sorted(set().union(*[set(g.yr) for g in tables.values()])))
    M = FEStats(tables[SATS[0]], "ln_A", years=years).multiplicities(np.random.default_rng(SEED), NB)
    est, boots = {}, {}
    for sat, g in tables.items():
        for c, cn in [(1, "low"), (2, "dcc")]:
            for v in VARS:
                st = FEStats(g[g.cls == c], v, "ln_tau", years=years)
                k = f"{sat}_{cn}_{v}"; est[k] = st.slope(); boots[k] = np.array([st.slope(m) for m in M])
            k = f"{sat}_{cn}_Q645"; est[k] = est[f"{sat}_{cn}_ln_ceres_sw"] - est[f"{sat}_{cn}_ln_modis_0645"]
            boots[k] = boots[f"{sat}_{cn}_ln_ceres_sw"] - boots[f"{sat}_{cn}_ln_modis_0645"]
        for v in VARS + ["Q645"]:
            k = f"{sat}_diff_{v}"; est[k] = est[f"{sat}_low_{v}"] - est[f"{sat}_dcc_{v}"]
            boots[k] = boots[f"{sat}_low_{v}"] - boots[f"{sat}_dcc_{v}"]
    # instrument-pair contrasts with the same year draws: weather common to all satellites cancels
    for a, b in [("ssf_n20", "ssf_aqua"), ("ssf_n20", "ssf_terra"), ("ssf_aqua", "ssf_terra")]:
        for cn in ("low", "dcc", "diff"):
            for v in VARS + ["Q645"]:
                k = f"{a}-{b}_{cn}_{v}"; est[k] = est[f"{a}_{cn}_{v}"] - est[f"{b}_{cn}_{v}"]
                boots[k] = boots[f"{a}_{cn}_{v}"] - boots[f"{b}_{cn}_{v}"]
    res = {"period": "2018-05..2022-12", "post_hoc": True, "years": years.tolist()}
    for k, v in est.items():
        res[k] = {"pct_per_decade": 1000 * v, "ci95": [1000 * float(np.percentile(boots[k], 2.5)), 1000 * float(np.percentile(boots[k], 97.5))]}
        print(f"{k:28s} {1000 * v:+.3f} %/dec  [{res[k]['ci95'][0]:+.3f}, {res[k]['ci95'][1]:+.3f}]", flush=True)
    (OUT / "p1e" / "overlap_2018-2022.json").write_text(json.dumps(res, indent=1))
    runlog.write(OUT / "p1e" / "overlap_log", {s: f"data/extract/{s}" for s in SATS}, {"seed": SEED, "n_boot": NB})


if __name__ == "__main__":
    main()
