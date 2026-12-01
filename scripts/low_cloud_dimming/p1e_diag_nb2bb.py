"""P1-E post-hoc diagnostic (labelled post-hoc, 2026-10-29): how much of the CERES broadband trend at fixed tau is
seen by the MODIS bands?

Within geometry x tau x latitude bins (bin-day means, weights = footprint counts), fit ln(CERES SW radiance) on the
six MODIS band log-radiances (0.47, 0.555, 0.645, 0.858, 1.24, 2.13 um), ln tau and decimal year jointly. The year
coefficient is the part of the CERES broadband trend NOT explained by any MODIS band (or by tau): the "unseen" trend.
"Seen" = full fixed-tau CERES trend minus unseen. This is the empirical analogue of the narrowband-to-broadband
step FBCT relies on. Same year-block bootstrap draws as scripts/low_cloud_dimming/p1e_ssf_test.py (seed 20261029, 1000 draws).
Usage: python scripts/low_cloud_dimming/p1e_diag_nb2bb.py ssf_aqua [ssf_terra]   Output: outputs/p1e/<sat>_nb2bb.json
"""
import json, sys
import numpy as np

sys.path[:0] = [str(_d) for _d in sorted(__import__("pathlib").Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
from p1e_ssf_test import load, SEED, NB
from p1e_diag_components import prepare, COMP, COLS
from darkening.config import OUT
from darkening.febootstrap import FEStats, FEMulti
from darkening import runlog

BANDS = [k for k in COMP if k.startswith("ln_modis")]


def main():
    for sat in sys.argv[1:] or ["ssf_aqua"]:
        df, nfiles = load(sat, COLS)
        g, names = prepare(df); del df
        years = np.array(sorted(g.yr.unique()))
        M = FEStats(g, names[0], years=years).multiplicities(np.random.default_rng(SEED), NB)
        res = {"post_hoc": True, "n_files": nfiles}
        for c, cn in [(1, "low"), (2, "dcc")]:
            bands = [b for b in BANDS if b in g and not (cn == "dcc" and b == "ln_modis_0858")]   # 0.858 unusable on DCC
            for y in ("ln_ceres_sw", "ln_A"):
                fm = FEMulti(g[g.cls == c], [y] + bands + ["ln_tau", "year"], years)
                full = lambda m: fm.solve(y, ["ln_tau", "year"], m)[1]
                unseen = lambda m: fm.solve(y, bands + ["ln_tau", "year"], m)[-1]
                est = {"total_fixtau": full(None), "unseen_by_modis": unseen(None)}
                bt = {"total_fixtau": [full(m) for m in M], "unseen_by_modis": [unseen(m) for m in M]}
                est["seen_by_modis"] = est["total_fixtau"] - est["unseen_by_modis"]
                bt["seen_by_modis"] = list(np.array(bt["total_fixtau"]) - np.array(bt["unseen_by_modis"]))
                coef = fm.solve(y, bands + ["ln_tau", "year"])
                res[f"{cn}_{y}"] = {k: {"pct_per_decade": 1000 * v, "ci95": [1000 * float(np.percentile(bt[k], 2.5)),
                                                                              1000 * float(np.percentile(bt[k], 97.5))]}
                                    for k, v in est.items()}
                res[f"{cn}_{y}"]["band_coefficients"] = dict(zip(bands + ["ln_tau"], map(float, coef[:-1])))
                for k, v in res[f"{cn}_{y}"].items():
                    if k != "band_coefficients":
                        print(f"{sat} {cn} {y:12s} {k:16s} {v['pct_per_decade']:+.3f} %/dec  [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]", flush=True)
        (OUT / "p1e" / f"{sat}_nb2bb.json").write_text(json.dumps(res, indent=1))
        runlog.write(OUT / "p1e" / f"{sat}_nb2bb_log", {"ssf": f"data/extract/{sat}"}, {"seed": SEED, "n_boot": NB})


if __name__ == "__main__":
    main()
