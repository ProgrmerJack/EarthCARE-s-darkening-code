"""P1-E post-hoc diagnostic (labelled post-hoc, added 2026-10-29 after the Aqua result): split the Q = ln(CERES/MODIS)
trends into their CERES and MODIS radiance components, for low liquid overcast and DCC footprints separately.

ln(CERES SW radiance), ln(MODIS 0.469 / 0.555 / 0.645 / 0.858 / 1.24 / 2.13 um radiance), ln(SW flux / insolation) and ln tau are each
regressed on
decimal year with the same geometry x tau x latitude fixed effects and year-block bootstrap as scripts/low_cloud_dimming/p1e_ssf_test.py.
At fixed geometry, DCC radiances are the standard stable calibration target, so a DCC trend in one component
locates an instrument drift in that instrument. "_fixtau" rows add the bin-day mean ln tau as a covariate (tau held
fixed within the FBCT bin). Spectral logic: a residual blue-end CERES degradation darkens bluer scenes (low cloud
under Rayleigh) and barely touches 1.24/2.13 um; water/droplet absorption darkens 1.24/2.13 um most.
Usage: python scripts/low_cloud_dimming/p1e_diag_components.py ssf_aqua [ssf_terra] [--end YEAR]   Output: outputs/p1e/<sat>_components.json
--end YEAR keeps footprints up to the end of YEAR (sensitivity to Terra's orbit drift after ~2020); output then
outputs/p1e/<sat>_components_to<YEAR>.json
"""
import json, sys
import numpy as np
import pandas as pd

sys.path[:0] = [str(_d) for _d in sorted(__import__("pathlib").Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
from p1e_ssf_test import load, fe_slope_fast, TAU_EDGES, SEED, NB
from darkening.config import OUT
from darkening.febootstrap import FEStats
from darkening import runlog

COMP = {"ln_ceres_sw": "sw_rad", "ln_modis_0469": "img_0469", "ln_modis_0555": "img_0555", "ln_modis_0645": "img_0645",
        "ln_modis_0858": "img_0858", "ln_modis_1240": "img_1240", "ln_modis_2130": "img_2130"}


COLS = list(COMP.values()) + ["time", "sw_flux", "insol", "tau", "cls", "sza", "vza", "raa", "lat"]


def prepare(df, season=False):
    """season=True adds calendar month to the fixed-effect bin (bin x month; sensitivity added after review)."""
    comp = {k: v for k, v in COMP.items() if v in df}            # bands the satellite's imager has
    ok = (df.sw_flux > 0) & (df.insol > 0) & (df.tau > 0)
    df = df[ok].copy()
    for k, v in comp.items():                                    # CORRECTION: each band required only where used
        df[k] = np.log(df[v].where(df[v] > 0))
    df["ln_A"] = np.log(df.sw_flux / df.insol)
    # same partition as the string bin label of p1e_ssf_test.prepare, as an integer code (memory)
    df["bin"] = (df.cls.astype(np.int64) * 10**9 + (df.sza // 10).astype(np.int64) * 10**7 + (df.vza // 10).astype(np.int64) * 10**5
                 + (df.raa // 30).astype(np.int64) * 10**3 + np.digitize(df.tau, TAU_EDGES) * 10**2 + ((df.lat + 90) // 15).astype(np.int64))
    if season:
        df["bin"] = df["bin"] * 100 + df.dt.dt.month
    df["ln_tau"] = np.log(df.tau)
    names = list(comp) + ["ln_A", "ln_tau"]
    g = df.groupby(["bin", "day", "cls"]).agg(**{n: (n, "mean") for n in names}, **{f"n_{n}": (n, "count") for n in names},
                                              year=("year", "mean"), n=("ln_A", "size")).reset_index()
    g["yr"] = g.year.astype(int)
    return g, names


def fe_slope_cov(g, var, cov="ln_tau"):
    """Within-bin weighted slope on year controlling for the bin-day mean ln tau (fixed tau within the bin)."""
    w = g.n.values.astype(float); sw = g.groupby("bin")["n"].transform("sum").values
    dm = lambda x: x.values - (x * g.n).groupby(g.bin).transform("sum").values / sw
    y, t, c = dm(g[var]), dm(g.year), dm(g[cov])
    A = np.array([[(w * t * t).sum(), (w * t * c).sum()], [(w * t * c).sum(), (w * c * c).sum()]])
    return float(np.linalg.solve(A, [(w * t * y).sum(), (w * c * y).sum()])[0])


def main():
    args = sys.argv[1:]
    end = int(args.pop(args.index("--end") + 1)) if "--end" in args else None
    season = "--season" in args
    args = [a for a in args if a not in ("--end", "--season")]
    for sat in args or ["ssf_aqua"]:
        df, nfiles = load(sat, COLS)
        if end:
            df = df[df.year < end + 1]
        g, names = prepare(df, season); del df
        years = np.array(sorted(g.yr.unique()))
        # same draws as p1e_ssf_test (one rng.choice of years per draw, shared by both classes and all variables),
        # evaluated from per-(bin, year) sufficient statistics (darkening.febootstrap; identical to refitting)
        M = FEStats(g, names[0], years=years).multiplicities(np.random.default_rng(SEED), NB)
        est, boots = {}, {}
        for c, cn in [(1, "low"), (2, "dcc")]:
            gc = g[g.cls == c]
            for v in names:
                for cov in ([None] + (["ln_tau"] if v != "ln_tau" else [])):
                    st = FEStats(gc, v, cov, years=years); k = f"{cn}_{v}" + ("_fixtau" if cov else "")
                    est[k] = st.slope(); boots[k] = [st.slope(m) for m in M]
        for v in [n for n in names if n != "ln_tau"]:
            for sfx in ("", "_fixtau"):                 # low minus DCC; valid because both use the same draws M
                est[f"diff_{v}{sfx}"] = est[f"low_{v}{sfx}"] - est[f"dcc_{v}{sfx}"]
                boots[f"diff_{v}{sfx}"] = list(np.array(boots[f"low_{v}{sfx}"]) - np.array(boots[f"dcc_{v}{sfx}"]))
        for who in ("low", "dcc", "diff"):             # Q = ln(CERES / MODIS 0.645) at fixed tau
            est[f"{who}_Q645_fixtau"] = est[f"{who}_ln_ceres_sw_fixtau"] - est[f"{who}_ln_modis_0645_fixtau"]
            boots[f"{who}_Q645_fixtau"] = list(np.array(boots[f"{who}_ln_ceres_sw_fixtau"]) - np.array(boots[f"{who}_ln_modis_0645_fixtau"]))
        res = {"post_hoc": True, "n_files": nfiles}
        for k, v in est.items():
            b = np.array(boots[k])
            res[k] = {"pct_per_decade": 1000 * v, "ci95": [1000 * float(np.percentile(b, 2.5)), 1000 * float(np.percentile(b, 97.5))]}
            print(f"{sat} {k:18s} {1000 * v:+.3f} %/dec  [{res[k]['ci95'][0]:+.3f}, {res[k]['ci95'][1]:+.3f}]", flush=True)
        tag = (f"_to{end}" if end else "") + ("_season" if season else "")
        res["end_year"] = end; res["bin_x_month"] = season
        (OUT / "p1e" / f"{sat}_components{tag}.json").write_text(json.dumps(res, indent=1))
        runlog.write(OUT / "p1e" / f"{sat}_components_log", {"ssf": f"data/extract/{sat}"}, {"seed": SEED, "n_boot": NB})


if __name__ == "__main__":
    main()
