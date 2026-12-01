"""P1-E: decisive test of the fixed-tau dimming with directly measured CERES SSF footprints (pre-registered in
docs/analysis_plan.md, 2026-10-29).

Classes (selected in darkening.ssf): 1 = ocean, overcast, single-layer, liquid, cloud-top p > 680 hPa;
2 = deep convective cloud (DCC, 30S-30N, overcast, CTT < 210 K, tau > 40). Geometry SZA < 70, VZA < 50.
Metrics: Q = ln(CERES SW radiance / MODIS 0.645-um radiance)   (no ADM, no tau retrieval)
         A = ln(CERES SW flux / TOA insolation)                (ADM flux, at fixed retrieved tau)
Fixed effects: SZA 10 deg x VZA 10 deg x RAA 30 deg x FBCT tau bin x 15-deg latitude band (x class).
Footprints are first averaged per (bin, day); the trend is the within-bin slope on decimal year, weighted by
footprint counts. 95% CIs: by-year block bootstrap (seed 20261029, 1000 draws), the same resampled years for
both classes so the low-minus-DCC difference has a valid CI.
Sensitivity (pre-listed in the script, not in the plan; labelled): Q with the 0.858-um channel.
Usage: python scripts/low_cloud_dimming/p1e_ssf_test.py ssf_aqua [ssf_terra]   Output: outputs/p1e/<sat>.json
"""
import json, sys
import numpy as np
import pandas as pd
import xarray as xr

from darkening.config import ROOT, OUT
from darkening import runlog

TAU_EDGES = [0.02, 1.27, 3.55, 9.38, 22.63, 60.36, 378.65]
SEED, NB = 20261029, 1000


# NOAA-20 VIIRS channels mapped to the nearest MODIS names used below (post-hoc extension, not pre-registered)
ALIAS = {"ssf_n20": {"img_0488": "img_0469", "img_0640": "img_0645", "img_0865": "img_0858"}}


def load(sat, cols=None):
    """All footprints of an SSF extract as one DataFrame; cols limits the variables read (memory); variables a
    satellite's imager lacks are skipped."""
    files = sorted((ROOT / "data" / "extract" / sat).glob(f"{sat}_*.nc"))
    alias = ALIAS.get(sat, {}); inv = {v: k for k, v in alias.items()}
    parts = []
    for f in files:
        with xr.open_dataset(f) as d:
            if "fp" not in d.dims:
                continue
            names = [inv.get(c, c) for c in cols if inv.get(c, c) in d] if cols else list(d.data_vars)
            parts.append(d[names].to_dataframe().rename(columns=alias))
    df = pd.concat(parts, ignore_index=True)
    df["dt"] = pd.to_datetime(df["time"] - 2440587.5, unit="D")       # Julian day -> datetime
    df["year"] = df.dt.dt.year + (df.dt.dt.day_of_year - 0.5) / 365.25
    df["day"] = df.dt.dt.floor("D")
    return df, len(files)


def prepare(df):
    # CORRECTION 2026-10-29 (separate review): the row filter used to require img_0858 > 0 for every metric. On
    # Aqua DCC the 0.858-um band saturates (NaN) on a growing share of the brightest footprints (11 % in 2003, 25 %
    # after 2013), which biased all DCC trends. Each band is now required only where it is used.
    ok = (df.sw_rad > 0) & (df.img_0645 > 0) & (df.sw_flux > 0) & (df.insol > 0)
    df = df[ok].copy()
    df["Q645"] = np.log(df.sw_rad / df.img_0645)
    df["Q858"] = np.log(df.sw_rad / df.img_0858.where(df.img_0858 > 0))
    df["A"] = np.log(df.sw_flux / df.insol)
    df["bin"] = (df.cls.astype(str) + "_" + (df.sza // 10).astype(int).astype(str) + "_" + (df.vza // 10).astype(int).astype(str) + "_"
                 + (df.raa // 30).astype(int).astype(str) + "_" + np.digitize(df.tau, TAU_EDGES).astype(str) + "_"
                 + ((df.lat + 90) // 15).astype(int).astype(str))
    g = df.groupby(["bin", "day", "cls"]).agg(Q645=("Q645", "mean"), Q858=("Q858", "mean"), A=("A", "mean"),
                                               year=("year", "mean"), n=("Q645", "size"), n858=("Q858", "count")).reset_index()
    g["yr"] = g.year.astype(int)
    return g


def fe_slope_fast(g, var):
    if var == "Q858":                                   # 0.858-um sensitivity: bin-days with valid 0.858 only
        g = g[g.n858 > 0].assign(n=lambda x: x.n858)
    w = g.n.values.astype(float)
    sw = g.groupby("bin")["n"].transform("sum").values
    ym = (g[var] * g.n).groupby(g.bin).transform("sum").values / sw
    tm = (g.year * g.n).groupby(g.bin).transform("sum").values / sw
    y = g[var].values - ym; t = g.year.values - tm
    return float((w * y * t).sum() / (w * t * t).sum())


def main():
    sats = sys.argv[1:] or ["ssf_aqua"]
    for sat in sats:
        rng = np.random.default_rng(SEED)                # per satellite, so draws match the diagnostics
        df, nfiles = load(sat)
        g = prepare(df)
        years = np.array(sorted(g.yr.unique()))
        res = {"n_granule_files": nfiles, "n_footprints": int(len(df)), "n_bin_days": int(len(g)),
               "n_low_footprints": int((df.cls == 1).sum()), "n_dcc_footprints": int((df.cls == 2).sum()),
               "years": [int(years.min()), int(years.max())]}
        est = {}
        for cls, cname in [(1, "low"), (2, "dcc")]:
            gc = g[g.cls == cls]
            for var in ("Q645", "Q858", "A"):
                est[f"{cname}_{var}"] = fe_slope_fast(gc, var)
        boots = {k: [] for k in est}; boots["diff_Q645"] = []; boots["diff_Q858"] = []
        by_year = {y: g[g.yr == y] for y in years}
        for _ in range(NB):
            pick = rng.choice(years, years.size, replace=True)
            gb = pd.concat([by_year[y] for y in pick], ignore_index=True)
            vals = {}
            for cls, cname in [(1, "low"), (2, "dcc")]:
                gc = gb[gb.cls == cls]
                for var in ("Q645", "Q858", "A"):
                    vals[f"{cname}_{var}"] = fe_slope_fast(gc, var)
            for k in est:
                boots[k].append(vals[k])
            boots["diff_Q645"].append(vals["low_Q645"] - vals["dcc_Q645"]); boots["diff_Q858"].append(vals["low_Q858"] - vals["dcc_Q858"])
        est["diff_Q645"] = est["low_Q645"] - est["dcc_Q645"]; est["diff_Q858"] = est["low_Q858"] - est["dcc_Q858"]
        for k, v in est.items():
            b = np.array(boots[k])
            res[k] = {"pct_per_decade": 1000 * v, "ci95_pct_per_decade": [1000 * float(np.percentile(b, 2.5)), 1000 * float(np.percentile(b, 97.5))]}
            print(f"{sat} {k:10s} {1000*v:+.3f} %/dec  95% [{res[k]['ci95_pct_per_decade'][0]:+.3f}, {res[k]['ci95_pct_per_decade'][1]:+.3f}]", flush=True)
        d = res["diff_Q645"]["ci95_pct_per_decade"]
        res["decision_hint"] = ("physical low-cloud NIR darkening (low minus DCC < 0, CI excludes 0)" if d[1] < 0 else
                                "no low-cloud-specific darkening detected relative to DCC" if d[0] <= 0 <= d[1] else
                                "low clouds brightened relative to DCC")
        print(sat, res["decision_hint"])
        out = OUT / "p1e"; out.mkdir(parents=True, exist_ok=True)
        (out / f"{sat}.json").write_text(json.dumps(res, indent=1))
        runlog.write(out / f"{sat}_log", {"ssf": f"data/extract/{sat}", "n_files": nfiles}, {"seed": SEED, "n_boot": NB})


if __name__ == "__main__":
    main()
