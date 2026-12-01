"""G48-P: post-hoc screen of non-physical ScaRaB orbits (docs/analysis_plan.md, "### G48-P", 2026-11-16T12:32:00Z).

Imports scripts/radiometry/g48_scarab_ceres.py and reuses its run() through its module-level hooks (ORBIT_DROP, RATIO_SCREEN, END_MONTH,
OUT_DIR, all inactive by default). Writes only under outputs/g48p/ (never outputs/g48/). The registered outputs/g48/verification.json
must be stored as passed (checked by run()).
Steps: (1) per-orbit median TOA_LW_Flux over all cells of every orbit in every day file (8 processes); (2) drop sets
P1 (median < 50) and P2 (median outside 150-350); (3) variants P0 (no screen; must equal outputs/g48/scarab_ceres.json),
P1, P2, P3 (P1, record ending 2020-12), P4 (P1 + valid months with ocean sum F / sum C outside 0.95-1.20 dropped);
(4) outputs/g48p/summary.json. Orbits are identified by (day-file stem, orbit_index); the drop is applied before the duplicate
removal and before the orbit attributes (C1) are collected. Run as a systemd unit with a memory cap.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g48_scarab_ceres as g
from darkening.config import OUT

OD = OUT / "g48p"
EXPECT_P1 = 134
RATIO_LO, RATIO_HI = 0.95, 1.20


def orbit_medians(f):
    out = []
    with xr.open_dataset(f) as d:
        if "cell" not in d.dims:
            return out
        oi = d["orbit_index"].values
        lw = d["TOA_LW_Flux"].values.astype(np.float64)
        for i in np.unique(oi):
            x = lw[oi == i]
            fin = x[np.isfinite(x)]
            out.append((Path(f).stem, int(i), float(np.median(fin)) if fin.size else None, int(x.size), int(fin.size)))
    return out


def same(a, b, path=""):
    """Exact recursive comparison of two JSON-like objects; returns a list of differences."""
    if isinstance(a, dict) and isinstance(b, dict):
        diffs = []
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                diffs.append(f"{path}/{k}: key missing in {'first' if k not in a else 'second'}")
            else:
                diffs += same(a[k], b[k], f"{path}/{k}")
        return diffs
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{path}: length {len(a)} vs {len(b)}"]
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in same(x, y, f"{path}[{i}]")]
    return [] if a == b else [f"{path}: {a!r} vs {b!r}"]


def variant(name, drop=None, ratio=None, end=None):
    g.ORBIT_DROP, g.RATIO_SCREEN, g.END_MONTH = drop, ratio, end
    g.OUT_DIR = OD / name
    print(f"=== variant {name}: drop {0 if not drop else len(drop)} orbits, ratio screen {ratio}, end {end}", flush=True)
    res = g.run()
    ratios = dict(g.LAST_RATIOS)
    g.ORBIT_DROP = g.RATIO_SCREEN = g.END_MONTH = g.OUT_DIR = None
    (OD / name / "monthly_ocean_ratio.json").write_text(g.jd(ratios))
    return res, ratios


def tinfo(a):
    return {k: a.get(k) for k in ("T", "lo", "hi", "se", "n_years", "df")} | {"decision_rule_outcome": g.verdict(a)}


def main():
    OD.mkdir(parents=True, exist_ok=True)
    files = sorted(g.SCA.glob("*/scarab_*.nc"))
    print("day files:", len(files), flush=True)
    with ProcessPoolExecutor(8) as ex:
        rows = [r for part in ex.map(orbit_medians, files, chunksize=20) for r in part]
    df = pd.DataFrame(rows, columns=["stem", "orbit_index", "median_lw", "n_cells", "n_finite"])
    df.to_csv(OD / "orbit_median_lw.csv", index=False)
    med = df["median_lw"]
    p1 = df[med < 50]
    p2 = df[(med < 150) | (med > 350) | med.isna()]
    nanmed = int(med.isna().sum())
    print("orbits with cells:", len(df), "median NaN:", nanmed, "P1:", len(p1), "P2:", len(p2), flush=True)

    def per_month(d):
        m = d["stem"].str[7:13].map(lambda s: f"{s[:4]}-{s[4:]}")
        return {k: int(v) for k, v in m.value_counts().sort_index().items()}
    summ = {"orbits_with_cells": int(len(df)), "orbits_median_nan": nanmed,
            "P1": {"rule": "median TOA_LW_Flux < 50", "total": int(len(p1)), "per_month": per_month(p1)},
            "P2": {"rule": "median TOA_LW_Flux outside 150-350 (NaN counted as outside)", "total": int(len(p2)), "per_month": per_month(p2)}}
    summ["P1"]["total_equals_134"] = bool(len(p1) == EXPECT_P1)
    (OD / "summary.json").write_text(g.jd(summ))
    if len(p1) != EXPECT_P1:
        raise SystemExit(f"STOP: P1 dropped {len(p1)} orbits, registered 134; nothing else run")
    d1 = set(zip(p1["stem"], p1["orbit_index"].astype(int)))
    d2 = set(zip(p2["stem"], p2["orbit_index"].astype(int)))

    R = {}
    R["P0"] = variant("P0")
    R["P1"] = variant("P1", d1)
    R["P2"] = variant("P2", d2)
    R["P3"] = variant("P3", d1, end=pd.Period("2020-12", "M"))
    R["P4"] = variant("P4", d1, ratio=(RATIO_LO, RATIO_HI))

    # P0 equality with the registered run
    ref = json.loads((g.OD / "scarab_ceres.json").read_text())
    p0 = json.loads((OD / "P0" / "scarab_ceres.json").read_text())
    diffs = same(ref, p0)
    summ["P0_equals_registered_run"] = {"identical": not diffs, "n_differences": len(diffs), "differences_first_20": diffs[:20]}
    print("P0 equality:", summ["P0_equals_registered_run"], flush=True)

    def keyres(res):
        return {"primary": tinfo(res["primary"]), "valid_months": res["valid_months"], "valid_years": res["valid_years"],
                "verdict_registered_logic": res["verdict"], "verdict_withheld_because": res["verdict_withheld_because"],
                "ratio_mean_exp_minus_S": res["ratio_mean_exp_minus_S"]}
    summ["variants_ocean_30S-30N"] = {k: keyres(v[0]) for k, v in R.items()}
    r1, ratios1 = R["P1"]
    summ["P1_all"] = {
        "regions": {k: {"valid_months": v["valid_months"], **tinfo(v["annual"])} for k, v in r1["regions"].items()},
        "C1": r1["C1"], "C2": r1["C2"], "secondary": r1["secondary"],
        "hour_check_pooled": r1["hour_check"]["pooled"],
        "injected_drift": r1["verification_run_stage"]["item2_injected_drift"],
        "local_hours_8_16_all_years_nonempty": r1["verification_run_stage"]["item3_full_record"]["local_hours_8_16_all_years_nonempty"]}
    # ratio ranges
    ratios0 = R["P0"][1]
    r0 = [v["ratio"] for k, v in ratios0.items() if "2012-01" <= k <= "2020-12" and v["valid_month"] and v["ratio"]]
    lo0, hi0 = min(r0), max(r0)
    vm1 = {k: v for k, v in ratios1.items() if v["valid_month"] and v["ratio"] is not None}
    rr = [v["ratio"] for v in vm1.values()]
    k5 = [f"2021-0{m}" for m in range(3, 8)]
    summ["ratio_P1"] = {"per_month_valid": {k: v["ratio"] for k, v in sorted(vm1.items())}, "valid_min": min(rr), "valid_max": max(rr),
                        "n_valid_months": len(rr), "P0_2012_2020_valid_range": [lo0, hi0],
                        "2021-03..07": {k: ratios1.get(k) for k in k5}}
    out_valid = {k: v["ratio"] for k, v in vm1.items() if not (RATIO_LO <= v["ratio"] <= RATIO_HI)}
    out_range = {k: ratios1[k]["ratio"] for k in k5 if k in ratios1 and (ratios1[k]["ratio"] is None or not (lo0 <= ratios1[k]["ratio"] <= hi0))}
    out_range_literal = {k: ratios1[k]["ratio"] for k in k5 if k in ratios1 and (ratios1[k]["ratio"] is None or not (1.019 <= ratios1[k]["ratio"] <= 1.111))}
    summ["P1_inadequate"] = {"inadequate": bool(out_valid or out_range), "valid_months_outside_0.95_1.20": out_valid,
                             "2021-03..07_outside_P0_2012_2020_range": out_range, "2021-03..07_outside_literal_1.019_1.111": out_range_literal,
                             "2021-03..07_missing_months": [k for k in k5 if k not in ratios1]}
    (OD / "summary.json").write_text(g.jd(summ))
    print(g.jd({k: summ[k] for k in ("variants_ocean_30S-30N", "P1_inadequate")}), flush=True)


if __name__ == "__main__":
    main()
