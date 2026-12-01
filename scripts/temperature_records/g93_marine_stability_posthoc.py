"""G93 post-hoc (2026-11-25, after the G93 result; not registered): at the marine stations used by G93 Part 1, the observed (sonde T700 -
OISST) trend split into its T700 and SST parts against the models at the same stations; a Jul 2003-Oct 2017 window; and the models
sampled at their nearest ocean cell (observed 1-degree land fraction < 0.5) instead of the nearest cell. Uses G93's Part 1 functions
(review fixes of 2026-11-25: per-hour anomalies, G6b adjustment rule, matched station sets).
.venv/bin/python scripts/temperature_records/g93_marine_stability_posthoc.py -> outputs/g93/posthoc_split.json
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g6_sonde_t700 as g6  # noqa: E402
from g91_stabilisation import trend_months  # noqa: E402
from g93_marine_stability import part1_obs, part1_models, part1_compare, OD  # noqa: E402
from darkening.config import OUT  # noqa: E402


def main():
    g6j = json.loads((OUT / "g6" / "sonde_t700.json").read_text()); st = pd.DataFrame(g6j["stations"]).set_index("id")
    sm = st[((st.landfrac < 0.5) | (st.box_ocean >= 0.5)).values]
    bl = np.floor(sm.lat.values / 5) * 5 + 2.5; bo = np.floor((sm.lon.values % 360) / 5) * 5 + 2.5
    boxes = np.array([f"{a:+.1f}_{b:.1f}" for a, b in zip(bl, bo)])
    wts = pd.Series({k: float(np.cos(np.deg2rad(float(k.split("_")[0])))) for k in np.unique(boxes)})
    ob = part1_obs(sm); mods = part1_models(sm)
    mask = np.isfinite(ob["raw"])
    ob2 = {"T700_raw": np.where(mask, ob["T700_raw"], np.nan), "SST": np.where(mask, ob["SST"], np.nan)}
    cut = g6.MONTHS < pd.Timestamp("2017-11-01")
    pre = np.array([trend_months((ob["an"] - ob["Sd"])[c][cut]) for c in sm.index])
    ob2["raw_pre2017_11"] = np.where(mask, pre, np.nan)
    out = {"split_T700": part1_compare(ob2, mods, boxes, wts, key="ta", okey=("T700_raw",))["T700_raw"],
           "split_SST": part1_compare(ob2, mods, boxes, wts, key="ts", okey=("SST",))["SST"]}
    # models in the pre-2017-11 window: recompute model diff trends over the same window
    import glob
    from g93_marine_stability import model_fields, CM
    mpre = {}
    for fta in sorted(glob.glob(str(CM / "*__ta.nc"))):
        model = Path(fta).name.split("__")[0]
        if not glob.glob(str(CM / f"{model}__*__ts.nc")):
            continue
        ta, ts = model_fields(fta, sm)
        d = (ta - ts)[ta.index < pd.Timestamp("2017-11-01")]
        mpre[model] = {"diff": np.array([trend_months(d[c]) for c in sm.index])}
    out["pre2017_11"] = part1_compare(ob2, mpre, boxes, wts, key="diff", okey=("raw_pre2017_11",))["raw_pre2017_11"]
    out["models_nearest_ocean_cell"] = part1_compare(ob, part1_models(sm, ocean_cell=True), boxes, wts)
    (OD / "posthoc_split.json").write_text(json.dumps(out, indent=1, default=float))
    for k, c in out.items():
        cs = c.items() if "obs" not in c else [(k, c)]
        for lab, cc in cs:
            print(k, lab, f"obs {cc['obs']['mean']:+.3f} {[round(x, 3) for x in cc['obs']['ci95']]} n {cc['obs']['n_stations']} | models [{cc['models']['min']:+.3f}, {cc['models']['max']:+.3f}] mean {cc['models']['mean']:+.3f}")


if __name__ == "__main__":
    main()
