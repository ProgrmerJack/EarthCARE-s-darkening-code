"""G7 post-hoc (labelled, 2026-10-31): zonal-mean trends of the G5 target (SWCRE_low', 5-degree boxes) by period, to
check whether the SH mid-latitude darkening predates the NOAA-20 merge (May 2022) and 2020.

Periods: full Jul 2003 - Jun 2024 (merged); Jul 2003 - Apr 2022 (Terra+Aqua only, before the merge); Jul 2003 - Dec 2019.
Trend: OLS per decade of the zonal mean of deseasonalised anomalies (calendar-month climatology of each period).
Input: outputs/g5/target5.nc (written by scripts/reproductions/g5_ccf_ensemble.py prep). Output: outputs/g7/zonal_target_trends.json
"""
import json

import numpy as np
import xarray as xr

from darkening.config import OUT

PERIODS = {"full_2003-07_2024-06": ("2003-07", "2024-06"), "terra_aqua_2003-07_2022-04": ("2003-07", "2022-04"),
           "pre2020_2003-07_2019-12": ("2003-07", "2019-12")}


def main():
    t = xr.open_dataset(OUT / "g5" / "target5.nc").swcre_low
    out = {"label": "post-hoc (G7 descriptive check)", "lat": [float(x) for x in t.lat.values]}
    for name, (a, b) in PERIODS.items():
        x = t.sel(time=slice(a, b))
        x = (x.groupby("time.month") - x.groupby("time.month").mean("time")).drop_vars("month").mean("lon")
        tt = np.arange(x.time.size) / 120.0
        out[name] = [float(np.polyfit(tt, x.sel(lat=la).values, 1)[0]) for la in x.lat.values]
    sh = [i for i, la in enumerate(t.lat.values) if -55 <= la <= -45]
    out["sh_45_55S_mean"] = {k: float(np.mean([out[k][i] for i in sh])) for k in PERIODS}
    print(out["sh_45_55S_mean"])
    (OUT / "g7").mkdir(exist_ok=True)
    (OUT / "g7" / "zonal_target_trends.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
