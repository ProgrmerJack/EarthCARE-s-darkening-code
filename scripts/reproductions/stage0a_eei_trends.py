"""Stage 0a: reproduce published CERES EBAF Ed4.2 energy-imbalance trends.

Targets (docs/analysis_plan.md, Stage 0):
  Ceppi et al. 2026 ACP: global EEI trend 0.44 W m-2 dec-1, Jul 2003-Jun 2024 (EBAF Ed4.2).
  Yuan et al. 2026 NatComm: 0.51 global; 0.63 +- 0.25 (95%) over ocean 60S-60N, 2003-2023 (EBAF Ed4.2).
Tolerance: +-0.05 W m-2 dec-1 of the central value.
Output: outputs/stage0/eei_trends.json (+ run_log.json)
"""
import json
import xarray as xr

from darkening.config import RAW, OUT
from darkening.grids import land_fraction_1deg
from darkening.stats import area_mean, deseasonalize, linear_trend
from darkening import runlog

EBAF = RAW / "ceres_ebaf_ed4.2.1" / "CERES_EBAF_Edition4.2.1_200003-202605.nc"
TOL = 0.05
TARGETS = [
    # name, start, end, domain, published central value, source
    ("ceppi2026_global", "2003-07", "2024-06", "global", 0.44, "Ceppi et al. 2026 ACP 26:4153, Sect. 2"),
    ("yuan2026_global", "2003-01", "2023-12", "global", 0.51, "Yuan et al. 2026 NatComm 17:6322, Introduction"),
    ("yuan2026_ocean60", "2003-01", "2023-12", "ocean60", 0.63, "Yuan et al. 2026 NatComm 17:6322, Results (0.63 +- 0.25, 95%)"),
]


def main():
    ds = xr.open_dataset(EBAF)
    net = ds["toa_net_all_mon"]
    ocean60 = (land_fraction_1deg() < 0.5) & (abs(net.lat) <= 60)
    results = {}
    for name, t0, t1, dom, pub, src in TARGETS:
        x = net.sel(time=slice(t0, t1))
        series = area_mean(x, ocean60 if dom == "ocean60" else None)
        tr = linear_trend(deseasonalize(series).values)
        results[name] = {**tr, "period": [t0, t1], "domain": dom, "published": pub, "source": src,
                         "within_tolerance": abs(tr["slope"] - pub) <= TOL, "n_months": int(x.time.size)}
        print(f"{name:20s} {t0}..{t1} {dom:8s} trend {tr['slope']:.3f} +- {tr['ci95']:.3f} (95%)  published {pub}  "
              f"{'OK' if results[name]['within_tolerance'] else 'MISMATCH'}")
    out = OUT / "stage0"
    out.mkdir(parents=True, exist_ok=True)
    (out / "eei_trends.json").write_text(json.dumps(results, indent=1, default=float))
    runlog.write(out, {"ebaf": str(EBAF.relative_to(RAW.parent.parent)), "ebaf_sha256": "see data/raw/ceres_ebaf_ed4.2.1/MANIFEST.json",
                       "lsm": "data/raw/era5_invariant/era5_lsm.nc"})


if __name__ == "__main__":
    main()
