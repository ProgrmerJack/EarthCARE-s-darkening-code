"""P1-A T8 (post-hoc, added after P1-D showed standard RT explains only ~5-20% of the fixed-tau dimming):
is the brightness term a gradual trend (physical) or a step (measurement-system event)?

For the global (60S-60N) brightness term of low/mid/high clouds (P1-C budget definition, Terra+Aqua FBCT,
Jan 2003 - Feb 2023) and for the NH/SH separately: compare a linear-trend model with a single-step model
(mean shift at month k, k searched over the central 70% of the record). Report the best step date, the
sup-F statistic (Andrews 1993 style; asymptotic 5% critical value for 15% trimming and one break is ~8.85),
and the step size. A step dominating over a trend, located at a known instrument/processing date, would point
to an artefact. Output: outputs/p1a/t8_timeshape.json and brightness_series.nc
"""
import json, sys
import numpy as np
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(__import__("pathlib").Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
from p1c_sw_budget import budget
from darkening.config import ROOT, RAW, OUT
from darkening.stats import area_mean, deseasonalize, zone_weights
from darkening import runlog

T0, T1 = "2003-01", "2023-02"


def sup_f(y):
    n = y.size; t = np.arange(n, dtype=float)
    X1 = np.column_stack([np.ones(n), t]); r1 = y - X1 @ np.linalg.lstsq(X1, y, rcond=None)[0]
    best = (None, -np.inf, None, None)
    for k in range(int(0.15 * n), int(0.85 * n)):
        step = (t >= k).astype(float)
        X2 = np.column_stack([np.ones(n), t, step]); b = np.linalg.lstsq(X2, y, rcond=None)[0]
        r2 = y - X2 @ b
        F = ((r1 @ r1 - r2 @ r2) / 1) / ((r2 @ r2) / (n - 3))
        if F > best[1]:
            best = (k, F, b[2], b[1] * 120)
    X0 = np.column_stack([np.ones(n)])
    step_only = []
    for k in range(int(0.15 * n), int(0.85 * n)):
        s = (t >= k).astype(float); X = np.column_stack([np.ones(n), s]); r = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
        step_only.append(r @ r)
    rss_step_only = min(step_only); rss_lin = r1 @ r1
    return {"break_index": best[0], "supF": best[1], "step_size": best[2], "trend_with_step_per_dec": best[3],
            "rss_linear": float(rss_lin), "rss_best_step_only": float(rss_step_only)}


def main():
    fb = xr.open_mfdataset(sorted((ROOT / "data" / "extract" / "fbct42_ta_4a").glob("*.nc")), combine="by_coords").sel(time=slice(T0, T1))
    w = zone_weights(fb.lat); frac = float(w.where(abs(fb.lat) <= 60).sum() / w.sum())
    fb = fb.sel(lat=slice(-60, 60))
    eb = xr.open_dataset(RAW / "ceres_ebaf_ed4.2.1" / "CERES_EBAF_Edition4.2.1_200003-202605.nc").sel(time=slice(T0, T1))
    S = float(area_mean(eb.solar_mon.where(abs(eb.lat) <= 60)).mean())
    terms = budget(fb)
    series, res = {}, {}
    for g in ("low", "mid", "high"):
        for hemi, sl in {"global": slice(-60, 60), "NH": slice(0, 60), "SH": slice(-60, 0)}.items():
            v = terms[f"brightness_{g}"].sel(lat=sl)
            s = (area_mean(v) * S * frac).compute()
            d = deseasonalize(s)
            series[f"{g}_{hemi}"] = d
            r = sup_f(d.values)
            r["break_date"] = str(d.time.values[r["break_index"]])[:7]
            res[f"{g}_{hemi}"] = r
            print(f"{g:4s} {hemi:6s} best step {r['break_date']} supF {r['supF']:6.1f} step {r['step_size']:+.3f} W m-2, "
                  f"trend|step {r['trend_with_step_per_dec']:+.3f}/dec; RSS lin {r['rss_linear']:.2f} vs step-only {r['rss_best_step_only']:.2f}", flush=True)
    out = OUT / "p1a"; out.mkdir(parents=True, exist_ok=True)
    xr.Dataset(series).to_netcdf(out / "brightness_series.nc")
    (out / "t8_timeshape.json").write_text(json.dumps(res, indent=1, default=float))
    runlog.write(out / "t8_log", {"fbct": "data/extract/fbct42_ta_4a"})


if __name__ == "__main__":
    main()
