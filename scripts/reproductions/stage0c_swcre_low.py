"""Stage 0c: reproduce the CERES-FBCT low-cloud SW CRE trend of Ceppi et al. 2026 (ACP 26:4153).

Target: SWCRE_low trend 0.22 +- 0.07 W m-2 dec-1 (1 sigma), Jul 2003 - Jun 2024, 60S-60N scaled to the
global area, CRE positive downward. Pre-specified tolerance: +-0.03 W m-2 dec-1.

Method as described in Ceppi et al. 2026 App. A2:
  K_SW(p,tau) = R_cld(p,tau) - R_clr  (here sign-flipped so CRE is positive downward)
  L_n = L / (1 - U);  SWCRE_low = (1 - U_clim) * sum_{low p, all tau} K * L_n
  Terra-Aqua Ed4A up to Apr 2022, NOAA-20 Ed1B from May 2022; NOAA-20 shifted by the per-cell,
  per-calendar-month climatology difference over May 2018 - Apr 2022.
  Normalised to annual-mean insolation: SWCRE * S_annual_clim / S.
Choices not specified in the paper (labelled here, reported in the output):
  - U_clim and the insolation climatology are per cell and calendar month (U) / annual mean (S) over the analysis period.
  - Where a low cloud type has amount > 0 but no flux (~1% of cases), K is filled from that cell/bin/calendar-month
    climatology of the same product; any remaining gaps contribute zero (count reported).
  - FBCT Ed4A configuration code: highest available per month (2022 reprocessing, 4xx401).
Output: outputs/stage0/swcre_low.json (+ log)
"""
import json
import numpy as np
import xarray as xr

from darkening.config import ROOT, OUT
from darkening.stats import area_mean, deseasonalize, linear_trend, zone_weights
from darkening import runlog

EX = ROOT / "data" / "extract"
PUBLISHED, TOL = 0.22, 0.03


def load(name):
    files = sorted((EX / name).glob(f"{name}_*.nc"))
    return xr.open_mfdataset(files, combine="by_coords"), len(files)


def swcre_low(ds, fill="clim", obscuration=True, kernel="time"):
    k = (ds.clr_sw - ds.Rcld_sw)                                    # positive downward
    kclim = k.groupby("time.month").mean("time")
    if kernel == "clim":                                            # Zelinka et al. 2026-style climatological kernel
        k = kclim.sel(month=ds["time.month"]).drop_vars("month")
    if fill == "clim":
        k_filled = xr.where(k.isnull() & (ds.L > 0), kclim.sel(month=ds["time.month"]).drop_vars("month"), k)
    else:
        k_filled = k
    gaps = int(((k_filled.isnull()) & (ds.L > 0)).sum())
    filled = int(((k.isnull()) & (ds.L > 0)).sum()) - gaps
    if obscuration:
        u_clim = ds.U.groupby("time.month").mean("time").sel(month=ds["time.month"]).drop_vars("month")
        ln = ds.L / (1 - ds.U)
        cre = (1 - u_clim) * (k_filled.fillna(0) * ln).sum(("od_bin", "low_bin"), min_count=1)
    else:
        cre = (k_filled.fillna(0) * ds.L).sum(("od_bin", "low_bin"), min_count=1)
    cre = cre.where(ds.U.notnull())
    return cre, filled, gaps


def insol_norm(cre, ins, normalise):
    """S-bar/S scaling. True: S-bar is the all-month period mean (pre-specified reading). "month": S-bar is the
    calendar-month climatology (post-hoc G5 diagnostic: removes only interannual insolation change, not the seasonal
    reweighting). False: no scaling."""
    if normalise == "month":
        return (cre * ins.groupby("time.month").mean("time").sel(month=ins["time.month"]) / ins).drop_vars("month")
    return cre * ins.mean("time") / ins if normalise else cre


def trend_for(ta, n20, normalise=True, scale_global=True, **kw):
    cre_ta, f_ta, g_ta = swcre_low(ta.sel(time=slice("2003-01", "2022-04")), **kw)
    cre_n20, f_n20, g_n20 = swcre_low(n20.sel(time=slice("2018-05", "2024-07")), **kw)
    ov = slice("2018-05", "2022-04")
    diff = cre_n20.sel(time=ov).groupby("time.month").mean("time") - cre_ta.sel(time=ov).groupby("time.month").mean("time")
    n20_adj = (cre_n20.sel(time=slice("2022-05", "2024-07")).groupby("time.month") - diff).drop_vars("month")
    cre = xr.concat([cre_ta, n20_adj], "time").sel(time=slice("2003-07", "2024-06"))
    ins = xr.concat([ta.insol.sel(time=slice("2003-01", "2022-04")), n20.insol.sel(time=slice("2022-05", "2024-07"))], "time")
    ins = ins.sel(time=slice("2003-07", "2024-06"))
    cre_n = insol_norm(cre, ins, normalise)
    lat60 = abs(cre_n.lat) <= 60
    w = zone_weights(cre_n.lat)
    frac60 = float(w.where(lat60).sum() / w.sum()) if scale_global else 1.0
    series = (area_mean(cre_n.where(lat60), lat60.broadcast_like(cre_n.isel(time=0, drop=True))) * frac60).compute()
    if series.time.size != 252:
        raise SystemExit(f"expected 252 months Jul 2003-Jun 2024, got {series.time.size}")
    tr = linear_trend(deseasonalize(series).values)
    return tr, series, frac60, f_ta + f_n20, g_ta + g_n20


VARIANTS = {   # name: (n20 product, kwargs). "main" is the pre-specified configuration; the rest are diagnostics.
    "main": ("fbct_n20_1b", {}),
    "fill_zero": ("fbct_n20_1b", {"fill": "zero"}),
    "no_insolation_norm": ("fbct_n20_1b", {"normalise": False}),
    "insolation_norm_calendar_month": ("fbct_n20_1b", {"normalise": "month"}),   # post-hoc (G5 diagnosis), 2026-10-31
    "no_obscuration": ("fbct_n20_1b", {"obscuration": False}),
    "clim_kernel": ("fbct_n20_1b", {"kernel": "clim"}),
    "n20_ed1c": ("fbct_n20_1c", {}),
    "not_scaled_to_global": ("fbct_n20_1b", {"scale_global": False}),
}


def ta_only_trend(ta, t1, normalise=True, **kw):
    """Terra+Aqua-only SWCRE_low trend, Jul 2003 - t1, same steps as trend_for without the NOAA-20 merge."""
    cre, f, g = swcre_low(ta.sel(time=slice("2003-01", t1)), **kw)
    ins = ta.insol.sel(time=slice("2003-01", t1))
    cre, ins = cre.sel(time=slice("2003-07", t1)), ins.sel(time=slice("2003-07", t1))
    cre_n = cre * ins.mean("time") / ins if normalise else cre
    lat60 = abs(cre_n.lat) <= 60
    w = zone_weights(cre_n.lat); frac60 = float(w.where(lat60).sum() / w.sum())
    series = (area_mean(cre_n.where(lat60), lat60.broadcast_like(cre_n.isel(time=0, drop=True))) * frac60).compute()
    return linear_trend(deseasonalize(series).values), series


def compare_config(t1="2021-07"):
    """G5 diagnosis step 1 (deviation forced by coverage: the 2020 production ends 2021-07, so the full stage0c merge
    cannot be rerun): the same Terra+Aqua-only trend from the 2020 production (4xx400) and the 2022 reprocessing
    (4xx401) over the common period Jul 2003 - Jul 2021, time-varying and climatological kernels."""
    res = {"period": ["2003-07", t1]}
    for name in ("fbct_ta_4a", "fbct_ta_4a_c400"):
        ds, n = load(name)
        for kern in ("time", "clim"):
            tr, s = ta_only_trend(ds, t1, kernel=kern)
            res[f"{name}_{kern}_kernel"] = {"slope": tr["slope"], "se": tr["se"], "ci95": tr["ci95"], "n_months": int(s.time.size)}
            print(name, kern, f"{tr['slope']:+.3f} +- {tr['se']:.3f}", flush=True)
    a, b = load("fbct_ta_4a")[0], load("fbct_ta_4a_c400")[0]
    sa, sb = ta_only_trend(a, t1)[1], ta_only_trend(b, t1)[1]
    d = linear_trend(deseasonalize(sb - sa).values)
    res["c400_minus_c401_time_kernel"] = {"slope": d["slope"], "se": d["se"], "ci95": d["ci95"]}
    print("c400 - c401 (paired)", f"{d['slope']:+.3f} +- {d['ci95']:.3f}", flush=True)
    (OUT / "stage0" / "swcre_low_config_compare.json").write_text(json.dumps(res, indent=1, default=float))
    runlog.write(OUT / "stage0" / "swcre_low_config_compare_log", {"extracts": ["data/extract/fbct_ta_4a", "data/extract/fbct_ta_4a_c400"]})


def main():
    import sys
    if "--compare-config" in sys.argv:
        return compare_config()
    # G5 diagnosis (pre-registered 2026-10-31): --ta fbct_ta_4a_c400 reruns with the 2020 production (4xx400) as the only change
    ta_name = sys.argv[sys.argv.index("--ta") + 1] if "--ta" in sys.argv else "fbct_ta_4a"
    tag = "" if ta_name == "fbct_ta_4a" else "_" + ta_name.removeprefix("fbct_ta_4a_")
    ta, n_ta = load(ta_name)
    n20s = {name: load(name) for name in ("fbct_n20_1b", "fbct_n20_1c")}
    res = {}
    for name, (n20name, kw) in VARIANTS.items():
        tr, series, frac60, filled, gaps = trend_for(ta, n20s[n20name][0], **kw)
        res[name] = {**tr, "n20_product": n20name, "options": kw, "k_filled_from_climatology": filled, "k_gaps_zeroed": gaps}
        print(f"{name:22s} SWCRE_low trend {tr['slope']:+.3f} +- {tr['se']:.3f} (1 s.e.) W m-2/dec", flush=True)
        if name == "main":
            series.to_netcdf(OUT / "stage0" / f"swcre_low_series{tag}.nc")
            res["main"].update(published=PUBLISHED, published_1sigma=0.07, area_fraction_60S60N=frac60,
                               within_tolerance=abs(tr["slope"] - PUBLISHED) <= TOL)
    print("main within tolerance:", res["main"]["within_tolerance"])
    res["n_files"] = {ta_name: n_ta, **{k: v[1] for k, v in n20s.items()}}
    (OUT / "stage0" / f"swcre_low{tag}.json").write_text(json.dumps(res, indent=1, default=float))
    runlog.write(OUT / "stage0" / f"swcre_low{tag}_log", {"extracts": [f"data/extract/{ta_name}", "data/extract/fbct_n20_1b", "data/extract/fbct_n20_1c"]})


def posthoc_0c():
    """Post-hoc (2026-11-28, external-audit response; named but not run in the G5 diagnosis): the two untested readings of the
    Ceppi et al. target construction. (A) NOAA-20 overlap merge applied after, not before, the S-bar/S normalisation (each record
    normalised with the merged per-cell S-bar). (B) S-bar/S formed from the 60S-60N area-mean insolation instead of per cell.
    Verification: the refactored 'main' path reproduces outputs/stage0/swcre_low.json main slope to 1e-9."""
    ta, _ = load("fbct_ta_4a"); n20, _ = load("fbct_n20_1b")
    ref = json.loads((OUT / "stage0" / "swcre_low.json").read_text())["main"]["slope"]
    cre_ta, _, _ = swcre_low(ta.sel(time=slice("2003-01", "2022-04")))
    cre_n20, _, _ = swcre_low(n20.sel(time=slice("2018-05", "2024-07")))
    ins_ta, ins_n20 = ta.insol.sel(time=slice("2003-01", "2022-04")), n20.insol.sel(time=slice("2018-05", "2024-07"))
    ins = xr.concat([ins_ta, ins_n20.sel(time=slice("2022-05", "2024-07"))], "time").sel(time=slice("2003-07", "2024-06"))
    ov = slice("2018-05", "2022-04")

    def merge(a, b):
        d = b.sel(time=ov).groupby("time.month").mean("time") - a.sel(time=ov).groupby("time.month").mean("time")
        return xr.concat([a, (b.sel(time=slice("2022-05", "2024-07")).groupby("time.month") - d).drop_vars("month")], "time").sel(time=slice("2003-07", "2024-06"))

    def trend(cre_n):
        lat60 = abs(cre_n.lat) <= 60; w = zone_weights(cre_n.lat); fr = float(w.where(lat60).sum() / w.sum())
        ser = (area_mean(cre_n.where(lat60), lat60.broadcast_like(cre_n.isel(time=0, drop=True))) * fr).compute()
        return linear_trend(deseasonalize(ser).values)
    sbar = ins.mean("time")
    main_ = trend(merge(cre_ta, cre_n20) * sbar / ins)
    res = {"label": "post hoc, not registered (2026-11-28)", "verification": {"main_slope": main_["slope"], "committed": ref,
                                                                              "pass": bool(abs(main_["slope"] - ref) <= 1e-9)}}
    if res["verification"]["pass"]:
        A = trend(merge(cre_ta * sbar / ins_ta, cre_n20 * sbar / ins_n20))
        lat60 = abs(ins.lat) <= 60
        sa = area_mean(ins.where(lat60), lat60.broadcast_like(ins.isel(time=0, drop=True))).compute()
        B = trend(merge(cre_ta, cre_n20) * sa.mean("time") / sa)
        res.update({"A_normalise_before_merge": A, "B_area_mean_insolation": B, "published": PUBLISHED})
    (OUT / "stage0" / "swcre_low_posthoc_0c.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk in ("slope", "se", "ci95", "pass", "main_slope")}) for k, v in res.items()}, indent=1, default=float))


if __name__ == "__main__":
    import sys as _s
    posthoc_0c() if "--posthoc-0c" in _s.argv else main()
