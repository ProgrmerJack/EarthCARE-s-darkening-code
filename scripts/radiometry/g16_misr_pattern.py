"""G16: does MISR (independently calibrated) confirm the spatial pattern of the darkening? (pre-registered in
docs/analysis_plan.md, 2026-11-10 04:19 UTC; sha256 in docs/prereg_hashes.txt)

MISR MIL3MAL broadband expansive albedo (data/extract/misr_mal) vs CERES EBAF all-sky albedo, same 1-degree cells and
months (months/cells missing in MISR dropped from both; MISR albedo > 1 excluded). Region albedo = insolation-weighted
mean (sum A S cos(lat) / sum S cos(lat)), deseasonalised. A multiplicative MISR drift common to all scenes cancels in
ln-albedo contrasts and in the de-meaned d ln A/dt pattern.
T16a: trends of ln A(40-60 S) - ln A(20 S-20 N) and ln A(40-60 N) - ln A(20 S-20 N), AR(1) CI; verdict per contrast.
T16b: per 5-degree box, d ln A/dt minus its 60 S-60 N area mean, MISR vs CERES: spatial r (rotation p, 1000, seed
20261110) and regression slope. Periods: primary Jul 2003-Dec 2019; sensitivities Mar 2000-Dec 2019, Jul 2003-Sep 2022.
Output: outputs/g16/misr_pattern.json
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
from g5_ccf_ensemble import month_index
from g7_residual_aerosol import wcorr
from darkening.config import ROOT, RAW, OUT
from darkening.stats import zone_weights, linear_trend
from darkening import runlog

OD = OUT / "g16"
PERIODS = {"primary_2003-07_2019-12": ("2003-07", "2019-12"), "sens_2000-03_2019-12": ("2000-03", "2019-12"),
           "sens_2003-07_2022-09": ("2003-07", "2022-09")}
SEED, NROT = 20261110, 1000


def load():
    m = xr.open_mfdataset(sorted((ROOT / "data" / "extract" / "misr_mal").glob("misr_mal_*.nc")), combine="by_coords")
    m = month_index(m.sel(lat=slice(-60, 60))).compute()
    eb = xr.open_dataset(sorted((RAW / "ceres_ebaf_ed4.2.1").glob("CERES_EBAF_Edition4.2.1_*.nc"))[0])
    eb = eb.assign_coords(lon=eb.lon % 360).sortby("lon").sortby("lat").sel(lat=slice(-60, 60))
    eb = month_index(eb[["toa_sw_all_mon", "solar_mon"]]).compute()
    t = np.intersect1d(m.time.values, eb.time.values)
    m, eb = m.sel(time=t), eb.sel(time=t)
    am = m.albedo_bb.where(m.albedo_bb <= 1.0)
    ok = am.notnull() & m.insol_bb.notnull() & (eb.solar_mon > 0)
    ac = (eb.toa_sw_all_mon / eb.solar_mon.where(eb.solar_mon > 0)).where(ok)
    return {"misr": (am.where(ok), m.insol_bb.where(ok)), "ceres": (ac, eb.solar_mon.where(ok))}


def region_lnA(A, S, la0, la1):
    w = np.cos(np.deg2rad(A.lat))
    sel = lambda x: x.sel(lat=slice(la0, la1))
    num = (sel(A) * sel(S) * w).sum(("lat", "lon")); den = (sel(S) * w).where(sel(A).notnull()).sum(("lat", "lon"))
    return np.log(num / den)


def deseason(s):
    return s - s.groupby("time.month").mean("time").sel(month=s["time.month"]).drop_vars("month")


def trend(s, a, b):
    s = s.sel(time=slice(a, b))
    s = s.reindex(time=pd.date_range(f"{a}-01", f"{b}-01", freq="MS"))       # fit against the date (gaps as NaN)
    t = linear_trend(deseason(s).values)
    return {"slope": float(t["slope"]), "ci95": float(t["ci95"])}


def box_lnA_trends(A, S, a, b):
    w = np.cos(np.deg2rad(A.lat))
    num = (A * S * w).coarsen(lat=5, lon=5, boundary="trim").sum(); den = (S * w).where(A.notnull()).coarsen(lat=5, lon=5, boundary="trim").sum()
    lnA = np.log(num / den.where(den > 0)).sel(time=slice(a, b))
    lnA = lnA.reindex(time=pd.date_range(f"{a}-01", f"{b}-01", freq="MS"))
    x = deseason(lnA).transpose("time", "lat", "lon").values
    tt = np.arange(x.shape[0]) / 120.0
    out = np.full(x.shape[1:], np.nan)
    for i in range(x.shape[1]):
        for j in range(x.shape[2]):
            y = x[:, i, j]; ok = np.isfinite(y)
            if ok.mean() >= 0.6:
                tc = tt[ok] - tt[ok].mean(); out[i, j] = np.sum(tc * (y[ok] - y[ok].mean())) / np.sum(tc ** 2)
    return out, lnA.lat.values


def main():
    d = load()
    res = {"n_common_months": int(d["misr"][0].time.size)}
    for pname, (a, b) in PERIODS.items():
        r = {}
        for src, (A, S) in d.items():
            trop = region_lnA(A, S, -20, 20)
            r[src] = {"SH_minus_trop": trend(region_lnA(A, S, -60, -40) - trop, a, b),
                      "NH_minus_trop": trend(region_lnA(A, S, 40, 60) - trop, a, b)}
        for c in ("SH_minus_trop", "NH_minus_trop"):
            mi, ce = r["misr"][c], r["ceres"][c]
            mex = abs(mi["slope"]) > mi["ci95"]
            if mex and np.sign(mi["slope"]) == np.sign(ce["slope"]):
                v = "MISR confirms"
            elif mex:
                v = "contradicts"
            elif abs(mi["slope"] - ce["slope"]) <= (mi["ci95"] + ce["ci95"]):
                v = "consistent"
            else:
                v = "inconsistent (CIs do not overlap)"
            r[f"verdict_{c}"] = v
        tm, lat5 = box_lnA_trends(*d["misr"], a, b); tc, _ = box_lnA_trends(*d["ceres"], a, b)
        w = zone_weights(xr.DataArray(lat5, dims="lat")).values[:, None] * np.ones(tm.shape)
        ok = np.isfinite(tm) & np.isfinite(tc)
        dm = tm - np.sum(tm[ok] * w[ok]) / w[ok].sum(); dc = tc - np.sum(tc[ok] * w[ok]) / w[ok].sum()
        dm = np.where(ok, dm, np.nan); dc = np.where(ok, dc, np.nan)
        rr = wcorr(dm, dc, w)
        shifts = np.random.default_rng(SEED).integers(1, tm.shape[1], NROT)
        null = np.array([wcorr(dm, np.roll(dc, s, axis=1), w) for s in shifts])
        slope = float(np.sum(w[ok] * dc[ok] * dm[ok]) / np.sum(w[ok] * dc[ok] ** 2))
        p = float(np.mean(np.abs(null) >= abs(rr)))
        r["T16b"] = {"r": rr, "p_rotation": p, "slope_misr_on_ceres": slope, "n_boxes": int(ok.sum()),
                     "verdict": "pattern confirmed" if rr > 0 and p < 0.05 else "not confirmed"}
        res[pname] = r
        print(pname, {c: (round(r["misr"][c]["slope"], 4), round(r["ceres"][c]["slope"], 4), r[f"verdict_{c}"]) for c in ("SH_minus_trop", "NH_minus_trop")},
              "T16b", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r["T16b"].items()}, flush=True)
    OD.mkdir(parents=True, exist_ok=True)
    (OD / "misr_pattern.json").write_text(json.dumps(res, indent=1, default=float))
    runlog.write(OD / "log", {"inputs": ["data/extract/misr_mal", "data/raw/ceres_ebaf_ed4.2.1"]})


if __name__ == "__main__":
    main()
