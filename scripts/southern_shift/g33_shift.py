"""G33: how unusual is the shift of the mid-latitude SW cloud effect after 2015 against CMIP6 control-run variability and
against the forced runs? (pre-registered in docs/analysis_plan.md, 2026-11-12; sha256 in docs/prereg_hashes.txt)

On 20 annual means y of the band-mean C = clear-sky - all-sky reflected SW:
  Delta = mean(last 8 years) - mean(first 12 years)            (observed: 2016-2023 minus 2004-2015)
  M     = max over k = 4..16 of [mean(y[k:]) - mean(y[:k])] * sqrt(k (20 - k) / 20)   (largest upward shift at any split)
Usage: .venv/bin/python scripts/southern_shift/g33_shift.py        (verification first; stops if it fails)
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g20_cmip6_bands as g20
from darkening.config import OUT
from darkening.stats import linear_trend, deseasonalize
from darkening import runlog

OD = OUT / "g33"
BANDS = g20.DECISION
NY, K0, K1, NLATE = 20, 4, 16, 8
Y0, Y1 = 2004, 2023
SEED = 20261112


def shift_stats(y):
    y = np.asarray(y, float)
    assert y.size == NY
    delta = y[NY - NLATE:].mean() - y[:NY - NLATE].mean()
    best, kb = -np.inf, None
    for k in range(K0, K1 + 1):
        m = (y[k:].mean() - y[:k].mean()) * np.sqrt(k * (NY - k) / NY)
        if m > best:
            best, kb = m, k
    return float(delta), float(best), int(kb)


def annual(series, year):
    """Calendar-year means of a monthly series; only years with 12 months."""
    s = pd.Series(series, index=year)
    g = s.groupby(level=0)
    a = g.mean()[g.count() == 12]
    return a.index.values.astype(int), a.values


def control_files():
    """The control runs accepted by g20.analyse_picontrol, as (model, monthly C per band)."""
    out = {}
    for p in sorted(g20.ED.glob("*__piControl.nc")):
        d = xr.open_dataset(p)
        year, month = d.year.values.astype(int), d.month.values.astype(int)
        ym = year * 12 + month - 1
        rsut, rcs = d.rsut.values.astype(np.float64), d.rsutcs.values.astype(np.float64)
        if (not np.all(np.diff(ym) == 1)) or d.sizes["time"] < 400 * 12 or not (np.isfinite(rsut).all() and np.isfinite(rcs).all()):
            continue
        latb = d.lat_bnds.values.astype(float)
        out[d.attrs["model"]] = {bn: g20.band_mean(rcs - rsut, latb, b) for bn, b in BANDS.items()}
    return out


def verify(ctl, obs):
    res, ok = {}, True
    # item 1a: pooled SD of 252-month trends of C at 40-60 S over the control runs (committed G20 value)
    ref = json.loads((OUT / "g20" / "cmip6_bands.json").read_text())["piControl"]["summary"]["40-60S"]["C"]
    tr = []
    for m, bands in ctl.items():
        s = bands["40-60S"]; n = s.size
        fy = 1700 + np.arange(n) // 12; fm = np.arange(n) % 12 + 1
        for s0 in range(0, n - g20.NWIN + 1, 120):
            seg = xr.DataArray(s[s0:s0 + g20.NWIN], dims="time",
                               coords={"time": pd.PeriodIndex.from_fields(year=fy[s0:s0 + g20.NWIN], month=fm[s0:s0 + g20.NWIN], freq="M").to_timestamp()})
            tr.append(float(linear_trend(deseasonalize(seg).values)["slope"]))
    sd = float(np.std(tr, ddof=1))
    p = bool(abs(sd - ref["pooled_sd"]) < 1e-8 and len(tr) == ref["pooled_n_segments"] and len(ctl) == ref["n_models"])
    res["control_pooled_sd_252_month_trends_40-60S"] = {"here": sd, "committed": ref["pooled_sd"], "n_segments": len(tr), "n_models": len(ctl), "pass": p}
    ok &= p
    print(f"verify 1a pooled SD {sd:.10f}  committed {ref['pooled_sd']:.10f}  segments {len(tr)} / {ref['pooled_n_segments']}  models {len(ctl)}  pass {p}", flush=True)
    # item 1b: EBAF trend of C, Jul 2003-Jun 2024
    for bn, refv in (("40-60S", 0.644), ("40-60N", 0.617)):
        s = g20.band_mean(obs["rsutcs"] - obs["rsut"], obs["latb"], BANDS[bn])
        t = g20.trend(s, obs["year"], obs["month"])
        p = bool(abs(t["slope"] - refv) < 0.005)
        res[f"ebaf_trend_{bn}"] = {"here": t["slope"], "registered": refv, "pass": p}
        ok &= p
        print(f"verify 1b EBAF C trend {bn} {t['slope']:+.4f}  registered {refv:+.3f}  pass {p}", flush=True)
    # item 2: synthetic AR(1) series with an imposed step
    rng = np.random.default_rng(SEED)
    hits, dl = 0, []
    for _ in range(200):
        e = np.zeros(NY)
        for i in range(1, NY):
            e[i] = 0.3 * e[i - 1] + rng.normal(0, 0.15)
        y = e + np.where(np.arange(NY) >= 12, 1.0, 0.0)
        d_, m_, k_ = shift_stats(y)
        hits += abs(k_ - 12) <= 1; dl.append(d_)
    p = bool(hits >= 180 and abs(np.mean(dl) - 1.0) < 0.05)
    res["synthetic_step"] = {"split_within_one_year_of_truth": int(hits), "of": 200, "mean_delta": float(np.mean(dl)), "pass": p}
    ok &= p
    print(f"verify 2 synthetic step: split within one year in {hits}/200, mean Delta {np.mean(dl):.3f} (imposed 1.0)  pass {p}", flush=True)
    res["passed"] = bool(ok)
    return res


def forced_models():
    """One member per model with historical + ssp245 (r1i1p1f1 if present, else the first in sorted order)."""
    mem = {}
    for p in sorted(g20.ED.glob("*__historical.nc")):
        model, member = p.name.split("__")[:2]
        if (g20.ED / f"{model}__{member}__ssp245.nc").exists():
            mem.setdefault(model, []).append(member)
    return {m: ("r1i1p1f1" if "r1i1p1f1" in v else sorted(v)[0]) for m, v in mem.items()}


def main():
    OD.mkdir(parents=True, exist_ok=True)
    obs, _ = g20.load_obs()
    ctl = control_files()
    res = {"verification": verify(ctl, obs)}
    if not res["verification"]["passed"]:
        (OD / "shift.json").write_text(json.dumps(res, indent=1, default=float))
        raise SystemExit("VERIFY FAILED: no shift statistic computed for a model")
    print("VERIFY PASSED", flush=True)
    # ---- observed
    O = {}
    for bn, b in BANDS.items():
        yr, a = annual(g20.band_mean(obs["rsutcs"] - obs["rsut"], obs["latb"], b), obs["year"])
        sel = (yr >= Y0) & (yr <= Y1)
        assert sel.sum() == NY
        d_, m_, k_ = shift_stats(a[sel])
        O[bn] = {"delta": d_, "M": m_, "split_year": int(yr[sel][k_]), "annual_anomaly_vs_2004_2015": (a[sel] - a[sel][:12].mean()).tolist()}
        print(f"observed {bn}: Delta {d_:+.3f}  M {m_:+.3f}  first year of the later segment {O[bn]['split_year']}", flush=True)
    res["observed"] = O
    # ---- control runs
    C = {"per_model": {}}
    pooled = {bn: {"delta": [], "M": []} for bn in BANDS}
    joint, nwin = 0, 0
    for m, bands in ctl.items():
        n = min(bands["40-60S"].size, 500 * 12) // 12
        ann = {bn: bands[bn][:n * 12].reshape(n, 12).mean(1) for bn in BANDS}
        st = {bn: [shift_stats(ann[bn][s:s + NY]) for s in range(0, n - NY + 1, 10)] for bn in BANDS}
        pm = {}
        for bn in BANDS:
            dd = np.array([x[0] for x in st[bn]]); mm = np.array([x[1] for x in st[bn]])
            pooled[bn]["delta"].append(dd); pooled[bn]["M"].append(mm)
            pm[bn] = {"n_windows": int(mm.size), "share_M_ge_obs": float((mm >= O[bn]["M"]).mean()), "share_delta_ge_obs": float((dd >= O[bn]["delta"]).mean()),
                      "n_M_ge_obs": int((mm >= O[bn]["M"]).sum()), "sd_annual": float(ann[bn].std(ddof=1)), "max_M": float(mm.max())}
        both = np.array([a[1] >= O["40-60S"]["M"] and b[1] >= O["40-60N"]["M"] for a, b in zip(st["40-60S"], st["40-60N"])])
        joint += int(both.sum()); nwin += both.size
        C["per_model"][m] = pm
    for bn in BANDS:
        mm = np.concatenate(pooled[bn]["M"]); dd = np.concatenate(pooled[bn]["delta"])
        sh = [C["per_model"][m][bn]["share_M_ge_obs"] for m in C["per_model"]]
        nex = {m: C["per_model"][m][bn]["n_M_ge_obs"] for m in C["per_model"]}
        tot = sum(nex.values())
        top = max(nex, key=nex.get)
        C[bn] = {"n_windows": int(mm.size), "p_M": float((mm >= O[bn]["M"]).mean()), "p_delta": float((dd >= O[bn]["delta"]).mean()),
                 "per_model_share_median": float(np.median(sh)), "per_model_share_range": [float(min(sh)), float(max(sh))],
                 "n_exceedances": int(tot), "largest_single_model": top, "largest_single_model_share_of_exceedances": float(nex[top] / tot) if tot else None,
                 "one_model_gives_more_than_half": bool(tot > 0 and nex[top] / tot > 0.5),
                 "verdict": "outside control variability" if (mm >= O[bn]["M"]).mean() < 0.05 else "within control variability"}
        print(f"control {bn}: windows {mm.size}  p_M {C[bn]['p_M']:.4f}  p_Delta {C[bn]['p_delta']:.4f}  per-model share median {C[bn]['per_model_share_median']:.4f} "
              f"range {C[bn]['per_model_share_range']}  exceedances {tot} (largest: {top} {nex[top]})  {C[bn]['verdict']}", flush=True)
    C["both_bands_same_window"] = {"n": joint, "of": nwin, "share": joint / nwin}
    print(f"control, both bands in the same window: {joint} of {nwin}", flush=True)
    res["control"] = C
    # ---- forced runs
    F = {"models": {}, "dropped": {}}
    for model, member in forced_models().items():
        d, defects = g20.load_member(model, member, "ssp245")
        if d is None or defects:
            F["dropped"][model] = defects; continue
        r = {"member": member}
        for bn, b in BANDS.items():
            yr, a = annual(g20.band_mean(d["rsutcs"] - d["rsut"], d["latb"], b), d["year"])
            sel = (yr >= Y0) & (yr <= Y1)
            if sel.sum() != NY:
                r = None; F["dropped"][model] = [f"{int(sel.sum())} full years in {Y0}-{Y1}"]; break
            d_, m_, k_ = shift_stats(a[sel])
            r[bn] = {"delta": d_, "M": m_, "split_year": int(yr[sel][k_])}
        if r:
            F["models"][model] = r
    for bn in BANDS:
        dd = np.array([v[bn]["delta"] for v in F["models"].values()]); mm = np.array([v[bn]["M"] for v in F["models"].values()])
        n = dd.size; ci = 1.96 * dd.std(ddof=1) / np.sqrt(n)
        F[bn] = {"n_models": int(n), "n_M_ge_obs": int((mm >= O[bn]["M"]).sum()), "n_delta_ge_obs": int((dd >= O[bn]["delta"]).sum()),
                 "models_M_ge_obs": [m for m, v in F["models"].items() if v[bn]["M"] >= O[bn]["M"]],
                 "mean_delta": float(dd.mean()), "ci95": float(ci), "sd_delta": float(dd.std(ddof=1)),
                 "verdict": "no forced shift" if dd.mean() + ci < 0.5 * O[bn]["delta"] else "a forced shift is not excluded"}
        print(f"forced {bn}: models {n}  M >= obs: {F[bn]['n_M_ge_obs']} {F[bn]['models_M_ge_obs']}  Delta >= obs: {F[bn]['n_delta_ge_obs']}  "
              f"mean Delta {dd.mean():+.3f} +- {ci:.3f} (obs {O[bn]['delta']:+.3f})  {F[bn]['verdict']}", flush=True)
    both = [m for m, v in F["models"].items() if v["40-60S"]["M"] >= O["40-60S"]["M"] and v["40-60N"]["M"] >= O["40-60N"]["M"]]
    F["both_bands"] = both
    print(f"forced, both bands: {len(both)} {both}; dropped {list(F['dropped'])}", flush=True)
    res["forced"] = F
    res["approach_wrong"] = {"southern_split_outside_2014_2018": bool(not (2014 <= O["40-60S"]["split_year"] <= 2018)),
                             "one_model_gives_more_than_half_south": C["40-60S"]["one_model_gives_more_than_half"]}
    (OD / "shift.json").write_text(json.dumps(res, indent=1, default=float))
    runlog.write(OD, {"inputs": ["data/raw/ceres_ebaf_ed4.2.1", "data/extract/cmip6_sw_zonal", "outputs/g20/cmip6_bands.json"]})
    print("wrote", OD / "shift.json", flush=True)


if __name__ == "__main__":
    main()
