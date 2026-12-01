"""G67 (docs/analysis_plan.md, pre-registered 2026-11-18T19:29:19Z): does OMI (Aura, collection 4) show the 2015-16 southern darkening?

Stages (.venv/bin/python scripts/southern_shift/g67_omi_step.py fetch | power | run):
  fetch  OMTO3d.004 daily files 2007-2022 from GES DISC (Earthdata token) into data/extract/omto3d/ (kept, read-only); monthly band means
         of RadiativeCloudFraction (valid, SZA < 80) and viewing zenith -> outputs/g67/monthly.csv (+ valid-day counts).
  power  registered gate on 2007-2014 only.
  run    steps, decision, controls -> outputs/g67/result.json.
"""
import json, os, re, sys, time, urllib.request, warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g35_independent_step as g35  # noqa: E402
from darkening.config import ROOT, OUT, secret  # noqa: E402
from darkening.grids import land_fraction_1deg  # noqa: E402
from darkening.stats import zone_weights  # noqa: E402
from darkening import runlog  # noqa: E402

OD = OUT / "g67"
RAWD = ROOT / "data" / "extract" / "omto3d"
BASE = "https://acdisc.gesdisc.eosdis.nasa.gov/data/Aura_OMI_Level3/OMTO3d.004/"
YEARS = range(2007, 2023)
BEFORE, AFTER = ("2011-01", "2014-12"), ("2017-01", "2019-12")
SEED, NSIM, HW_LIM = 20261124, 2000, 0.5
GROUP = "HDFEOS/GRIDS/OMI Column Amount O3/Data Fields/"


def get(u, binary=False):
    tok = secret("EARTHDATA_TOKEN")
    for a in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(u, headers={"Authorization": "Bearer " + tok}), timeout=180) as r:
                b = r.read()
            return b if binary else b.decode("utf8", "ignore")
        except Exception as e:  # noqa
            last = e; time.sleep(10 * (a + 1))
    raise last


def one(args):
    y, fn = args
    p = RAWD / str(y) / fn
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        b = get(BASE + f"{y}/{fn}", True)
        tmp = p.with_suffix(".part"); tmp.write_bytes(b); os.replace(tmp, p)
    return p


def lat_ascending(f):
    sm = f["HDFEOS INFORMATION/StructMetadata.0"][()].decode() if isinstance(f["HDFEOS INFORMATION/StructMetadata.0"][()], bytes) else str(f["HDFEOS INFORMATION/StructMetadata.0"][()])
    ul = re.search(r"UpperLeftPointMtrs=\(([-\d.]+),([-\d.]+)\)", sm); lr = re.search(r"LowerRightMtrs=\(([-\d.]+),([-\d.]+)\)", sm)
    return float(ul.group(2)) < float(lr.group(2)), sm[:0]


def fetch():
    import h5py
    OD.mkdir(parents=True, exist_ok=True)
    tasks = []
    for y in YEARS:
        fs = sorted(set(re.findall(r'href="(OMI-Aura_L3-OMTO3d_[^"]+\.he5)"', get(BASE + f"{y}/"))))
        tasks += [(y, f) for f in fs]
    print("files:", len(tasks), flush=True)
    with ThreadPoolExecutor(8) as ex:
        paths = list(ex.map(one, tasks))
    lf = land_fraction_1deg().values
    lat = np.arange(-89.5, 90, 1.0); assert lf.shape == (180, 360)
    w = zone_weights(xr.DataArray(lat, dims="lat")).values[:, None] * np.ones((1, 360))
    oc = lf < 0.5
    masks = {"S": oc & ((lat >= -60) & (lat <= -40))[:, None], "T": oc & ((lat >= -20) & (lat <= 20))[:, None], "N": oc & ((lat >= 40) & (lat <= 60))[:, None]}
    acc = {}
    orient = None
    for p in paths:
        d = re.search(r"OMTO3d_(\d{4})m(\d{2})(\d{2})", p.name); ym = f"{d.group(1)}-{d.group(2)}"
        with h5py.File(p, "r") as f:
            if orient is None:
                orient = lat_ascending(f)[0]
            g = f[GROUP]
            def rd(n):
                x = g[n][()].astype(np.float64); mv = g[n].attrs["MissingValue"][0]
                x[(x == mv) | (x < -1e29)] = np.nan
                return x if orient else x[::-1]
            rcf, sza, vza = rd("RadiativeCloudFraction"), rd("SolarZenithAngle"), rd("ViewingZenithAngle")
        ok = np.isfinite(rcf) & np.isfinite(sza) & (sza < 80)
        a = acc.setdefault(ym, {"rs": np.zeros((180, 360)), "n": np.zeros((180, 360)), "vs": np.zeros((180, 360)), "days": 0})
        a["rs"] += np.where(ok, rcf, 0); a["vs"] += np.where(ok, vza, 0); a["n"] += ok; a["days"] += 1
    rows = {}
    for ym, a in sorted(acc.items()):
        with np.errstate(invalid="ignore"):
            r = a["rs"] / np.where(a["n"] > 0, a["n"], np.nan); v = a["vs"] / np.where(a["n"] > 0, a["n"], np.nan)
        row = {"days": a["days"]}
        for k, m in masks.items():
            okc = m & np.isfinite(r)
            row[f"rcf_{k}"] = float((r * w)[okc].sum() / w[okc].sum()) if okc.any() else np.nan
            row[f"vza_{k}"] = float((v * w)[okc].sum() / w[okc].sum()) if okc.any() else np.nan
            row[f"cover_{k}"] = float(w[okc].sum() / w[m].sum())
        rows[ym] = row
    pd.DataFrame(rows).T.to_csv(OD / "monthly.csv")
    (OD / "fetch.json").write_text(json.dumps({"files": len(paths), "lat_ascending_in_file": bool(orient), "years": [YEARS.start, YEARS.stop - 1]}, indent=1))
    runlog.write(OD / "fetch_log", {"inputs": ["GES DISC OMTO3d.004"]}, {"stage": "fetch"})


def series(df, col, months):
    return np.array([df[col].get(m, np.nan) for m in months], float)


def dse(months, v):
    v = v.copy(); mon = np.array([int(m[5:]) for m in months])
    for k in range(1, 13):
        s = (mon == k) & np.isfinite(v)
        if s.any():
            v[mon == k] -= v[s].mean()
    return v


def months(a, b):
    return [str(p) for p in pd.period_range(a, b, freq="M")]


def power():
    df = pd.read_csv(OD / "monthly.csv", index_col=0)
    pre = months("2007-01", "2014-12"); x = series(df, "rcf_S", pre); rel = 100 * x / np.nanmean(x)
    d = dse(pre, rel); ok = np.isfinite(d)
    sd = float(np.nanstd(d[ok], ddof=12)); r1 = float(max(np.corrcoef(d[:-1][ok[:-1] & ok[1:]], d[1:][ok[:-1] & ok[1:]])[0, 1], 0))
    rng = np.random.default_rng(SEED); nb, na, gap = 48, 36, 24; hws = []
    for _ in range(NSIM):
        e = rng.standard_normal(nb + gap + na); y = np.empty_like(e); y[0] = e[0]
        for i in range(1, e.size):
            y[i] = r1 * y[i - 1] + np.sqrt(1 - r1 ** 2) * e[i]
        y *= sd; hws.append(g35.step(y[:nb], y[nb + gap:])["ci95"])
    out = {"sd_pct": sd, "lag1": r1, "median_halfwidth_pct": float(np.median(hws)), "limit": HW_LIM, "run_allowed": bool(np.median(hws) <= HW_LIM)}
    (OD / "power.json").write_text(json.dumps(out, indent=1)); print(out)
    runlog.write(OD / "power_log", {"inputs": ["outputs/g67/monthly.csv"]}, {"stage": "power", "seed": SEED})


def run():
    pw = json.loads((OD / "power.json").read_text())
    if not pw["run_allowed"]:
        raise SystemExit("G67 run refused: power gate failed")
    df = pd.read_csv(OD / "monthly.csv", index_col=0)
    win = months(*BEFORE) + months(*AFTER); isb = np.array([m <= BEFORE[1] for m in win])
    res = {"verification": {}, "bands": {}}
    res["verification"]["v1_mean_rcf_S_2011_2019"] = float(np.nanmean(series(df, "rcf_S", months("2011-01", "2019-12"))))
    res["verification"]["v2_min_days_in_windows"] = int(np.nanmin(series(df, "days", win)))
    for b in ("S", "T", "N"):
        x = series(df, f"rcf_{b}", win); rel = 100 * x / np.nanmean(x[isb]); d = dse(win, rel)
        st = g35.step(d[isb], d[~isb])
        v = series(df, f"vza_{b}", win); vst = float(np.nanmean(v[~isb]) - np.nanmean(v[isb]))
        res["bands"][b] = {"rel_step_pct": st["step"], "ci95": st["ci95"], "mean_rcf_before": float(np.nanmean(x[isb])), "vza_step_deg": vst,
                           "v3_vza_flag": bool(abs(vst) > 2)}
    s = res["bands"]["S"]; lo, hi = s["rel_step_pct"] - s["ci95"], s["rel_step_pct"] + s["ci95"]
    res["verification"]["v1_pass"] = bool(0.3 <= res["verification"]["v1_mean_rcf_S_2011_2019"] <= 0.8)
    res["verification"]["v2_pass"] = bool(res["verification"]["v2_min_days_in_windows"] >= 20)
    res["decision"] = ("OMI shows the southern darkening" if hi < 0 and s["rel_step_pct"] <= -0.5 else
                       "OMI shows no darkening of that size" if lo > -0.5 else "undetermined")
    res["ceres_g60"] = {"S": [-1.06, 0.43], "T": [-1.09, 0.68], "N": [-0.58, 0.65]}
    (OD / "result.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))
    runlog.write(OD, {"inputs": ["outputs/g67/monthly.csv", "outputs/g67/power.json"]}, {"stage": "run"})


def ebaf_lnalb():
    """Monthly 100 x ln(band-mean reflected / band-mean solar), EBAF, same 1-degree ocean masks; cached to outputs/g67/ebaf_lnalb.csv."""
    cp = OD / "ebaf_lnalb.csv"
    if cp.exists():
        return pd.read_csv(cp, index_col=0)
    d = xr.open_dataset(ROOT / "data" / "raw" / "ceres_ebaf_ed4.2.1" / "CERES_EBAF_Edition4.2.1_200003-202605.nc")
    lat = d.lat.values; lf = land_fraction_1deg().values; oc = lf < 0.5
    w = zone_weights(xr.DataArray(lat, dims="lat")).values[:, None] * np.ones((1, 360))
    masks = {"S": oc & ((lat >= -60) & (lat <= -40))[:, None], "T": oc & ((lat >= -20) & (lat <= 20))[:, None], "N": oc & ((lat >= 40) & (lat <= 60))[:, None]}
    sw, so = d.toa_sw_all_mon.values, d.solar_mon.values
    t = pd.DatetimeIndex(d.time.values); idx = [f"{x.year}-{x.month:02d}" for x in t]
    out = {k: 100 * np.log(np.nansum(sw * np.where(m, w, 0)[None], (1, 2)) / np.nansum(so * np.where(m, w, 0)[None], (1, 2))) for k, m in masks.items()}
    df = pd.DataFrame(out, index=idx); df.to_csv(cp); return df


def paired(b, fit_months):
    om = pd.read_csv(OD / "monthly.csv", index_col=0); eb = ebaf_lnalb()
    allm = months("2007-01", "2019-12")
    o = series(om, f"rcf_{b}", allm); o = 100 * o / np.nanmean(o); o = dse(allm, o)
    c = dse(allm, series(eb, b, allm))
    fm = np.isin(allm, fit_months)
    ok = fm & np.isfinite(o) & np.isfinite(c)
    X = np.column_stack([np.ones(ok.sum()), c[ok]]); beta, res, *_ = np.linalg.lstsq(X, o[ok], rcond=None)
    r = o[ok] - X @ beta; s2 = r @ r / (ok.sum() - 2); se = np.sqrt(s2 * np.linalg.inv(X.T @ X)[1, 1])
    return allm, o, c, float(beta[1]), float(1.96 * se)


def power_b():
    pre = months("2007-01", "2014-12")
    allm, o, c, s, sci = paired("S", pre)
    p = o - s * c; sel = np.isin(allm, pre); x = p[sel]; ok = np.isfinite(x)
    sd = float(np.nanstd(x[ok], ddof=1)); r1 = float(max(np.corrcoef(x[:-1][ok[:-1] & ok[1:]], x[1:][ok[:-1] & ok[1:]])[0, 1], 0))
    rng = np.random.default_rng(20261125); nb, na, gap = 48, 36, 24; hws = []
    for _ in range(NSIM):
        e = rng.standard_normal(nb + gap + na); y = np.empty_like(e); y[0] = e[0]
        for i in range(1, e.size):
            y[i] = r1 * y[i - 1] + np.sqrt(1 - r1 ** 2) * e[i]
        y *= sd; hws.append(g35.step(y[:nb], y[nb + gap:])["ci95"])
    lim = 0.5 * abs(s) * 1.0
    out = {"slope_s": s, "slope_ci95": sci, "sd_p_pct": sd, "lag1": r1, "median_halfwidth_pct": float(np.median(hws)), "limit": lim,
           "run_allowed": bool(np.median(hws) <= lim)}
    (OD / "power_b.json").write_text(json.dumps(out, indent=1)); print(out)
    runlog.write(OD / "power_b_log", {"inputs": ["outputs/g67/monthly.csv", "data/raw/ceres_ebaf_ed4.2.1"]}, {"stage": "power_b", "seed": 20261125})


def run_b():
    pw = json.loads((OD / "power_b.json").read_text())
    if not pw["run_allowed"]:
        raise SystemExit("G67b run refused: power gate failed")
    pre = months("2007-01", "2014-12"); res = {"bands": {}}
    for b in ("S", "T", "N"):
        allm, o, c, s, sci = paired(b, pre)
        p = o - s * c
        isb = np.isin(allm, months(*BEFORE)); isa = np.isin(allm, months(*AFTER))
        dc, do, dp = g35.step(c[isb], c[isa]), g35.step(o[isb], o[isa]), g35.step(p[isb], p[isa])
        den = s * dc["step"]; f = 1 - dp["step"] / den; fci = dp["ci95"] / abs(den)
        res["bands"][b] = {"s": s, "s_ci95": sci, "dc": dc, "do": do, "dp": dp, "f": f, "f_ci95": fci}
    S = res["bands"]["S"]
    v1 = S["dc"]["step"]; res["v1_dc_vs_g60"] = {"here": v1, "g60": -1.06, "pass": bool(abs(v1 + 1.06) <= 0.05)}
    if (S["dc"]["step"] - S["dc"]["ci95"] <= 0 <= S["dc"]["step"] + S["dc"]["ci95"]) or (S["s"] - S["s_ci95"] <= 0):
        dec = "no test"
    elif S["f"] - S["f_ci95"] > 0.5:
        dec = "OMI confirms the southern step (at least half)"
    elif S["f"] + S["f_ci95"] < 0.5:
        dec = "OMI does not confirm it"
    else:
        dec = "undetermined"
    res["decision"] = dec
    (OD / "result_b.json").write_text(json.dumps(res, indent=1, default=float))
    for b, r in res["bands"].items():
        print(b, "s %.2f±%.2f dc %+.2f±%.2f do %+.2f±%.2f dp %+.2f±%.2f f %.2f±%.2f" % (r["s"], r["s_ci95"], r["dc"]["step"], r["dc"]["ci95"], r["do"]["step"], r["do"]["ci95"], r["dp"]["step"], r["dp"]["ci95"], r["f"], r["f_ci95"]))
    print("v1", res["v1_dc_vs_g60"], "decision:", dec)
    runlog.write(OD / "run_b_log", {"inputs": ["outputs/g67/monthly.csv", "outputs/g67/ebaf_lnalb.csv"]}, {"stage": "run_b"})


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    st = sys.argv[1] if len(sys.argv) > 1 else ""
    {"fetch": fetch, "power": power, "run": run, "power_b": power_b, "run_b": run_b}.get(st, lambda: (_ for _ in ()).throw(SystemExit("usage: g67_omi_step.py fetch|power|run")))()
