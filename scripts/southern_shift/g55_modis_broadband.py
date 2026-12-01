"""G55 (docs/analysis_plan.md, pre-registered 2026-11-17): is the 40-60 S darkening in an independently calibrated radiometer
(MODIS, narrow-to-broadband) viewing the same CERES footprint at the same instant?

Stages (.venv/bin/python scripts/southern_shift/g55_modis_broadband.py verify | train | power | run):
  verify  reduction check: one raw SSF granule re-downloaded and every kept footprint compared with the stored day file and
          with an independent re-derivation of the selection (outputs/g55/verify.json). Needs EARTHDATA_TOKEN.
  train   per satellite, frozen model fitted on 2007-2012 footprints: ln L_SW(unfiltered) = b0 + sum_i b_i ln L_i (six MODIS
          radiances) in classes of SZA (10 deg) x VZA (10 deg) x relative azimuth (30 deg, folded to 0-180) x cloud cover
          (0-1, 1-99, 99-100 %); also six single-band models (each band alone, same classes) for the per-band diagnostic.
          Reports R^2 and rms by class; applies the frozen model to 2007-2014; mean q in 2013-2014 (out of sample).
          Writes outputs/g55/model_{sat}.npz (+ sha256 in train.json), train.json, monthly_q_train_{sat}.json.
  power   registered power check on the combined (Terra+Aqua) 40-60 S series: monthly residual sd and lag-1 of q from
          2007-2014, 2 000 simulated series on the real primary design, median half-width of the trend (<= 0.3 %/dec) and
          step (<= 0.5 %) intervals -> outputs/g55/power.json (run_allowed).
  run     refuses unless verify and train passed and power.run_allowed; applies the frozen models to every day file,
          trend/step tests, decisions, falsifier checks, per-band q diagnostics -> outputs/g55/result.json.

Implementation choices where the registration is silent (all fixed before any 2013+ data were examined):
  * q = ln L_CERES - ln L_hat_MODIS per footprint; q x 100 is a percent of reflected SW radiance.
  * cloud cover = 100 - 'All subpixel clear area percent coverage'; footprints without it are dropped.
  * relative azimuth is folded to 0-180 deg (raa -> min(raa, 360 - raa)).
  * classes with < NMIN training footprints use the model of the same class pooled over RAA, then over RAA and VZA, then over
    all SZA/VZA/RAA at the same cloud-cover class; the pooling level per class is stored.
  * Terra's sixth channel is 1.64 um (SSF Terra carries no 2.13 um); Aqua's is 2.13 um.
  * trend and step: OLS on deseasonalised monthly means (calendar-month climatology of the fitted period), lag-1 of residuals
    between consecutive present months, floored at 0, n_eff = n (1 - r1)/(1 + r1), t interval on n_eff - p degrees of freedom.
  * W m-2 conversion: percent x mean TOA SW flux (CERES 'TOA SW flux - upwards') of the band's footprints over the fitted period / 100.
  * 'Terra and Aqua combined' = mean of the two deseasonalised monthly series over months present in both (to 2019-12).
  * power: residual sd uses the 2007-2014 calendar-month climatology with a sqrt(n/(n-12)) degrees-of-freedom correction.
"""
import hashlib, json, os, sys, time, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import xarray as xr
from scipy import stats as sps

from darkening.config import ROOT
from darkening import runlog

OD = ROOT / "outputs" / "g55"
DATA = ROOT / "data" / "extract"
SATS = ("terra", "aqua")
BANDS = {"S4060": (-60.0, -40.0), "T2020": (-20.0, 20.0), "N4060": (40.0, 60.0)}
BNAMES = list(BANDS)
CH = ["img_0469", "img_0555", "img_0645", "img_0858", "img_1240", "img_swir"]
TRAIN_Y, OOS_Y = range(2007, 2013), (2013, 2014)
PRIMARY_END = {"terra": "2019-12", "aqua": "2021-12", "combined": "2019-12"}
START = {"terra": "2000-03", "aqua": "2002-07"}
NMIN, NCLS = 500, 8 * 6 * 6 * 3
STEP_AT = "2016-01"
SEED, NSIM = 20261117, 2000
TREND_LIM, STEP_LIM, TREND_BIG, STEP_BIG = 0.3, 0.5, 0.35, 0.5
AREA_W = np.array([np.sin(np.radians(60)) - np.sin(np.radians(40)), 2 * np.sin(np.radians(20)), np.sin(np.radians(60)) - np.sin(np.radians(40))])
# Clarification (1), docs/analysis_plan.md "G55 clarification before the run" (2026-11-18): months with no granule at the source
# (every day re-queried in CMR, 0 granules) are missing months, not an incomplete fetch. Nothing else is accepted.
SOURCE_ABSENT = {"terra": {"2006-01", "2006-02"}, "aqua": {"2016-02"}}
CODE_NOTE_PCT = 0.5   # clarification (2): a code step with CI excluding 0 and |step| > 0.5 % triggers the note
PI_W = -0.109   # global MODIS - CERES difference of Loeb et al., CERES Science Team Meeting, Oct 2026 (flux positive down) = CERES - MODIS reflected, the q convention


# ---------------------------------------------------------------------------------------------- data
def day_files(sat, years=None):
    fs = sorted((DATA / f"ssf_allfp_{sat}").glob("[12]*/ssf_allfp_*_*.nc"))
    return [f for f in fs if years is None or int(f.parent.name) in years]


def read_day(path):
    """Footprint arrays of one day file: ln radiances X (n,6), y = ln sw_rad, class id, band id (-1 none), flux."""
    with xr.open_dataset(path) as d:
        if "fp" not in d.dims or d.sizes["fp"] == 0:
            return None
        g = {k: d[k].values.astype(np.float64) for k in ["lat", "sza", "vza", "raa", "sw_rad", "sw_flux", "clear"] + CH}
    X = np.log(np.column_stack([g[c] for c in CH])); y = np.log(g["sw_rad"])
    cc = 100.0 - g["clear"]
    raf = np.minimum(g["raa"], 360.0 - g["raa"])
    ok = np.isfinite(X).all(1) & np.isfinite(y) & np.isfinite(cc)
    cov = np.where(cc < 1, 0, np.where(cc >= 99, 2, 1))
    cls = ((np.clip(g["sza"] // 10, 0, 7).astype(int) * 6 + np.clip(g["vza"] // 10, 0, 5).astype(int)) * 6
           + np.clip(raf // 30, 0, 5).astype(int)) * 3 + cov
    band = np.full(len(y), -1)
    for i, (lo, hi) in enumerate(BANDS.values()):
        band[(g["lat"] >= lo) & (g["lat"] <= hi)] = i
    ok &= band >= 0
    return X[ok], y[ok], cls[ok], band[ok], g["sw_flux"][ok]


def day_gram(path):
    r = read_day(path)
    G = np.zeros((NCLS, 8, 8))
    if r is None:
        return G
    X, y, cls, _, _ = r
    Z = np.column_stack([np.ones(len(y)), X, y])
    for i in range(8):
        for j in range(i, 8):
            G[:, i, j] = np.bincount(cls, weights=Z[:, i] * Z[:, j], minlength=NCLS)
            G[:, j, i] = G[:, i, j]
    return G


def _pool_groups():
    """For each class c = ((s*6+v)*6+r)*3+k, the class indices pooled at levels 1 (over r), 2 (over v, r), 3 (over s, v, r)."""
    c = np.arange(NCLS); k = c % 3; r = (c // 3) % 6; v = (c // 18) % 6; s = c // 108
    lv1 = [np.flatnonzero((s == s[i]) & (v == v[i]) & (k == k[i])) for i in c]
    lv2 = [np.flatnonzero((s == s[i]) & (k == k[i])) for i in c]
    lv3 = [np.flatnonzero(k == k[i]) for i in c]
    return lv1, lv2, lv3


def solve_models(G):
    """Per class: full 6-band coefficients (7: b0, b1..b6) and six single-band (b0, b1) from the Gram matrix, with pooling."""
    lv = _pool_groups()
    B = np.zeros((NCLS, 7)); Bs = np.zeros((NCLS, 6, 2)); level = np.zeros(NCLS, int)
    for c in range(NCLS):
        for L, g in enumerate([[c]] + [l[c] for l in lv]):
            Gc = G[g].sum(0)
            if Gc[0, 0] >= NMIN:
                break
        level[c] = L
        B[c] = np.linalg.lstsq(Gc[:7, :7], Gc[:7, 7], rcond=1e-12)[0]
        for j in range(6):
            idx = [0, j + 1]
            Bs[c, j] = np.linalg.lstsq(Gc[np.ix_(idx, idx)], Gc[idx, 7], rcond=1e-12)[0]
    return B, Bs, level


def fit_stats(G, B, Bs):
    """R^2 and rms (ln units) of each class's own training data under the frozen coefficients (own class's Gram matrix)."""
    n = G[:, 0, 0]; yy = G[:, 7, 7]; sy = G[:, 0, 7]
    ssr = []
    ssr.append(yy - 2 * np.einsum("ci,ci->c", B, G[:, :7, 7]) + np.einsum("ci,cij,cj->c", B, G[:, :7, :7], B))
    for j in range(6):
        idx = [0, j + 1]; b = Bs[:, j]
        ssr.append(yy - 2 * np.einsum("ci,ci->c", b, G[:, idx, 7]) + np.einsum("ci,cij,cj->c", b, G[:, idx][:, :, idx], b))
    ssr = np.array(ssr)
    tss = yy - sy ** 2 / np.maximum(n, 1)
    return n, ssr, tss


def apply_day(args):
    path, mpath = args
    r = read_day(path)
    out = np.zeros((3, 7, 3)); flux = np.zeros((3, 2))
    if r is None:
        return out, flux
    m = np.load(mpath); B, Bs = m["B"], m["Bs"]
    X, y, cls, band, fl = r
    qs = [y - (B[cls, 0] + (X * B[cls, 1:]).sum(1))] + [y - (Bs[cls, j, 0] + Bs[cls, j, 1] * X[:, j]) for j in range(6)]
    for mi, q in enumerate(qs):
        out[:, mi, 0] = np.bincount(band, weights=q, minlength=3); out[:, mi, 1] = np.bincount(band, weights=q * q, minlength=3)
        out[:, mi, 2] = np.bincount(band, minlength=3)
    f = np.isfinite(fl)
    flux[:, 0] = np.bincount(band[f], weights=fl[f], minlength=3); flux[:, 1] = np.bincount(band[f], minlength=3)
    return out, flux


def monthly(sat, years, mpath, workers=8):
    """Monthly aggregates {YYYY-MM: {'q': (3,7,3) sum,sumsq,n ; 'flux': (3,2); 'ndays': (3,)}} for the day files of `years`."""
    fs = day_files(sat, years)
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(apply_day, [(f, str(mpath)) for f in fs], chunksize=4))
    mo = {}
    for f, (q, fl) in zip(fs, res):
        ym = f.name.split("_")[-1][:4] + "-" + f.name.split("_")[-1][4:6]
        a = mo.setdefault(ym, {"q": np.zeros((3, 7, 3)), "flux": np.zeros((3, 2)), "ndays": np.zeros(3)})
        a["q"] += q; a["flux"] += fl; a["ndays"] += (q[:, 0, 2] > 0)
    return mo


def mo_json(mo):
    return {ym: {"q_mean_pct": {b: [(100 * a["q"][i, m, 0] / a["q"][i, m, 2]) if a["q"][i, m, 2] else None for m in range(7)] for i, b in enumerate(BNAMES)},
                 "q_sd_pct": {b: [(100 * np.sqrt(max(a["q"][i, m, 1] / a["q"][i, m, 2] - (a["q"][i, m, 0] / a["q"][i, m, 2]) ** 2, 0))) if a["q"][i, m, 2] else None for m in range(7)] for i, b in enumerate(BNAMES)},
                 "n": {b: int(a["q"][i, 0, 2]) for i, b in enumerate(BNAMES)},
                 "flux_mean": {b: (a["flux"][i, 0] / a["flux"][i, 1]) if a["flux"][i, 1] else None for i, b in enumerate(BNAMES)},
                 "ndays": {b: int(a["ndays"][i]) for i, b in enumerate(BNAMES)}} for ym, a in sorted(mo.items())}


# ---------------------------------------------------------------------------------------------- statistics
def months_between(a, b):
    return [f"{y}-{m:02d}" for y in range(int(a[:4]), int(b[:4]) + 1) for m in range(1, 13) if a <= f"{y}-{m:02d}" <= b]


def mi(ym):
    return int(ym[:4]) * 12 + int(ym[5:]) - 1


def deseason(months, v):
    """Remove the calendar-month climatology of the present values."""
    v = np.array(v, float); cm = np.array([int(m[5:]) for m in months]); out = v.copy()
    for k in range(1, 13):
        s = (cm == k) & np.isfinite(v)
        if s.any():
            out[cm == k] = v[cm == k] - v[s].mean()
    return out


def fit(months, v, step=False):
    """OLS of v on [1, t, (step at STEP_AT)]; slope per decade (x120), step in the units of v; intervals per the module header."""
    ok = np.isfinite(v)
    t = np.array([mi(m) for m in months], float)
    n = int(ok.sum())
    cols = [np.ones(len(t)), t - t[ok].mean()] + ([(t >= mi(STEP_AT)).astype(float)] if step else [])
    X = np.column_stack(cols)[ok]; yv = np.asarray(v, float)[ok]; tt = t[ok]
    beta = np.linalg.lstsq(X, yv, rcond=None)[0]; res = yv - X @ beta
    adj = np.diff(tt) == 1
    r1 = float(np.corrcoef(res[:-1][adj], res[1:][adj])[0, 1]) if adj.sum() > 5 and res.std() > 0 else 0.0
    r1 = max(r1, 0.0); neff = n * (1 - r1) / (1 + r1); p = X.shape[1]
    if neff <= p + 1:
        return {"n": n, "r1": r1, "n_eff": neff, "error": "n_eff too small"}
    s2 = (res @ res) / (neff - p); cov = s2 * np.linalg.inv(X.T @ X); tc = sps.t.ppf(0.975, neff - p)
    o = {"n": n, "r1": r1, "n_eff": float(neff), "slope_per_dec": float(beta[1] * 120), "slope_ci95": float(tc * np.sqrt(cov[1, 1]) * 120),
         "resid_sd": float(np.sqrt((res @ res) / (n - p)))}
    if step:
        o.update(step=float(beta[2]), step_ci95=float(tc * np.sqrt(cov[2, 2])))
    return o


def jload(p):
    return json.loads(Path(p).read_text())


def jdump(o):
    def d(x):
        if isinstance(x, (np.floating,)): return float(x)
        if isinstance(x, (np.integer,)): return int(x)
        if isinstance(x, np.ndarray): return x.tolist()
        raise TypeError(type(x))
    return json.dumps(o, indent=1, default=d)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""):
            h.update(c)
    return h.hexdigest()


def complete(sat, a, b):
    """Every day CMR listed for months a..b has a day file and a manifest entry (checked against the listing cache)."""
    lst = jload(DATA / f"ssf_allfp_{sat}" / f"CMR_LISTING_{a}_{b}_1-8-15-22.json")["by_day"]
    man = jload(DATA / f"ssf_allfp_{sat}" / "MANIFEST.json")
    miss = [d for d in lst if d not in man or not (DATA / f"ssf_allfp_{sat}" / d[:4] / f"ssf_allfp_{sat}_{d.replace('-', '')}.nc").exists()]
    return not miss, len(lst), miss


def complete_all(sat):
    """Every day of every listing cache (all fetch passes) has a day file and a manifest entry."""
    man = jload(DATA / f"ssf_allfp_{sat}" / "MANIFEST.json"); miss = []; nl = 0; listed_months = set()
    for lf in sorted((DATA / f"ssf_allfp_{sat}").glob("CMR_LISTING_*_1-8-15-22.json")):
        lst = jload(lf)["by_day"]; nl += len(lst)
        miss += [d for d in lst if d not in man or not (DATA / f"ssf_allfp_{sat}" / d[:4] / f"ssf_allfp_{sat}_{d.replace('-', '')}.nc").exists()]
        listed_months.update(d[:7] for d in lst)
    # review fix 2026-11-18: the listings must also cover every month of the registered period (START..2022-12)
    uncovered = [m for m in months_between(START[sat], "2022-12") if m not in listed_months and m not in SOURCE_ABSENT[sat]]
    miss += [f"{m} (no listing)" for m in uncovered]
    return not miss, nl, miss


# ---------------------------------------------------------------------------------------------- verify
def verify():
    """Independent re-reduction of one raw granule vs the stored day file (hour with the most footprints, Terra 2010-03-08
    and Aqua 2010-03-08)."""
    import urllib.request
    from pyhdf.SD import SD, SDC
    from darkening.config import secret
    res = {}
    for sat, short in (("terra", "CER_SSF_Terra-FM1-MODIS"), ("aqua", "CER_SSF_Aqua-FM3-MODIS")):
        lst = jload(DATA / f"ssf_allfp_{sat}" / "CMR_LISTING_2007-01_2014-12_1-8-15-22.json")["by_day"]["2010-03-08"]
        hh = "12"
        url = lst[hh]["url"]; tmp = OD / f"verify_{sat}.hdf.part"
        OD.mkdir(parents=True, exist_ok=True)
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"Authorization": "Bearer " + secret("EARTHDATA_TOKEN")}), timeout=180) as r, tmp.open("wb") as f:
                while c := r.read(1 << 22):
                    f.write(c)
            # independent derivation: python-level reads, no shared helper with darkening.ssf
            f = SD(str(tmp), SDC.READ)
            rd = lambda n: np.array(f.select(n).get(), dtype=np.float64)
            colat, lon, sza, vza, insol, swr = (rd(n) for n in ["Colatitude of CERES FOV at surface", "Longitude of CERES FOV at surface", "CERES solar zenith at surface",
                                                               "CERES viewing zenith at surface", "TOA Incoming Solar Radiation", "CERES SW radiance - upwards"])
            im, ad = rd("Mean imager radiances over full CERES FOV"), rd("Additional mean imager radiances over full CERES FOV")
            sidx, spct = np.array(f.select("Surface type index").get()), np.array(f.select("Surface type percent coverage").get(), float)
            f.end()
            lat = 90 - colat
            water = np.array([sum(p for s, p in zip(si, sp) if s == 17 and p <= 100) for si, sp in zip(sidx, spct)])
            ch = np.column_stack([im[:, 0], ad[:, 0], im[:, 1], im[:, 2], ad[:, 1], ad[:, 2]])
            good = lambda a: np.isfinite(a) & (np.abs(a) < 3e38)
            keep = np.array([bool(any(lo <= la <= hi for lo, hi in BANDS.values())) and w >= 99 and sz < 80 and vz < 60 and ins > 0 and good(s) and s > 0
                             and all(good(x) and x > 0 for x in c) for la, w, sz, vz, ins, s, c in zip(lat, water, sza, vza, insol, swr, ch)])
        finally:
            tmp.unlink(missing_ok=True)
        with xr.open_dataset(DATA / f"ssf_allfp_{sat}" / "2010" / f"ssf_allfp_{sat}_20100308.nc") as d:
            st = d.isel(fp=(d.hour.values == int(hh))).load()
        n_raw, n_st = int(keep.sum()), st.sizes["fp"]
        same = {"n_independent": n_raw, "n_stored": n_st}
        if n_raw == n_st and n_raw:
            for nm, arr in [("lat", lat[keep]), ("lon", lon[keep]), ("sza", sza[keep]), ("vza", vza[keep]), ("sw_rad", swr[keep])] + [(c, ch[keep, i]) for i, c in enumerate(CH)]:
                same[nm + "_maxabsdiff"] = float(np.max(np.abs(st[nm].values.astype(np.float64) - arr)))
        same["pass"] = bool(n_raw == n_st and n_raw > 0 and all(v < 1e-3 for k, v in same.items() if k.endswith("maxabsdiff")))
        same["granule"] = lst[hh]["title"]
        res[sat] = same
    res["pass"] = all(res[s]["pass"] for s in SATS)
    (OD / "verify.json").write_text(jdump(res)); print(jdump(res))
    runlog.write(OD / "verify_log", {"inputs": ["data/extract/ssf_allfp_terra", "data/extract/ssf_allfp_aqua"]}, {"stage": "verify"})


# ---------------------------------------------------------------------------------------------- train
def train(workers=8):
    out = {"nmin": NMIN, "train_years": list(TRAIN_Y), "oos_years": list(OOS_Y), "satellites": {}}
    for sat in SATS:
        ok, nl, miss = complete(sat, "2007-01", "2014-12")
        if not ok:
            raise SystemExit(f"G55 train refused: {sat} 2007-2014 incomplete, {len(miss)} of {nl} listed days missing (e.g. {miss[:3]})")
        t0 = time.time()
        with ProcessPoolExecutor(workers) as ex:
            G = sum(ex.map(day_gram, day_files(sat, TRAIN_Y), chunksize=4))
        B, Bs, level = solve_models(G)
        mp = OD / f"model_{sat}.npz"
        np.savez(mp, B=B, Bs=Bs, level=level, nmin=NMIN)
        n, ssr, tss = fit_stats(G, B, Bs)
        ntot = n.sum()
        def agg(sel):
            nn = n[sel].sum()
            return {"n": int(nn), "R2_full": float(1 - ssr[0, sel].sum() / tss[sel].sum()), "rms_pct_full": float(100 * np.sqrt(ssr[0, sel].sum() / nn)),
                    "R2_single_band": {CH[j]: float(1 - ssr[1 + j, sel].sum() / tss[sel].sum()) for j in range(6)},
                    "rms_pct_single_band": {CH[j]: float(100 * np.sqrt(ssr[1 + j, sel].sum() / nn)) for j in range(6)}}
        k = np.arange(NCLS) % 3; s = np.arange(NCLS) // 108
        cls_rows = [{"class": int(c), "sza_bin": int(c // 108), "vza_bin": int((c // 18) % 6), "raa_bin": int((c // 3) % 6), "cover": int(c % 3), "n": int(n[c]), "pool_level": int(level[c]),
                     "R2_full": float(1 - ssr[0, c] / tss[c]) if n[c] > 8 and tss[c] > 0 else None, "rms_pct_full": float(100 * np.sqrt(ssr[0, c] / n[c])) if n[c] > 0 else None}
                    for c in range(NCLS) if n[c] > 0]
        # frozen model applied to 2007-2014
        mo = monthly(sat, range(2007, 2015), mp, workers)
        (OD / f"monthly_q_train_{sat}.json").write_text(jdump(mo_json(mo)))
        oos = {}
        for b in BNAMES:
            for tag, yrs in (("in_sample_2007_2012", TRAIN_Y), ("out_of_sample_2013_2014", OOS_Y)):
                v = [100 * a["q"][BNAMES.index(b), 0, 0] / a["q"][BNAMES.index(b), 0, 2] for ym, a in mo.items() if int(ym[:4]) in yrs and a["q"][BNAMES.index(b), 0, 2] > 0]
                nfp = sum(a["q"][BNAMES.index(b), 0, 2] for ym, a in mo.items() if int(ym[:4]) in yrs)
                oos.setdefault(b, {})[tag] = {"mean_monthly_q_pct": float(np.mean(v)), "sd_monthly_q_pct": float(np.std(v, ddof=1)), "n_months": len(v), "n_footprints": int(nfp)}
        out["satellites"][sat] = {"model_sha256": sha(mp), "swir_um": 1.64 if sat == "terra" else 2.13, "n_train_footprints": int(ntot), "n_days_train": len(day_files(sat, TRAIN_Y)),
                                  "overall": agg(n > 0), "by_cover": {["0-1", "1-99", "99-100"][c]: agg(k == c) for c in range(3)},
                                  "by_sza_bin": {f"{10 * i}-{10 * i + 10}": agg(s == i) for i in range(8) if n[s == i].sum() > 0},
                                  "classes_pooled": {f"level{L}": int(((level == L) & (n > 0)).sum()) for L in range(4)},
                                  "footprints_in_pooled_classes": int(n[level > 0].sum()), "classes": cls_rows, "mean_q_pct": oos, "seconds": time.time() - t0}
        print(sat, "train done", agg(n > 0)["R2_full"], agg(n > 0)["rms_pct_full"], flush=True)
    worst = max(abs(out["satellites"][s]["mean_q_pct"][b]["out_of_sample_2013_2014"]["mean_monthly_q_pct"]) for s in SATS for b in BNAMES)
    out["falsifier_oos_gt_1pct"] = bool(worst > 1.0); out["worst_abs_oos_mean_q_pct"] = float(worst)
    out["train_complete"] = True
    (OD / "train.json").write_text(jdump(out))
    runlog.write(OD / "train_log", {"inputs": ["data/extract/ssf_allfp_terra", "data/extract/ssf_allfp_aqua"]}, {"stage": "train", "nmin": NMIN})


# ---------------------------------------------------------------------------------------------- power
def power():
    tr = jload(OD / "train.json")
    if not tr.get("train_complete"):
        raise SystemExit("G55 power refused: train not complete")
    ms_t = months_between("2007-01", "2014-12")
    ser = {}
    for sat in SATS:
        mo = jload(OD / f"monthly_q_train_{sat}.json")
        ser[sat] = np.array([mo[m]["q_mean_pct"]["S4060"][0] if m in mo and mo[m]["q_mean_pct"]["S4060"][0] is not None else np.nan for m in ms_t])
    des = {s: deseason(ms_t, ser[s]) for s in SATS}
    comb = np.nanmean(np.vstack([des["terra"], des["aqua"]]), 0)
    both = np.isfinite(des["terra"]) & np.isfinite(des["aqua"])
    comb = np.where(both, comb, np.nan)
    design = months_between(START["aqua"], PRIMARY_END["combined"])
    rng = np.random.default_rng(SEED)
    out = {"seed": SEED, "nsim": NSIM, "design_months": len(design), "thresholds": {"trend_pct_per_dec": TREND_LIM, "step_pct": STEP_LIM}, "series": {}}
    t = np.array([mi(m) for m in design], float); X = np.column_stack([np.ones(len(t)), t - t.mean(), (t >= mi(STEP_AT)).astype(float)])
    for name, v in [("combined", comb), ("terra", des["terra"]), ("aqua", des["aqua"])]:
        ok = np.isfinite(v)
        sd = float(np.nanstd(v[ok], ddof=0) * np.sqrt(ok.sum() / max(ok.sum() - 12, 1)))
        adj = ok[:-1] & ok[1:]
        r1 = float(max(np.corrcoef(v[:-1][adj], v[1:][adj])[0, 1], 0.0))
        e = rng.standard_normal((NSIM, len(design)))
        y = np.empty_like(e); y[:, 0] = e[:, 0]
        for i in range(1, len(design)):
            y[:, i] = r1 * y[:, i - 1] + np.sqrt(1 - r1 ** 2) * e[:, i]
        y *= sd
        hw = {"trend": [], "step": []}
        for p in (2, 3):
            Xp = X[:, :p]; H = np.linalg.inv(Xp.T @ Xp) @ Xp.T
            for k in range(NSIM):
                b = H @ y[k]; res = y[k] - Xp @ b
                rr = float(np.corrcoef(res[:-1], res[1:])[0, 1]); rr = max(rr, 0.0); ne = len(res) * (1 - rr) / (1 + rr)
                s2 = (res @ res) / (ne - p); cov = s2 * np.linalg.inv(Xp.T @ Xp); tc = sps.t.ppf(0.975, ne - p)
                if p == 2:
                    hw["trend"].append(tc * np.sqrt(cov[1, 1]) * 120)
                else:
                    hw["step"].append(tc * np.sqrt(cov[2, 2]))
        out["series"][name] = {"n_months_2007_2014": int(ok.sum()), "resid_sd_pct": sd, "lag1_floored": r1, "median_halfwidth_trend_pct_per_dec": float(np.median(hw["trend"])),
                               "median_halfwidth_step_pct": float(np.median(hw["step"]))}
    c = out["series"]["combined"]
    out["run_allowed"] = bool(c["median_halfwidth_trend_pct_per_dec"] <= TREND_LIM and c["median_halfwidth_step_pct"] <= STEP_LIM)
    (OD / "power.json").write_text(jdump(out)); print(jdump(out))
    runlog.write(OD / "power_log", {"inputs": ["outputs/g55/train.json", "outputs/g55/monthly_q_train_terra.json", "outputs/g55/monthly_q_train_aqua.json"]}, {"stage": "power", "seed": SEED})


# ---------------------------------------------------------------------------------------------- production-code steps (clarification 2)
def config_codes(sat):
    """Per month: the SSF configuration code held by the majority of the month's days (a day's code = majority of its hourly
    granules, from the source URL suffix after 'Edition4A_'). Returns ({ym: code}, {ym: {code: n_days}}, ties)."""
    from collections import Counter
    man = jload(DATA / f"ssf_allfp_{sat}" / "MANIFEST.json"); dcode = {}; ties = []
    for d, v in man.items():
        mc = Counter(g["source_url"].split("Edition4A_")[1].split(".")[0] for g in v["granules"].values()).most_common()
        if len(mc) > 1 and mc[0][1] == mc[1][1]:
            ties.append(d)
        dcode[d] = mc[0][0]
    mo = {}
    for d, c in dcode.items():
        mo.setdefault(d[:7], Counter())[c] += 1
    return {ym: c.most_common(1)[0][0] for ym, c in sorted(mo.items())}, {ym: dict(c) for ym, c in sorted(mo.items())}, ties


def code_events(sat):
    """Events = months whose majority code differs from the previous listed month's (the first month a new code holds the majority);
    'new' marks a code not previously held as majority."""
    mc, counts, ties = config_codes(sat); ev = []; seen = set(); prev = None
    for ym, c in mc.items():
        if c != prev and prev is not None:
            ev.append({"event": ym, "from": prev, "to": c, "new_code": c not in seen, "days_by_code": counts[ym]})
        seen.add(c); prev = c
    return ev, mc, ties


def welch_step(months, v, ev):
    """As g48_scarab_ceres.step_est (+-24 months, event month itself excluded from both windows, Welch t interval), in the units of v."""
    mv = np.array([mi(m) for m in months]); ok = np.isfinite(v); e = mi(ev)
    bef = v[ok & (mv >= e - 24) & (mv < e)]; aft = v[ok & (mv > e) & (mv <= e + 24)]
    if len(bef) < 12 or len(aft) < 12:
        return {"event": ev, "n_before": len(bef), "n_after": len(aft), "step_pct": None}
    vb, va = bef.var(ddof=1) / len(bef), aft.var(ddof=1) / len(aft); se = np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(aft) - 1) + vb ** 2 / (len(bef) - 1))
    return {"event": ev, "n_before": len(bef), "n_after": len(aft), "step_pct": float(aft.mean() - bef.mean()),
            "ci95_pct": float(sps.t.ppf(0.975, df) * se), "df": float(df)}


def trend_with_code_steps(months, v, events):
    """Trend (per decade) with one step term per event, lag-1 floored at 0 and computed on consecutive months; a step column that is
    constant over the valid months or equal to an earlier kept column is not estimable and is dropped and listed."""
    ok = np.isfinite(v); t = np.array([mi(m) for m in months], float); tt = t[ok]; yv = np.asarray(v, float)[ok]
    cols = [np.ones(len(t)), t - tt.mean()] + [(t >= mi(e)).astype(float) for e in events]
    X = np.column_stack(cols)[ok]; keep, dropped = [0, 1], []
    for j, e in enumerate(events, start=2):
        c = X[:, j]
        if c.min() == c.max() or any(np.array_equal(c, X[:, i]) for i in keep[2:]):
            dropped.append(e)
        else:
            keep.append(j)
    X = X[:, keep]; kept = [e for e in events if e not in dropped]; p = X.shape[1]; n = len(yv)
    beta = np.linalg.lstsq(X, yv, rcond=None)[0]; res = yv - X @ beta
    adj = np.diff(tt) == 1
    r1 = max(float(np.corrcoef(res[:-1][adj], res[1:][adj])[0, 1]), 0.0) if adj.sum() > 5 else 0.0
    neff = n * (1 - r1) / (1 + r1)
    if neff <= p + 1:
        return {"error": "n_eff too small", "n": n, "events_dropped": dropped}
    s2 = (res @ res) / (neff - p); cov = s2 * np.linalg.inv(X.T @ X); tc = sps.t.ppf(0.975, neff - p)
    return {"n": n, "r1": r1, "n_eff": float(neff), "slope_per_dec": float(beta[1] * 120), "slope_ci95": float(tc * np.sqrt(cov[1, 1]) * 120),
            "step_terms_pct": {e: {"step": float(beta[2 + i]), "ci95": float(tc * np.sqrt(cov[2 + i, 2 + i]))} for i, e in enumerate(kept)}, "events_dropped": dropped}


# ---------------------------------------------------------------------------------------------- run
def decide_trend(f):
    lo, hi = f["slope_per_dec"] - f["slope_ci95"], f["slope_per_dec"] + f["slope_ci95"]
    if lo >= -TREND_LIM and hi <= TREND_LIM:
        return "CERES and MODIS agree at 40-60 S"
    if (lo > 0 or hi < 0) and abs(f["slope_per_dec"]) > TREND_BIG:
        return "CERES drifts against MODIS by a signal-size amount"
    return "undetermined"


def decide_step(f):
    lo, hi = f["step"] - f["step_ci95"], f["step"] + f["step_ci95"]
    if lo >= -STEP_BIG and hi <= STEP_BIG:
        return "the 2016 step is in MODIS too (real)"
    if (lo > 0 or hi < 0) and abs(f["step"]) > STEP_BIG:
        return "the step is in CERES only"
    return "undetermined"


def run(workers=8):
    for p, key in ((OD / "verify.json", "pass"), (OD / "train.json", "train_complete"), (OD / "power.json", "run_allowed")):
        if not p.exists() or not jload(p).get(key):
            raise SystemExit(f"G55 run refused: {p.name} missing or {key} not true")
    tr = jload(OD / "train.json")
    for sat in SATS:
        if sha(OD / f"model_{sat}.npz") != tr["satellites"][sat]["model_sha256"]:
            raise SystemExit(f"G55 run refused: model_{sat}.npz changed since training")
        ok, nl, miss = complete_all(sat)
        if not ok:
            raise SystemExit(f"G55 run refused: {sat} acquisition incomplete, {len(miss)} of {nl} listed days missing (e.g. {miss[:3]})")
    mos = {}
    for sat in SATS:
        mos[sat] = jload(OD / f"monthly_q_{sat}.json") if (OD / f"monthly_q_{sat}.json").exists() else None
        if mos[sat] is None:
            mo = monthly(sat, None, OD / f"model_{sat}.npz", workers)
            mos[sat] = mo_json(mo); (OD / f"monthly_q_{sat}.json").write_text(jdump(mos[sat]))
    res = {"decision_rules": {"trend_agree_within_pct": TREND_LIM, "trend_drift_if_abs_gt_pct": TREND_BIG, "step_real_within_pct": STEP_BIG, "step_ceres_only_if_abs_gt_pct": STEP_BIG}, "results": {}}
    flux = {sat: {b: np.nanmean([mos[sat][m]["flux_mean"][b] for m in months_between(START[sat], PRIMARY_END[sat]) if m in mos[sat] and mos[sat][m]["flux_mean"][b] is not None]) for b in BNAMES} for sat in SATS}
    def get(sat, b, model):
        ms = months_between(START[sat], PRIMARY_END[sat])
        return ms, np.array([mos[sat][m]["q_mean_pct"][b][model] if m in mos[sat] and mos[sat][m]["q_mean_pct"][b][model] is not None else np.nan for m in ms])
    def combined(b, model):
        """Raw monthly q of the two satellites over the common months 2002-07..2019-12, their mean (NaN unless both present)."""
        ms = months_between(START["aqua"], PRIMARY_END["combined"])
        raw = {sat: dict(zip(*get(sat, b, model))) for sat in SATS}
        v = np.array([(raw["terra"].get(m, np.nan) + raw["aqua"].get(m, np.nan)) / 2 for m in ms])
        return ms, v, raw
    def stats_of(ms, v, fl):
        d = deseason(ms, v); f = fit(ms, d, step=False); fs = fit(ms, d, step=True)
        if "error" in f or "error" in fs:
            return {"error": f.get("error") or fs.get("error")}
        o = {"trend": f, "trend_W_m2_per_dec": f["slope_per_dec"] * fl / 100, "trend_W_m2_ci95": f["slope_ci95"] * fl / 100, "mean_flux_W_m2": fl,
             "trend_with_step": fs, "step_pct": fs["step"], "step_ci95_pct": fs["step_ci95"], "decision_trend": decide_trend(f), "decision_step": decide_step(fs)}
        return o
    for b in BNAMES:
        res["results"][b] = {}
        for model, mname in [(0, "full")] + [(j + 1, CH[j]) for j in range(6)]:
            r = {}
            for sat in SATS:
                ms, v = get(sat, b, model)
                r[sat] = stats_of(ms, v, flux[sat][b])
            ms, v, _ = combined(b, model)
            r["combined"] = stats_of(ms, v, 0.5 * (flux["terra"][b] + flux["aqua"][b]))
            res["results"][b][mname] = r
    # placebo: Terra - Aqua q trend, 20 S-20 N (common months to 2019-12)
    ms, v, ds = combined("T2020", 0)
    dif = np.array([ds["terra"].get(m, np.nan) - ds["aqua"].get(m, np.nan) for m in ms])
    fd = fit(ms, deseason(ms, dif), step=False)
    res["placebo_T2020_terra_minus_aqua"] = {"trend": fd, "excludes_zero": bool(abs(fd["slope_per_dec"]) > fd["slope_ci95"])}
    # all three bands pooled (area weights), combined satellites
    ms, _, _ = combined("S4060", 0)
    vv = np.array([combined(b, 0)[1] for b in BNAMES]); wv = AREA_W / AREA_W.sum()
    pooled = np.array([np.nansum(wv * vv[:, i]) if np.isfinite(vv[:, i]).all() else np.nan for i in range(len(ms))])
    flp = float(sum(wv[i] * 0.5 * (flux["terra"][b] + flux["aqua"][b]) for i, b in enumerate(BNAMES)))
    fp = fit(ms, deseason(ms, pooled), step=False); wm = fp["slope_per_dec"] * flp / 100
    res["pooled_three_bands_combined"] = {"trend": fp, "trend_W_m2_per_dec": wm, "ci95_W_m2": fp["slope_ci95"] * flp / 100, "area_weights": wv, "mean_flux_W_m2": flp,
                                          "pi_value_W_m2_per_dec": PI_W, "differs_from_pi_by_gt_0p3_literal": bool(abs(wm - PI_W) > 0.3), "abs_trend_W_m2": abs(wm)}
    # production-code steps (clarification 2): Welch steps at each configuration change, per satellite and combined, three bands;
    # series = deseasonalised monthly q (full model) over every month present (Terra 2000-03.., Aqua 2002-07.., combined = months in
    # both, 2002-07..2022-12; deseasonalised over that whole series); primary trend refitted with one step term per event.
    cs = {}; evs = {}
    for sat in SATS:
        evs[sat], mcode, ties = code_events(sat)
        cs[sat] = {"events": evs[sat], "month_majority_codes": mcode, "day_ties": ties}
    allms = {sat: months_between(START[sat], "2022-12") for sat in SATS}
    def full(sat, b):
        return np.array([mos[sat][m]["q_mean_pct"][b][0] if m in mos[sat] and mos[sat][m]["q_mean_pct"][b][0] is not None else np.nan for m in allms[sat]])
    cms = months_between(START["aqua"], "2022-12")
    ev_union = sorted({e["event"] for sat in SATS for e in evs[sat]})
    flagged = []; prim = {"terra": ("terra", START["terra"], PRIMARY_END["terra"]), "aqua": ("aqua", START["aqua"], PRIMARY_END["aqua"]),
                          "combined": (None, START["aqua"], PRIMARY_END["combined"])}
    steps = {}
    for b in BNAMES:
        ser = {sat: dict(zip(allms[sat], full(sat, b))) for sat in SATS}
        series = {sat: (allms[sat], full(sat, b)) for sat in SATS}
        series["combined"] = (cms, np.array([(ser["terra"].get(m, np.nan) + ser["aqua"].get(m, np.nan)) / 2 for m in cms]))
        steps[b] = {}
        for name, (ms, v) in series.items():
            d = deseason(ms, v)
            evn = [e["event"] for e in evs["aqua" if name == "combined" else name]]
            if name == "combined":
                evn = ev_union
            lst = [welch_step(ms, d, e) for e in evn]
            for r in lst:
                r["flag_ci_excludes0_and_abs_gt_0p5"] = bool(r["step_pct"] is not None and abs(r["step_pct"]) > r["ci95_pct"] and abs(r["step_pct"]) > CODE_NOTE_PCT)
                if r["flag_ci_excludes0_and_abs_gt_0p5"]:
                    flagged.append({"band": b, "series": name, **{k: r[k] for k in ("event", "step_pct", "ci95_pct")}})
            pm = months_between(prim[name][1], prim[name][2]); sel = [m in set(pm) for m in ms]
            pv = deseason(pm, np.array([v[i] for i, m in enumerate(ms) if m in set(pm)]))
            pe = [e for e in evn if prim[name][1] < e <= prim[name][2]]
            steps[b][name] = {"welch_steps_pct": lst, "primary_trend_with_code_steps": trend_with_code_steps(pm, pv, pe), "events_in_primary_period": pe}
    res["production_code_steps"] = {"codes": cs, "steps": steps, "flagged": flagged,
                                    "note": ("an SSF production-code step of this size is present" if flagged else "no SSF production-code step with interval excluding 0 and |step| > 0.5 % found"),
                                    "flag_rule": "Welch step interval excludes 0 and |step| > 0.5 % (percent of reflected SW radiance)"}
    res["falsifier_oos_2013_2014"] = {"worst_abs_mean_q_pct": tr["worst_abs_oos_mean_q_pct"], "exceeds_1pct": tr["falsifier_oos_gt_1pct"]}
    (OD / "result.json").write_text(jdump(res)); print(jdump(res["results"]["S4060"]["full"]))
    runlog.write(OD, {"inputs": ["outputs/g55/train.json", "outputs/g55/power.json", "outputs/g55/model_terra.npz", "outputs/g55/model_aqua.npz", "data/extract/ssf_allfp_terra", "data/extract/ssf_allfp_aqua"]}, {"stage": "run"})


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    st = sys.argv[1] if len(sys.argv) > 1 else ""
    if st in ("verify", "train", "power", "run"):
        OD.mkdir(parents=True, exist_ok=True)
        {"verify": verify, "train": train, "power": power, "run": run}[st]()
    else:
        raise SystemExit("usage: g55_modis_broadband.py verify | train | power | run")
