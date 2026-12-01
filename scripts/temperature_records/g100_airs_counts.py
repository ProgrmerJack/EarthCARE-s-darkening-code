"""G100 (docs/analysis_plan.md, pre-registered 2026-11-27T11:57:00Z; sha256 in docs/prereg_hashes.txt): is AIRS v7's 700 hPa cold
drift against the radiosondes a change in which scenes are retrieved (retrieval yield, AIRS3STM Temperature_A_ct/_D_ct)?
.venv/bin/python scripts/temperature_records/g100_airs_counts.py -> outputs/g100/result.json (+ run_log.json)
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g6_sonde_t700 as g6  # noqa: E402
from g95_sounder_bias import setup, prod_anom, network  # noqa: E402
from darkening.config import OUT, ROOT  # noqa: E402
from darkening import runlog  # noqa: E402

OD = OUT / "g100"; NSUR, SEED = 2000, 100


def airs_raw():
    fs = sorted((ROOT / "data" / "extract" / "airs3stm").glob("airs3stm_*.nc"))
    d = xr.open_mfdataset(fs, combine="by_coords").sel(plev=700.0)
    d = d.assign_coords(time=pd.DatetimeIndex(d.time.values).to_period("M").to_timestamp())
    return d.sel(time=slice(g6.MONTHS[0], g6.MONTHS[-1]))


def at_stations(da, st):
    lat1 = np.floor(st.lat.values) + 0.5; lon1 = np.floor(((st.lon.values + 180) % 360) - 180) + 0.5
    v = da.sel(lat=xr.DataArray(lat1, dims="s"), lon=xr.DataArray(lon1, dims="s"), method="nearest").compute().transpose("time", "s")
    return pd.DataFrame(v.values, index=pd.DatetimeIndex(v.time.values), columns=st.index).reindex(g6.MONTHS)


def ols(X, y):
    ok = np.all(np.isfinite(X), 1) & np.isfinite(y); X, y = X[ok], y[ok]
    b, *_ = np.linalg.lstsq(X, y, rcond=None); r = y - X @ b
    cov = (r @ r / (len(y) - X.shape[1])) * np.linalg.inv(X.T @ X)
    return b, np.sqrt(np.diag(cov)), ok


def ar1_surrogates(x, rng, n):
    ok = np.isfinite(x); t = np.arange(len(x)) / 120.0
    r = x[ok] - np.polyval(np.polyfit(t[ok], x[ok], 1), t[ok])
    r1 = float(np.corrcoef(r[:-1], r[1:])[0, 1]); sd = float(r.std())
    out = np.empty((n, len(x)))
    for k in range(n):
        e = np.empty(len(x)); e[0] = rng.standard_normal()
        for i in range(1, len(x)):
            e[i] = r1 * e[i - 1] + np.sqrt(1 - r1 ** 2) * rng.standard_normal()
        out[k] = np.where(ok, e * sd, np.nan)
    return out, r1


def trend(y):
    t = np.arange(len(y)) / 120.0; ok = np.isfinite(y)
    return float(np.polyfit(t[ok], y[ok], 1)[0])


def main():
    OD.mkdir(parents=True, exist_ok=True)
    st, boxes, wts, an, fields = setup()
    g95 = json.loads((OUT / "g95" / "result.json").read_text())
    b0_stored = g95["verification"]["v1_reproduces_g91"]["airs"]
    A = airs_raw()
    # (v2) counts non-negative and missing exactly where temperature is missing
    v2 = {}
    for s in ("A", "D"):
        T, C = A[f"Temperature_{s}"], A[f"Temperature_{s}_ct"]
        v2[s] = {"min_ct": float(C.min().compute()),
                 "ct_missing_or_zero_where_T_present": int(((C.isnull() | (C == 0)) & T.notnull()).sum().compute()),
                 "ct_positive_where_T_missing": int(((C > 0) & T.isnull()).sum().compute())}
    v2_pass = all(v["min_ct"] >= 0 and v["ct_missing_or_zero_where_T_present"] == 0 and v["ct_positive_where_T_missing"] == 0
                  for v in v2.values())
    # station series
    D = prod_anom(fields, "airs", st, an) - an
    cA, cD = at_stations(A.Temperature_A_ct, st), at_stations(A.Temperature_D_ct, st)
    n = cA.fillna(0) + cD.fillna(0); n = n.where((cA.notnull() | cD.notnull()) & (n > 0))
    ell = g6.deseason(np.log(n).where(D.notnull()))
    Dn, Ln = network(D, boxes, wts), network(ell, boxes, wts)
    t = np.arange(len(Dn)) / 120.0
    b_full, se_full, ok = ols(np.column_stack([np.ones_like(t), t, Ln]), Dn)
    b_tr, _, _ = ols(np.column_stack([np.ones_like(t), t]), np.where(np.isfinite(Ln), Dn, np.nan))
    b0 = trend(Dn)
    ver = {"v1_b0": b0, "v1_stored_g95": b0_stored, "v1_pass": abs(b0 - b0_stored) <= 0.005, "v2": v2, "v2_pass": v2_pass}
    res = {"registration": "G100", "verification": ver}
    if not (ver["v1_pass"] and v2_pass):
        res["stopped"] = "verification failed"
        (OD / "result.json").write_text(json.dumps(res, indent=1, default=float)); print(json.dumps(res, indent=1, default=float)); return
    tc = b_full[2] / se_full[2]
    rng = np.random.default_rng(SEED); sur, r1 = ar1_surrogates(Ln, rng, NSUR); cnt = 0
    for s in sur:
        bb, ss, _ = ols(np.column_stack([np.ones_like(t), t, s]), Dn); cnt += abs(bb[2] / ss[2]) >= abs(tc)
    share = 1 - b_full[1] / b_tr[1]
    net = {"b0_trend_only": b0, "b0_same_months_as_full_fit": float(b_tr[1]), "b_with_count": float(b_full[1]),
           "c_K_per_unit_ln_count": float(b_full[2]), "c_t": float(tc), "c_p_surrogate": cnt / NSUR, "L_lag1": r1,
           "share_explained": float(share), "L_network_trend_per_decade": trend(Ln),
           "corr_D_L_detrended": float(np.corrcoef(*[ (x - np.polyval(np.polyfit(t[ok], x[ok], 1), t))[ok] for x in (Dn, Ln)])[0, 1])}
    # (2) cross-station
    Dtr = st.D_airs.values
    ltr = np.array([g6.ols_trend(ell[c].values) for c in st.index])
    okc = np.isfinite(Dtr) & np.isfinite(ltr)
    nb = pd.Series(boxes[okc]).value_counts()
    w = np.array([wts[b] / nb[b] for b in boxes[okc]])

    def wls(idx):
        x, y, ww = ltr[okc][idx], Dtr[okc][idx], w[idx]
        X = np.column_stack([np.ones_like(x), x]); W = np.sqrt(ww)
        return float(np.linalg.lstsq(X * W[:, None], y * W, rcond=None)[0][1])
    slope = wls(np.arange(okc.sum()))
    ub = np.unique(boxes[okc]); rr = np.random.default_rng(g6.SEED); bs = []
    bidx = {b: np.where(boxes[okc] == b)[0] for b in ub}
    for _ in range(g6.NBOOT):
        pick = rr.choice(ub, ub.size); bs.append(wls(np.concatenate([bidx[b] for b in pick])))
    cross = {"slope_K_per_dec_per_unit_ln_count_trend": slope, "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
             "n_stations": int(okc.sum()), "n_boxes": int(ub.size),
             "station_ln_count_trend_mean": g6.box_stats(ltr, boxes, wts, np.random.default_rng(g6.SEED))}
    # (3) terciles of station count trend
    q = np.nanpercentile(ltr[okc], [100 / 3, 200 / 3]); terc = {}
    for k, (lo, hi) in enumerate(((-np.inf, q[0]), (q[0], q[1]), (q[1], np.inf))):
        m = okc & (ltr >= lo) & (ltr < hi) if k < 2 else okc & (ltr >= lo)
        terc[f"T{k + 1}"] = {"ln_count_trend_range": [float(np.nanmin(ltr[m])), float(np.nanmax(ltr[m]))],
                             "D_airs": g6.box_stats(Dtr[m], boxes[m], wts, np.random.default_rng(g6.SEED))}
    # (4) global descriptive
    lsm = xr.open_dataset(ROOT / "data" / "raw" / "era5_invariant" / "era5_lsm.nc")
    lv = [v for v in lsm.data_vars][0]; lsm = lsm[lv].squeeze(drop=True)
    lsm = lsm.rename({c: n for c, n in (("latitude", "lat"), ("longitude", "lon")) if c in lsm.dims})
    lsm = lsm.assign_coords(lon=((lsm.lon + 180) % 360) - 180).sortby("lon").interp(lat=A.lat, lon=A.lon, method="nearest")
    wlat = np.cos(np.deg2rad(A.lat))
    glob = {}
    for s in ("A", "D"):
        lc = np.log(A[f"Temperature_{s}_ct"].where(A[f"Temperature_{s}_ct"] > 0))
        lc = (lc.groupby("time.month") - lc.groupby("time.month").mean()).drop_vars("month")
        for name, m in (("all", lsm.notnull()), ("ocean", lsm < 0.5), ("land", lsm >= 0.5)):
            y = lc.where(m).weighted(wlat).mean(("lat", "lon")).compute().values
            glob[f"{s}_{name}_ln_count_trend_per_decade"] = trend(y)
    # AIRS - sonde drift from A only and D only
    for s in ("A", "D"):
        Ts = A[f"Temperature_{s}"].assign_coords(lon=A.lon % 360).sortby("lon")
        fs = {"x": Ts}
        Dx = prod_anom(fs, "x", st, an) - an
        glob[f"airs_{s}_only_minus_sonde_network_trend"] = trend(network(Dx, boxes, wts))
    dec = ("Retrieval-yield artefact" if share >= 0.5 and cnt / NSUR < 0.05 and (cross["ci95"][0] > 0 or cross["ci95"][1] < 0)
           and np.sign(slope) == np.sign(b_full[2]) else
           "Not retrieval yield" if share < 0.25 and cross["ci95"][0] <= 0 <= cross["ci95"][1] else "partly")
    res.update({"network": net, "cross_station": cross, "terciles": terc, "global_descriptive": glob, "decision": dec})
    (OD / "result.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))
    runlog.write(OD, {"inputs": ["outputs/g6/sonde_t700.json", "IGRA2", "AIRS3STM v7 700 hPa T and _ct", "ERA5 LSM"]}, {"seed": SEED})


if __name__ == "__main__":
    main()
