"""G65 (docs/analysis_plan.md, pre-registered 2026-11-18T18:07:44Z): do atmospheres forced by the observed ocean and sea ice reproduce
the 2015-16 southern cloud step?

Stages (.venv/bin/python scripts/southern_shift/g65_amip_step.py fetch | run):
  fetch  ESGF search for CMIP6 amip Amon rsut/rsutcs/rsdt datasets reaching >= 2018-12; per run, files overlapping 2011-2019 are
         downloaded over HTTPS (checksum-verified), reduced to band means on the 1-degree grid, and deleted. Band series ->
         outputs/g65/series_<model>_<member>.csv; provenance -> outputs/g65/fetch.json. Resumable.
  run    verification v1/v2, steps, ensemble, decision -> outputs/g65/result.json.
"""
import hashlib, json, os, sys, time, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats as sps

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import fetch_cmip6_zonal as z  # noqa: E402
import g35_independent_step as g35  # noqa: E402
from darkening.config import ROOT, RAW, OUT  # noqa: E402
from darkening.grids import land_fraction_1deg  # noqa: E402
from darkening.stats import zone_weights  # noqa: E402
from darkening import runlog  # noqa: E402

OD = OUT / "g65"
TMP = ROOT / "data" / "extract" / "g65_tmp"
VARS = ["rsut", "rsutcs", "rsdt"]
Y0, Y1 = 2011, 2019
BEFORE, AFTER, AFTER2 = ("2011-01", "2014-12"), ("2017-01", "2019-12"), ("2017-01", "2018-12")
GRID_LAT, GRID_LON = np.arange(-69.5, 70, 1.0), np.arange(0.5, 360, 1.0)


def masks():
    lf = land_fraction_1deg().reindex(lat=GRID_LAT, lon=GRID_LON, method="nearest", tolerance=1e-6).values
    oc = lf < 0.5
    b = lambda lo, hi: ((GRID_LAT >= lo) & (GRID_LAT <= hi))[:, None] & np.ones((1, 360), bool)
    return {"S": b(-60, -40) & oc, "T": b(-20, 20) & oc, "N": b(40, 60) & oc, "S_all": b(-60, -40)}


def bmean(x, m, w):
    ww = np.where(m, w, 0.0)[None]; ok = np.isfinite(x)
    return np.where(ok, x * ww, 0).sum((1, 2)) / np.where(ok, ww, 0).sum((1, 2))


# ---------------------------------------------------------------------------------------------- fetch
def find_runs():
    rows = []
    _, _, js = z.esgf_query({"project": "CMIP6", "experiment_id": "amip", "table_id": "Amon", "variable_id": ",".join(VARS),
                             "type": "Dataset", "latest": "true", "limit": 2000, "distrib": "true",
                             "fields": "id,instance_id,source_id,member_id,variable_id,datetime_stop,data_node"})
    for d in js["response"]["docs"]:
        g = lambda k: d[k][0] if isinstance(d.get(k), list) else d.get(k)
        stop = g("datetime_stop") or ""
        if stop[:7] >= "2018-12":
            rows.append({"id": d["id"], "instance": g("instance_id"), "model": g("source_id"), "member": g("member_id"), "var": g("variable_id"),
                         "stop": stop[:10], "node": g("data_node")})
    runs = {}
    for r in rows:
        runs.setdefault((r["model"], r["member"]), {}).setdefault(r["var"], []).append(r)
    return {k: v for k, v in runs.items() if set(v) >= set(VARS)}


def reduce_file(path, var, m, w):
    import g23_perfect_model as g23
    with xr.open_dataset(path, decode_times=False) as ds:
        y, mo, _, _ = z._year_month(ds)
        sel = (y >= Y0) & (y <= Y1)
        if not sel.any():
            return None
        da = ds[var].isel(time=np.where(sel)[0]).load()
        units = z._norm_units(da.attrs.get("units"))
        if units not in z.W_M2:
            raise RuntimeError(f"{var} units {units}")
        lat = ds["lat"].values; latw = np.cos(np.radians(lat))
        nat_S = float((da.isel(time=0).where((ds["lat"] >= -60) & (ds["lat"] <= -40)) * xr.DataArray(latw, dims="lat", coords={"lat": ds["lat"]})).sum() /
                      (xr.DataArray(latw, dims="lat", coords={"lat": ds["lat"]}).where((ds["lat"] >= -60) & (ds["lat"] <= -40)) * xr.ones_like(da.isel(time=0))).sum())
        glob = (da * xr.DataArray(latw, dims="lat", coords={"lat": ds["lat"]})).sum(("lat", "lon")).values / (latw.sum() * ds.sizes["lon"])
        x = da.assign_coords(time=pd.date_range("2000-01-01", periods=da.sizes["time"], freq="MS"))
        x = x.sel(lat=slice(-75, 75)) if float(ds["lat"][0]) < float(ds["lat"][-1]) else x.sel(lat=slice(75, -75))
        g1 = g23.to_grid(x).values
    out = {k: bmean(g1, mm, w) for k, mm in m.items()}
    out["global_native"] = glob; out["ym"] = y[sel] * 12 + mo[sel] - 1; out["v2_native_S_all_first"] = nat_S
    out["v2_regrid_S_all_first"] = float(out["S_all"][0])
    return out


def fetch():
    OD.mkdir(parents=True, exist_ok=True); TMP.mkdir(parents=True, exist_ok=True)
    m = masks(); w = zone_weights(xr.DataArray(GRID_LAT, dims="lat")).values[:, None] * np.ones((1, 360))
    runs = find_runs()
    prov = json.loads((OD / "fetch.json").read_text()) if (OD / "fetch.json").exists() else {}
    print("runs:", sorted(f"{a} {b}" for a, b in runs), flush=True)
    for (model, member), vs in sorted(runs.items()):
        key = f"{model}_{member}"
        if (OD / f"series_{key}.csv").exists():
            continue
        rec = {"model": model, "member": member, "vars": {}}
        try:
            cols = {}
            for v in VARS:
                pieces, used, errs = [], None, []
                for cand in sorted(vs[v], key=lambda r: r["node"] != "esgf.ceda.ac.uk"):      # every replica in turn
                    try:
                        docs = z.esgf_files(cand["id"])
                        if not docs:
                            raise RuntimeError("no file documents")
                        got = []
                        for fd in docs:
                            title = fd["title"] if isinstance(fd["title"], str) else fd["title"][0]
                            if not z._file_window_overlap(title, Y0, 1, Y1, 12):
                                continue
                            url = [u.split("|")[0] for u in fd["url"] if u.endswith("HTTPServer")][0]
                            ck = (fd.get("checksum") or [None])[0]; ckt = (fd.get("checksum_type") or ["SHA256"])[0].upper()
                            dest = TMP / title
                            sha, md5, n = z._download(url, dest, int(fd.get("size", 0) or 0))
                            if ck and ck.lower() != (sha if ckt == "SHA256" else md5):
                                dest.unlink(missing_ok=True); raise RuntimeError(f"checksum mismatch {title}")
                            r = reduce_file(dest, v, m, w); dest.unlink(missing_ok=True)
                            if r is not None:
                                got.append(r)
                            print(f"  {key} {v} {title} {n / 1e6:.0f} MB ({cand['node']})", flush=True)
                        pieces, used = got, cand
                        break
                    except Exception as e:  # noqa
                        errs.append(f"{cand['node']}: {type(e).__name__}: {str(e)[:120]}")
                if used is None:
                    raise RuntimeError("all replicas failed: " + " | ".join(errs))
                if not pieces:
                    raise RuntimeError(f"no {v} months in {Y0}-{Y1}")
                ym = np.concatenate([p["ym"] for p in pieces]); order = np.argsort(ym)
                for k in ("S", "T", "N", "S_all", "global_native"):
                    cols[f"{v}_{k}"] = pd.Series(np.concatenate([p[k] for p in pieces])[order], index=ym[order])
                rec["vars"][v] = {"dataset": used["instance"], "stop": used["stop"], "v2_native_S_all": pieces[0]["v2_native_S_all_first"],
                                  "v2_regrid_S_all": pieces[0]["v2_regrid_S_all_first"]}
            df = pd.DataFrame(cols)
            df.index = [f"{i // 12}-{i % 12 + 1:02d}" for i in df.index]
            df.to_csv(OD / f"series_{key}.csv"); rec["status"] = "ok"; rec["months"] = len(df)
        except Exception as e:  # noqa
            rec["status"] = "failed"; rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        prov[key] = rec
        (OD / "fetch.json").write_text(json.dumps(prov, indent=1, default=str))
        print(key, rec["status"], rec.get("error", ""), flush=True)
    runlog.write(OD / "fetch_log", {"inputs": ["ESGF CMIP6 amip Amon rsut rsutcs rsdt"]}, {"stage": "fetch"})


# ---------------------------------------------------------------------------------------------- run
def wstep(s, before, after):
    s = s.copy(); idx = pd.Index(s.index)
    win = [m for m in idx if before[0] <= m <= before[1] or after[0] <= m <= after[1]]
    x = s.loc[win]; mon = np.array([int(m[5:]) for m in win])
    for k in range(1, 13):
        sel = mon == k
        if sel.any():
            x.iloc[sel] = x.iloc[sel] - x.iloc[sel].mean()
    b = x[[before[0] <= m <= before[1] for m in win]].values; a = x[[after[0] <= m <= after[1] for m in win]].values
    return g35.step(b, a)


def observed():
    d = xr.open_dataset(RAW / "ceres_ebaf_ed4.2.1" / "CERES_EBAF_Edition4.2.1_200003-202605.nc")
    t = pd.DatetimeIndex(d.time.values); sel = (t.year >= Y0) & (t.year <= Y1)
    C = (d.toa_sw_clr_t_mon - d.toa_sw_all_mon).isel(time=np.where(sel)[0]).sel(lat=slice(-69.5, 69.5)).values
    m = masks(); w = zone_weights(xr.DataArray(GRID_LAT, dims="lat")).values[:, None] * np.ones((1, 360))
    idx = [f"{x.year}-{x.month:02d}" for x in t[sel]]
    return {k: pd.Series(bmean(C, m[k], w), index=idx) for k in ("S", "T", "N")}


def run():
    prov = json.loads((OD / "fetch.json").read_text())
    obs = observed(); res = {"runs": {}, "verification": {}}
    for key, rec in sorted(prov.items()):
        if rec.get("status") != "ok":
            continue
        df = pd.read_csv(OD / f"series_{key}.csv", index_col=0)
        last = df.index.max()
        C = {k: df[f"rsutcs_{k}"] - df[f"rsut_{k}"] for k in ("S", "T", "N")}
        gl_rsdt = float(df["rsdt_global_native"].mean()); gl_C = float((df["rsutcs_global_native"] - df["rsut_global_native"]).mean())
        v2 = abs(rec["vars"]["rsut"]["v2_regrid_S_all"] / rec["vars"]["rsut"]["v2_native_S_all"] - 1)
        ok1 = 338 <= gl_rsdt <= 344 and -55 <= gl_C <= -40
        primary = last >= "2019-12"
        aft = AFTER if primary else AFTER2
        res["runs"][key] = {"last_month": last, "set": "primary" if primary else "secondary", "v1_global_rsdt": gl_rsdt, "v1_global_C": gl_C,
                            "v1_pass": bool(ok1), "v2_rel_diff": v2, "v2_pass": bool(v2 <= 0.005),
                            "steps": {k: wstep(C[k], BEFORE, aft) for k in ("S", "T", "N")}}
    res["observed"] = {"primary": {k: wstep(obs[k], BEFORE, AFTER) for k in obs}, "secondary": {k: wstep(obs[k], BEFORE, AFTER2) for k in obs}}
    good = {k: r for k, r in res["runs"].items() if r["v1_pass"] and r["v2_pass"]}
    res["verification"] = {"runs_failing": sorted(set(res["runs"]) - set(good))}
    for setname, aft in (("primary", AFTER), ("secondary", AFTER2)):
        mem = [r for r in good.values() if r["set"] == setname]
        ens = {}
        for b in ("S", "T", "N"):
            st = np.array([r["steps"][b]["step"] for r in mem]); n = st.size
            P = float(st.mean()) if n else float("nan")
            hw = float(sps.t.ppf(0.975, n - 1) * st.std(ddof=1) / np.sqrt(n)) if n >= 2 else float("nan")
            ens[b] = {"n": n, "P": P, "ci95": hw, "per_run": dict(zip([k for k, r in good.items() if r["set"] == setname], st.tolist()))}
        res[f"ensemble_{setname}"] = ens
    O = res["observed"]["primary"]["S"]; E = res["ensemble_primary"]["S"]
    if E["n"] < 3:
        dec = "cannot decide (fewer than three primary runs)"
    elif O["step"] - O["ci95"] <= 0 <= O["step"] + O["ci95"]:
        dec = "no observed step to test"
    elif E["P"] >= 0.5 * O["step"] and E["P"] - E["ci95"] > 0:
        dec = "observed-ocean-forced atmospheres reproduce the southern step"
    elif E["P"] + E["ci95"] < 0.5 * O["step"]:
        dec = "they do not reproduce it"
    else:
        dec = "undetermined"
    res["decision"] = dec
    (OD / "result.json").write_text(json.dumps(res, indent=1, default=float))
    print("observed:", {k: (round(v["step"], 3), round(v["ci95"], 3)) for k, v in res["observed"]["primary"].items()})
    for k, r in res["runs"].items():
        print(k, r["set"], r["last_month"], "v1", r["v1_pass"], round(r["v1_global_rsdt"], 1), round(r["v1_global_C"], 1), "v2", r["v2_pass"], round(r["v2_rel_diff"], 4),
              {b: (round(s["step"], 3), round(s["ci95"], 3)) for b, s in r["steps"].items()})
    for s in ("primary", "secondary"):
        print(s, {b: (e["n"], round(e["P"], 3), round(e["ci95"], 3)) for b, e in res[f"ensemble_{s}"].items()})
    print("decision:", dec)
    runlog.write(OD, {"inputs": ["outputs/g65/series_*.csv", "data/raw/ceres_ebaf_ed4.2.1"]}, {"stage": "run"})


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    st = sys.argv[1] if len(sys.argv) > 1 else ""
    {"fetch": fetch, "run": run}.get(st, lambda: (_ for _ in ()).throw(SystemExit("usage: g65_amip_step.py fetch | run")))()
