"""G23 fetch: monthly 2-D fields of the CMIP6 models of G20's ssp245 sample, for the perfect-model test of the CCF
reconstruction. (pre-registered in docs/analysis_plan.md, "G23", 2026-11-10 14:01:34 UTC)

Source: Pangeo CMIP6 Google Cloud archive, via the catalogue snapshot stored by scripts/acquisition/fetch_cmip6_zonal.py
(data/extract/cmip6_sw_zonal/pangeo-cmip6.csv); catalogue access, time-axis decoding (non-standard calendars, labels on
month starts/ends) and the anonymous Zarr opener are imported from that script, not copied.
Models and members: data/extract/cmip6_sw_zonal/SELECTION.json, ssp245 "primary" member (the G20 sample).
Variables (Amon): rsut, rsutcs, rsdt, ts, tas, psl, uas, vas, sfcWind; ta, zg, hur, wap (the plev level nearest 70000 Pa, which must
be within 100 Pa); od550aer (AERmon, optional). A model whose member lacks a required variable in either experiment is not
fetched and is listed in DROPPED.json (nothing else is dropped here).
Months Jan 2003-Dec 2024 (264): `historical` 2003-01..2014-12 joined to `ssp245` 2015-01..2024-12. Native grid, latitude
subset to |lat| <= 75, float32, zlib-compressed. One file per (model, member, variable): <model>__<member>__<var>.nc.

Validation after each store read (failures go to FAILURES.json, a failure never aborts the run, no file is written for it):
exact 144 + 120 contiguous months, one lat/lon grid in both experiments, expected `units` attribute (never converted),
finite fraction (2-D fields must be entirely finite; plev fields may be missing under terrain), plausible value range.
Outputs in data/extract/cmip6_ccf2d/: <files>, MANIFEST.json (source stores, bytes, sha256, level found, grid), FAILURES.json,
DROPPED.json, SELECTION.json. Resumable and idempotent: a file that is already complete and valid is skipped.

Usage: python scripts/acquisition/fetch_cmip6_ccf2d.py [--workers N<=6] [--models A,B] [--vars v1,v2] [--dry-run] [--overwrite]
"""
import argparse, hashlib, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import fetch_cmip6_zonal as z
from darkening.config import ROOT

OUTDIR = ROOT / "data" / "extract" / "cmip6_ccf2d"
VARS2D = ["rsut", "rsutcs", "rsdt", "ts", "tas", "psl", "uas", "vas", "sfcWind"]
VARS3D = ["ta", "zg", "hur", "wap"]
REQUIRED = VARS2D + VARS3D
OPTIONAL = ["od550aer"]
TABLE = {v: "Amon" for v in REQUIRED} | {"od550aer": "AERmon"}
UNITS = {"rsut": {"W m-2"}, "rsutcs": {"W m-2"}, "rsdt": {"W m-2"}, "ts": {"K"}, "tas": {"K"}, "psl": {"Pa"},
         "uas": {"m s-1"}, "vas": {"m s-1"}, "sfcWind": {"m s-1"}, "ta": {"K"}, "zg": {"m"}, "hur": {"%"},
         "wap": {"Pa s-1"}, "od550aer": {"1", "1.0", ""}}
RANGE = {"rsut": (-0.1, 1000), "rsutcs": (-0.1, 1000), "rsdt": (0, 1500), "ts": (170, 360), "tas": (170, 360), "psl": (80000, 112000),
         "uas": (-80, 80), "vas": (-80, 80), "sfcWind": (0, 80), "ta": (180, 340), "zg": (1000, 4500), "hur": (-1, 250),
         "wap": (-30, 30), "od550aer": (0, 100)}
WIN = [("historical", 2003 * 12, 2014 * 12 + 11), ("ssp245", 2015 * 12, 2024 * 12 + 11)]   # month index = year*12 + month-1
NMONTHS = 264
LATMAX = 75.0
LEVEL, LEVEL_TOL = 70000.0, 100.0
MIN_FINITE_3D = 0.5
BLOCK = 24


def fname(model, member, var):
    return f"{model}__{member}__{var}.nc"


def _check_units(var, units):
    u = (units or "").strip()
    if u not in UNITS[var]:
        raise ValueError(f"DEFECT units {u!r} for {var}, expected one of {sorted(UNITS[var])}")


def read_one(url, var, exp, lo, hi, latmax=LATMAX):
    """Read one store: validated (months, lat, lon, [level], data float32 [time, lat, lon]), latitudes |lat| <= latmax."""
    ds = z._open(url)
    da = ds[var]
    want3d = var in VARS3D
    dims = ("time", "plev", "lat", "lon") if want3d else ("time", "lat", "lon")
    if da.dims != dims:
        raise ValueError(f"DEFECT dims {da.dims} are not {dims}")
    _check_units(var, da.attrs.get("units"))
    year, month, cal, tsrc = z._year_month(ds)
    ym = year * 12 + (month - 1)
    wanted = np.arange(lo, hi + 1)
    # The check applies to the window only (decision 2026-11-10): some stores hold the months of the whole run in a non-chronological
    # block order outside the window (the `units` reference is the first element's date), so months are located by label, not by position.
    store_chronological = bool(np.all(np.diff(ym) >= 1))
    where = {int(mm): np.where(ym == mm)[0] for mm in wanted}
    absent = [int(mm) for mm in wanted if where[int(mm)].size == 0]
    if absent:
        raise ValueError(f"DEFECT {exp}: {len(absent)} months of the window missing (first {absent[0] // 12}-{absent[0] % 12 + 1:02d})")
    first_pos = np.array([where[int(mm)][0] for mm in wanted])
    dups = [int(mm) for mm in wanted if where[int(mm)].size > 1]
    notes = []
    if not store_chronological:
        notes.append(f"{exp}: store time axis not chronological outside/inside the window; months selected by label")
    if np.any(np.diff(first_pos) != 1):
        notes.append(f"{exp}: window months not contiguous or not in chronological order along the store axis ({int((np.diff(first_pos) != 1).sum())} breaks); read by position")
    lat = np.asarray(ds["lat"].values, float); lon = np.asarray(ds["lon"].values, float)
    if lat.ndim != 1 or lon.ndim != 1:
        raise ValueError("DEFECT lat/lon are not 1-D")
    desc = bool(lat[0] > lat[-1])
    latA = lat[::-1] if desc else lat
    if not np.all(np.diff(latA) > 0):
        raise ValueError("DEFECT latitude is not monotonic")
    keep = np.where(np.abs(latA) <= latmax)[0]
    k0, k1 = int(keep[0]), int(keep[-1]) + 1                      # contiguous in ascending order
    if desc:                                                      # same cells in native (descending) order
        n = lat.size; n0, n1 = n - k1, n - k0
    else:
        n0, n1 = k0, k1
    level = None
    ip = None
    if want3d:
        pl = ds["plev"]
        if pl.attrs.get("units", "Pa") != "Pa":
            raise ValueError(f"DEFECT plev units {pl.attrs.get('units')!r}")
        pv = np.asarray(pl.values, float)
        ip = int(np.argmin(np.abs(pv - LEVEL))); level = float(pv[ip])
        if abs(level - LEVEL) > LEVEL_TOL:
            raise ValueError(f"DEFECT no plev within {LEVEL_TOL} Pa of {LEVEL} (nearest {level})")
    def read(posv):
        outb = []
        for b0 in range(0, posv.size, BLOCK):
            x = da.isel(time=posv[b0:b0 + BLOCK], lat=slice(n0, n1))
            if want3d:
                x = x.isel(plev=ip)
            a_ = np.asarray(x.values, np.float32)
            outb.append(a_[:, ::-1, :] if desc else a_)
        return np.concatenate(outb)
    out = [read(first_pos)]
    for mm in dups:                                                # exact duplicates: keep the first, record; differing data: defect
        for q in where[mm][1:]:
            if not np.array_equal(read(np.array([q]))[0], out[0][mm - lo], equal_nan=True):
                raise ValueError(f"DEFECT {exp}: month {mm // 12}-{mm % 12 + 1:02d} duplicated with different data")
        notes.append(f"{exp}: month {mm // 12}-{mm % 12 + 1:02d} stored {where[mm].size}x, bit-identical, first kept")
    data = np.concatenate(out)
    return {"data": data, "lat": latA[k0:k1], "lon": lon, "months": wanted, "level": level, "calendar": cal, "time_source": tsrc,
            "plev_all_n": None if ip is None else int(pv.size), "lat_descending_in_store": desc, "lat_full_n": int(lat.size), "notes": notes}


def fetch_one(task):
    """Worker: one NetCDF (model, member, variable), never raises."""
    import xarray as xr
    t0 = time.time()
    model, member, var = task["model"], task["member"], task["var"]
    out = OUTDIR / fname(model, member, var)
    key = f"{model}|{member}|{var}"
    try:
        z._count_bytes(); z._BYTES[0] = 0
        parts = []
        for (exp, lo, hi) in WIN:
            last = None
            for attempt in range(3):                              # network errors are retried; defects are not
                try:
                    parts.append(read_one(task["urls"][exp], var, exp, lo, hi)); last = None; break
                except ValueError:
                    raise
                except Exception as e:  # noqa
                    last = e; time.sleep(5 * (attempt + 1))
            if last is not None:
                raise last
        h, s = parts
        if not (np.array_equal(h["lat"], s["lat"]) and np.array_equal(h["lon"], s["lon"])):
            raise ValueError("DEFECT lat/lon grid differs between historical and ssp245 stores")
        if h["level"] != s["level"]:
            raise ValueError(f"DEFECT level differs between experiments ({h['level']} vs {s['level']})")
        data = np.concatenate([h["data"], s["data"]])
        months = np.concatenate([h["months"], s["months"]])
        if data.shape[0] != NMONTHS or not np.array_equal(np.diff(months), np.ones(NMONTHS - 1)):
            raise ValueError("DEFECT joined axis is not 264 contiguous months")
        fin = np.isfinite(data)
        frac = float(fin.mean()); per_month_min = float(fin.mean(axis=(1, 2)).min())
        if var in VARS3D:
            if per_month_min < MIN_FINITE_3D:
                raise ValueError(f"DEFECT finite fraction {per_month_min:.3f} < {MIN_FINITE_3D} in a month")
        elif frac < 1.0:
            raise ValueError(f"DEFECT {int((~fin).sum())} non-finite values in a 2-D field (finite fraction {frac:.6f})")
        vmin, vmax = float(np.nanmin(data)), float(np.nanmax(data))
        extra = {"notes": h["notes"] + s["notes"]}
        if var == "hur":                                           # record (decision 2026-11-10): maximum and share of values > 110 % in 60S-60N
            band = np.abs(h["lat"]) <= 60
            v = data[:, band, :]; v = v[np.isfinite(v)]
            extra["hur_share_gt110_60S60N"] = float((v > 110).mean())
        if vmin < 0 and var in ("rsut", "rsutcs"):
            extra["notes"].append(f"minimum {vmin:.6g} W m-2 (< 0, accepted down to -0.1 as numerical noise, not clipped)")
        lo_, hi_ = RANGE[var]
        if vmin < lo_ or vmax > hi_:
            raise ValueError(f"DEFECT range {vmin:.4g}..{vmax:.4g} outside plausible {lo_}..{hi_}")
        yy, mm = months // 12, months % 12 + 1
        da = xr.DataArray(data, dims=("time", "lat", "lon"), coords={"time": np.arange(NMONTHS, dtype="int32"), "lat": h["lat"], "lon": h["lon"]},
                          attrs={"units": next(iter(UNITS[var])) if var != "od550aer" else "1", "source_stores": json.dumps(task["urls"])})
        ds = xr.Dataset({var: da, "year": (("time",), yy.astype("int32")), "month": (("time",), mm.astype("int8"))})
        ds.attrs.update({"model": model, "member": member, "variable": var, "table": TABLE[var], "grid_label": task["grid"],
                         "calendar_hist": h["calendar"], "calendar_ssp245": s["calendar"], "time_source": f"{h['time_source']} / {s['time_source']}",
                         "plev_found_Pa": -1.0 if h["level"] is None else h["level"], "lat_max_abs_kept": LATMAX,
                         "finite_fraction": frac, "min_finite_fraction_in_a_month": per_month_min, "value_min": vmin, "value_max": vmax,
                         "source_stores": json.dumps(task["urls"]), "catalogue": z.CAT_URL,
                         "fetch_notes": json.dumps(extra), "note": "historical 2003-01..2014-12 + ssp245 2015-01..2024-12; native grid; G23 pre-registration 2026-11-10"})
        tmp = out.with_name(out.name + ".tmp")
        ds.to_netcdf(tmp, encoding={var: {"zlib": True, "complevel": 4, "shuffle": True, "chunksizes": (12, data.shape[1], data.shape[2])}})
        os.replace(tmp, out)
        return {"key": key, "file": out.name, "status": "ok", "seconds": round(time.time() - t0, 1), "bytes_read": z._BYTES[0],
                "months": NMONTHS, "level": h["level"], "grid": task["grid"], "n_lat": int(h["lat"].size), "n_lon": int(h["lon"].size),
                "finite_fraction": frac, "min_finite_fraction_in_a_month": per_month_min, "vmin": vmin, "vmax": vmax,
                "calendar": [h["calendar"], s["calendar"]], "time_source": [h["time_source"], s["time_source"]],
                "lat_descending_in_store": h["lat_descending_in_store"], "plev_all_n": h["plev_all_n"], "source_stores": task["urls"], "extra": extra}
    except Exception as e:  # noqa
        kind = "defect" if isinstance(e, ValueError) and str(e).startswith("DEFECT") else "error"
        return {"key": key, "file": out.name, "status": "failed", "kind": kind, "error": f"{type(e).__name__}: {e}",
                "seconds": round(time.time() - t0, 1), "source_stores": task.get("urls")}


def fetch_gm(task):
    """Worker: global-mean (cos-latitude weighted, whole sphere, native grid) ts series -> <model>__<member>__ts_gm.nc.
    The main files keep |lat| <= 75 only; this is for the exploratory E_m vs global-warming-trend correlation."""
    import xarray as xr
    t0 = time.time(); model, member = task["model"], task["member"]
    out = OUTDIR / fname(model, member, "ts_gm"); key = f"{model}|{member}|ts_gm"
    try:
        z._count_bytes(); z._BYTES[0] = 0
        ser, mon = [], []
        for (exp, lo, hi) in WIN:
            r = read_one(task["urls"][exp], "ts", exp, lo, hi, latmax=90.0)
            w = np.cos(np.deg2rad(r["lat"]))
            ser.append((r["data"].astype(np.float64).mean(2) * w[None]).sum(1) / w.sum()); mon.append(r["months"])
        months = np.concatenate(mon)
        g = np.concatenate(ser)
        ds = xr.Dataset({"ts_gm": (("time",), g), "year": (("time",), (months // 12).astype("int32")), "month": (("time",), (months % 12 + 1).astype("int8"))},
                        coords={"time": np.arange(NMONTHS, dtype="int32")})
        ds.attrs.update({"model": model, "member": member, "variable": "ts_gm", "source_stores": json.dumps(task["urls"]),
                         "note": "cos(lat)-weighted whole-sphere mean of ts on the native grid, K"})
        tmp = out.with_name(out.name + ".tmp"); ds.to_netcdf(tmp); os.replace(tmp, out)
        return {"key": key, "file": out.name, "status": "ok", "seconds": round(time.time() - t0, 1), "bytes_read": z._BYTES[0],
                "source_stores": task["urls"]}
    except Exception as e:  # noqa
        kind = "defect" if isinstance(e, ValueError) and str(e).startswith("DEFECT") else "error"
        return {"key": key, "file": out.name, "status": "failed", "kind": kind, "error": f"{type(e).__name__}: {e}", "seconds": round(time.time() - t0, 1),
                "source_stores": task.get("urls")}


def valid_file(p, var):
    """Existing file is complete and valid: 264 months, the variable present, contiguous months, expected attributes."""
    import xarray as xr
    try:
        with xr.open_dataset(p) as d:
            m = d["year"].values.astype(int) * 12 + d["month"].values.astype(int) - 1
            return (var in d and d[var].shape[0] == NMONTHS and np.array_equal(np.diff(m), np.ones(NMONTHS - 1))
                    and d.attrs.get("variable") == var and int(m[0]) == 2003 * 12 and np.isfinite(d.attrs.get("finite_fraction", np.nan)))
    except Exception:  # noqa
        return False


def lookup(cat, model, member, var, exp):
    x = cat[(cat.source_id == model) & (cat.experiment_id == exp) & (cat.member_id == member) & (cat.table_id == TABLE[var])
            & (cat.variable_id == var)]
    st = sorted(set(zip(x.zstore, x.grid_label)))
    if len(st) > 1:
        raise RuntimeError(f"{len(st)} different stores for {model} {member} {var} {exp}: {st}")
    return st[0] if st else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--models", default=None)
    ap.add_argument("--vars", default=None)
    ap.add_argument("--global-ts", action="store_true", help="fetch only the whole-sphere ts means (<model>__<member>__ts_gm.nc)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    if a.workers > 6:
        raise SystemExit("at most 6 fetch processes")
    OUTDIR.mkdir(parents=True, exist_ok=True)
    cat = z.load_catalogue(False)
    zman = json.loads((z.OUTDIR / "MANIFEST.json").read_text())
    sel = json.loads((z.OUTDIR / "SELECTION.json").read_text())["scenarios"]["ssp245"]
    models = sorted(sel)
    want_m = set(a.models.split(",")) if a.models else None
    want_v = set(a.vars.split(",")) if a.vars else None
    dropped, selection, jobs = {}, {}, []
    for m in models:
        mem = sel[m]["primary"]
        info = {"member": mem, "variables": {}}
        miss = []
        for v in REQUIRED + OPTIONAL:
            found = {}
            for exp, _, _ in WIN:
                r = lookup(cat, m, mem, v, exp)
                found[exp] = r
            if all(found.values()):
                info["variables"][v] = {"urls": {e: r[0] for e, r in found.items()}, "grid": sorted({r[1] for r in found.values()})}
            else:
                (miss if v in REQUIRED else info.setdefault("optional_missing", [])).append(
                    f"{v} ({', '.join(e for e, r in found.items() if not r)})")
        info["missing_required"] = miss
        selection[m] = info
        if miss:
            dropped[m] = {"member": mem, "reason": "required variable missing in the Pangeo catalogue snapshot for this member: " + "; ".join(miss)}
            continue
        if want_m and m not in want_m:
            continue
        for v in REQUIRED + OPTIONAL:
            if v not in info["variables"] or (want_v and v not in want_v):
                continue
            g = info["variables"][v]
            jobs.append({"model": m, "member": mem, "var": v, "urls": g["urls"], "grid": ",".join(g["grid"])})
    (OUTDIR / "SELECTION.json").write_text(json.dumps({"catalogue_sha256": zman["pangeo-cmip6.csv"]["sha256"], "models": selection}, indent=1))
    (OUTDIR / "DROPPED.json").write_text(json.dumps(dropped, indent=1))
    man_p, fail_p = OUTDIR / "MANIFEST.json", OUTDIR / "FAILURES.json"
    man = json.loads(man_p.read_text()) if man_p.exists() else {}
    man["_decisions_2026-11-10"] = {
        "context": "made after the first fetch pass (258/273 ok, 15 failed), before any reconstruction existed; they relax the checks written in this script's first version",
        "1": "rsut/rsutcs minimum accepted down to -0.1 W m-2 (numerical noise); no clipping",
        "2": "hur maximum accepted up to 250 % (a few supersaturated cells); no clipping; per-file maximum (vmax) and share of 700 hPa values > 110 % in 60S-60N recorded",
        "3": "time-axis check applied to Jan 2003-Dec 2024 only; months located by label (stores may be in non-chronological block order); exact duplicates keep the first; differing duplicates or missing months are a defect",
        "4": "od550aer: units '1.0' accepted; maximum accepted up to 100; CNRM-ESM2-1 historical time axis holds float64 bit patterns in an int64 array (not decodable): no aerosol sensitivity for that model"}
    fails = json.loads(fail_p.read_text()) if fail_p.exists() else {}
    if a.global_ts:
        jobs = [dict(j, var="ts_gm") for j in jobs if j["var"] == "ts"]
        worker = fetch_gm
        todo = [j for j in jobs if a.overwrite or not (OUTDIR / fname(j["model"], j["member"], "ts_gm")).exists()]
    else:
        worker = fetch_one
        todo = [j for j in jobs if a.overwrite or not valid_file(OUTDIR / fname(j["model"], j["member"], j["var"]), j["var"])]
    print(f"{len(selection)} models in G20 sample, {len(dropped)} dropped (missing required variable): {sorted(dropped)}", flush=True)
    print(f"{len(jobs)} files wanted, {len(jobs) - len(todo)} present and valid, {len(todo)} to fetch", flush=True)
    if a.dry_run:
        return
    t0 = time.time(); tot = 0; ok = 0
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(worker, j) for j in todo]
        for k, f in enumerate(as_completed(futs), 1):
            r = f.result()
            if r["status"] == "ok":
                p = OUTDIR / r["file"]
                man[r["file"]] = {"source_urls": r["source_stores"], "catalogue": z.CAT_URL, "catalogue_sha256": zman["pangeo-cmip6.csv"]["sha256"],
                                  "bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                                  "bytes_read_from_store": r["bytes_read"], "seconds": r["seconds"],
                                  **{k: r[k] for k in ("months", "level", "grid", "n_lat", "n_lon", "finite_fraction", "vmin", "vmax", "calendar") if k in r},
                                  "fetched_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
                if r.get("extra"):
                    man[r["file"]].update(r["extra"])
                if "level" in r:
                    man[r["file"]]["plev_found_Pa"] = man[r["file"]].pop("level")
                fails.pop(r["key"], None); tot += r["bytes_read"]; ok += 1
            else:
                fails[r["key"]] = {"kind": r["kind"], "error": r["error"], "source_stores": r["source_stores"],
                                   "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            man_p.write_text(json.dumps(man, indent=1, sort_keys=True)); fail_p.write_text(json.dumps(fails, indent=1, sort_keys=True))
            print(f"{k}/{len(todo)} {r['status']} {r['file']} {r['seconds']}s {r.get('bytes_read', 0) / 1e6:.0f} MB {r.get('error', '')[:150]}", flush=True)
    dt = time.time() - t0
    print(f"done: {ok}/{len(todo)} ok, {tot / 1e6:.0f} MB read from stores in {dt:.0f} s ({tot / 1e6 / max(dt, 1):.1f} MB/s)", flush=True)


if __name__ == "__main__":
    main()
