"""Acquire MISR MIL2TCAL v002 orbits for the Terra SSF sample days (15th of each month, 2003-2022) and keep only the
values collocated with the stored Terra footprints (darkening.misr). Each 480 MB orbit granule is streamed,
checksummed, reduced and deleted. Quarter months (Jan/Apr/Jul/Oct) are queued first, so an evenly spread subset is
complete early in the ~1.7 TB stream.
Usage: python scripts/acquisition/fetch_misr.py [--workers 3] [--start 2003-01] [--end 2022-12]
Output: data/extract/misr_tc/misr_tc_YYYYMMDD.nc + MANIFEST.json (granules and sha256).
Needs EARTHDATA_TOKEN and the ssf_terra / ssf_terra_clr extracts on disk.
"""
import hashlib, json, re, sys, time, urllib.request
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import xarray as xr

from darkening import misr
from darkening.config import ROOT, secret
from darkening.fetch import cmr_granules, data_url

OUT = ROOT / "data" / "extract" / "misr_tc"
SSF = {"terra": 1, "terra_clr": 3}                  # same ds codes as the GERB collocations


def footprints(day):
    cols = {"ds": [], "stamp": [], "fp_idx": [], "cls": [], "t_unix": [], "lat": [], "lon": []}
    for name, code in SSF.items():
        for f in sorted((ROOT / "data" / "extract" / f"ssf_{name}").glob(f"ssf_{name}_{day}??.nc")):
            with xr.open_dataset(f) as ds:
                if "time" not in ds:
                    continue
                n = ds.sizes["fp"]
                lon = ds.lon.values.astype(np.float64)
                cols["ds"].append(np.full(n, code, np.int8)); cols["stamp"].append(np.full(n, int(f.stem[-10:]), np.int64))
                cols["fp_idx"].append(np.arange(n, dtype=np.int32)); cols["cls"].append(ds.cls.values.astype(np.int8))
                cols["t_unix"].append((ds.time.values - 2440587.5) * 86400.0)
                cols["lat"].append(ds.lat.values.astype(np.float64)); cols["lon"].append(np.where(lon > 180, lon - 360, lon))
    return {c: np.concatenate(v) for c, v in cols.items()} if cols["ds"] else None


def _ts(s):
    return datetime.strptime(s[:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc).timestamp()


def _download(url, dest, token):
    for a in range(5):
        try:
            h = hashlib.sha256()
            n = 0
            with urllib.request.urlopen(urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"}), timeout=180) as r, \
                    open(dest, "wb") as f:
                size = r.headers.get("Content-Length")
                while b := r.read(1 << 22):
                    f.write(b); h.update(b); n += len(b)
            if size is not None and n != int(size):          # an early close raises nothing in urllib
                raise IOError(f"truncated: {n} of {size} bytes")
            return h.hexdigest()
        except Exception as e:
            if a == 4:
                raise RuntimeError(f"{url}: {type(e).__name__}: {e}") from None
            time.sleep(10 * (a + 1))


def one_day(day, done):
    dest = OUT / f"misr_tc_{day}.nc"
    if dest.name in done and dest.exists():
        return dest.name, "skip", None
    fp = footprints(day)
    if fp is None:
        return dest.name, "no footprints", None
    d = f"{day[:4]}-{day[4:6]}-{day[6:]}"
    t0, t1 = fp["t_unix"].min(), fp["t_unix"].max()
    listed = cmr_granules("MIL2TCAL", "002", f"{d}T00:00:00Z,{d}T23:59:59Z")
    # CMR lists several production versions per orbit (F04_0007, F04_0008, F05_0011); F05_0011 exists for every orbit
    # sampled 2003-2022 (checked 2026-10-30), so only it is used: one version for the whole record, one granule per orbit
    by_orbit = {}
    for g in listed:
        m = re.search(r"_O(\d+)_F05_0011", g["title"])
        if m:
            by_orbit[m.group(1)] = g
    orbits_all = {re.search(r"_O(\d+)_", g["title"]).group(1) for g in listed if re.search(r"_O(\d+)_", g["title"])}
    grans = [g for g in by_orbit.values() if _ts(g["time_end"]) >= t0 and _ts(g["time_start"]) <= t1]
    token = secret("EARTHDATA_TOKEN")
    parts, rec = [], {}
    for g in grans:
        a, b = _ts(g["time_start"]), _ts(g["time_end"])
        k = np.nonzero((fp["t_unix"] >= a) & (fp["t_unix"] <= b))[0]
        if not len(k):
            continue
        url = data_url(g); tmp = OUT / (Path(url).name + ".part")
        try:
            sha = _download(url, tmp, token)
            ds = misr.extract(tmp, {c: v[k] for c, v in fp.items() if c != "t_unix"})
        finally:
            tmp.unlink(missing_ok=True)
        rec[Path(url).name] = sha
        if ds is not None:
            parts.append(ds.assign(orbit_start_unix=("fp", np.full(ds.sizes["fp"], a))))
    ds = xr.concat(parts, "fp") if parts else xr.Dataset(attrs={"empty": 1})
    ds.attrs.update(day=day, n_granules=len(rec), n_footprints=len(fp["ds"]), window_px=2 * misr.WIN + 1, version="F05_0011",
                    n_orbits_without_F05_0011=len(orbits_all - set(by_orbit)))
    ds.to_netcdf(dest, encoding={v: {"zlib": True, "complevel": 4} for v in ds.data_vars})
    return dest.name, f"ok ({ds.sizes.get('fp', 0)} matched of {len(fp['ds'])}, {len(rec)} orbits)", \
        {"granules": rec, "extracted_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def main():
    a = sys.argv[1:]
    workers = int(a[a.index("--workers") + 1]) if "--workers" in a else 3
    start = a[a.index("--start") + 1] if "--start" in a else "2003-01"
    end = a[a.index("--end") + 1] if "--end" in a else "2022-12"
    OUT.mkdir(parents=True, exist_ok=True)
    man_path = OUT / "MANIFEST.json"
    manifest = json.loads(man_path.read_text()) if man_path.exists() else {}
    days = [f"{y}{m:02d}15" for y in range(int(start[:4]), int(end[:4]) + 1) for m in range(1, 13)
            if start <= f"{y}-{m:02d}" <= end]
    days.sort(key=lambda d: (int(d[4:6]) not in (1, 4, 7, 10), d))     # quarter months first
    print(f"{len(days)} days", flush=True)
    failed = []
    with ProcessPoolExecutor(workers) as ex:
        futs = {ex.submit(one_day, d, set(manifest)): d for d in days}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                name, status, rec = f.result()
            except Exception as e:
                failed.append(futs[f]); print(f"[{i}/{len(futs)}] {futs[f]} FAILED {e!r}", flush=True); continue
            if rec:
                manifest[name] = rec; man_path.write_text(json.dumps(manifest, indent=1, sort_keys=True))
            print(f"[{i}/{len(futs)}] {name} {status}", flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} days failed: {failed}")


if __name__ == "__main__":
    main()
