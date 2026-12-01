"""G55 acquisition: all daytime ocean CERES SSF Ed4A footprints (Terra-FM1 / Aqua-FM3 with MODIS) in 40-60 S, 20 S-20 N and
40-60 N, with the six MODIS radiances and the unfiltered CERES SW radiance (reducer: darkening.ssf.select_allfp).

Usage: python scripts/acquisition/fetch_ssf_allfp.py {terra|aqua} START END [--days 1,8,15,22] [--workers 4]   (START/END = YYYY-MM)
Output: data/extract/ssf_allfp_<sat>/YYYY/ssf_allfp_<sat>_YYYYMMDD.nc (one file per day, the union of that day's hourly
granules), MANIFEST.json (per day: every source granule with URL, bytes, sha256) and CMR_LISTING_<days>.json (cache).
Granule selection rule: ALL 24 hourly granules of each listed day (highest configuration code per hour). Evidence
(2010 day-15 extracts of the P1 footprint test, bands taken with SZA < 80): the three bands together have daytime footprints in
18-23 of 24 hourly granules per day (cloud-selected footprints, so a lower bound on the hours with any footprints), so a
granule-level pre-selection would drop at most ~3 granules a day and would need the orbit phase of each day; it was not used.
Each granule is streamed to a temp file, reduced and deleted. Workers are processes (HDF4 is not thread-safe).
A day is written only if every listed hourly granule was reduced; a failed day is reported and retried on the next run.
"""
import argparse, calendar, hashlib, json, os, time, urllib.request
import numpy as np, xarray as xr
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from darkening.config import ROOT, secret
from darkening.fetch import cmr_granules, data_url

SATS = {"terra": "CER_SSF_Terra-FM1-MODIS", "aqua": "CER_SSF_Aqua-FM3-MODIS"}
VERSION = "Edition4A"


def list_day_granules(short, months, days, cache):
    key = {"short": short, "version": VERSION, "months": months, "days": days}
    if cache.exists():
        c = json.loads(cache.read_text())
        if c["key"] == key:
            return c["by_day"]
    wins = [(f"{ym}-{d:02d}", f"{ym}-{d:02d}T00:00:00Z,{ym}-{d:02d}T23:59:59Z") for ym in months for d in days
            if d <= calendar.monthrange(int(ym[:4]), int(ym[5:]))[1]]
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(lambda w: cmr_granules(short, VERSION, w[1]), wins))
    by_day = {}
    for (day, _), ents in zip(wins, res):
        hours = {}
        for e in sorted(ents, key=lambda e: e["title"]):
            if e["time_start"][:10] == day:
                hours[e["time_start"][11:13]] = {"title": e["title"], "url": data_url(e)}      # highest config code wins
        if hours:
            by_day[day] = hours
    cache.write_text(json.dumps({"key": key, "listed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "by_day": by_day}))
    return by_day


def one_day(sat, day, hours, out_dir, token):
    from darkening.ssf import select_allfp
    tmp = out_dir / f".{day}.{os.getpid()}.part"
    parts, recs = [], {}
    try:
        for hh in sorted(hours):
            url = hours[hh]["url"]
            for attempt in range(4):
                try:
                    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
                    with urllib.request.urlopen(req, timeout=180) as r, tmp.open("wb") as f:
                        h = hashlib.sha256(); n = 0
                        while chunk := r.read(1 << 22):
                            f.write(chunk); h.update(chunk); n += len(chunk)
                        cl = r.headers.get("Content-Length")
                        if cl is not None and int(cl) != n:
                            raise IOError(f"truncated download: {n} of {cl} bytes")
                    break
                except Exception as err:
                    if attempt == 3:
                        raise RuntimeError(f"{day} {hh}: download failed after 4 attempts: {type(err).__name__}: {err}") from None
                    time.sleep(2 ** (attempt + 1))
            ds = select_allfp(tmp)
            tmp.unlink(missing_ok=True)
            recs[hh] = {"source_url": url, "source_bytes": n, "source_sha256": h.hexdigest(),
                        "n_footprints": 0 if ds is None else int(ds.sizes["fp"])}
            if ds is not None:
                parts.append(ds.assign(hour=("fp", np.full(ds.sizes["fp"], int(hh), np.int8))))
    finally:
        tmp.unlink(missing_ok=True)
    out = xr.concat(parts, "fp") if parts else xr.Dataset(attrs={"empty": 1})
    out.attrs.update(day=day, satellite=sat, granules=len(hours), swir_um=parts[0].attrs["swir_um"] if parts else 0.0)
    (out_dir / day[:4]).mkdir(exist_ok=True)
    dest = out_dir / day[:4] / f"{out_dir.name}_{day.replace('-', '')}.nc"
    part = dest.with_suffix(".nc.tmp")
    out.to_netcdf(part, encoding={v: {"zlib": True, "complevel": 4} for v in out.data_vars})
    part.rename(dest)
    return day, {"granules": recs, "n_footprints": int(sum(r["n_footprints"] for r in recs.values())),
                 "extracted_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sat", choices=sorted(SATS)); ap.add_argument("start"); ap.add_argument("end")
    ap.add_argument("--days", default="1,8,15,22"); ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    out_dir = ROOT / "data" / "extract" / f"ssf_allfp_{a.sat}"
    out_dir.mkdir(parents=True, exist_ok=True)
    days = [int(x) for x in a.days.split(",")]
    months = [f"{y}-{m:02d}" for y in range(int(a.start[:4]), int(a.end[:4]) + 1) for m in range(1, 13) if a.start <= f"{y}-{m:02d}" <= a.end]
    by_day = list_day_granules(SATS[a.sat], months, days, out_dir / f"CMR_LISTING_{a.start}_{a.end}_{a.days.replace(',', '-')}.json")
    man_path = out_dir / "MANIFEST.json"
    manifest = json.loads(man_path.read_text()) if man_path.exists() else {}
    todo = [d for d in sorted(by_day) if d not in manifest or not (out_dir / d[:4] / f"{out_dir.name}_{d.replace('-', '')}.nc").exists()]
    print(f"{a.sat}: {len(by_day)} days listed ({sum(len(v) for v in by_day.values())} granules), {len(todo)} to do", flush=True)
    token = secret("EARTHDATA_TOKEN"); failed = []; t0 = time.time(); nb = 0
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(one_day, a.sat, d, by_day[d], out_dir, token): d for d in todo}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                day, rec = f.result()
            except Exception as err:
                failed.append(futs[f]); print(f"[{i}/{len(futs)}] {futs[f]} FAILED {err!r}", flush=True); continue
            manifest[day] = rec
            man_path.write_text(json.dumps(manifest, indent=0, sort_keys=True))
            nb += sum(g["source_bytes"] for g in rec["granules"].values())
            el = time.time() - t0
            print(f"[{i}/{len(futs)}] {day} {rec['n_footprints']} fp; {nb / 1e6 / el:.1f} MB/s; eta {el / i * (len(futs) - i) / 3600:.2f} h", flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} days failed: {failed}")


if __name__ == "__main__":
    main()
