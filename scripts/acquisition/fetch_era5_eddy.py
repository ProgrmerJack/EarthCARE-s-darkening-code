"""Fetch 6-hourly ERA5 fields for the SH storm-track (baroclinic activity) predictor of G9.

850 hPa meridional wind (v850; primary: band-pass 2-6 day variance v'v') and mean sea-level pressure (secondary), at
00/06/12/18 UTC, 25-75 S, 1-degree grid, one output file per year and variable.
Sources:
  cds   (default) Copernicus CDS, one request per year and variable, 1-degree by CDS regridding. On 2026-11-04 both
        requests sat queued ("accepted") for 12 h without starting.
  gdex  NCAR GDEX copy of the same ERA5 analyses (ds633.0, e5.oper.an.pl / e5.oper.an.sfc), subset server-side by
        THREDDS NCSS: one level, 25-75 S, every 4th 0.25-degree point (1 degree by subsampling, not regridding),
        every 6th hour. One request per day (v850) or month (msl); requests run in parallel (--workers).
Usage: python scripts/acquisition/fetch_era5_eddy.py 2002 2024 [--kind v850|msl] [--source cds|gdex] [--workers 8]
Output: data/raw/era5_eddy/era5_{v850,msl}_YYYY.nc (variable v or msl; dims valid_time, latitude, longitude, and
pressure_level for v850), read-only once written, and MANIFEST.json (source and per-piece sha256 for gdex).
A restart skips finished years.
"""
import calendar, fcntl, hashlib, json, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import xarray as xr

from darkening.config import RAW, secret

OUT = RAW / "era5_eddy"
COMMON = {"product_type": ["reanalysis"], "month": [f"{m:02d}" for m in range(1, 13)], "day": [f"{d:02d}" for d in range(1, 32)],
          "time": ["00:00", "06:00", "12:00", "18:00"], "grid": [1.0, 1.0], "area": [-25, 0, -75, 359],
          "data_format": "netcdf", "download_format": "unarchived"}
KINDS = {"v850": ("reanalysis-era5-pressure-levels", {"variable": ["v_component_of_wind"], "pressure_level": ["850"]}),
         "msl": ("reanalysis-era5-single-levels", {"variable": ["mean_sea_level_pressure"]})}
NCSS = "https://thredds.rda.ucar.edu/thredds/ncss/grid/files/g/d633000"
SUB = "north=-25&south=-75&west=0&east=359.75&horizStride=4&temporal=all&timeStride=6&accept=netcdf"


def get_cds(kind, year):
    import cdsapi
    dest = OUT / f"era5_{kind}_{year}.nc"
    name, extra = KINDS[kind]
    c = cdsapi.Client(url="https://cds.climate.copernicus.eu/api", key=secret("CDSAPI_KEY"), quiet=True)
    for attempt in range(48):
        try:
            c.retrieve(name, {**COMMON, **extra, "year": [str(year)]}, str(dest) + ".part")
            break
        except Exception as err:
            if attempt == 47:
                raise
            print(f"{dest.name}: {type(err).__name__}: {str(err)[:200]}; retry {attempt + 1} in 5 min", flush=True)
            time.sleep(300)
    return {"source": "cds", "request": {**COMMON, **extra, "year": [str(year)]}}


def _gdex_urls(kind, year):
    if kind == "v850":
        out = []
        for m in range(1, 13):
            for d in range(1, calendar.monthrange(year, m)[1] + 1):
                ymd = f"{year}{m:02d}{d:02d}"
                out.append(f"{NCSS}/e5.oper.an.pl/{year}{m:02d}/e5.oper.an.pl.128_132_v.ll025uv.{ymd}00_{ymd}23.nc?var=V&vertCoord=850&{SUB}")
        return out
    return [f"{NCSS}/e5.oper.an.sfc/{year}{m:02d}/e5.oper.an.sfc.128_151_msl.ll025sc.{year}{m:02d}0100_{year}{m:02d}"
            f"{calendar.monthrange(year, m)[1]:02d}23.nc?var=MSL&{SUB}" for m in range(1, 13)]


def _valid(path, var, times):
    """The piece holds `var` on the 25-75 S, 0-359 1-degree grid (850 hPa for V) at exactly `times`. On 2026-11-05 the
    GDEX THREDDS server answered one request with another request's result (Z, 1995-12-18, other region)."""
    try:
        with xr.open_dataset(path, decode_times=False) as d:
            if var not in d:
                return False
            t0 = np.datetime64("1900-01-01T00")
            t = t0 + d.time.values.astype("int64").astype("timedelta64[h]")
            la, lo = d.latitude.values, d.longitude.values
            ok = (t.size == times.size and (t == times).all() and la.size == 51 and np.isclose(la.max(), -25) and np.isclose(la.min(), -75)
                  and lo.size == 360 and np.isclose(lo.min(), 0) and np.isclose(lo.max(), 359))
            if var == "V":
                ok = ok and np.allclose(d.level.values, [850.0])
            return bool(ok and np.isfinite(d[var].values).all())
    except Exception:
        return False


def _fetch(url, path, var, times):
    for attempt in range(8):
        try:
            with urllib.request.urlopen(url, timeout=180) as r:
                b = r.read()
            if b[:3] not in (b"CDF", b"\x89HD"):
                raise IOError(f"not netCDF: {b[:80]!r}")
            chk = path.with_suffix(".chk"); chk.write_bytes(b)
            if not _valid(chk, var, times):
                chk.unlink()
                raise IOError("response failed validation (wrong variable, grid, level or times)")
            chk.unlink()
            tmp = path.with_suffix(".tmp"); tmp.write_bytes(b); tmp.rename(path)     # atomic: a killed job leaves no
            return hashlib.sha256(b).hexdigest()                                         # truncated piece that looks done
        except Exception as e:
            if attempt == 7:
                raise RuntimeError(f"{url}: {e}") from None
            time.sleep(15 * (attempt + 1))


def get_gdex(kind, year, workers):
    tmp = OUT / f"_parts_{kind}_{year}"; tmp.mkdir(exist_ok=True)
    urls = _gdex_urls(kind, year)
    paths = [tmp / f"{i:03d}.nc" for i in range(len(urls))]
    var = "V" if kind == "v850" else "MSL"
    if kind == "v850":
        days = np.arange(np.datetime64(f"{year}-01-01"), np.datetime64(f"{year + 1}-01-01"))
        expect = [np.datetime64(d, "h") + np.arange(0, 24, 6).astype("timedelta64[h]") for d in days]
    else:
        expect = [np.arange(np.datetime64(f"{year}-{m:02d}-01T00"), np.datetime64(f"{year + (m == 12)}-{m % 12 + 1:02d}-01T00"),
                            np.timedelta64(6, "h")) for m in range(1, 13)]
    todo = [(u, p, var, e) for u, p, e in zip(urls, paths, expect) if not (p.exists() and _valid(p, var, e))]
    if todo:
        print(f"{kind} {year}: fetching {len(todo)} of {len(urls)} pieces", flush=True)
    for rnd in range(30):                    # the server returns 502/504 in bursts: retry failed pieces in later passes
        failed = []
        def _try(a):
            try:
                _fetch(*a)
            except Exception as e:
                failed.append((a, str(e)[-80:]))
        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(_try, todo))
        if not failed:
            break
        print(f"{kind} {year}: {len(failed)} pieces failed in pass {rnd + 1} ({failed[0][1]}); retrying in {min(60 * (rnd + 1), 900)} s", flush=True)
        todo = [a for a, _ in failed]
        time.sleep(min(60 * (rnd + 1), 900))
    else:
        raise RuntimeError(f"{kind} {year}: {len(todo)} pieces still failing after 30 passes")
    sha = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    ds = xr.open_mfdataset(paths, combine="by_coords")[var].load()
    ds = ds.rename({"time": "valid_time"} | ({"level": "pressure_level"} if "level" in ds.dims else {}))
    t = ds.valid_time.values
    exp = np.arange(np.datetime64(f"{year}-01-01T00"), np.datetime64(f"{year + 1}-01-01T00"), np.timedelta64(6, "h"))
    if t.size != exp.size or not np.all(t == exp.astype(t.dtype)):
        raise RuntimeError(f"{kind} {year}: {t.size} time steps, expected {exp.size} 6-hourly")
    ds.rename("v" if kind == "v850" else "msl").to_dataset().to_netcdf(OUT / f"era5_{kind}_{year}.nc.part")
    for p in paths:
        p.unlink()
    tmp.rmdir()
    return {"source": "gdex ds633.0 via THREDDS NCSS", "urls": urls, "piece_sha256": sha}


def get(kind, year, source, workers):
    dest = OUT / f"era5_{kind}_{year}.nc"
    if dest.exists():
        return "skip"
    info = get_cds(kind, year) if source == "cds" else get_gdex(kind, year, workers)
    (OUT / (dest.name + ".part")).rename(dest)
    dest.chmod(0o444)
    man_path = OUT / "MANIFEST.json"
    entry = {**info, "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(), "fetched_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    with open(OUT / ".manifest.lock", "w") as lk:          # several workers (disjoint year ranges) share the manifest
        fcntl.flock(lk, fcntl.LOCK_EX)
        man = json.loads(man_path.read_text()) if man_path.exists() else {}
        man[dest.name] = entry
        tmp = man_path.with_suffix(".tmp"); tmp.write_text(json.dumps(man, indent=1, sort_keys=True)); tmp.replace(man_path)
    return "ok"


def main():
    y0, y1 = int(sys.argv[1]), int(sys.argv[2])
    arg = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
    source, workers = arg("--source", "cds"), int(arg("--workers", "8"))
    OUT.mkdir(parents=True, exist_ok=True)
    kinds = [arg("--kind", None)] if "--kind" in sys.argv else list(KINDS)
    for kind in kinds:
        for y in range(y0, y1 + 1):
            print(kind, y, get(kind, y, source, workers), flush=True)


if __name__ == "__main__":
    main()
