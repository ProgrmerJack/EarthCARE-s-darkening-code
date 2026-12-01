"""Fetch ERA5 monthly means for cloud-controlling factors on the CERES 1-degree grid (cell centres x.5).

Single levels: SST, skin T, 2 m T, 2 m dewpoint, surface pressure, MSLP, 10 m u/v, 10 m wind speed.
Pressure levels (700, 850, 1000 hPa): T, RH, omega, geopotential.
--plt (G99): temperature only at 500, 300, 200, 100 and 50 hPa, era5_plt_YYYY-YYYY.nc.
--gdex (G99, 2026-11-27; the CDS queue held the --plt blocks for hours): the same temperatures from NCAR GDEX d633001 (ERA5
monthly means, 0.25 deg) via THREDDS NCSS, subset server-side to the x.5-degree nodes 59.5 S-59.5 N (native 0.25-degree grid
points, i.e. the CDS 1-degree grid positions), one request per level-year, 16 parallel (rerun failures with --workers 4; d633001 ends 2022, so 2023-24 come from CDS); plus 700 hPa for 2007 and 2017 to check
identity with the CDS files. Output data/raw/era5_gdex_plt/era5_t_<level>_<year>.nc + MANIFEST.json (URL, sha256).
Usage: python scripts/acquisition/fetch_era5_monthly.py 2002 2025 [--block 6] [--plt]
Output: data/raw/era5_monthly/era5_{sl,pl,plt}_YYYY-YYYY.nc (read-only once written)
CDS rejects bursts of parallel requests from one user (4 at once were rejected on 2026-10-29), so requests
are multi-year blocks submitted one at a time. A restart adopts a matching job already queued or finished at CDS
(same dataset, years and variables) instead of submitting a duplicate that would wait at the back of the queue.
"""
import sys, time
from concurrent.futures import ThreadPoolExecutor
import cdsapi
from ecmwf.datastores import Client

from darkening.config import RAW, secret

OUT = RAW / "era5_monthly"
GRID = {"grid": [1.0, 1.0], "area": [89.5, 0.5, -89.5, 359.5]}
SL = ["sea_surface_temperature", "skin_temperature", "2m_temperature", "2m_dewpoint_temperature", "surface_pressure",
      "mean_sea_level_pressure", "10m_u_component_of_wind", "10m_v_component_of_wind", "10m_wind_speed"]
PL = ["temperature", "relative_humidity", "vertical_velocity", "geopotential"]


def _adopt(name, req, dest):
    """Wait on and download a matching CDS job from an earlier run; True if one was found and downloaded."""
    c = Client(url="https://cds.climate.copernicus.eu/api", key=secret("CDSAPI_KEY"))
    same = lambda r: (r.collection_id == name and r.request.get("year") == req["year"]
                      and sorted(r.request.get("variable", [])) == sorted(req["variable"]))
    for rid in c.get_jobs(limit=50, sortby="created", status=["accepted", "running", "successful"]).request_ids:
        r = c.get_remote(rid)
        if same(r):
            print(f"{dest.name}: adopting CDS job {rid} ({r.status})", flush=True)
            r.download(str(dest) + ".part")
            return True
    return False


def get(kind, years):
    dest = OUT / f"era5_{kind}_{years[0]}-{years[-1]}.nc"
    if dest.exists():
        return dest, "skip"
    c = cdsapi.Client(url="https://cds.climate.copernicus.eu/api", key=secret("CDSAPI_KEY"), quiet=True)
    common = {"product_type": ["monthly_averaged_reanalysis"], "year": [str(y) for y in years], "month": [f"{m:02d}" for m in range(1, 13)],
              "time": ["00:00"], "data_format": "netcdf", "download_format": "unarchived", **GRID}
    if kind == "sl":
        name, req = "reanalysis-era5-single-levels-monthly-means", {**common, "variable": SL}
    elif kind == "plt":
        name, req = "reanalysis-era5-pressure-levels-monthly-means", {**common, "variable": ["temperature"],
                                                                     "pressure_level": ["50", "100", "200", "300", "500"]}
    else:
        name, req = "reanalysis-era5-pressure-levels-monthly-means", {**common, "variable": PL, "pressure_level": ["700", "850", "1000"]}
    for attempt in range(48):                        # CDS rejects when this account's queue slots are full: wait, retry
        if attempt == 0 and _adopt(name, req, dest):
            break
        try:
            c.retrieve(name, req, str(dest) + ".part")
            break
        except Exception as err:
            if "Maximum number queued requests" not in str(err) or attempt == 47:
                raise
            print(f"{dest.name}: queue full at CDS, retry {attempt + 1} in 10 min", flush=True)
            time.sleep(600)
    (OUT / (dest.name + ".part")).rename(dest)
    dest.chmod(0o444)
    return dest, "ok"


GDEX = "https://thredds.rda.ucar.edu/thredds/ncss/grid/files/g/d633001/e5.moda.an.pl"


def _gdex_one(level, year):
    import hashlib, urllib.request
    import numpy as np, xarray as xr
    out = RAW / "era5_gdex_plt"; dest = out / f"era5_t_{level}_{year}.nc"
    if dest.exists():
        return dest.name, None
    url = (f"{GDEX}/{year}/e5.moda.an.pl.128_130_t.ll025sc.{year}010100_{year}120100.nc?var=T&vertCoord={level}"
           "&north=59.5&south=-59.5&west=0.5&east=359.5&horizStride=4&temporal=all&accept=netcdf")
    for attempt in range(10):
        try:
            with urllib.request.urlopen(url, timeout=600) as r:
                b = r.read()
            tmp = dest.with_suffix(".chk"); tmp.write_bytes(b)
            with xr.open_dataset(tmp) as d:              # GDEX once answered with another request's result (FAILURES.md)
                la, lo, lv = d.latitude.values, d.longitude.values, d.level.values
                ok = ("T" in d and d.T.shape == (12, 1, 120, 360) and np.allclose(lv, [level]) and np.isclose(la.max(), 59.5)
                      and np.isclose(la.min(), -59.5) and np.isclose(lo.min(), 0.5) and np.isclose(lo.max(), 359.5)
                      and pd_years(d.time.values) == {year} and np.isfinite(d.T.values).all())
            if not ok:
                tmp.unlink(); raise IOError("response failed validation")
            tmp.rename(dest)
            return dest.name, {"url": url, "sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b)}
        except Exception as e:
            if attempt == 9:
                raise RuntimeError(f"{level} {year}: {e}") from None
            time.sleep(15 * (attempt + 1))


def pd_years(t):
    import pandas as pd
    return set(pd.DatetimeIndex(t).year)


def gdex(y0, y1):
    import json
    out = RAW / "era5_gdex_plt"; out.mkdir(parents=True, exist_ok=True)
    jobs = [(L, y) for y in range(y0, min(y1, 2022) + 1) for L in (500, 300, 200, 100, 50)] + [(700, 2007), (700, 2017)]   # d633001 ends 2022
    mp = out / "MANIFEST.json"; man = json.loads(mp.read_text()) if mp.exists() else {}
    failed = []
    nw = int(sys.argv[sys.argv.index('--workers') + 1]) if '--workers' in sys.argv else 16
    with ThreadPoolExecutor(nw) as ex:
        for (L, y), f in zip(jobs, [ex.submit(_gdex_one, L, y) for L, y in jobs]):
            try:
                name, rec = f.result()
                if rec:
                    man[name] = rec; mp.write_text(json.dumps(man, indent=1, sort_keys=True))
                print(name, "ok", flush=True)
            except Exception as e:
                failed.append((L, y)); print(L, y, "FAILED", e, flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} failed: {failed}")


def main():
    if "--gdex" in sys.argv:
        return gdex(int(sys.argv[1]), int(sys.argv[2]))
    y0, y1 = int(sys.argv[1]), int(sys.argv[2])
    block = int(sys.argv[sys.argv.index("--block") + 1]) if "--block" in sys.argv else 6
    OUT.mkdir(parents=True, exist_ok=True)
    years = list(range(y0, y1 + 1))
    blocks = [years[i:i + block] for i in range(0, len(years), block)]
    kinds = ("plt",) if "--plt" in sys.argv else ("pl", "sl")
    jobs = [(k, b) for k in kinds for b in blocks]   # pressure levels first: they have run fastest on CDS
    with ThreadPoolExecutor(1) as ex:   # CDS rejected a 2nd concurrent request from this account
        for dest, status in ex.map(lambda a: get(*a), jobs):
            print(dest.name, status, flush=True)


if __name__ == "__main__":
    main()
