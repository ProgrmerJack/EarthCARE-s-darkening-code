"""Extract monthly Aqua MODIS chlorophyll-a (OB.DAAC L3m, R2022.0, 9 km) as 1-degree means of log10(chl) (G15: DMS /
marine biogenic aerosol proxy).

CMR collection MODISA_L3m_CHL (version 2022.0); monthly granules AQUA_MODIS.YYYYMMDD_YYYYMMDD.L3m.MO.CHL.chlor_a.9km.nc,
downloaded with the Earthdata token, reduced and deleted. Kept per 1-degree cell (CERES grid, 60 S - 60 N): mean
log10(chlor_a) over valid pixels, and the valid-pixel fraction.
Usage: python scripts/acquisition/fetch_chl.py 2002-07 2024-12 [--workers 4]
Output: data/extract/modisa_chl/modisa_chl_YYYY-MM.nc + MANIFEST.json (url, bytes, sha256)
"""
import fcntl, hashlib, json, sys, time, urllib.request
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import xarray as xr

from darkening.config import ROOT, secret

OD = ROOT / "data" / "extract" / "modisa_chl"
REDUCER = "2"   # v2 (2026-11-10, review fix): pooled mean over the cell's valid pixels (v1 averaged column means)


def granule_url(month):
    """Download URL of the monthly 9 km granule, found in CMR by its exact name (a temporal query returns the
    multi-year climatologies first and crowds out the monthly file)."""
    p = pd.Period(month, "M")
    name = f"AQUA_MODIS.{p.start_time:%Y%m%d}_{p.end_time:%Y%m%d}.L3m.MO.CHL.chlor_a.9km.nc"
    u = (f"https://cmr.earthdata.nasa.gov/search/granules.json?short_name=MODISA_L3m_CHL&version=2022.0"
         f"&readable_granule_name=MODISA_L3m_CHL_{name}_2022.0")
    for e in json.loads(urllib.request.urlopen(u, timeout=120).read())["feed"]["entry"]:
        for l in e["links"]:
            if l["href"].endswith(name) and "earthdatacloud" in l["href"]:
                return l["href"]
    return None


def reduce(path, month):
    with xr.open_dataset(path) as d:
        c = d["chlor_a"].sel(lat=slice(60, -60)).load()
    lc = np.log10(c.where(c > 0))
    lat_bin = np.floor(lc.lat.values) + 0.5; lon_bin = np.floor(lc.lon.values % 360) + 0.5
    lc = lc.assign_coords(lat=("lat", lat_bin), lon=("lon", lon_bin))
    ok = lc.notnull()
    ssum = lc.fillna(0).groupby("lat").sum().groupby("lon").sum()          # pooled over the cell's valid pixels
    nval = ok.astype("float64").groupby("lat").sum().groupby("lon").sum()
    ntot = xr.ones_like(lc, dtype="float64").groupby("lat").sum().groupby("lon").sum()
    mean = (ssum / nval.where(nval > 0))
    frac = nval / ntot
    ds = xr.Dataset({"log10_chl": mean.astype("float32"), "valid_frac": frac.astype("float32")}).sortby("lat").sortby("lon")
    ds.attrs["reducer"] = REDUCER
    return ds.expand_dims(time=[np.datetime64(f"{month}-15", "ns")])


def one(month):
    OD.mkdir(parents=True, exist_ok=True)
    dest = OD / f"modisa_chl_{month}.nc"
    if dest.exists():
        with xr.open_dataset(dest) as old:
            if old.attrs.get("reducer") == REDUCER:
                return month, "skip"
    url = granule_url(month)
    if url is None:
        return month, "no granule"
    tmp = OD / f"_{month}.nc"
    for attempt in range(6):
        try:
            h = hashlib.sha256(); n = 0
            req = urllib.request.Request(url, headers={"Authorization": "Bearer " + secret("EARTHDATA_TOKEN")})
            with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as fo:
                while b := r.read(1 << 22):
                    fo.write(b); h.update(b); n += len(b)
            ds = reduce(tmp, month)
            break
        except Exception as e:
            if attempt == 5:
                tmp.unlink(missing_ok=True)
                return month, f"FAILED {type(e).__name__}: {str(e)[:120]}"
            time.sleep(30 * (attempt + 1))
    tmp.unlink(missing_ok=True)
    ds.to_netcdf(str(dest) + ".part"); (OD / (dest.name + ".part")).rename(dest)
    with open(OD / ".manifest.lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        mp = OD / "MANIFEST.json"; m = json.loads(mp.read_text()) if mp.exists() else {}
        m[dest.name] = {"source_url": url, "bytes": n, "sha256": h.hexdigest(), "fetched_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        t = mp.with_suffix(".tmp"); t.write_text(json.dumps(m, indent=1, sort_keys=True)); t.replace(mp)
    return month, "ok"


def main():
    workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 4
    OD.mkdir(parents=True, exist_ok=True)
    months = [str(p) for p in pd.period_range(sys.argv[1], sys.argv[2], freq="M")]
    with ProcessPoolExecutor(workers) as ex:         # processes: HDF5 readers are not thread-safe (FAILURES.md)
        for i, (m, s) in enumerate(ex.map(one, months), 1):
            print(f"[{i}/{len(months)}] {m} {s}", flush=True)


if __name__ == "__main__":
    main()
