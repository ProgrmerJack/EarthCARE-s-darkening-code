"""MERRA-2 M2IMNPASM monthly temperature at 850, 700, 500, 300, 200, 100 and 50 hPa, 60S-60N (G99).

The full monthly granules are 1.1 GB each, so this script asks the Earthdata cloud OPeNDAP (Hyrax) service for the T subset only
(~16 MB per month as netCDF-4). Granule names come from CMR (MERRA2_300/400/401 streams). The goldsmr5 OPeNDAP host returned
410 Gone on 2026-11-27.
Usage: python scripts/acquisition/fetch_merra2_levels.py 2003-07 2024-06 [--workers 4]
Output: data/extract/m2_tlev/m2_tlev_YYYYMM.nc + MANIFEST.json (request URL, sha256 of each response).
"""
import hashlib, io, json, sys, time, urllib.parse, urllib.request
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import xarray as xr

from darkening.config import ROOT, secret

OUT = ROOT / "data" / "extract" / "m2_tlev"
CID = "C1276812904-GES_DISC"                      # M2IMNPASM 5.12.4
LEVELS = [850.0, 700.0, 500.0, 300.0, 200.0, 100.0, 50.0]
LEV_IDX = {850.0: 6, 700.0: 12, 500.0: 16, 300.0: 20, 200.0: 22, 100.0: 24, 50.0: 26}   # positions in the 42-level axis


def granule(ym):
    y, m = ym.split("-")
    q = f"https://cmr.earthdata.nasa.gov/search/granules.json?collection_concept_id={CID}&temporal={y}-{m}-01T00:00:00Z,{y}-{m}-02T00:00:00Z"
    e = json.load(urllib.request.urlopen(q, timeout=120))["feed"]["entry"]
    t = [x["title"] for x in e if f".{y}{m}." in x["title"]]
    if len(t) != 1:
        raise RuntimeError(f"{ym}: {len(t)} granules")
    return t[0]


def one(ym, tok):
    dest = OUT / f"m2_tlev_{ym.replace('-', '')}.nc"
    title = granule(ym)
    ce = "/T[0][0:41][60:300][0:575];/lev;/lat[60:300];/lon"
    url = (f"https://opendap.earthdata.nasa.gov/collections/{CID}/granules/{urllib.parse.quote(title)}.dap.nc4?dap4.ce="
           + urllib.parse.quote(ce))
    for a in range(8):
        try:
            b = urllib.request.urlopen(urllib.request.Request(url, headers={"Authorization": f"Bearer {tok}"}), timeout=600).read()
            break
        except Exception as e:
            if a == 7:
                raise
            time.sleep(20 * (a + 1))
    with xr.open_dataset(io.BytesIO(b), engine="h5netcdf") as d:
        lev = d.lev.values
        assert all(abs(lev[LEV_IDX[p]] - p) < 1e-3 for p in LEVELS), lev
        assert abs(float(d.lat.values[0]) + 60) < 1e-6 and abs(float(d.lat.values[-1]) - 60) < 1e-6
        t = d.T.isel(time=0, lev=[LEV_IDX[p] for p in LEVELS]).load().astype(np.float32)
    t = t.where(t < 1e14)                                   # MERRA-2 fill 1e15 below ground
    ds = xr.Dataset({"t": t}).expand_dims(time=[np.datetime64(f"{ym}-15", "ns")])
    ds.attrs.update(source=f"MERRA-2 M2IMNPASM 5.12.4 {title} via Earthdata cloud OPeNDAP",
                    extracted_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    tmp = dest.with_suffix(".nc.part")
    ds.to_netcdf(tmp, encoding={"t": {"zlib": True, "complevel": 4}}); tmp.rename(dest)
    return dest.name, {"url": url, "sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b), "granule": title}


def main():
    a = sys.argv[1:]; start, end = a[0], a[1]
    workers = int(a[a.index("--workers") + 1]) if "--workers" in a else 4
    OUT.mkdir(parents=True, exist_ok=True)
    mp = OUT / "MANIFEST.json"; man = json.loads(mp.read_text()) if mp.exists() else {}
    months = [f"{y}-{m:02d}" for y in range(int(start[:4]), int(end[:4]) + 1) for m in range(1, 13) if start <= f"{y}-{m:02d}" <= end]
    todo = [ym for ym in months if f"m2_tlev_{ym.replace('-', '')}.nc" not in man or not (OUT / f"m2_tlev_{ym.replace('-', '')}.nc").exists()]
    print(f"{len(months)} months, {len(todo)} to fetch", flush=True)
    tok = secret("EARTHDATA_TOKEN"); failed = []
    with ProcessPoolExecutor(workers) as ex:                # processes: HDF5 decoding is not thread-safe
        futs = {ex.submit(one, ym, tok): ym for ym in todo}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                name, rec = f.result()
            except Exception as e:
                failed.append(futs[f]); print(f"[{i}/{len(futs)}] {futs[f]} FAILED {e!r}", flush=True); continue
            man[name] = rec; tmp = mp.with_suffix(".tmp"); tmp.write_text(json.dumps(man, indent=1, sort_keys=True)); tmp.replace(mp)
            print(f"[{i}/{len(futs)}] {name} ok", flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} months failed: {failed}")


if __name__ == "__main__":
    main()
