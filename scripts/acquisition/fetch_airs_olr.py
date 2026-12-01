"""AIRS v7 L3 monthly (AIRS3STM 7.0) OLR by orbit node, via Earthdata cloud OPeNDAP (G101).

Fields: OLR_A, OLR_D, ClrOLR_A, ClrOLR_D (W m-2) and OLR_A_ct, OLR_D_ct; A = ascending (13:30 local, day), D = descending
(01:30, night). Global 1-degree grid. Granule names from CMR.
Usage: python scripts/acquisition/fetch_airs_olr.py 2002-09 2024-12 [--workers 4] [--daily 1,8,15,22]
--daily (G101b): AIRS3STD v7 daily granules for the listed days of each month, into data/extract/airs_olr_daily/.
Output: data/extract/airs_olr/airs_olr_YYYYMM.nc + MANIFEST.json (request URL, sha256 of each response).
"""
import hashlib, io, json, sys, time, urllib.parse, urllib.request
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import xarray as xr

from darkening.config import ROOT, secret

OUT = ROOT / "data" / "extract" / "airs_olr"
CID = "C1701805662-GES_DISC"                      # AIRS3STM 7.0
VARS = ["OLR_A", "OLR_D", "ClrOLR_A", "ClrOLR_D", "OLR_A_ct", "OLR_D_ct"]
PATH = {v: f"/{'ascending' if v.split('_')[1] == 'A' else 'descending'}/Data_Fields/{v}" for v in VARS}   # HDF-EOS groups
LOC = ["/location/Data_Fields/Latitude", "/location/Data_Fields/Longitude"]


DAILY = "--daily" in sys.argv
if DAILY:
    OUT = ROOT / "data" / "extract" / "airs_olr_daily"; CID = "C1701805652-GES_DISC"     # AIRS3STD 7.0


def granule(ym):
    if DAILY:
        y, m, dd = ym.split("-")
        q = (f"https://cmr.earthdata.nasa.gov/search/granules.json?collection_concept_id={CID}&page_size=20"
             f"&temporal={y}-{m}-{dd}T00:00:00Z,{y}-{m}-{dd}T23:59:59Z")
        e = json.load(urllib.request.urlopen(q, timeout=120))["feed"]["entry"]
        t = [x["title"] for x in e if f"AIRS.{y}.{m}.{dd}.L3.RetStd" in x["title"]]
        if len(t) != 1:
            raise RuntimeError(f"{ym}: {len(t)} granules {t}")
        return t[0]
    y, m = ym.split("-")
    q = (f"https://cmr.earthdata.nasa.gov/search/granules.json?collection_concept_id={CID}&page_size=50"
         f"&temporal={y}-{m}-01T00:00:00Z,{y}-{m}-28T00:00:00Z")
    e = json.load(urllib.request.urlopen(q, timeout=120))["feed"]["entry"]
    t = [x["title"] for x in e if f"AIRS.{y}.{m}.01.L3.RetStd" in x["title"]]
    if len(t) != 1:
        raise RuntimeError(f"{ym}: {len(t)} granules {t}")
    return t[0]


def one(ym, tok):
    dest = OUT / f"airs_olr_{ym.replace('-', '')}.nc"
    title = granule(ym)
    stamp = ym if DAILY else f"{ym}-15"
    ce = ";".join([PATH[v] for v in VARS] + LOC)
    url = (f"https://opendap.earthdata.nasa.gov/collections/{CID}/granules/{urllib.parse.quote(title)}.dap.nc4?dap4.ce="
           + urllib.parse.quote(ce))
    for a in range(8):
        try:
            b = urllib.request.urlopen(urllib.request.Request(url, headers={"Authorization": f"Bearer {tok}"}), timeout=600).read()
            break
        except Exception as e:
            if a == 7:
                raise RuntimeError(f"{ym}: {type(e).__name__}: {e}") from None
            time.sleep(20 * (a + 1))
    import h5py
    with h5py.File(io.BytesIO(b), "r") as d:
        get = lambda pth: d[pth.lstrip("/")][()]
        dims = d[PATH[VARS[0]].lstrip("/")].shape
        lat = get(LOC[0]); lon = get(LOC[1])
        lat1 = lat[:, 0] if lat.ndim == 2 else lat; lon1 = lon[0, :] if lon.ndim == 2 else lon
        out = {}
        for v in VARS:
            a = get(PATH[v]).astype(np.float32)
            out[v] = (("lat", "lon"), np.where((a < -9000) | ~np.isfinite(a), np.nan, a))
    ds = xr.Dataset(out, coords={"lat": lat1.astype(np.float32), "lon": lon1.astype(np.float32)}).sortby("lat")
    assert ds.sizes["lat"] == 180 and ds.sizes["lon"] == 360, (dims, ds.sizes)
    ds = ds.expand_dims(time=[np.datetime64(stamp, "ns")])
    ds.attrs.update(source=f"AIRS3STM 7.0 {title} via Earthdata cloud OPeNDAP", extracted_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    tmp = dest.with_suffix(".nc.part")
    ds.to_netcdf(tmp, encoding={v: {"zlib": True, "complevel": 4} for v in VARS}); tmp.rename(dest)
    return dest.name, {"url": url, "sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b), "granule": title}


def main():
    a = sys.argv[1:]; start, end = a[0], a[1]
    days = a[a.index("--daily") + 1].split(",") if DAILY else None
    workers = int(a[a.index("--workers") + 1]) if "--workers" in a else 4
    OUT.mkdir(parents=True, exist_ok=True)
    mp = OUT / "MANIFEST.json"; man = json.loads(mp.read_text()) if mp.exists() else {}
    months = [f"{y}-{m:02d}" for y in range(int(start[:4]), int(end[:4]) + 1) for m in range(1, 13) if start <= f"{y}-{m:02d}" <= end]
    if DAILY:
        months = [f"{ym}-{int(d):02d}" for ym in months for d in days]
    todo = [ym for ym in months if f"airs_olr_{ym.replace('-', '')}.nc" not in man or not (OUT / f"airs_olr_{ym.replace('-', '')}.nc").exists()]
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
