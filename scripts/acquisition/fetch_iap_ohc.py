"""IAPv4.2 ocean heat content anomaly (Cheng et al., IAP/CAS), global monthly series 0-100 ... 0-6000 m, for the
multi-product ocean-heat comparison of G1d (Hakuba et al. 2024 show the in-situ products disagree on the trend).

Access: www.ocean.iap.ac.cn answers over HTTP only (HTTPS is reset by this container's egress proxy). Plain HTTP
has no transport integrity, so every file's sha256 is recorded, and the global series is checked against NCEI
(scripts/low_cloud_dimming/g1d_stakes.py and the check below).
Each monthly 1-degree file (J m-2 per layer, 1981-2010 baseline) is downloaded, integrated over the ocean on the
sphere (R = 6371 km, NaN = land), and discarded.
Usage: python scripts/acquisition/fetch_iap_ohc.py 2005-01 2026-06 [--workers 4]
Output: data/extract/iap_ohc/iap_ohc_global_monthly.nc (ZJ) + MANIFEST.json (URL, sha256, bytes per file).
"""
import hashlib, io, json, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import xarray as xr

from darkening.config import ROOT

OUT = ROOT / "data" / "extract" / "iap_ohc"
BASE = "http://www.ocean.iap.ac.cn/ftp/cheng/IAPv4.2_Ocean_Heat_Content_anomaly_0_6000m/Monthly"
LAYERS = ["OHC100", "OHC300", "OHC700", "OHC1500", "OHC2000", "OHC3000", "OHC4000", "OHC5000", "OHC6000"]
R = 6.371e6


def _get(url, tries=6):
    for a in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=180) as r:
                size = r.headers.get("Content-Length"); b = r.read()
            if size is not None and len(b) != int(size):
                raise IOError(f"truncated: {len(b)} of {size}")
            return b
        except Exception as e:
            if a == tries - 1:
                raise RuntimeError(f"{url}: {type(e).__name__}: {e}") from None
            time.sleep(10 * (a + 1))


def one(ym):
    y, m = ym.split("-")
    url = f"{BASE}/OHCa_IAP_0_6000m_year_{y}_month_{m}.nc"
    b = _get(url)
    with xr.open_dataset(io.BytesIO(b), engine="scipy") as ds:                  # netCDF-3 classic
        if (int(ds.attrs["StartYear"]), int(ds.attrs["StartMonth"])) != (int(y), int(m)):
            raise RuntimeError(f"{url}: file says {ds.attrs['StartYear']}-{ds.attrs['StartMonth']}")
        lat = np.deg2rad(ds.lat.values.astype(float))
        area = (R ** 2 * np.deg2rad(1.0) * (np.sin(lat + np.deg2rad(0.5)) - np.sin(lat - np.deg2rad(0.5))))[:, None]
        # land is 1e30; _FillValue is stored as float64 over float32 data, so xarray's exact-match masking misses it
        f = {k: np.where(np.abs(ds[k].values) < 1e29, ds[k].values.astype(float), np.nan) for k in LAYERS}
        vals = {k: float(np.nansum(f[k] * area)) / 1e21 for k in LAYERS}                   # ZJ
        ocean_area = float(np.sum(np.isfinite(f["OHC2000"]) * area))
    return ym, vals, {"url": url, "sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b)}, ocean_area


def main():
    a = sys.argv[1:]
    start, end = a[0], a[1]
    workers = int(a[a.index("--workers") + 1]) if "--workers" in a else 4
    months = [f"{y}-{m:02d}" for y in range(int(start[:4]), int(end[:4]) + 1) for m in range(1, 13) if start <= f"{y}-{m:02d}" <= end]
    OUT.mkdir(parents=True, exist_ok=True)
    rows, man, areas = {}, {}, set()
    with ThreadPoolExecutor(workers) as ex:                 # netCDF-3 read from memory (scipy), one file per task
        for ym, vals, rec, oa in ex.map(one, months):
            rows[ym] = vals; man[rec["url"].rsplit("/", 1)[1]] = rec; areas.add(round(oa / 1e12))
            print(ym, f"OHC2000 {vals['OHC2000']:.1f} ZJ", flush=True)
    t = np.array([np.datetime64(f"{ym}-15", "ns") for ym in months])
    ds = xr.Dataset({k: ("time", np.array([rows[ym][k] for ym in months])) for k in LAYERS}, coords={"time": t})
    for k in LAYERS:
        ds[k].attrs.update(units="ZJ", long_name=f"global ocean heat content anomaly 0-{k[3:]} m, 1981-2010 baseline (IAPv4.2)")
    ds.attrs.update(source=BASE, ocean_area_1e12_m2=str(sorted(areas)), extracted_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    ds.to_netcdf(OUT / "iap_ohc_global_monthly.nc")
    (OUT / "MANIFEST.json").write_text(json.dumps(man, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
