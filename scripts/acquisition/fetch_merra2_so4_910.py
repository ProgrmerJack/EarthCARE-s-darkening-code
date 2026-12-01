"""MERRA-2 sulphate mass concentration at 910 hPa, monthly (the MERRA-2 log(s) predictor of Wall et al. 2022 and
Ceppi et al. 2026; roadmap G5). RECONSTRUCTION: neither paper nor the released Zelinka/Ceppi code (Zenodo 18896195,
which reads a precomputed log10s910 file written by an unreleased script) states how 910 hPa was obtained, and MERRA-2
has no monthly 3-D aerosol product or 910 hPa level. Here: s = SO4 x AIRDENS (kg m-3; the released file's values,
~1e-9.8, are consistent with these units) from M2I3NVAER (3-hourly, model levels), interpolated linearly in ln p to
910 hPa, then averaged per month. Both the monthly mean of s and the monthly mean of log10 s are stored.

Model-level pressures: p_edge = A + B * PS. A, B for edges 63..71 were derived (2026-10-30) by least squares from the
DELP column of MERRA2_300 2010-07-15 00 UTC (residual <= 9 Pa over all 73 edges) and reproduce MERRA2_400 2020-01-15
15 UTC to <= 16 Pa. Mid-levels 63..70 (0-based) bracket 910 hPa for surface pressures ~931-1049 hPa (ocean, incl.
deep lows); outside that the value is missing. Checked against the full DELP column on 2010-07-15: median relative
difference 2e-5, max 4e-3.
Access: Earthdata Cloud OPeNDAP (DAP4 subset), EARTHDATA_TOKEN; domain 60S-60N, native 0.5 x 0.625 deg.
Usage: python scripts/acquisition/fetch_merra2_so4_910.py 2003-01 2025-12 [--workers 4]
Output: data/extract/m2_so4_910/m2_so4_910_YYYYMM.nc + MANIFEST.json (granules and sha256 of each subset response).
"""
import hashlib, io, json, sys, time, urllib.parse, urllib.request
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import xarray as xr

from darkening.config import ROOT, secret
from darkening.fetch import cmr_granules

OUT = ROOT / "data" / "extract" / "m2_so4_910"
COLL = "C1276812882-GES_DISC"                     # M2I3NVAER 5.12.4
K0, K1 = 63, 70                                    # 0-based model levels kept
A = np.array([5169.766, 4534.042, 3898.331, 3257.21, 2609.323, 1961.417, 1313.57, 659.433, 4.831])      # edges 63..71 (Pa)
B = np.array([0.813302, 0.834659, 0.856016, 0.877427, 0.898906, 0.920386, 0.941864, 0.963405, 0.984952])
P0 = 91000.0
LAT = (60, 300)                                    # indices of -60 .. +60 deg on the 361-point 0.5 deg grid


def _subset(ur, token):
    ce = (f"/SO4[0:7][{K0}:{K1}][{LAT[0]}:{LAT[1]}][0:575];/AIRDENS[0:7][{K0}:{K1}][{LAT[0]}:{LAT[1]}][0:575];"
          f"/PS[0:7][{LAT[0]}:{LAT[1]}][0:575];/lat[{LAT[0]}:{LAT[1]}];/lon")
    url = (f"https://opendap.earthdata.nasa.gov/collections/{COLL}/granules/{urllib.parse.quote(ur)}.dap.nc4?dap4.ce="
           + urllib.parse.quote(ce, safe="/;:"))
    for a in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"}), timeout=300) as r:
                size = r.headers.get("Content-Length"); b = r.read()
            if size is not None and len(b) != int(size):
                raise IOError(f"truncated: {len(b)} of {size}")
            return b
        except Exception as e:
            if a == 5:
                raise RuntimeError(f"{ur}: {type(e).__name__}: {e}") from None
            time.sleep(15 * (a + 1))


def s910(ds):
    """(time, lat, lon) sulphate concentration at 910 hPa; NaN where 910 hPa is not bracketed by the kept levels."""
    ps = ds["PS"].values.astype(np.float64)                                          # (t, y, x)
    pm = 0.5 * (A[:-1] + A[1:])[None, :, None, None] + 0.5 * (B[:-1] + B[1:])[None, :, None, None] * ps[:, None]
    s = ds["SO4"].values.astype(np.float64) * ds["AIRDENS"].values.astype(np.float64)
    out = np.full(ps.shape, np.nan)
    lp, l0 = np.log(pm), np.log(P0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ls = np.log(np.where(s > 0, s, np.nan))
        for k in range(K1 - K0):                                                      # pressure increases with k
            hit = (pm[:, k] <= P0) & (pm[:, k + 1] >= P0)
            w = (l0 - lp[:, k]) / (lp[:, k + 1] - lp[:, k])
            val = np.exp((1 - w) * ls[:, k] + w * ls[:, k + 1])
            out = np.where(hit & np.isnan(out), val, out)
    return out


def one_month(ym, done):
    dest = OUT / f"m2_so4_910_{ym.replace('-', '')}.nc"
    if dest.name in done and dest.exists():
        return dest.name, "skip", None
    y, m = map(int, ym.split("-"))
    last = (np.datetime64(f"{ym}-01") + np.timedelta64(31, "D")).astype("datetime64[M]") - np.timedelta64(1, "D")
    grans = sorted(cmr_granules("M2I3NVAER", "5.12.4", f"{ym}-01T00:00:00Z,{last}T23:59:59Z"), key=lambda g: g["title"])
    byday = {}
    for g in grans:                                               # keep the latest stream per day (e.g. 401 over 400)
        byday[g["time_start"][:10]] = g
    token = secret("EARTHDATA_TOKEN")
    acc_s = acc_l = cnt = None; rec = {}
    for day, g in sorted(byday.items()):
        if not day.startswith(ym):
            continue
        ur = g["title"]
        b = _subset(ur, token); rec[ur] = hashlib.sha256(b).hexdigest()
        with xr.open_dataset(io.BytesIO(b), engine="h5netcdf") as ds:
            v = s910(ds); lat, lon = ds["lat"].values, ds["lon"].values
        if acc_s is None:
            acc_s, acc_l, cnt = np.zeros(v.shape[1:]), np.zeros(v.shape[1:]), np.zeros(v.shape[1:], np.int32)
        ok = np.isfinite(v)
        acc_s += np.where(ok, v, 0).sum(0); acc_l += np.where(ok, np.log10(np.where(ok, v, 1)), 0).sum(0); cnt += ok.sum(0)
    if acc_s is None:
        return dest.name, "no granules", None
    with np.errstate(invalid="ignore", divide="ignore"):
        out = xr.Dataset({"s910": (("lat", "lon"), (acc_s / cnt).astype(np.float32)),
                          "log10s910": (("lat", "lon"), (acc_l / cnt).astype(np.float32)),
                          "n": (("lat", "lon"), cnt.astype(np.int16))},
                         coords={"lat": lat.astype(np.float32), "lon": lon.astype(np.float32)}).expand_dims(
            time=[np.datetime64(f"{ym}-15", "ns")])
    out.s910.attrs.update(units="kg m-3", long_name="monthly mean of 3-hourly SO4 x AIRDENS at 910 hPa (reconstruction)")
    out.log10s910.attrs.update(long_name="monthly mean of log10 of 3-hourly SO4 x AIRDENS at 910 hPa (reconstruction)")
    out.attrs.update(n_days=len(rec))
    out.to_netcdf(dest, encoding={v: {"zlib": True, "complevel": 4} for v in out.data_vars})
    return dest.name, f"ok ({len(rec)} days)", {"granules": rec, "extracted_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def main():
    a = sys.argv[1:]
    start, end = a[0], a[1]
    workers = int(a[a.index("--workers") + 1]) if "--workers" in a else 4
    OUT.mkdir(parents=True, exist_ok=True)
    man_path = OUT / "MANIFEST.json"
    manifest = json.loads(man_path.read_text()) if man_path.exists() else {}
    months = [f"{y}-{m:02d}" for y in range(int(start[:4]), int(end[:4]) + 1) for m in range(1, 13) if start <= f"{y}-{m:02d}" <= end]
    failed = []
    with ProcessPoolExecutor(workers) as ex:
        futs = {ex.submit(one_month, ym, set(manifest)): ym for ym in months}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                name, status, rec = f.result()
            except Exception as e:
                failed.append(futs[f]); print(f"[{i}/{len(futs)}] {futs[f]} FAILED {e!r}", flush=True); continue
            if rec:
                manifest[name] = rec; man_path.write_text(json.dumps(manifest, indent=1, sort_keys=True))
            print(f"[{i}/{len(futs)}] {name} {status}", flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} months failed: {failed}")


if __name__ == "__main__":
    main()
