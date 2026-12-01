"""Extract CALIOP cloud-phase sample counts from CALIPSO Lidar L3 Cloud Occurrence V2-00 monthly granules (G12).

Collection CAL_LID_L3_Cloud_Occurrence-Standard-V2-00 (ASDC, Earthdata token), 2006-06 to 2023-06; one granule per month
and lighting (N night, D day, A all), ~260 MB each, 2 x 2.5 deg grid, 60 m altitude bins. Each granule is streamed to a
temp file, reduced, and deleted. Kept per cell (60 S - 60 N) and month, summed over altitude bins:
  W_low, I_low       water / ice cloud samples (transparent + opaque), Altitude_Midpoint 0-3 km
  W_sc, I_sc         water / ice samples in bins 0-6 km with Temperature_Mean < 0 degC (the field is in degC; supercooled range)
  W_mid, I_mid       3-7 km
  U_low              unknown-phase samples 0-3 km (excluded from the fractions; kept for checks)
Usage: python scripts/acquisition/fetch_calipso.py N|D [--workers 3]
Output: data/extract/calipso_occ_{n,d}/calipso_occ_{n,d}_YYYY-MM.nc + MANIFEST.json (url, bytes, sha256)

G36 (second reducer, `--occ2`; the extract above is not touched): python scripts/acquisition/fetch_calipso.py N|D --occ2 [--start YYYY-MM] [--end YYYY-MM]
Output: data/extract/calipso_occ2_{n,d}/calipso_occ2_{n,d}_YYYY-MM.nc + MANIFEST.json. Per cell (60 S - 60 N) and month:
  N, NEXC      Number_Of_333m_Profiles_Evaluated / _Excluded (columns per cell; at every altitude bin Cloud_Free + Cloud + Totally_Attenuated
               + Lidar_Surface_Subsurface = N exactly: the residual is stored in attrs)
  TA0, SS0     Totally_Attenuated_Samples and Lidar_Surface_Subsurface_Samples at the lowest bin (-0.38 km); TA0 = columns whose laser does not
               reach the surface (opaque column flag), TA0 + SS0 = N over ocean
  CFMAX        max over 60 m bins 0-12 km of the accepted cloud samples (a lower bound of the number of cloudy columns)
  per 1 km layer k = 0..11 (Altitude_Midpoint in [k, k+1)): FREE (Cloud_Free), TA (Totally_Attenuated), WT/WO, IT/IO, UT/UO = water / ice /
               unknown phase x transparent / opaque samples (their sum is Cloud_Accepted_Samples; the QC-rejected samples are not kept)

G42 (third output, `--occ3`; the extracts above are not touched): python scripts/acquisition/fetch_calipso.py N|D --occ3 [--workers 4]
Same reducer as --occ2 (reduce2, every cell 60 S - 60 N), every month 2006-06 to 2023-06 (override with --start/--end).
Output: data/extract/calipso_occ3_{n,d}/calipso_occ3_{n,d}_YYYY-MM.nc + MANIFEST.json (url, bytes, sha256).
"""
import fcntl, hashlib, json, sys, time, urllib.request
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import xarray as xr

from darkening.config import ROOT, secret

SHORT = "CAL_LID_L3_Cloud_Occurrence-Standard-V2-00"
REDUCER2 = "occ2-1"   # G36 (2026-11-12)
REDUCER = "2"   # v2 (2026-11-05): count fill -9999 masked to 0; Temperature_Mean is in degC (supercooled = -120 < T < 0 degC)


def granules(light):
    out = {}
    for page in range(1, 5):
        u = f"https://cmr.earthdata.nasa.gov/search/granules.json?short_name={SHORT}&page_size=2000&page_num={page}&sort_key=start_date"
        d = json.loads(urllib.request.urlopen(u, timeout=120).read())["feed"]["entry"]
        for e in d:
            if e["title"].endswith(f"{light}.hdf"):
                href = [l["href"] for l in e["links"] if l["href"].endswith(".hdf")][0]
                out[e["title"].split(".")[-2][:7]] = href          # YYYY-MM
        if len(d) < 2000:
            break
    return dict(sorted(out.items()))


def reduce(path, month):
    from pyhdf.SD import SD, SDC
    f = SD(str(path), SDC.READ)
    g = lambda k: f.select(k)[:]
    lat, lon, alt = g("Latitude_Midpoint").ravel(), g("Longitude_Midpoint").ravel(), g("Altitude_Midpoint").ravel()
    rows = (lat >= -60) & (lat <= 60)
    cnt = lambda a, b: (np.clip(g(a), 0, None) + np.clip(g(b), 0, None))[rows].astype(np.float64)    # fill -9999 = no sample
    W = cnt("Water_Cloud_Transparent_Samples", "Water_Cloud_Opaque_Samples")
    I = cnt("Ice_Cloud_Transparent_Samples", "Ice_Cloud_Opaque_Samples")
    U = cnt("Unknown_Cloud_Transparent_Samples", "Unknown_Cloud_Opaque_Samples")
    T = g("Temperature_Mean")[rows].astype(np.float64)                  # degC, fill -9999
    f.end()
    low = (alt >= 0) & (alt < 3.0); mid = (alt >= 3.0) & (alt < 7.0); sc_alt = (alt >= 0) & (alt < 6.0)
    sc = sc_alt[None, None, :] & (T < 0.0) & (T > -120.0)               # below freezing (pre-registered 273.15 K); excludes fill
    out = {"W_low": W[..., low].sum(-1), "I_low": I[..., low].sum(-1), "U_low": U[..., low].sum(-1),
           "W_mid": W[..., mid].sum(-1), "I_mid": I[..., mid].sum(-1),
           "W_sc": np.where(sc, W, 0).sum(-1), "I_sc": np.where(sc, I, 0).sum(-1)}
    ds = xr.Dataset({k: (("lat", "lon"), v.astype(np.float32)) for k, v in out.items()},
                    coords={"lat": lat[rows], "lon": (lon % 360)})
    ds.attrs["reducer"] = REDUCER
    return ds.sortby("lon").expand_dims(time=[np.datetime64(f"{month}-15", "ns")])


LAYERS = 12


def reduce2(path, month):
    from pyhdf.SD import SD, SDC
    f = SD(str(path), SDC.READ)
    g = lambda k: f.select(k)[:]
    lat, lon, alt = g("Latitude_Midpoint").ravel(), g("Longitude_Midpoint").ravel(), g("Altitude_Midpoint").ravel()
    rows = (lat >= -60) & (lat <= 60)
    cnt = lambda k: np.clip(g(k), 0, None)[rows].astype(np.int64)       # fill -9999 = no sample
    N, NEXC = cnt("Number_Of_333m_Profiles_Evaluated"), cnt("Number_Of_333m_Profiles_Excluded")
    free, cloud, ta, ss = cnt("Cloud_Free_Samples"), cnt("Cloud_Samples"), cnt("Totally_Attenuated_Samples"), cnt("Lidar_Surface_Subsurface_Samples")
    resid = int(np.abs(free + cloud + ta + ss - N[..., None]).max())
    ph = {k: cnt(n) for k, n in dict(WT="Water_Cloud_Transparent_Samples", WO="Water_Cloud_Opaque_Samples", IT="Ice_Cloud_Transparent_Samples",
                                     IO="Ice_Cloud_Opaque_Samples", UT="Unknown_Cloud_Transparent_Samples", UO="Unknown_Cloud_Opaque_Samples").items()}
    f.end()
    acc = sum(ph.values())
    low12 = (alt >= 0) & (alt < float(LAYERS))
    lay = [(alt >= k) & (alt < k + 1) for k in range(LAYERS)]
    layer_sum = lambda a: np.stack([a[..., m].sum(-1) for m in lay], -1)
    out2 = {"N": N, "NEXC": NEXC, "TA0": ta[..., 0], "SS0": ss[..., 0], "CFMAX": acc[..., low12].max(-1)}
    out3 = {"FREE": layer_sum(free), "TA": layer_sum(ta), **{k: layer_sum(v) for k, v in ph.items()}}
    ds = xr.Dataset({**{k: (("lat", "lon"), v.astype(np.int32)) for k, v in out2.items()},
                     **{k: (("lat", "lon", "layer"), v.astype(np.int32)) for k, v in out3.items()}},
                    coords={"lat": lat[rows], "lon": (lon % 360), "layer": np.arange(LAYERS)})
    ds.attrs.update(reducer=REDUCER2, partition_max_abs_residual=resid, lowest_bin_alt_km=float(alt[0]), n_bins=int(alt.size),
                    bin0_free_plus_cloud_max=int((free[..., 0] + cloud[..., 0]).max()))
    return ds.sortby("lon").expand_dims(time=[np.datetime64(f"{month}-15", "ns")])


def one(args):
    month, url, od, occ2 = args
    dest = od / f"{od.name}_{month}.nc"
    if dest.exists():
        with xr.open_dataset(dest) as old:
            if old.attrs.get("reducer") == (REDUCER2 if occ2 else REDUCER):
                return month, "skip"
    tmp = od / f"_{month}.hdf"
    for attempt in range(6):
        try:
            h = hashlib.sha256(); n = 0
            req = urllib.request.Request(url, headers={"Authorization": "Bearer " + secret("EARTHDATA_TOKEN")})
            with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as fo:
                while b := r.read(1 << 22):
                    fo.write(b); h.update(b); n += len(b)
            ds = (reduce2 if occ2 else reduce)(tmp, month)
            break
        except Exception as e:
            if attempt == 5:
                tmp.unlink(missing_ok=True)
                return month, f"FAILED {type(e).__name__}: {str(e)[:120]}"
            time.sleep(30 * (attempt + 1))
    tmp.unlink(missing_ok=True)
    ds.to_netcdf(str(dest) + ".part"); (od / (dest.name + ".part")).rename(dest)
    with open(od / ".manifest.lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        mp = od / "MANIFEST.json"; m = json.loads(mp.read_text()) if mp.exists() else {}
        m[dest.name] = {"source_url": url, "bytes": n, "sha256": h.hexdigest(), "fetched_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        t = mp.with_suffix(".tmp"); t.write_text(json.dumps(m, indent=1, sort_keys=True)); t.replace(mp)
    return month, "ok"


def main():
    light = sys.argv[1].upper()
    workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 3
    occ3 = "--occ3" in sys.argv
    occ2 = "--occ2" in sys.argv or occ3
    opt = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
    od = ROOT / "data" / "extract" / f"calipso_occ{'3' if occ3 else '2' if occ2 else ''}_{light.lower()}"
    od.mkdir(parents=True, exist_ok=True)
    g = {m: u for m, u in granules(light).items() if opt("--start", "2006-06" if occ3 else "0000-00") <= m <= opt("--end", "2023-06" if occ3 else "9999-99")}
    print(f"{len(g)} {light} granules {min(g)} .. {max(g)}", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        for i, (m, s) in enumerate(ex.map(one, [(m, u, od, occ2) for m, u in g.items()]), 1):
            print(f"[{i}/{len(g)}] {m} {s}  t={time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
