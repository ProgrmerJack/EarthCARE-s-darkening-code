"""Acquire CM SAF CLARA-A3 (AVHRR) monthly cloud fraction from the Copernicus CDS and keep it at 1 degree.

Source: CDS `satellite-cloud-properties`, product_family clara_a3, origin eumetsat, variable cloud_fraction, monthly mean
(DOI 10.5676/EUM_SAF_CM/CLARA_AVHRR/V003; credit "Copyright (c) EUMETSAT"; CM SAF acknowledged). TCDR for 2007-2020,
ICDR for 2021-2022. One request per year (all 12 months, day 01); the zip is checksummed, extracted into a fresh
directory under --tmp (the content is untrusted: member names are not used for paths, files are only read), reduced
and the extracts deleted. Needs CDSAPI_URL / CDSAPI_KEY in .env (licences accepted on the account).

Reduction 0.25 -> 1 degree (function `reduce_1deg`, reused by scripts/southern_shift/g49_avhrr_cover.py). Output grid = CERES/MODIS 1 degree
grid (lat -89.5..89.5, lon 0.5..359.5). For each variable (cfc, cfc_day, cfc_night, cfc_low, cfc_middle, cfc_high, nobs,
nobs_day, nobs_night) the 1-degree value is the cos(lat)-weighted mean over the FINITE 0.25-degree cells of the 4 x 4
block (NaN when none is finite); cells with nobs = 0 are finite for the nobs variables and enter as 0, and for cfc
variables a cell that the source masks is simply absent. Added: frac_nobs0 = share of the 16 cells with nobs = 0 or masked
(unweighted), frac_cfc_missing = share of the 16 cells with cfc masked. The CDS `record_status` flag (0 ok, 1 void,
2 bad quality) is stored as attribute and in MANIFEST.json.

Usage: .venv/bin/python -I scripts/acquisition/fetch_clara.py [--years 2007 2022] [--tmp DIR]
Output: data/extract/clara_a3_cfc/clara_cfc_YYYYMM.nc, MANIFEST.json (zip sha256 and bytes, request, record type, file name
        inside the zip, record_status, source file sha256), ref025/ (the unreduced 0.25 degree files of 2010-01 and 2021-06,
        kept for the G49 verification). A month is done when its output exists; rerun to resume.
"""
import argparse, hashlib, json, shutil, sys, tempfile, threading, zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import xarray as xr

from darkening.config import ROOT, secret

OUT = ROOT / "data/extract/clara_a3_cfc"
REF = OUT / "ref025"
REF_MONTHS = ("201001", "202106")
VARS = ("cfc", "cfc_day", "cfc_night", "cfc_low", "cfc_middle", "cfc_high", "nobs", "nobs_day", "nobs_night")
LAT1 = np.arange(-89.5, 90.0, 1.0)
LON1 = np.arange(0.5, 360.0, 1.0)
LOCK = threading.Lock()
H5LOCK = threading.Lock()


def record_type(year):
    return "thematic_climate_data_record" if year <= 2020 else "interim_climate_data_record"


def request(year, months):
    return {"product_family": "clara_a3", "origin": "eumetsat", "variable": ["cloud_fraction"],
            "climate_data_record_type": record_type(year), "time_aggregation": "monthly_mean",
            "year": [str(year)], "month": [f"{m:02d}" for m in months], "day": ["01"]}


def reduce_1deg(ds):
    """Dataset with the 0.25-degree CLARA variables (lat ascending -89.875.., lon -179.875..) -> dict of 1-degree arrays (180, 360) on LAT1 x LON1."""
    lat, lon = ds.lat.values.astype(float), ds.lon.values.astype(float)
    assert lat.size == 720 and lon.size == 1440 and np.allclose(lat, -89.875 + 0.25 * np.arange(720)) and np.allclose(lon, -179.875 + 0.25 * np.arange(1440))
    w = np.broadcast_to(np.cos(np.deg2rad(lat))[:, None], (720, 1440))

    def blocks(a):
        return a.reshape(180, 4, 360, 4)

    def to_grid(a):
        return np.roll(a, -180, axis=1)            # lon -179.5..179.5 -> 0.5..359.5

    out = {}
    for v in VARS:
        x = np.asarray(ds[v].isel(time=0).values, float)
        fin = np.isfinite(x)
        if v.startswith("cfc"):
            assert np.nanmin(x) >= 0 and np.nanmax(x) <= 100, (v, np.nanmin(x), np.nanmax(x))
        num = blocks(np.where(fin, x, 0.0) * w).sum((1, 3))
        den = blocks(w * fin).sum((1, 3))
        out[v] = to_grid(np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan))
    nob = np.asarray(ds["nobs"].isel(time=0).values, float)
    out["frac_nobs0"] = to_grid(blocks(((nob == 0) | ~np.isfinite(nob)).astype(float)).mean((1, 3)))
    out["frac_cfc_missing"] = to_grid(blocks((~np.isfinite(np.asarray(ds["cfc"].isel(time=0).values, float))).astype(float)).mean((1, 3)))
    return out


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def manifest_update(entries):
    with LOCK:
        mp = OUT / "MANIFEST.json"
        m = json.loads(mp.read_text()) if mp.exists() else {}
        m.update(entries)
        tmp = mp.with_suffix(".tmp")
        tmp.write_text(json.dumps(m, indent=1, sort_keys=True))
        tmp.replace(mp)


def download(client, year, months, zpath):
    last = None
    try:
        client.retrieve("satellite-cloud-properties", request(year, months), str(zpath))
        return "year" if len(months) > 1 else "month"
    except Exception as e:                                    # noqa: BLE001
        last = e
    raise RuntimeError(f"download failed {year} {months}: {last}")


def process_zip(zpath, year, months, req, tmpdir):
    """Extract (untrusted zip) into a fresh directory, reduce each file, write outputs; returns manifest entries."""
    zsha, zbytes = sha256(zpath), Path(zpath).stat().st_size
    ex = Path(tempfile.mkdtemp(dir=tmpdir, prefix=f"x{year}_"))
    entries = {}
    try:
        with zipfile.ZipFile(zpath) as zf:
            for i, info in enumerate(zf.infolist()):
                if info.is_dir() or not info.filename.endswith(".nc"):
                    continue
                dst = ex / f"m{i:03d}.nc"
                with zf.open(info) as src, open(dst, "wb") as f:
                    shutil.copyfileobj(src, f)
                with H5LOCK:
                    with xr.open_dataset(dst) as d:
                        d = d.load()
                t = d.time.values
                assert t.size == 1, (info.filename, t.size)
                ym = str(t[0])[:7].replace("-", "")
                assert ym[:4] == str(year) and int(ym[4:]) in months, (info.filename, ym)
                rs = int(d.record_status.values[0])
                red = reduce_1deg(d)
                ds = xr.Dataset({k: (("lat", "lon"), v.astype("float32")) for k, v in red.items()},
                                coords={"lat": LAT1, "lon": LON1})
                ds = ds.expand_dims(time=[np.datetime64(f"{ym[:4]}-{ym[4:]}-01")])
                ds.attrs.update({"source": "CM SAF CLARA-A3 " + req["climate_data_record_type"] + ", DOI 10.5676/EUM_SAF_CM/CLARA_AVHRR/V003, Copyright (c) EUMETSAT",
                                 "reduction": "4x4 blocks of 0.25 degree cells, cos(lat)-weighted mean over finite cells; see scripts/acquisition/fetch_clara.py",
                                 "record_status": rs, "record_status_meaning": "0 ok, 1 void, 2 bad quality", "units_cfc": "%",
                                 "source_file": info.filename, "source_title": str(d.attrs.get("title", ""))})
                final = OUT / f"clara_cfc_{ym}.nc"
                tmpo = OUT / f".{final.name}.part"
                with H5LOCK:
                    ds.to_netcdf(tmpo)
                tmpo.replace(final)
                if ym in REF_MONTHS:
                    REF.mkdir(exist_ok=True)
                    shutil.copyfile(dst, REF / f"clara_{ym}_0p25.nc")
                entries[ym] = {"file": final.name, "zip_sha256": zsha, "zip_bytes": zbytes, "file_in_zip": info.filename,
                               "source_file_sha256": sha256(dst), "record_type": req["climate_data_record_type"],
                               "record_status": rs, "request": req}
    finally:
        shutil.rmtree(ex, ignore_errors=True)
    return entries


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", nargs=2, type=int, default=[2007, 2022])
    ap.add_argument("--tmp", default="/tmp/darkening/clara_tmp")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    import cdsapi
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = Path(a.tmp); tmp.mkdir(parents=True, exist_ok=True)
    client = cdsapi.Client(url=secret("CDSAPI_URL"), key=secret("CDSAPI_KEY"), quiet=True)
    jobs = []
    for y in range(a.years[0], a.years[1] + 1):
        todo = [m for m in range(1, 13) if not (OUT / f"clara_cfc_{y}{m:02d}.nc").exists()]
        if todo:
            jobs.append((y, todo))
    print("years to fetch:", [(y, len(m)) for y, m in jobs], flush=True)

    def work(y, todo):
        zp = tmp / f"clara_{y}.zip"
        mode = download(client, y, todo, zp) if not zp.exists() else "cached"
        n = process_zip(zp, y, todo, request(y, todo), tmp)
        zp.unlink()
        return y, n

    bad = 0
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(work, y, m): y for y, m in jobs}
        for f in as_completed(futs):
            try:
                y, n = f.result()
                manifest_update(n)
                print(f"{y}: {len(n)} months, record_status {sorted({e['record_status'] for e in n.values()})}", flush=True)
            except Exception as e:                            # noqa: BLE001
                bad += 1; print(f"{futs[f]} FAILED: {e!r}", flush=True)
    missing = [f"{y}{m:02d}" for y in range(a.years[0], a.years[1] + 1) for m in range(1, 13) if not (OUT / f"clara_cfc_{y}{m:02d}.nc").exists()]
    print("missing months:", missing, flush=True)
    sys.exit(1 if (bad or missing) else 0)


if __name__ == "__main__":
    main()
