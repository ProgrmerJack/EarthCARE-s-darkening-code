"""Extract 700 hPa radiosonde temperatures and their homogenisation adjustments from CUON (G6b).

CUON (Copernicus Comprehensive Upper-air Observation Network, CDS `insitu-comprehensive-upper-air-observation-network`,
version 1_1_0, DOI 10.24381/ba504f7a) has no pressure-level filter and ~12 MB per global day, so the full daily record is
not practical. CUON's homogenisation adjustments are break-wise (piecewise constant per station), so a sample of days
per month recovers each station's adjustment series. Days sampled: the 1st and 15th of each month.
Per month the raw download is streamed, the 700 hPa air-temperature rows are kept, and the raw file is deleted.
Sign convention (CDS variable table, read 2026-11-04): homogenisation_adjustment is the "value to be subtracted from
the observation value" (adjusted = observation_value - homogenisation_adjustment).
Usage: python scripts/acquisition/fetch_cuon.py 2003-01 2024-12   (several workers with disjoint ranges may run at once)
       python scripts/acquisition/fetch_cuon.py --sensor 2016-11 2017-04 2018-05 2018-10  (G98 arm C: adds sensor_id, the WMO radiosonde
       type code, into data/extract/cuon_t700_sensor/; only the months listed as start/end pairs)
Output: data/extract/cuon_t700/cuon_t700_YYYY-MM.nc + MANIFEST.json (request, raw sha256, rows kept)
"""
import fcntl, hashlib, json, sys, time, zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import cdsapi

from darkening.config import ROOT, secret

OUT = ROOT / "data" / "extract" / "cuon_t700"
NAME = "insitu-comprehensive-upper-air-observation-network"
DAYS = ["01", "15"]
KEEP = ["primary_station_id", "latitude", "longitude", "report_timestamp", "observation_value", "homogenisation_adjustment",
        "homogenisation_method", "fg_depar@body", "an_depar@body", "quality_flag", "height_of_station_above_sea_level"]


def _open_nc(path):
    """The delivery is either a NetCDF file or a zip holding one."""
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            name = [n for n in z.namelist() if n.endswith(".nc")][0]
            tmp = path.with_suffix(".unz.nc"); tmp.write_bytes(z.read(name))
        return tmp
    return path


def month(ym):
    global OUT
    if SENSOR:
        OUT = ROOT / "data" / "extract" / "cuon_t700_sensor"; OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / f"cuon_t700_{ym}.nc"
    if dest.exists():
        return "skip"
    y, m = ym.split("-")
    req = {"version": "1_1_0", "variable": ["air_temperature"], "year": [y], "month": [m], "day": DAYS, "data_format": "netcdf"}
    raw = OUT / f"_raw_{ym}"
    from darkening.fetch import cds_retrieve_fast          # parallel HTTP ranges: CDS throttles each connection
    for attempt in range(48):
        try:
            cds_retrieve_fast(NAME, req, raw); break
        except Exception as err:
            if attempt == 47:
                raise
            print(f"{ym}: {type(err).__name__}: {str(err)[:200]}; retry {attempt + 1} in 5 min", flush=True)
            time.sleep(300)
    h = hashlib.sha256(raw.read_bytes()).hexdigest()
    nc = _open_nc(raw)
    try:
        with xr.open_dataset(nc) as d:
            z = d.z_coordinate.values
            keep = (np.abs(z - 70000.0) < 1.0) & (d.z_coordinate_type.values == 1)
            df = pd.DataFrame({k: d[k].values[keep] for k in KEEP + (["sensor_id"] if SENSOR else [])})
        for k in ("primary_station_id",) + (("sensor_id",) if SENSOR else ()):
            df[k] = df[k].str.decode("utf-8").str.strip() if df[k].dtype == object else df[k]
        col = lambda k: df[k].to_numpy(dtype="U") if df[k].dtype == object or str(df[k].dtype).startswith(("string", "str")) else df[k].to_numpy()
        ds = xr.Dataset({k.replace("@body", ""): ("obs", col(k)) for k in KEEP + (["sensor_id"] if SENSOR else [])})   # pandas>=3 StringDtype
        ds.attrs.update({"source": f"CDS {NAME} 1_1_0", "days": ",".join(DAYS), "raw_sha256": h,
                         "sign": "adjusted = observation_value - homogenisation_adjustment"})
        ds.to_netcdf(str(dest) + ".part")
        Path(str(dest) + ".part").rename(dest)
    finally:
        for p in {raw, nc}:
            p.unlink(missing_ok=True)
    man_path = OUT / "MANIFEST.json"
    with open(OUT / ".manifest.lock", "w") as lk:            # several workers (disjoint month ranges) share the manifest
        fcntl.flock(lk, fcntl.LOCK_EX)
        man = json.loads(man_path.read_text()) if man_path.exists() else {}
        man[dest.name] = {"request": req, "raw_sha256": h, "rows_700hPa": int(len(df)),
                          "fetched_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        tmp = man_path.with_suffix(".tmp"); tmp.write_text(json.dumps(man, indent=1, sort_keys=True)); tmp.replace(man_path)
    return f"ok ({len(df)} rows)"


SENSOR = "--sensor" in sys.argv


def main():
    a = [x for x in sys.argv[1:] if x != "--sensor"]
    OUT.mkdir(parents=True, exist_ok=True)
    for i in range(0, len(a), 2):
        for t in pd.period_range(a[i], a[i + 1], freq="M"):
            print(str(t), month(str(t)), flush=True)


if __name__ == "__main__":
    main()
