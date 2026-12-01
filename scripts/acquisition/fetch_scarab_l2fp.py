"""Acquire ScaRaB-3 (Megha-Tropiques) Level-2 FOOTPRINT orbit files from ICARE for G51 (docs/analysis_plan.md, "# G51").

Source: ICARE archive SCARAB/MT1_L2-FLUX-SCASL1A2.v2.02 (HDF4, one file per orbit, 1143 scans x 51 pixels, product v2.02 of
2025-12 from Level-1A2 1.09). Reuses the ICARE login/session of scripts/acquisition/fetch_scarab.py (ONE shared login, retried with
backoff). Etiquette (task rules): at most 4 workers, at most 2 requests per second overall (listings and downloads together);
on HTTP 403 the run stops, writes data/extract/scarab_l2fp/_tmp/BLOCKED_UNTIL (now + 40 min) and exits with status 3: it never
retries a 403, and a later start waits until that time.

Usage: python scripts/acquisition/fetch_scarab_l2fp.py [--dates YYYYMMDD,YYYYMMDD ...] [--workers 4]
  default dates: the 1st, 8th, 15th and 22nd of every month 2012-01 .. 2020-12 that have an L2B day file (G51 correction item 2).
Output: data/extract/scarab_l2fp/YYYY/scarab_l2fp_YYYYMMDD.nc: one file per day with every pixel of every orbit file listed under
that day that is daytime (SZA < 70), VZA < 60, with a finite unfiltered SW radiance and a TOA latitude in 30 S-30 N (dimension fp),
plus per-orbit variables (dimension orbit: source file, orbit counts, median SANN TOA LW flux over ALL valid pixels, attributes).
Per-pixel time: t_pix = POSIX_Date_Scan + T_FIRST_OFFSET + 0.0625 s x pixel index (seconds since 1970, float64); the raw scan time
and pixel index are stored as well. Rule and its check: see T_FIRST_OFFSET below. manifest_YYYYMMDD.json: source file, bytes, sha256
(the day is complete only when its .nc exists; rerun resumes).
"""
import hashlib, json, multiprocessing as mp, re, sys, threading, time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import fetch_scarab as fs
from darkening.config import ROOT

PROD = "SCARAB/MT1_L2-FLUX-SCASL1A2.v2.02"
OUT = ROOT / "data/extract/scarab_l2fp"
TMP = OUT / "_tmp"
BLOCK = TMP / "BLOCKED_UNTIL"
MIN_INTERVAL = 1.0            # s between requests (task limit is 2 per second; 1 per second after two HTTP 403 on 2026-11-17, see below)
PIX_DT = 0.0625               # s between consecutive pixels of a scan (task statement; per-pixel times are not in the L1A2 file)
# POSIX_Date_Scan is 0.795 s (mean; range 0.782-0.808) BEFORE the L1A2 Scan_FirstPixelAcq_Time of the same scan, checked on one
# orbit (2015-06-10T01-15-25, all 1143 scans, 2026-11-17); the L2 file carries no per-pixel times, the L1A2 file only the first-pixel
# time per scan.
T_FIRST_OFFSET = 0.795
HDF4_MAGIC = b"\x0e\x03\x13\x01"
VARS_SCALED = {  # product name -> stored name
    "Colatitude_for_radiance_at_TOA": "colat_toa", "Longitude_for_radiance_at_TOA": "lon_toa",
    "Colatitude_for_radiance_at_surface": "colat_sfc", "Longitude_for_radiance_at_surface": "lon_sfc",
    "Solar_Zenith_Angle": "sza", "Viewing_Zenith_Angle": "vza", "Relative_Azimuth_Angle": "raa",
    "Viewing_Azimuth_Angle": "vaa", "Pixel_Orientation": "orient",
    "Along_Track_diagonal_dimension": "along_m", "Across_Track_diagonal_dimension": "across_m",
    "Unfiltered_SW_radiance": "rad_sw", "Filtered_Radiance_for_Solar_Channel": "rad_solar_filt",
    "Filtered_Radiance_for_Visible_Channel": "rad_vis_filt",
}
VARS_RAW = {"QF_RD_SW": "qf_sw", "QF_RD_Vis": "qf_vis", "Geotype": "geotype", "SANN_SW_Scene_Identification": "sann_scene",
            "Quality_Index": "quality_index"}
VARS_FLUX = {"SANN_TOA_SW_Flux_(1)": "sann_flux1", "SANN_Albedo_(1)": "sann_albedo1", "SANN_TOA_SW_Flux_(2)": "sann_flux2"}
ATTRS = ["Rad_Cal_File_Version", "A_coefficient", "Level1_Version", "QF_Product", "Beginning_Acquisition_Date"]

LOCK = threading.Lock()
LAST = [0.0]
STOP = threading.Event()


class Blocked(Exception):
    pass


def throttle():
    with LOCK:
        w = LAST[0] + MIN_INTERVAL - time.monotonic()
        if w > 0:
            time.sleep(w)
        LAST[0] = time.monotonic()


def block(msg):
    STOP.set()
    TMP.mkdir(parents=True, exist_ok=True)
    BLOCK.write_text(str(time.time() + 2400))
    raise Blocked(msg)


def get(url, stream=False, timeout=300):
    """One throttled GET with the shared session; a 403 stops everything. Other errors raise requests exceptions."""
    if STOP.is_set():
        raise Blocked("stopped")
    throttle()
    r = fs.sess().get(url, timeout=timeout, stream=stream)
    if r.status_code == 403:
        r.close()
        block(f"HTTP 403 for {url}")
    return r


def listing_files(d):
    for a in range(5):
        try:
            r = get(f"{fs.BASE}/asd-content/archive/?dir=/{d}/", timeout=120)
            if r.status_code == 200 and "Please, login" not in r.text:
                return sorted(set(re.findall(r"MT1_L2-FLUX-SCASL1A2-[0-9.]+_[0-9T-]+_V2-02\.hdf", r.text)))
            fs.sess(renew=True)
        except Blocked:
            raise
        except Exception:
            pass
        time.sleep(10 * (a + 1))
    raise RuntimeError(f"listing failed: {d}")


def download(rel, dest):
    for a in range(5):
        try:
            with get(f"{fs.BASE}/asd-content/archive/download.php?file={rel}", stream=True) as r:
                r.raise_for_status()
                h, n = hashlib.sha256(), 0
                with open(dest, "wb") as f:
                    for b in r.iter_content(1 << 20):
                        f.write(b); h.update(b); n += len(b)
            if open(dest, "rb").read(4) != HDF4_MAGIC:
                raise ValueError("not an HDF4 file (session expired?)")
            return n, h.hexdigest()
        except Blocked:
            raise
        except Exception:
            fs.sess(renew=True)
            time.sleep(15 * (a + 1))
    raise RuntimeError(f"download failed: {rel}")


def _read(f, name, fill_raw=None, scale=True):
    s = f.select(name)
    raw = s[:]
    at = s.attributes()
    fv = at.get("_FillValue")
    a = raw.astype(np.float64)
    bad = np.zeros(raw.shape, bool) if fv is None else (raw == fv)
    vr = at.get("valid_range")                       # raw units; out-of-range codes (65534, 32767, ...) are invalid
    if vr is not None:
        bad |= (raw < vr[0]) | (raw > vr[1])
    if scale:
        a = a * float(at.get("scale_factor", 1.0)) + float(at.get("add_offset", 0.0))
    a[bad] = np.nan
    if np.issubdtype(raw.dtype, np.floating):
        a[np.abs(raw.astype(np.float64)) > 9e4] = np.nan     # product fill 99999
    return a


def reduce_orbit(path, k):
    """Reduce one orbit file to its kept pixels (arrays of equal length) and per-orbit facts. Runs in a worker process."""
    from pyhdf.SD import SD, SDC
    f = SD(str(path), SDC.READ)
    ga = f.attributes()
    posix = f.select("POSIX_Date_Scan")[:].astype(np.float64)
    nscan = posix.size
    scan_no = f.select("Scan_Number")[:].astype(np.int32)
    d = {v: _read(f, p) for p, v in VARS_SCALED.items()}
    raw = {v: f.select(p)[:] for p, v in VARS_RAW.items()}
    fl = {v: _read(f, p, scale=False).astype(np.float32) for p, v in VARS_FLUX.items()}
    lw = _read(f, "SANN_TOA_LW_Flux_(1)", scale=False)
    f.end()
    lat = 90.0 - d["colat_toa"]
    keep = np.isfinite(d["rad_sw"]) & (d["sza"] < 70) & (d["vza"] < 60) & (np.abs(lat) <= 30)
    iscan, ipix = np.nonzero(keep)
    rec = {}
    for v, a in d.items():
        if v in ("colat_toa", "colat_sfc"):
            continue
        rec[v] = a[iscan, ipix].astype(np.float32)
    rec["lat_toa"] = lat[iscan, ipix].astype(np.float32)
    rec["lat_sfc"] = (90.0 - d["colat_sfc"])[iscan, ipix].astype(np.float32)
    for v, a in raw.items():
        rec[v] = a[iscan, ipix].astype(np.int32)
    for v, a in fl.items():
        rec[v] = a[iscan, ipix]
    rec["t_scan"] = posix[iscan]
    rec["pix"] = ipix.astype(np.int16)
    rec["scan"] = scan_no[iscan]
    rec["orbit_index"] = np.full(iscan.size, k, np.int32)
    fin = lw[np.isfinite(lw)]
    info = {"n_scans": int(nscan), "n_kept": int(iscan.size), "lw_median_all": float(np.median(fin)) if fin.size else None,
            "n_lw": int(fin.size), "attrs": {a: str(ga.get(a, "")).strip() for a in ATTRS}}
    return rec, info


def do_day(date, pool):
    import xarray as xr
    y, mo, dd = date[:4], date[4:6], date[6:]
    out = OUT / y / f"scarab_l2fp_{date}.nc"
    if out.exists():
        return date, "skip", 0
    files = listing_files(f"{PROD}/{y}/{y}_{mo}_{dd}")
    if not files:
        return date, "no files listed (not written)", 0
    recs, infos, man = [], [], []
    for k, fn in enumerate(files):
        tmp = TMP / fn
        n, sha = download(f"{PROD}/{y}/{y}_{mo}_{dd}/{fn}", tmp)
        try:
            rec, info = pool.submit(reduce_orbit, str(tmp), k).result()
        finally:
            tmp.unlink(missing_ok=True)
        recs.append(rec); infos.append(info); man.append({"file": fn, "bytes": n, "sha256": sha})
    cat = {v: np.concatenate([r[v] for r in recs]) for v in recs[0]}
    ds = xr.Dataset({v: (("fp",), a) for v, a in cat.items()})
    ds["t_pix"] = ("fp", cat["t_scan"] + T_FIRST_OFFSET + PIX_DT * cat["pix"].astype(np.float64))
    ds["t_pix"].attrs["note"] = "seconds since 1970-01-01 UTC; t_scan + 0.795 + 0.0625 x pix"
    ds["source_file"] = ("orbit", np.array(files, dtype=object))
    ds["n_scans"] = ("orbit", np.array([i["n_scans"] for i in infos], np.int32))
    ds["n_kept"] = ("orbit", np.array([i["n_kept"] for i in infos], np.int32))
    ds["lw_median_all"] = ("orbit", np.array([np.nan if i["lw_median_all"] is None else i["lw_median_all"] for i in infos]))
    for a in ATTRS:
        ds[a] = ("orbit", np.array([i["attrs"][a] for i in infos], dtype=object))
    ds.attrs.update(source=f"ICARE {PROD}/{y}/{y}_{mo}_{dd}", n_orbits=len(files),
                    selection="SZA<70, VZA<60, finite Unfiltered_SW_radiance, |lat_toa|<=30", pixel_dt_s=PIX_DT,
                    first_pixel_offset_s=T_FIRST_OFFSET)
    part = out.with_suffix(".part")
    out.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(part, encoding={v: {"zlib": True, "complevel": 4} for v in ds.data_vars if ds[v].dtype != object})
    part.rename(out)
    (OUT / y / f"manifest_{date}.json").write_text(json.dumps(man))
    return date, "done", len(files)


def default_dates():
    """The 1st, 8th, 15th and 22nd of every month 2012-2020 (G51 correction item 2) that have an L2B day file in data/extract/scarab_l2b (17 days have none; the
    ICARE listing of the first of them, 2012_05_01, answered HTTP 403 on 2026-11-17 (two 403 in all that day: the first, at
    2012_01_15 / 2012_02_15 with four workers at once, the second at 2012_05_01), so those days are not requested)."""
    days = [f"{y}{m:02d}{d:02d}" for y in range(2012, 2021) for m in range(1, 13) for d in (1, 8, 15, 22)]
    return [d for d in days if (ROOT / f"data/extract/scarab_l2b/{d[:4]}/scarab_{d}.nc").exists()]


def main():
    args = sys.argv[1:]
    workers = min(4, int(args[args.index("--workers") + 1])) if "--workers" in args else 4
    dates = args[args.index("--dates") + 1].split(",") if "--dates" in args else default_dates()
    TMP.mkdir(parents=True, exist_ok=True)
    if BLOCK.exists():
        wait = float(BLOCK.read_text()) - time.time()
        if wait > 0:
            print(f"previous 403: waiting {wait / 60:.1f} min", flush=True)
            time.sleep(wait)
        BLOCK.unlink()
    t0, ndone, nfile = time.time(), 0, 0
    pool = ProcessPoolExecutor(2, mp_context=mp.get_context("spawn"))
    try:
        with ThreadPoolExecutor(workers) as ex:
            futs = [ex.submit(do_day, d, pool) for d in dates]
            for fu in futs:
                try:
                    date, st, n = fu.result()
                except Blocked as e:
                    print("BLOCKED:", e, flush=True); continue
                except Exception as e:                      # one failed day does not stop the others; it is retried on the next run
                    print("FAILED day:", repr(e), flush=True); continue
                if st != "skip":
                    ndone += 1; nfile += n
                    print(f"{date} {st} {n} orbits  [{ndone} days, {nfile} files, {(time.time() - t0) / 60:.1f} min]", flush=True)
    finally:
        pool.shutdown()
    if STOP.is_set():
        print("stopped by HTTP 403; wait at least 30 min before restarting (BLOCKED_UNTIL written)", flush=True)
        sys.exit(3)
    man = sorted(OUT.glob("*/manifest_*.json"))
    (OUT / "MANIFEST.json").write_text(json.dumps({m.stem[9:]: json.loads(m.read_text()) for m in man}))
    print("finished", flush=True)


if __name__ == "__main__":
    main()
