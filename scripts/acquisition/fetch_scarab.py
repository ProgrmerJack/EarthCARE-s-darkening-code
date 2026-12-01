"""Acquire ScaRaB-3 (Megha-Tropiques) Level-2B 1.0 deg orbit files from ICARE and keep only the valid cells.

Source: ICARE archive SCARAB/MT1_L2B-FLUX-SCASL1A2_1.0deg.v2.02 (one netCDF-3 file per orbit, 30 S-30 N, produced
2025-12 from Level-1A2 version 1.09). Needs ICARE_USER / ICARE_PASSWORD in .env (web login; the account must be
registered at ICARE). Each orbit file is downloaded, checksummed, reduced and deleted.
Usage: python scripts/acquisition/fetch_scarab.py [YEAR ...] [--workers 4]
Output: data/extract/scarab_l2b/YYYY/scarab_YYYYMMDD.nc, one file per day: every cell with a finite TOA SW flux or
        albedo (dimension cell), with orbit_index; per-orbit attributes (start time, Rad_Cal_File_Version,
        A_coefficient, Level1_Version, QF_Product) in variables over dimension orbit; MANIFEST.json (source file,
        bytes, sha256). A day is done when its output exists; rerun to resume.
"""
import hashlib, json, re, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
import xarray as xr

from darkening.config import ROOT, secret

BASE = "https://www.icare.univ-lille.fr"
PROD = "SCARAB/MT1_L2B-FLUX-SCASL1A2_1.0deg.v2.02"
OUT = ROOT / "data/extract/scarab_l2b"
TMP = ROOT / "data/extract/scarab_l2b/_tmp"
VARS2 = ["TOA_SW_Flux", "Albedo", "TOA_LW_Flux", "TOA_VIS_Rad", "TOA_IR_Rad", "Solar_Zenith_Angle",
         "Viewing_Zenith_Angle", "Relative_Azimuth_Angle", "Quality_Index", "Box_percent_coverage"]
VARS3 = ["SW_Scene_Identification", "SW_Scene_Identification_percent_coverage", "Geotype",
         "Geotype_percent_coverage"]
ATTRS = ["Rad_Cal_File_Version", "A_coefficient", "Level1_Version", "QF_Product", "Beginning_Acquisition_Date"]


TLS = threading.local()
LOCK = threading.Lock()
H5LOCK = threading.Lock()          # the netCDF/HDF5 library is not thread-safe (segfaulted twice, 2026-11-15)
COOKIES = {"jar": None, "gen": 0}


def login():
    """One web login shared by all threads; retried with backoff (repeated logins get throttled)."""
    for a in range(6):
        s = requests.Session()
        try:
            r = s.post(BASE + "/login", files={"login": (None, secret("ICARE_USER")),
                                               "password": (None, secret("ICARE_PASSWORD")), "submit": (None, "Submit")},
                       timeout=60)
            if "You are connected" in r.text:
                return s.cookies
        except requests.RequestException:
            pass
        time.sleep(120 * (a + 1))
    raise SystemExit("ICARE login failed")


def sess(renew=False):
    """Per-thread session carrying the shared login cookies; renew=True logs in again only if no other thread has."""
    with LOCK:
        gen = getattr(TLS, "gen", -1)
        if COOKIES["jar"] is None or (renew and gen == COOKIES["gen"]):
            COOKIES["jar"] = login(); COOKIES["gen"] += 1
        if gen != COOKIES["gen"] or not hasattr(TLS, "s"):
            TLS.s = requests.Session(); TLS.s.cookies.update(COOKIES["jar"]); TLS.gen = COOKIES["gen"]
    return TLS.s


def listing(d):
    for a in range(5):
        try:
            r = sess(renew=a > 0).get(f"{BASE}/asd-content/archive/?dir=/{d}/", timeout=120)
            if r.status_code == 200 and "Please, login" not in r.text:
                return r.text
        except requests.RequestException:
            pass
        time.sleep(10 * (a + 1))
    raise RuntimeError(f"listing failed: {d}")


def fetch(rel, dest):
    for a in range(5):
        try:
            with sess(renew=a > 0).get(f"{BASE}/asd-content/archive/download.php?file={rel}", timeout=300, stream=True) as r:
                r.raise_for_status()
                h, n = hashlib.sha256(), 0
                with open(dest, "wb") as f:
                    for b in r.iter_content(1 << 20):
                        f.write(b); h.update(b); n += len(b)
            if open(dest, "rb").read(4)[:3] != b"CDF":
                raise ValueError("not a netCDF file (session expired?)")
            return n, h.hexdigest()
        except (requests.RequestException, ValueError):
            time.sleep(15 * (a + 1))
    raise RuntimeError(f"download failed: {rel}")


def reduce_orbit(path, k):
    with xr.open_dataset(path) as d:
        sw, al = d["TOA_SW_Flux"].values[0], d["Albedo"].values[0]
        ok = np.isfinite(sw) | np.isfinite(al)
        iy, ix = np.nonzero(ok)
        rec = {"lat": d["latitude"].values[iy].astype(np.float32), "lon": d["longitude"].values[ix].astype(np.float32),
               "pixel_time": d["Pixel_time"].values[0][iy, ix].astype("datetime64[ns]").astype(np.int64)}
        for v in VARS2:
            rec[v] = d[v].values[0][iy, ix].astype(np.float32)
        for v in VARS3:
            rec[v] = d[v].values[0][:, iy, ix].T.astype(np.float32)        # (cell, layer)
        rec["orbit_index"] = np.full(iy.size, k, np.int32)
        att = {a: str(d.attrs.get(a, "")).strip() for a in ATTRS}
        units = "nanoseconds since 1970-01-01"
    return rec, att, units


def do_day(year, day):
    out = OUT / str(year) / f"scarab_{day.replace('_', '')}.nc"
    if out.exists():
        return day, "skip", 0
    html = listing(f"{PROD}/{year}/{day}")
    files = sorted(set(re.findall(r"MT1_L2B-FLUX-SCASL1A2-[0-9.]+_[0-9T-]+_1\.0deg_V2-02\.nc", html)))
    if not files:                                   # never write an empty day: it is retried on the next run
        return day, "empty", 0
    recs, atts, man, units = [], [], [], ""
    for k, fn in enumerate(files):
        tmp = TMP / fn
        n, sha = fetch(f"{PROD}/{year}/{day}/{fn}", tmp)
        with H5LOCK:
            rec, att, units = reduce_orbit(tmp, k)
        tmp.unlink()
        recs.append(rec); atts.append(att); man.append({"file": fn, "bytes": n, "sha256": sha})
    out.parent.mkdir(parents=True, exist_ok=True)
    if recs:
        cat = {v: np.concatenate([r[v] for r in recs]) for v in recs[0]}
        ds = xr.Dataset({v: (("cell", "layer") if a.ndim == 2 else ("cell",), a) for v, a in cat.items()})
        ds["pixel_time"].attrs["units"] = units
        for a in ATTRS:
            ds[a] = ("orbit", np.array([t[a] for t in atts], dtype=object))
        ds["source_file"] = ("orbit", np.array([m["file"] for m in man], dtype=object))
    else:
        ds = xr.Dataset()
    ds.attrs.update(source=f"ICARE {PROD}/{year}/{day}", n_orbits=len(files))
    part = out.with_suffix(".part")
    with H5LOCK:
        ds.to_netcdf(part, encoding={v: {"zlib": True, "complevel": 4} for v in ds.data_vars if ds[v].dtype != object})
    part.rename(out)
    (OUT / str(year) / f"manifest_{day.replace('_', '')}.json").write_text(json.dumps(man))
    return day, "done", len(files)


def main():
    args = sys.argv[1:]
    workers = int(args[args.index("--workers") + 1]) if "--workers" in args else 4
    years = [int(a) for a in args if a.isdigit() and len(a) == 4] or list(range(2011, 2023))
    TMP.mkdir(parents=True, exist_ok=True)
    for y in years:
        days = sorted(set(re.findall(rf"{PROD}/{y}/({y}_\d\d_\d\d)", listing(f"{PROD}/{y}"))))
        print(y, len(days), "days", flush=True)
        with ThreadPoolExecutor(workers) as ex:
            for day, st, n in ex.map(lambda d: do_day(y, d), days):
                if st != "skip":
                    print(day, n, "orbits" if st == "done" else "EMPTY listing (not written)", flush=True)
    man = sorted((OUT).glob("*/manifest_*.json"))
    (OUT / "MANIFEST.json").write_text(json.dumps({m.stem[9:]: json.loads(m.read_text()) for m in man}))
    print("finished", flush=True)


if __name__ == "__main__":
    main()
