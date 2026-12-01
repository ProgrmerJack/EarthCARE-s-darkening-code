"""Fetch Remote Sensing Systems monthly passive-microwave cloud-liquid-water maps for G26 (anonymous HTTPS, no credentials).

Sensors -> data/raw/rss_mw/<sensor>/ (files read-only once written; MANIFEST.json per sensor directory with source URL,
bytes, sha256, fetch time; months that the server does not hold are recorded under "missing"):
  amsre  AMSR-E v07 monthly bytemaps   https://data.remss.com/amsre/bmaps_v07/yYYYY/mMM/f32_YYYYMMv7.gz
  f16    SSMIS F16 v07 monthly bytemaps https://data.remss.com/ssmi/f16/bmaps_v07/yYYYY/mMM/f16_YYYYMMv7.gz
  f17    SSMIS F17 v07 monthly bytemaps https://data.remss.com/ssmi/f17/bmaps_v07/yYYYY/mMM/f17_YYYYMMv7.gz
  amsr2  AMSR2 v08.2 monthly netCDF     https://data.remss.com/amsr2/ocean/L3/v08.2/monthly/RSS_AMSR2_ocean_L3_monthly_YYYY-MM_v08.2.nc
  gmi    GMI v8.2 monthly bytemaps      https://data.remss.com/gmi/bmaps_v08.2/yYYYY/mMM/f35_YYYYMMv8.2.gz
  windsat WindSat v7.0.1 monthly bytemaps https://data.remss.com/windsat/bmaps_v07.0.1/yYYYY/mMM/wsat_YYYYMMv7.0.1.gz
          (only the final-version v7.0.1 name is fetched; near-real-time months are named wsat_YYYYMMrt.gz and are NOT fetched,
          so they land in "missing")
Window 2002-07 .. 2024-12 for amsre, f16, f17, amsr2; 2014-03 .. 2024-12 for gmi (GMI starts 2014-03); 2007-01 .. 2020-12 for windsat. Resumable (files listed in the manifest with the right size are skipped; partial
downloads continue with HTTP Range), at most 4 parallel downloads, retries with back-off, generic User-Agent. Downloaded
files are untrusted data: they are only written to disk and hashed here.
Usage: python scripts/acquisition/fetch_rss_mw.py [sensor ...] [--workers N] [--list]
"""
import hashlib, json, os, sys, threading, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from darkening.config import RAW

UA = "research-fetch/1.0 (python-urllib)"
T0, T1 = (2002, 7), (2024, 12)
WINDOW = {"gmi": ((2014, 3), (2024, 12)), "windsat": ((2007, 1), (2020, 12))}      # per-sensor override of (T0, T1)
ALL_SENSORS = ("amsre", "f16", "f17", "amsr2", "gmi", "windsat")
BASE = "https://data.remss.com"
DEST = RAW / "rss_mw"
AMSR2_DIR = f"{BASE}/amsr2/ocean/L3/v08.2/monthly/"
LOCK = threading.Lock()


def months(sensor=None):
    (y, m), end = WINDOW.get(sensor, (T0, T1))
    while (y, m) <= end:
        yield y, m
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def url_for(sensor, y, m):
    if sensor == "amsre":
        return f"{BASE}/amsre/bmaps_v07/y{y}/m{m:02d}/f32_{y}{m:02d}v7.gz"
    if sensor in ("f16", "f17"):
        return f"{BASE}/ssmi/{sensor}/bmaps_v07/y{y}/m{m:02d}/{sensor}_{y}{m:02d}v7.gz"
    if sensor == "windsat":
        return f"{BASE}/windsat/bmaps_v07.0.1/y{y}/m{m:02d}/wsat_{y}{m:02d}v7.0.1.gz"
    if sensor == "gmi":
        return f"{BASE}/gmi/bmaps_v08.2/y{y}/m{m:02d}/f35_{y}{m:02d}v8.2.gz"
    return f"{AMSR2_DIR}RSS_AMSR2_ocean_L3_monthly_{y}-{m:02d}_v08.2.nc"


def _open(url, have=0):
    h = {"User-Agent": UA}
    if have:
        h["Range"] = f"bytes={have}-"
    return urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=120)


def get(url, dest, retries=8):
    """Stream url to dest via dest.part (resumed with Range). Returns (bytes, sha256), or None if the server answers 404."""
    part = dest.with_name(dest.name + ".part")
    for a in range(retries):
        have = part.stat().st_size if part.exists() else 0
        try:
            with _open(url, have) as r:
                if have and r.status != 206:
                    have = 0; part.unlink(missing_ok=True)
                n = r.headers.get("Content-Length")
                total = have + int(n) if n is not None else None
                with open(part, "ab") as f:
                    while b := r.read(1 << 20):
                        f.write(b)
            size = part.stat().st_size
            if total is not None and size != total:
                raise IOError(f"truncated: {size} of {total} bytes")
            break
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if e.code == 416 and have:          # already complete
                break
            if a == retries - 1:
                raise RuntimeError(f"{url}: HTTP {e.code}") from None
            time.sleep(min(5 * (a + 1), 60))
        except Exception as e:
            if a == retries - 1:
                raise RuntimeError(f"{url}: {type(e).__name__}: {e}") from None
            time.sleep(min(5 * (a + 1), 60))
    h = hashlib.sha256()
    with open(part, "rb") as f:
        while b := f.read(1 << 22):
            h.update(b)
    part.rename(dest)
    os.chmod(dest, 0o444)
    return dest.stat().st_size, h.hexdigest()


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    workers = 4
    if "--workers" in sys.argv:
        workers = min(4, int(sys.argv[sys.argv.index("--workers") + 1]))
    sensors = [a for a in args if a in ALL_SENSORS] or list(ALL_SENSORS)
    failed = []
    for s in sensors:
        out = DEST / s
        out.mkdir(parents=True, exist_ok=True)
        mp = out / "MANIFEST.json"
        man = json.loads(mp.read_text()) if mp.exists() else {}
        man.setdefault("files", {}); man.setdefault("missing", {})
        todo = []
        for y, m in months(s):
            url = url_for(s, y, m)
            name = url.rsplit("/", 1)[1]
            if name in man["files"] and (out / name).exists() and (out / name).stat().st_size == man["files"][name]["bytes"]:
                continue
            todo.append((f"{y}-{m:02d}", name, url))
        print(s, "to fetch", len(todo), flush=True)
        if "--list" in sys.argv:
            continue

        def one(t):
            ym, name, url = t
            try:
                r = get(url, out / name)
            except RuntimeError as e:
                return ym, name, url, None, str(e)
            return ym, name, url, r, None

        with ThreadPoolExecutor(workers) as ex:
            for ym, name, url, r, err in ex.map(one, todo):
                with LOCK:
                    if err:
                        failed.append(name); print(s, ym, "FAILED", err, flush=True); continue
                    if r is None:
                        man["missing"][ym] = {"source_url": url, "status": "HTTP 404",
                                              "checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
                        print(s, ym, "missing (404)", flush=True)
                    else:
                        man["missing"].pop(ym, None)
                        man["files"][name] = {"source_url": url, "bytes": r[0], "sha256": r[1],
                                              "fetched_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
                    mp.write_text(json.dumps(man, indent=1, sort_keys=True))
        print(s, "files", len(man["files"]), "missing", sorted(man["missing"]), flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} files failed: {failed}")


if __name__ == "__main__":
    main()
