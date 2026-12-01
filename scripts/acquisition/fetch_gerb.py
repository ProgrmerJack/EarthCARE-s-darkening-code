"""Acquire GERB L2 ARG shortwave data for the SSF sample days (15th of each month) and keep only the values collocated
with the stored CERES SSF footprints (darkening.gerb). Granules are streamed, checksummed and deleted.

Sources (public validated releases): GERB-2 (2004-2007) and GERB-1 (2007-2013) Edition 1 at CEDA (CEDA_TOKEN);
GERB-4 V100 (2018-02..2023-02) at RMIB, anonymous. GERB-3 exists only as unvalidated NRT data and is not used.
Usage: python scripts/acquisition/fetch_gerb.py [g2 g1 g4] [--workers 3]
Output: data/extract/gerb_<inst>/gerb_<inst>_YYYYMMDD.nc + MANIFEST.json (source files and sha256);
        data/raw/gerb_geo/<ARG_GEO files> (read-only once written).
Needs the SSF extracts (ssf_aqua, ssf_terra, ssf_aqua_clr, ssf_terra_clr, ssf_n20) on disk.
"""
import gzip, hashlib, json, re, shutil, sys, tempfile, time, urllib.error, urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import xarray as xr

from darkening import gerb
from darkening.config import RAW, ROOT, secret

CEDA = "https://data.ceda.ac.uk/badc/gerb/data"           # listings (?json)
CEDA_DL = "https://dap.ceda.ac.uk/badc/gerb/data"         # downloads (token)
RMIB = "https://gerb.oma.be/public/GERB/V100/G4/SEV4"
INST = {"g2": ("ceda", "gerb-2", (2004, 2007)), "g1": ("ceda", "gerb-1", (2007, 2013)), "g4": ("rmib", "G4", (2018, 2023))}
SSF = {"aqua": 0, "terra": 1, "aqua_clr": 2, "terra_clr": 3, "n20": 4}     # ds code stored per footprint
GEO_DIR = RAW / "gerb_geo"


def _get(url, dest=None, token=None, retries=5):
    hdr = {"Authorization": f"Bearer {token}"} if token else {}
    for a in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=hdr), timeout=180) as r:
                size = r.headers.get("Content-Length")
                h, n = hashlib.sha256(), 0
                if dest is None:
                    body = r.read(); n = len(body)
                else:
                    with open(dest, "wb") as f:
                        while b := r.read(1 << 20):
                            f.write(b); h.update(b); n += len(b)
                if size is not None and n != int(size):      # an early close raises nothing in urllib
                    raise IOError(f"truncated: {n} of {size} bytes")
                return body if dest is None else h.hexdigest()
        except urllib.error.HTTPError as e:
            if e.code == 404:                                # genuinely absent (e.g. no directory for that day)
                raise FileNotFoundError(url) from None
            if a == retries - 1:
                raise RuntimeError(f"{url}: HTTPError {e.code}") from None
            time.sleep(5 * (a + 1))
        except Exception as e:
            if a == retries - 1:
                raise RuntimeError(f"{url}: {type(e).__name__}: {e}") from None
            time.sleep(5 * (a + 1))


def list_sol(inst, day):
    src, name, _ = INST[inst]
    y, m, d = day[:4], day[4:6], day[6:]
    if src == "ceda":
        try:
            items = json.loads(_get(f"{CEDA}/{name}/l2arg/{y}/{m}/{d}?json"))["items"]
        except FileNotFoundError:                         # other errors propagate: the day fails and is retried
            return []
        return [f"{CEDA_DL}/{name}/l2arg/{y}/{m}/{d}/{i['name']}" for i in items if "_ARG_SOL_" in i["name"]]
    try:
        html = _get(f"{RMIB}/G4_SEV4_L20_ARG_SOL/{y}/{m}{d}/").decode()
    except FileNotFoundError:
        return []
    return [f"{RMIB}/G4_SEV4_L20_ARG_SOL/{y}/{m}{d}/{h}" for h in re.findall(r'href="(G4_SEV4_L20_ARG_SOL_[^"]+)"', html)]


def geo_files(inst):
    """Download (once) and read every ARG_GEO file of the instrument."""
    src, name, _ = INST[inst]
    GEO_DIR.mkdir(parents=True, exist_ok=True)
    if src == "ceda":
        items = json.loads(_get(f"{CEDA}/{name}/l2arg/geolocation_files?json"))["items"]
        urls = [f"{CEDA_DL}/{name}/l2arg/geolocation_files/{i['name']}" for i in items if i["name"].endswith(".hdf")]
        tok = secret("CEDA_TOKEN")
    else:
        base = f"{RMIB}/G4_SEV4_L20_ARG_GEO/2018/0111/"
        urls = [base + h for h in re.findall(r'href="(G4_SEV4_L20_ARG_GEO_[^"]+)"', _get(base).decode())]
        tok = None
    out = []
    for u in urls:
        dest = GEO_DIR / Path(u).name
        if not dest.exists():
            _get(u, dest.with_suffix(".part"), tok); dest.with_suffix(".part").rename(dest)
        plain = dest
        if dest.suffix == ".gz":
            plain = dest.with_suffix("")
            if not plain.exists():
                with gzip.open(dest) as fi, open(plain, "wb") as fo:
                    shutil.copyfileobj(fi, fo)
        out.append(gerb.read_geo(plain) | {"file": plain.name})
    return out


def footprints(day):
    """SSF footprints of the day inside the GERB view: id columns + t_unix, lat, lon."""
    cols = {"ds": [], "stamp": [], "fp_idx": [], "cls": [], "t_unix": [], "lat": [], "lon": []}
    for name, code in SSF.items():
        for f in sorted((ROOT / "data" / "extract" / f"ssf_{name}").glob(f"ssf_{name}_{day}??.nc")):
            with xr.open_dataset(f) as ds:
                if "time" not in ds:
                    continue                                   # empty granule extract
                lon = ds.lon.values.astype(np.float64); lon = np.where(lon > 180, lon - 360, lon)
                lat = ds.lat.values.astype(np.float64)
                k = np.nonzero((np.abs(lon) <= 80) & (np.abs(lat) <= 75))[0]
                if not len(k):
                    continue
                cols["ds"].append(np.full(len(k), code, np.int8)); cols["stamp"].append(np.full(len(k), int(f.stem[-10:]), np.int64))
                cols["fp_idx"].append(k.astype(np.int32)); cols["cls"].append(ds.cls.values[k].astype(np.int8))
                cols["t_unix"].append((ds.time.values[k] - 2440587.5) * 86400.0)      # SSF time is Julian day
                cols["lat"].append(lat[k]); cols["lon"].append(lon[k])
    return {c: np.concatenate(v) for c, v in cols.items()} if cols["ds"] else None


def one_day(inst, day, geos, done):
    out_dir = ROOT / "data" / "extract" / f"gerb_{inst}"; out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / f"gerb_{inst}_{day}.nc"
    if dest.name in done and dest.exists():
        return dest.name, "skip", None
    fp = footprints(day)
    urls = list_sol(inst, day)
    if fp is None or not urls:
        return dest.name, f"no data (footprints {0 if fp is None else len(fp['ds'])}, files {len(urls)})", None
    tok = secret("CEDA_TOKEN") if INST[inst][0] == "ceda" else None
    with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
        tmp = Path(tmp)
        with ThreadPoolExecutor(6) as ex:
            shas = dict(zip(urls, ex.map(lambda u: _get(u, tmp / Path(u).name, tok), urls)))
        files, unreadable = [], {}
        for u in urls:
            p = tmp / Path(u).name
            if p.suffix == ".gz":
                with gzip.open(p) as fi, open(p.with_suffix(""), "wb") as fo:
                    shutil.copyfileobj(fi, fo)
                p.unlink(); p = p.with_suffix("")
            try:
                files.append(gerb.read_sol(p))
            except OSError as e:                          # corrupt at the source (e.g. a 32 kB file in the archive)
                unreadable[Path(u).name] = str(e)[:120]
            p.unlink()
    ds = gerb.collocate(fp, files, geos)
    if ds is None:
        ds = xr.Dataset(attrs={"empty": 1})
    ds.attrs.update(instrument=inst, day=day, n_files=len(urls), n_unreadable=len(unreadable), n_footprints_in_view=len(fp["ds"]),
                    max_dt_s=gerb.MAX_DT_S, max_dist_km=gerb.MAX_DIST_KM)
    ds.to_netcdf(dest, encoding={v: {"zlib": True, "complevel": 4} for v in ds.data_vars})
    rec = {"sources": {Path(u).name: shas[u] for u in urls}, "unreadable": unreadable, "base_url": str(Path(urls[0]).parent),
           "extracted_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    return dest.name, f"ok ({ds.sizes.get('fp', 0)} matched of {len(fp['ds'])})", rec


def main():
    args = sys.argv[1:]
    workers = int(args[args.index("--workers") + 1]) if "--workers" in args else 3
    insts = [a for a in args if a in INST] or list(INST)
    failed = []
    for inst in insts:
        y0, y1 = INST[inst][2]
        days = [f"{y}{m:02d}15" for y in range(y0, y1 + 1) for m in range(1, 13)]
        out_dir = ROOT / "data" / "extract" / f"gerb_{inst}"; out_dir.mkdir(parents=True, exist_ok=True)
        man_path = out_dir / "MANIFEST.json"
        manifest = json.loads(man_path.read_text()) if man_path.exists() else {}
        geos = geo_files(inst)
        print(f"{inst}: {len(days)} candidate days, {len(geos)} geolocation files", flush=True)
        with ProcessPoolExecutor(workers) as ex:
            futs = {ex.submit(one_day, inst, d, geos, set(manifest)): d for d in days}
            for i, f in enumerate(as_completed(futs), 1):
                try:
                    name, status, rec = f.result()
                except Exception as e:
                    failed.append(f"{inst} {futs[f]}"); print(f"[{i}/{len(futs)}] {inst} {futs[f]} FAILED {e!r}", flush=True); continue
                if rec:
                    manifest[name] = rec; man_path.write_text(json.dumps(manifest, indent=1, sort_keys=True))
                print(f"[{i}/{len(futs)}] {name} {status}", flush=True)
    if failed:                                    # after all instruments, so one bad day does not stop the others
        raise SystemExit(f"{len(failed)} days failed: {failed}")


if __name__ == "__main__":
    main()
