"""MYD08_M3 variable subsets through LAADS OPeNDAP (Earthdata token) -> the same 1-degree extract files as fetch_extract.py MYD08_M3I,
but transferring only the needed variables (~0.3 MB per month instead of ~385 MB per granule).

Checked 2026-11-24 on MYD08_M3.A2003001: the OPeNDAP .nc4 subset equals the full-granule extract (darkening.modis.extract) to 4e-6 with
the same NaN pattern (OPeNDAP applies scale/offset/fill). Uses the cached CMR listing of the target extract directory.
Usage: .venv/bin/python scripts/acquisition/fetch_opendap_m3.py myd08_m3i [--workers 8]
"""
import json, sys, time, urllib.request
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import xarray as xr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from darkening.config import secret  # noqa: E402
from darkening.modis import VARS_I  # noqa: E402

SETS = {"myd08_m3i": VARS_I}


def one(entry, outdir, names, tok):
    gid = entry["producer_granule_id"]; t0 = entry["time_start"][:7]
    dest = outdir / f"{outdir.name}_{t0.replace('-', '')}.nc"
    if dest.exists():
        return gid, "exists", 0
    link = next(l["href"] for l in entry["links"] if "opendap" in l["href"])
    url = link.replace(".hdf.html", ".hdf") + ".nc4?" + ",".join(names + ["XDim", "YDim"])
    tmp = outdir / f".{gid}.opendap.part"
    for a in range(4):
        try:
            req = urllib.request.Request(url, headers={"Authorization": f"Bearer {tok}"})
            with urllib.request.urlopen(req, timeout=600) as r, open(tmp, "wb") as f:
                f.write(r.read())
            with xr.open_dataset(tmp) as d:
                lat, lon = d["YDim"].values, d["XDim"].values
                out = {}
                for v in names:
                    da = xr.DataArray(d[v].values.astype(np.float32), dims=("lat", "lon"), coords={"lat": lat, "lon": lon % 360})
                    out[v] = da.sortby("lat").sortby("lon")
                ds = xr.Dataset(out).expand_dims(time=[np.datetime64(t0 + "-01", "ns")])
                ds.attrs.update(source_granule=gid, source_url=url.split("?")[0], route="LAADS OPeNDAP nc4 subset")
                ds.to_netcdf(dest)
            n = tmp.stat().st_size; tmp.unlink(missing_ok=True)
            return gid, "ok", n
        except Exception as e:  # noqa
            last = e; time.sleep(15 * (a + 1))
    tmp.unlink(missing_ok=True)
    return gid, f"failed: {type(last).__name__}: {str(last)[:100]}", 0


def main():
    name = sys.argv[1]; workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 8
    outdir = ROOT / "data" / "extract" / name
    entries = json.load(open(outdir / "CMR_LISTING.json"))["entries"]
    tok = secret("EARTHDATA_TOKEN")
    todo = [e for e in entries if not (outdir / f"{name}_{e['time_start'][:7].replace('-', '')}.nc").exists()]
    print(f"{len(todo)} of {len(entries)} months to fetch via OPeNDAP", flush=True)
    with ProcessPoolExecutor(workers) as ex:
        futs = [ex.submit(one, e, outdir, SETS[name], tok) for e in todo]
        for i, f in enumerate(as_completed(futs)):
            gid, st, n = f.result()
            print(f"[{i + 1}/{len(todo)}] {gid} {st} {n / 1e6:.2f} MB", flush=True)
    add_manifest(outdir)


def add_manifest(outdir):
    """MANIFEST.json entries for OPeNDAP-built files (no source granule sha256 exists for a server-side subset; the extract's own is kept)."""
    import hashlib
    mp = outdir / "MANIFEST.json"; m = json.loads(mp.read_text()) if mp.exists() else {}
    for f in sorted(outdir.glob(f"{outdir.name}_*.nc")):
        if f.name in m:
            continue
        with xr.open_dataset(f) as d:
            a = dict(d.attrs)
        m[f.name] = {"extracted_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(f.stat().st_mtime)), "route": a.get("route"),
                     "source_url": a.get("source_url"), "source_granule": a.get("source_granule"),
                     "extract_sha256": hashlib.sha256(f.read_bytes()).hexdigest()}
    mp.write_text(json.dumps(m, indent=1))


if __name__ == "__main__":
    main()
