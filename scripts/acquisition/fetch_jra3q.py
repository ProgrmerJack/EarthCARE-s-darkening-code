"""JRA-3Q monthly means (NCAR GDEX d640002, JMA) for the EIS member of the Ceppi et al. 2026 reproduction (roadmap G5).

Fields (EIS as in Zelinka's calc_EIS.py: tas, ps, T700, z700 and the 2 m dew point; SST and MSLP for the other CCFs):
  tmp-pres and hgt-pres (700 hPa kept), tmp2m, depr2m (dew-point depression; Td = tas - depr2m), pres-sfc,
  prmsl, wtmp-sfc (bnd_ocean125; SST over open water).
Access: THREDDS fileServer at tds.gdex.ucar.edu (port 443). The OSDF caches (port 8443) are refused by this
container's egress proxy. UCAR serves its own certificate chain, which ends at emSign Root CA - G1 (eMudhra). That
root is in Mozilla's root store (certifi) but not in the container bundle, so the script verifies against the
container bundle plus that one root, taken from certifi and checked by SHA-256 fingerprint. Verification stays on.
Each full file is streamed, its sha256 recorded, reduced (700 hPa, 60S-60N) and discarded.
Usage: python scripts/acquisition/fetch_jra3q.py 2003-01 2025-12 [--workers 3] [--levels]
Output: data/extract/jra3q_mon/jra3q_mon_YYYYMM.nc + MANIFEST.json (source URL and sha256 of every file).
--levels (G99): temperature only at 850, 700, 500, 300, 200, 100 and 50 hPa, 60S-60N, into data/extract/jra3q_tlev/.
"""
import calendar, hashlib, io, json, re, ssl, sys, time, urllib.request
from concurrent.futures import ProcessPoolExecutor, as_completed

import certifi
import numpy as np
import xarray as xr

from darkening.config import ROOT

OUT = ROOT / "data" / "extract" / "jra3q_mon"
BASE = "https://tds.gdex.ucar.edu/thredds"
EMSIGN_SHA256 = "40f6af0346a99aa1cd1d555a4e9cce62c7f9634603ee406615833dc8c8d00367"   # emSign Root CA - G1
FIELDS = {  # output name: (sub-dataset, file-name fragment, variable, keep 700 hPa only)
    "t700": ("anl_p125", "0_0_0.tmp-pres-an-ll125-mn", "tmp-pres-an-ll125-mn", True),
    "z700": ("anl_p125", "0_3_5.hgt-pres-an-ll125-mn", "hgt-pres-an-ll125-mn", True),
    "tas": ("anl_surf125", "0_0_0.tmp2m-hgt-an-ll125-mn", "tmp2m-hgt-an-ll125-mn", False),
    "depr2m": ("anl_surf125", "0_0_7.depr2m-hgt-an-ll125-mn", "depr2m-hgt-an-ll125-mn", False),
    "ps": ("anl_surf125", "0_3_0.pres-sfc-an-ll125-mn", "pres-sfc-an-ll125-mn", False),
    "psl": ("anl_surf125", "0_3_1.prmsl-msl-an-ll125-mn", "prmsl-msl-an-ll125-mn", False),
    "sst": ("bnd_ocean125", "10_3_0.wtmp-sfc-fc-ll125-mn", "wtmp-sfc-fc-ll125-mn", False),
}


def ssl_context():
    pem = open(certifi.where()).read().split('# Label: "emSign Root CA - G1"')[1]
    cert = re.search(r"-----BEGIN CERTIFICATE-----.*?-----END CERTIFICATE-----", pem, re.S).group(0)
    if hashlib.sha256(ssl.PEM_cert_to_DER_cert(cert)).hexdigest() != EMSIGN_SHA256:
        raise RuntimeError("emSign Root CA - G1 in certifi does not match the recorded fingerprint")
    bundle = "/root/.ccr/ca-bundle.crt"                     # cloud container bundle; elsewhere the certifi bundle
    try:
        ctx = ssl.create_default_context(cafile=bundle)
    except (FileNotFoundError, PermissionError):
        ctx = ssl.create_default_context(cafile=certifi.where())
    ctx.load_verify_locations(cadata=cert)
    return ctx


def _get(url, ctx, tries=10):
    for a in range(tries):                                   # GDEX THREDDS resets or 504s intermittently
        try:
            with urllib.request.urlopen(url, timeout=180, context=ctx) as r:
                size = r.headers.get("Content-Length"); b = r.read()
            if size is not None and len(b) != int(size):
                raise IOError(f"truncated: {len(b)} of {size}")
            return b
        except Exception as e:
            if a == tries - 1 or "404" in str(e):
                raise RuntimeError(f"{url}: {type(e).__name__}: {e}") from None
            time.sleep(10 * (a + 1))


def _url(sub, frag, y, m, ctx, cats):
    """File URL from the naming pattern (anl files end at 18 UTC of the last day, forecast files at 23 UTC); the
    THREDDS catalog, which resets or 504s more often than file requests, is read only if the pattern 404s."""
    last = calendar.monthrange(int(y), int(m))[1]
    end = "23" if "-fc-" in frag else "18"
    path = f"files/d640002/{sub}/{y}{m}/jra3q-ms-mn.{sub}.{frag}.{y}{m}0100_{y}{m}{last:02d}{end}.nc"
    try:
        return f"{BASE}/fileServer/{path}", _get(f"{BASE}/fileServer/{path}", ctx)
    except RuntimeError as e:
        if "404" not in str(e):
            raise
    if sub not in cats:
        cats[sub] = _get(f"{BASE}/catalog/files/d640002/{sub}/{y}{m}/catalog.xml", ctx).decode()
    files = re.findall(rf'urlPath="([^"]*jra3q-ms-mn\.{sub}\.{re.escape(frag)}\.{y}{m}[^"]*\.nc)"', cats[sub])
    if len(files) != 1:
        raise RuntimeError(f"{y}-{m} {frag}: {len(files)} matching files")
    return f"{BASE}/fileServer/{files[0]}", _get(f"{BASE}/fileServer/{files[0]}", ctx)


def one_month(ym):
    ctx = ssl_context(); y, m = ym.split("-"); dest = OUT / f"jra3q_mon_{y}{m}.nc"
    cats = {}
    out, rec = {}, {}
    for name, (sub, frag, var, p700) in FIELDS.items():
        url, b = _url(sub, frag, y, m, ctx, cats)
        rec[name] = {"url": url, "sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b)}
        with xr.open_dataset(io.BytesIO(b), engine="h5netcdf") as ds:
            v = ds[var]
            if p700:
                v = v.sel(pressure_level=700.0)
            v = v.isel(time=0, drop=True).sel(lat=slice(60, -60)).load()
        out[name] = v.drop_vars([c for c in v.coords if c not in ("lat", "lon")]).astype(np.float32)
    ds = xr.Dataset(out).sortby("lat").expand_dims(time=[np.datetime64(f"{ym}-15", "ns")])
    ds["td2m"] = (ds.tas - ds.depr2m).astype(np.float32)
    ds.attrs.update(source="JRA-3Q monthly means, NCAR GDEX d640002 (JMA)", extracted_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    tmp = dest.with_suffix(".nc.part")
    ds.to_netcdf(tmp, encoding={v: {"zlib": True, "complevel": 4} for v in ds.data_vars}); tmp.rename(dest)
    return dest.name, rec


LEVELS = [850.0, 700.0, 500.0, 300.0, 200.0, 100.0, 50.0]
OUT_LEV = ROOT / "data" / "extract" / "jra3q_tlev"


def one_month_levels(ym):
    ctx = ssl_context(); y, m = ym.split("-"); dest = OUT_LEV / f"jra3q_tlev_{y}{m}.nc"
    sub, frag, var, _ = FIELDS["t700"]
    url, b = _url(sub, frag, y, m, ctx, {})
    rec = {"url": url, "sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b)}
    with xr.open_dataset(io.BytesIO(b), engine="h5netcdf") as ds:
        v = ds[var].sel(pressure_level=LEVELS).isel(time=0, drop=True).sel(lat=slice(60, -60)).load()
    v = v.drop_vars([c for c in v.coords if c not in ("lat", "lon", "pressure_level")]).astype(np.float32)
    out = xr.Dataset({"t": v}).sortby("lat").expand_dims(time=[np.datetime64(f"{ym}-15", "ns")])
    out.attrs.update(source="JRA-3Q monthly means, NCAR GDEX d640002 (JMA)", extracted_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    tmp = dest.with_suffix(".nc.part")
    out.to_netcdf(tmp, encoding={"t": {"zlib": True, "complevel": 4}}); tmp.rename(dest)
    return dest.name, rec


def main():
    a = sys.argv[1:]
    global OUT, one_month
    if "--levels" in a:
        OUT, one_month = OUT_LEV, one_month_levels
    start, end = a[0], a[1]
    workers = int(a[a.index("--workers") + 1]) if "--workers" in a else 3
    OUT.mkdir(parents=True, exist_ok=True)
    man_path = OUT / "MANIFEST.json"
    manifest = json.loads(man_path.read_text()) if man_path.exists() else {}
    months = [f"{y}-{m:02d}" for y in range(int(start[:4]), int(end[:4]) + 1) for m in range(1, 13) if start <= f"{y}-{m:02d}" <= end]
    stem = "jra3q_tlev" if "--levels" in a else "jra3q_mon"
    todo = [ym for ym in months if f"{stem}_{ym.replace('-', '')}.nc" not in manifest
            or not (OUT / f"{stem}_{ym.replace('-', '')}.nc").exists()]
    print(f"{len(months)} months, {len(todo)} to fetch", flush=True)
    failed = []
    with ProcessPoolExecutor(workers) as ex:
        futs = {ex.submit(one_month, ym): ym for ym in todo}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                name, rec = f.result()
            except Exception as e:
                failed.append(futs[f]); print(f"[{i}/{len(futs)}] {futs[f]} FAILED {e!r}", flush=True); continue
            manifest[name] = rec; man_path.write_text(json.dumps(manifest, indent=1, sort_keys=True))
            print(f"[{i}/{len(futs)}] {name} ok", flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} months failed: {failed}")


if __name__ == "__main__":
    main()
