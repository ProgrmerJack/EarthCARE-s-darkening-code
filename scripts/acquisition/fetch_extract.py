"""Fetch monthly granules from Earthdata and keep compact extracts only.

Full granules (MODIS MxD08_M3 ~360 MB, CERES FBCT ~66 MB, MERRA-2 M2TMNXAER ~80 MB) do not fit the workstation disk for the
whole record, so each granule is streamed to a temp file, checksummed, reduced to the fields the
analyses need, and deleted. MANIFEST.json records source URL, bytes and sha256 per extract, so every
extract can be re-derived. When CMR lists several granules for one month (e.g. FBCT Ed4A configuration
codes 4xx400 = 2020 production and 4xx401 = 2022 reprocessing), the highest configuration code is used.

Usage: python scripts/acquisition/fetch_extract.py DATASET START END [--workers 6]
  DATASET in: MYD08_M3, MYD08_M3X, MYD08_M3I, MOD08_M3, FBCT_TA_4A, FBCT_TA_4A_C400 (2020 production only), FBCT_N20_1B, FBCT_N20_1C, M2TMNXAER, M2TMNXSLV, M2IMNPASM, FBCT42_TA_4A, FBCT42_N20_1B, SSF_AQUA, SSF_TERRA, SSF_N20, SSF_AQUA_CLR, SSF_TERRA_CLR, CLDPROP_AQUA, CLDPROP_SNPP, CLDPROP_N20, AIRS3STM, CLIMCAPS_AQUA, MISR_COD, MISR_MAL, MISR_MAL_SPEC, SSF1DEG_TERRA, SSF1DEG_AQUA, SSF1DEG_HOUR_TERRA, SSF1DEG_HOUR_AQUA, SSF1DEG_HOUR_AQUA_SH (G50-P, 40-60 S, --days 15), SSF1DEG_HOUR_AQUA_LW (G101b, --days 1,8,15,22), SSF1DEG_HOUR_AQUA_LWWN (G101c), SSF1DEG_HOUR_TERRA_LWWN (G101d), SYN1DEG_MHOUR (+ --days), SYN1DEG_MHOUR_LW (G101)
Output: data/extract/<dataset>/<dataset>_YYYYMM.nc + MANIFEST.json (SSF1DEG_HOUR_*: daily granules, <dataset>/YYYY/<dataset>_YYYYMMDD.nc;
  `--first YYYY-MM,...` puts those months at the head of the queue; a rerun skips days already in MANIFEST.json)
"""
import argparse, calendar, hashlib, json, time, urllib.error, urllib.request
import xarray as xr
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

from darkening.config import ROOT, secret
from darkening.fetch import cmr_granules, data_url

# Workers are processes: HDF4 (pyhdf) and HDF5 (netCDF4) are not thread-safe; threads segfaulted.
DATASETS = {
    "MYD08_M3": ("MYD08_M3", "6.1", "LAADS", "modis"),
    "MOD08_M3": ("MOD08_M3", "6.1", "LAADS", "modis"),
    "MYD08_M3X": ("MYD08_M3", "6.1", "LAADS", "modisx"),   # + cloud-inhomogeneity variables
    "MYD08_M3I": ("MYD08_M3", "6.1", "LAADS", "modisi"),   # ice / phase variables (G79-Ice, 2026-11-24)
    "FBCT_TA_4A": ("CER_FluxByCldTyp-Month_Terra-Aqua-MODIS", "Edition4A", None, "fbct"),
    "FBCT_TA_4A_C400": ("CER_FluxByCldTyp-Month_Terra-Aqua-MODIS", "Edition4A", None, "fbct"),   # G5: 2020 production (4xx400) only
    "FBCT_N20_1B": ("CER_FluxByCldTyp-Month_NOAA20-VIIRS", "Edition1B", None, "fbct"),
    "FBCT_N20_1C": ("CER_FluxByCldTyp-Month_NOAA20-VIIRS", "Edition1C", None, "fbct"),
    "M2TMNXAER": ("M2TMNXAER", "5.12.4", None, "merra2"),
    "FBCT42_TA_4A": ("CER_FluxByCldTyp-Month_Terra-Aqua-MODIS", "Edition4A", None, "fbct42"),
    "FBCT42_N20_1B": ("CER_FluxByCldTyp-Month_NOAA20-VIIRS", "Edition1B", None, "fbct42"),
    "M2TMNXSLV": ("M2TMNXSLV", "5.12.4", None, "merra2slv"),
    "M2IMNPASM": ("M2IMNPASM", "5.12.4", None, "merra2asm"),
    "SSF_AQUA": ("CER_SSF_Aqua-FM3-MODIS", "Edition4A", None, "ssf"),       # hourly granules; use --days
    "SSF_TERRA": ("CER_SSF_Terra-FM1-MODIS", "Edition4A", None, "ssf"),
    "SSF_N20": ("CER_SSF_NOAA20-FM6-VIIRS", "Edition1C", None, "ssf_viirs"),
    "CLDPROP_AQUA": ("CLDPROP_M3_MODIS_Aqua", "1.1", "LAADS", "cldprop"),    # P1-G continuity product
    "CLDPROP_SNPP": ("CLDPROP_M3_VIIRS_SNPP", "1.1", "LAADS", "cldprop"),
    "CLDPROP_N20": ("CLDPROP_M3_VIIRS_NOAA20", "1.1", "LAADS", "cldprop"),
    "CLDPROP_SNPP_I": ("CLDPROP_M3_VIIRS_SNPP", "1.1", "LAADS", "cldpropi"),     # ice fields (G79 cross-check, 2026-11-24)
    "CLDPROP_AQUA_I": ("CLDPROP_M3_MODIS_Aqua", "1.1", "LAADS", "cldpropi"),
    "SSF_AQUA_CLR": ("CER_SSF_Aqua-FM3-MODIS", "Edition4A", None, "ssf_clr"),     # P1-F clear-ocean footprints
    "SSF_TERRA_CLR": ("CER_SSF_Terra-FM1-MODIS", "Edition4A", None, "ssf_clr"),
    "AIRS3STM": ("AIRS3STM", "7.0", None, "airs"),                          # G5: T700 for the EIS ensemble
    "CLIMCAPS_AQUA": ("SNDRAQIL3CMCCP", "2", None, "climcaps"),
    "MISR_COD": ("MIL3MCOD", "001", None, "misrcod"),                      # G11: MISR stereo CTH x OD histograms, 30-70 S
    "MISR_MAL": ("MIL3MAL", "006", None, "misrmal"),                       # G16: MISR broadband expansive albedo, 1 deg
    "MISR_MAL_SPEC": ("MIL3MAL", "006", None, "misrmal_spec"),             # G29: the five MISR bands (blue, green, red, NIR, broadband)
    "SSF1DEG_TERRA": ("CER_SSF1deg-Month_Terra-MODIS", "Edition4A", None, "ssf1deg"),   # G27 part C: Terra-only monthly 1-degree fluxes (HDF4, ~40 MB)
    "SSF1DEG_AQUA": ("CER_SSF1deg-Month_Aqua-MODIS", "Edition4A", None, "ssf1deg"),
    "SSF1DEG_HOUR_TERRA": ("CER_SSF1deg-Hour_Terra-MODIS", "Edition4A", None, "ssf1deg_hour"),   # G50: observed hourly 1-degree fluxes, daily granules (HDF4, ~51 MB)
    "SSF1DEG_HOUR_AQUA": ("CER_SSF1deg-Hour_Aqua-MODIS", "Edition4A", None, "ssf1deg_hour"),
    "SSF1DEG_HOUR_TERRA_LWWN": ("CER_SSF1deg-Hour_Terra-MODIS", "Edition4A", None, "ssf1deg_hour_lwwn"),   # G101d: Terra LW + WN day/night
    "SSF1DEG_HOUR_AQUA_LWWN": ("CER_SSF1deg-Hour_Aqua-MODIS", "Edition4A", None, "ssf1deg_hour_lwwn"),   # G101c: LW + WN day/night
    "SSF1DEG_HOUR_AQUA_LW": ("CER_SSF1deg-Hour_Aqua-MODIS", "Edition4A", None, "ssf1deg_hour_lw"),   # G101b: day/night LW, 60 S-60 N, --days 1,8,15,22
    "SSF1DEG_HOUR_AQUA_SH": ("CER_SSF1deg-Hour_Aqua-MODIS", "Edition4A", None, "ssf1deg_hour_sh"),   # G50-P: 40-60 S, use --days 15
    "SYN1DEG_MHOUR": ("CER_SYN1deg-MHour_Terra-Aqua-NOAA20", "Edition4B", None, "syn1deg"),
    "SYN1DEG_MHOUR_LW": ("CER_SYN1deg-MHour_Terra-Aqua-NOAA20", "Edition4B", None, "syn1deg_lw"),   # G101: observed LW by GMT hour, 60 S-60 N   # G48: hourly monthly means, 30 S-30 N (HDF4, ~1 GB)
}
HOURLY = {"ssf", "ssf_viirs", "ssf_clr"}
DAILY = {"ssf1deg_hour", "ssf1deg_hour_sh", "ssf1deg_hour_lw", "ssf1deg_hour_lwwn"}


def _extractor(kind):
    if kind == "modis":
        from darkening.modis import extract
    elif kind == "modisx":
        from functools import partial
        from darkening.modis import extract as _e, VARS_X
        extract = partial(_e, variables=VARS_X)
    elif kind == "modisi":
        from functools import partial
        from darkening.modis import extract as _e, VARS_I
        extract = partial(_e, variables=VARS_I)
    elif kind == "merra2":
        from darkening.merra2 import extract
    elif kind == "merra2slv":
        from darkening.merra2 import extract_slv as extract
    elif kind == "merra2asm":
        from darkening.merra2 import extract_asm as extract
    elif kind == "fbct42":
        from darkening.ceres_fbct import extract_full as extract
    elif kind == "ssf":
        from darkening.ssf import select
        def extract(path, time):
            return select(path)
    elif kind == "cldprop":
        from darkening.cldprop import extract
    elif kind == "cldpropi":
        from darkening.cldprop import extract_ice as extract
    elif kind == "ssf_clr":
        from darkening.ssf import select_clear
        def extract(path, time):
            return select_clear(path)
    elif kind == "airs":
        from darkening.sounder import extract_airs as extract
    elif kind == "climcaps":
        from darkening.sounder import extract_climcaps as extract
    elif kind == "misrmal":
        from darkening.misr import extract_mal as extract
    elif kind == "misrmal_spec":
        from darkening.misr import extract_mal_spec as extract
    elif kind == "ssf1deg":
        from darkening.ssf1deg import extract
    elif kind == "ssf1deg_hour":
        from darkening.ssf1deg_hour import extract
    elif kind == "ssf1deg_hour_lwwn":
        from darkening.ssf1deg_hour import extract_lw_wn as extract
    elif kind == "ssf1deg_hour_lw":
        from darkening.ssf1deg_hour import extract_lw as extract
    elif kind == "ssf1deg_hour_sh":
        from darkening.ssf1deg_hour import extract_sh as extract
    elif kind == "syn1deg":
        from darkening.syn1deg import extract
    elif kind == "syn1deg_lw":
        from darkening.syn1deg import extract_lw as extract
    elif kind == "misrcod":
        from darkening.misr import extract_cod as extract
    elif kind == "ssf_viirs":
        from darkening.ssf import select_viirs
        def extract(path, time):
            return select_viirs(path)
    else:
        from darkening.ceres_fbct import extract
    return extract


def _current_laads_url(url: str, token: str) -> str:
    """LAADS reprocesses files under new production timestamps while CMR can keep the old URL (404). For LAADS URLs
    whose HEAD fails with 404, list the day's directory (<dir>.json) and return the file with the same
    PRODUCT.AYYYYDDD.CCC prefix; otherwise return url unchanged."""
    if "ladsweb.modaps.eosdis.nasa.gov" not in url:
        return url
    hdr = {"Authorization": f"Bearer {token}"}
    try:
        urllib.request.urlopen(urllib.request.Request(url, headers=hdr, method="HEAD"), timeout=60).close()
        return url
    except urllib.error.HTTPError as e:
        if e.code != 404:
            return url
    d, name = url.rsplit("/", 1)
    prefix = ".".join(name.split(".")[:3])                       # e.g. CLDPROP_M3_VIIRS_NOAA20.A2024061.011
    with urllib.request.urlopen(urllib.request.Request(d + ".json", headers=hdr), timeout=120) as r:
        files = [c for c in json.load(r)["content"] if c["name"].startswith(prefix)]
    if not files:
        return url
    return sorted(files, key=lambda c: c["name"])[-1]["downloadsLink"]   # latest production timestamp


def one(entry, out_dir: Path, kind: str, token: str, done: set):
    stamp = entry["time_start"][:13].replace("-", "").replace("T", "") if kind in HOURLY else entry["time_start"][:7].replace("-", "")
    if kind in DAILY:
        stamp = entry["time_start"][:10].replace("-", "")
        (out_dir / stamp[:4]).mkdir(exist_ok=True)
    dest = out_dir / (stamp[:4] if kind in DAILY else "") / f"{out_dir.name}_{stamp}.nc"
    if dest.name in done and dest.exists():
        return dest.name, "skip", None
    url = _current_laads_url(data_url(entry), token)
    tmp = out_dir / (Path(url).name + ".part")
    if kind in DAILY:
        tmp = out_dir / f".{stamp}.part"
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
            with urllib.request.urlopen(req, timeout=180) as r, tmp.open("wb") as f:   # per-read timeout: LAADS sometimes stalls connections
                h = hashlib.sha256(); n = 0
                while chunk := r.read(1 << 22):
                    f.write(chunk); h.update(chunk); n += len(chunk)
                cl = r.headers.get("Content-Length")
                if kind in DAILY and cl is not None and int(cl) != n:
                    raise IOError(f"truncated download: {n} of {cl} bytes")
            break
        except Exception as err:
            if attempt == 3:       # re-raise as a plain error: HTTPError holds a socket and cannot be pickled to the parent
                raise RuntimeError(f"download failed after 4 attempts: {type(err).__name__}: {err}") from None
            time.sleep(2 ** (attempt + 1))
    try:
        ds = _extractor(kind)(tmp, entry["time_start"][:10] if kind in DAILY else f"{entry['time_start'][:7]}-15")
        if ds is None:                                    # no selected footprints in this granule
            ds = xr.Dataset(attrs={"empty": 1})
        ds.attrs.update(source_granule=Path(url).name, source_url=url, source_sha256=h.hexdigest(), source_bytes=n)
        ds.to_netcdf(dest, encoding={v: {"zlib": True, "complevel": 4} for v in ds.data_vars})
    finally:
        tmp.unlink(missing_ok=True)       # never leave full granules behind (a failed run once filled the disk)
    rec = {"source_url": url, "source_bytes": n, "source_sha256": h.hexdigest(),
           "extracted_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    return dest.name, "ok", rec


def list_granules(short, version, provider, start, end, days, out_dir):
    """CMR entries for START..END (YYYY-MM), optionally only the given days of month.
    With --days, CMR is queried per day (8 queries in flight) instead of listing every hourly granule of the period
    and filtering (for SSF that was ~2 GB of JSON per run). The listing is cached in out_dir/CMR_LISTING.json for the
    same arguments, so a restarted run starts extracting at once."""
    cache = out_dir / "CMR_LISTING.json"
    key = {"short": short, "version": version, "provider": provider, "start": start, "end": end, "days": days}
    if cache.exists():
        c = json.loads(cache.read_text())
        if c["key"] == key:
            print(f"granule listing from cache ({len(c['entries'])} entries, listed {c['listed_utc']})", flush=True)
            return c["entries"]
    if days:
        months = [f"{y}-{m:02d}" for y in range(int(start[:4]), int(end[:4]) + 1) for m in range(1, 13)
                  if start <= f"{y}-{m:02d}" <= end]
        windows = [f"{ym}-{int(d):02d}T00:00:00Z,{ym}-{int(d):02d}T23:59:59Z" for ym in months for d in days.split(",")
                   if int(d) <= calendar.monthrange(int(ym[:4]), int(ym[5:]))[1]]
        with ThreadPoolExecutor(8) as ex:
            lists = ex.map(lambda w: cmr_granules(short, version, w, provider=provider), windows)
        keep = {int(d) for d in days.split(",")}
        entries = [e for l in lists for e in l if int(e["time_start"][8:10]) in keep]
    else:
        y1, m1 = map(int, end.split("-"))
        temporal = f"{start}-01T00:00:00Z,{end}-{calendar.monthrange(y1, m1)[1]:02d}T23:59:59Z"
        entries = cmr_granules(short, version, temporal, provider=provider)
    entries = [e for e in entries if start <= e["time_start"][:7] <= end]
    cache.write_text(json.dumps({"key": key, "listed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "entries": entries}))
    return entries


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=sorted(DATASETS))
    ap.add_argument("start"); ap.add_argument("end"); ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--first", default="", help="comma-separated YYYY-MM months queued first")
    ap.add_argument("--days", default="", help="comma-separated days of month to keep (hourly products), e.g. 15")
    a = ap.parse_args()
    short, version, provider, kind = DATASETS[a.dataset]
    out_dir = ROOT / "data" / "extract" / a.dataset.lower()
    out_dir.mkdir(parents=True, exist_ok=True)
    man_path = out_dir / "MANIFEST.json"
    manifest = json.loads(man_path.read_text()) if man_path.exists() else {}
    entries = list_granules(short, version, provider, a.start, a.end, a.days, out_dir)
    if a.dataset == "FBCT_TA_4A_C400":                            # keep the 2020 production, not the 2022 reprocessing
        import re
        entries = [e for e in entries if re.search(r"_\d{3}400\.", e["title"])]
    key_len = 13 if kind in HOURLY else 10 if kind in DAILY else 7   # one granule per hour (hourly), day (daily) or month
    by_month = {}
    for e in sorted(entries, key=lambda e: e["title"]):          # config code sorts before the time suffix
        by_month[e["time_start"][:key_len]] = e                    # keep the highest configuration code
    print(f"{len(entries)} granules -> {len(by_month)} unique time slots", flush=True)
    token = secret("EARTHDATA_TOKEN")
    failed = []
    with ProcessPoolExecutor(a.workers) as ex:
        first = tuple(a.first.split(",")) if a.first else ()
        queue = sorted(by_month.values(), key=lambda e: (not e["time_start"].startswith(first) if first else False, e["time_start"]))
        futs = {ex.submit(one, e, out_dir, kind, token, set(manifest)): e["title"] for e in queue}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                name, status, rec = f.result()
            except Exception as err:
                failed.append(futs[f]); print(f"[{i}/{len(futs)}] {futs[f]} FAILED {err!r}", flush=True); continue
            if rec:
                manifest[name] = rec
                man_path.write_text(json.dumps(manifest, indent=1, sort_keys=True))
            print(f"[{i}/{len(futs)}] {name} {status}", flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} granules failed: {failed}")


if __name__ == "__main__":
    main()
