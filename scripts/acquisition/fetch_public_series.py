"""Fetch small public time series used in the EEI bound (roadmap G1d) and the energy-budget step (G2).

Sources (public, no token), each into data/raw/<dir>/ with MANIFEST.json (source URL, bytes, sha256), read-only once
written:
  ncei_ohc   NOAA NCEI world ocean heat content, 0-700 and 0-2000 m (3-month, yearly, pentadal)
  hadcrut5   HadCRUT 5.1.0.0 global mean surface temperature anomaly, monthly and annual summary series
  gistemp    NASA GISTEMP v4 global land-ocean index (GLB.Ts+dSST)
  edgar_htap_v32_so2  EDGAR-HTAP v3.2 SO2 grids 2017-2020 by sector (shipping corridors, G4)
  igra2      IGRA v2.2 radiosonde monthly-mean temperature (00/12 UTC) and station list (G6)
  igcc2025   Indicators of Global Climate Change 2025 data (Zenodo 10.5281/zenodo.21494229; ERF and other series)
  oisst_sst  NOAA OISST v2.1 monthly SST, 0.25 deg (NOAA PSL; G93 marine stability without reanalysis).
  oisst_icec NOAA OISST v2.1 monthly sea-ice concentration, 0.25 deg (NOAA PSL; G9 sea-ice test). PSL rewrites the
             file monthly, so the MANIFEST sha256 and fetch date identify the vintage used
  ucar_ro_cdr UCAR CDAAC gridded GNSS radio-occultation climate record (release 2026-08), G6b
  zelinka_ccf           Zelinka et al. CCF analysis code (Zenodo 18896195; unpacked into zelinka_ccf/unzipped/)
  kramer_kernel_decomp  Kramer kernel decomposition of CERES flux anomalies (Zenodo 17825264)
  wmo_cct               WMO common code table C-2 (radiosonde types, TEMP and BUFR figures), github.com/wmo-im/CCT (G98 arm C post hoc)
  rharm_zenodo          RHARM homogenised radiosondes, open review subset (Madonna et al.; Zenodo 5524729, CC-BY-4.0; G98 arm D)
  myhre2025             Myhre et al. 2025 (Science 388:1210) Fig. 3b,c CMIP6 2001-2023 LW/SW EEI trends per member, Zenodo 15087491 (G97)
  zelinka_ecs           Zelinka CMIP5/6 effective climate sensitivity and feedbacks table, JSON (GitHub master; v2.2, G20)
Usage: python scripts/acquisition/fetch_public_series.py [dir ...]
"""
import hashlib, json, shutil, sys, tarfile, time, urllib.request, zipfile

from darkening.config import RAW

NCEI = "https://www.ncei.noaa.gov/data/oceans/woa/DATA_ANALYSIS/3M_HEAT_CONTENT/DATA/basin"
HAD = "https://www.metoffice.gov.uk/hadobs/hadcrut5/data/HadCRUT.5.1.0.0/analysis/diagnostics"
SOURCES = {
    "ncei_ohc": {rel.replace("/", "_"): f"{NCEI}/{rel}" for rel in
                 [f"3month/h22-w0-{d}m{s}.dat" for d in ("700", "2000") for s in ("", "1-3", "4-6", "7-9", "10-12")]
                 + [f"yearly/h22-w0-{d}m.dat" for d in ("700", "2000")] + [f"pentad/pent_h22-w0-{d}m.dat" for d in ("700", "2000")]},
    "hadcrut5": {f"HadCRUT.5.1.0.0.analysis.summary_series.global.{p}.csv":
                 f"{HAD}/HadCRUT.5.1.0.0.analysis.summary_series.global.{p}.csv" for p in ("monthly", "annual")},
    "gistemp": {"GLB.Ts+dSST.csv": "https://data.giss.nasa.gov/gistemp/tabledata_v4/GLB.Ts+dSST.csv"},
    "igcc2025": {"data-IGCC-2025a.zip": "https://zenodo.org/api/records/21494229/files/ClimateIndicator/data-IGCC-2025a.zip/content"},
    # EDGAR-HTAP v3.2 SO2 0.5 deg monthly grids by sector (International Shipping defines the IMO2020/Red Sea corridors, G4)
    "edgar_htap_v32_so2": {f"edgar_HTAPv32_{y}_SO2.zip":
                           f"https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/EDGAR/datasets/htap_v32/gridmaps_05x05/emissions/SO2/edgar_HTAPv32_{y}_SO2.zip"
                           for y in range(2017, 2021)},
    # IGRA v2.2 radiosonde monthly means, temperature at 00/12 UTC, and the station list (G6)
    "igra2": {**{f"temp_{h}z-mly.txt.zip": f"https://www.ncei.noaa.gov/data/integrated-global-radiosonde-archive/access/monthly-por/temp_{h}z-mly.txt.zip"
                 for h in ("00", "12")},
              "igra2-station-list.txt": "https://www.ncei.noaa.gov/data/integrated-global-radiosonde-archive/doc/igra2-station-list.txt"},
    "oisst_sst": {"sst.mon.mean.nc": "https://downloads.psl.noaa.gov/Datasets/noaa.oisst.v2.highres/sst.mon.mean.nc",
                  "lsmask.oisst.nc": "https://downloads.psl.noaa.gov/Datasets/noaa.oisst.v2.highres/lsmask.oisst.nc"},
    "oisst_icec": {"icec.mon.mean.nc": "https://downloads.psl.noaa.gov/Datasets/noaa.oisst.v2.highres/icec.mon.mean.nc",
                   "lsmask.oisst.nc": "https://downloads.psl.noaa.gov/Datasets/noaa.oisst.v2.highres/lsmask.oisst.nc"},
    # UCAR CDAAC gridded GNSS-RO climate record (10 x 5 deg, 200 m, from atmPrf profiles; G6b T700 arbiter)
    "ucar_ro_cdr": {"cdr_2026-08.tar.gz": "https://data.cosmic.ucar.edu/gnss-ro/gridded/cdr/cdr_2026-08.tar.gz"},
    # sources used by earlier stages but not in the Zenodo archive (re-fetched in a fresh clone)
    "zelinka_ccf": {"CCF_analysis-v1.0.zip": "https://zenodo.org/api/records/18896195/files/mzelinka/CCF_analysis-v1.0.zip/content"},
    "wmo_cct": {"C02.csv": "https://raw.githubusercontent.com/wmo-im/CCT/master/C02.csv"},
    "rharm_zenodo": {"climate_zones_2021.zip": "https://zenodo.org/api/records/5524729/files/climate_zones_2021.zip/content"},
    "myhre2025": {"lw_sw_yr23_histssp585.txt": "https://zenodo.org/api/records/15087491/files/lw_sw_yr23_histssp585.txt/content"},
    "zelinka_ecs": {"cmip56_forcing_feedback_ecs.json":
                    "https://raw.githubusercontent.com/mzelinka/cmip56_forcing_feedback_ecs/master/cmip56_forcing_feedback_ecs.json"},
    "kramer_kernel_decomp": {f"TOA_Fluxanom_{k}_Results_KCloudSat_AIRSCLIMCAPS_2003to2023_forShare.nc":
                             f"https://zenodo.org/api/records/17825264/files/TOA_Fluxanom_{k}_Results_KCloudSat_AIRSCLIMCAPS_2003to2023_forShare.nc/content"
                             for k in ("lapserate", "clouds", "albedo", "watervapor", "IRF", "planck", "netrad")},
}

# Archives the scripts read unpacked: directory -> (archive, subdirectory it is unpacked into)
UNPACK = {"ucar_ro_cdr": ("cdr_2026-08.tar.gz", "unpacked"), "zelinka_ccf": ("CCF_analysis-v1.0.zip", "unzipped")}


def _unpack(out, name, sub):
    """Unpack out/name into out/sub (via a temporary directory, so an interrupted run leaves no partial tree); skip if present."""
    dest = out / sub
    if dest.is_dir() and any(dest.iterdir()):
        print(out.name, sub, "skip"); return
    tmp = out / (sub + ".tmp"); shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir()
    if name.endswith(".zip"):
        with zipfile.ZipFile(out / name) as z:
            z.extractall(tmp)
    else:
        with tarfile.open(out / name) as tf:
            tf.extractall(tmp, filter="data")
    tmp.rename(dest); print(out.name, sub, "unpacked")


def _get(url, dest, retries=30):
    """Stream url to dest (via dest.part, resumed with HTTP Range after a dropped connection); return (bytes, sha256)."""
    part = dest.with_name(dest.name + ".part")
    total = None
    for a in range(retries):
        have = part.stat().st_size if part.exists() else 0
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
            with urllib.request.urlopen(req, timeout=120) as r:
                if have and r.status != 206:                 # server ignored the range: start again
                    have = 0; part.unlink(missing_ok=True)
                n = r.headers.get("Content-Length")
                total = have + int(n) if n is not None else None
                with open(part, "ab") as f:
                    while b := r.read(1 << 22):
                        f.write(b)
            size = part.stat().st_size
            if total is not None and size != total:
                raise IOError(f"truncated: {size} of {total} bytes")
            break
        except Exception as e:
            if a == retries - 1:
                raise RuntimeError(f"{url}: {type(e).__name__}: {e}") from None
            time.sleep(min(5 * (a + 1), 60))
    h = hashlib.sha256()
    with open(part, "rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    part.rename(dest)
    return dest.stat().st_size, h.hexdigest()


def main():
    dirs = sys.argv[1:] or list(SOURCES)
    failed = []
    for d in dirs:
        out = RAW / d; out.mkdir(parents=True, exist_ok=True)
        man_path = out / "MANIFEST.json"
        man = json.loads(man_path.read_text()) if man_path.exists() else {}
        for name, url in SOURCES[d].items():
            if name in man and (out / name).exists():
                print(d, name, "skip"); continue
            try:
                nbytes, sha = _get(url, out / name)
            except RuntimeError as e:
                failed.append(name); print(d, name, "FAILED", e); continue
            man[name] = {"source_url": url, "bytes": nbytes, "sha256": sha,
                         "fetched_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            man_path.write_text(json.dumps(man, indent=1, sort_keys=True))
            print(d, name, nbytes)
        if d in UNPACK and (out / UNPACK[d][0]).exists():
            _unpack(out, *UNPACK[d])
    if failed:
        raise SystemExit(f"{len(failed)} files failed: {failed}")


if __name__ == "__main__":
    main()
