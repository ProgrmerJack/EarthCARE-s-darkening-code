"""G51 (docs/analysis_plan.md, "# G51"): CERES SSF Ed4A footprints (Aqua FM3, Terra FM1) near ScaRaB-3 Level-2 footprints.

For each day with a ScaRaB footprint file (data/extract/scarab_l2fp, scripts/acquisition/fetch_scarab_l2fp.py) and each satellite:
 1. candidate hours: CERES (date, UTC hour) granules that hold at least one observed 1-degree cell (3 x 3 cells around a ScaRaB
    footprint, SSF1deg-Hour extract data/extract/ssf1deg_hour_<sat>) whose centre-footprint GMT is within about 18 min of that
    footprint's time (hour p, p-1, p+1 of the footprint's time are all tried);
 2. each candidate granule (hourly SSF Ed4A, ~64 MB, highest configuration code of that hour) is streamed from the ASDC archive
    (Earthdata token), reduced and deleted;
 3. a CERES footprint is kept when it lies within 15 km and 15 min of some ScaRaB footprint of that day, where the ScaRaB position is
    EITHER its TOA coordinate OR its surface coordinate (the SSF product has only the surface coordinate; the choice between the two
    is made later in scripts/radiometry/g51_radiance_pairs.py, this keeps both candidates). Only SZA < 72, VZA < 62, 30.5 S-30.5 N and finite
    unfiltered SW radiance are considered.
Output: data/extract/g51_ceres_fp/<sat>/YYYYMMDD.nc (dimension fp; fields: time (POSIX s), lat, lon (surface), sza, vza, raa, vaa,
sw_rad (unfiltered), sw_filt, sw_flux, insol, rad_flags, adm, scan_sample, surface type index/percent (8 slots), water_pct,
land_pct, igbp_main, imager coverage, granule hour, config code), MANIFEST per day (url, bytes, sha256 of every granule read).
Usage: python scripts/acquisition/fetch_g51_ceres_fp.py [--sats aqua,terra] [--dates YYYYMMDD,...] [--workers 4]  (default: every ScaRaB day file).
Heavy: process pool, HDF4 is not thread-safe. Reruns skip days whose output exists.
"""
import hashlib, json, re, sys, time, urllib.request
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
from darkening.config import ROOT, secret
from darkening.fetch import cmr_granules, data_url

SCA = ROOT / "data/extract/scarab_l2fp"
OUT = ROOT / "data/extract/g51_ceres_fp"
TMPD = OUT / "_tmp"
H1D = {s: ROOT / f"data/extract/ssf1deg_hour_{s}" for s in ("aqua", "terra")}
SHORT = {"aqua": "CER_SSF_Aqua-FM3-MODIS", "terra": "CER_SSF_Terra-FM1-MODIS"}
R_EARTH = 6371.0
MAX_KM, MAX_DT = 15.0, 15 * 60.0
CAND_DT_H = 15.5 / 60.0                       # 15 min pairing window + 0.5 min for in-cell footprint spread
J2000_UNIX = 2440587.5
VARS = {"time": "Time of observation", "colat": "Colatitude of CERES FOV at surface", "lon": "Longitude of CERES FOV at surface",
        "sza": "CERES solar zenith at surface", "vza": "CERES viewing zenith at surface", "raa": "CERES relative azimuth at surface",
        "vaa": "CERES viewing azimuth at surface wrt North", "sw_rad": "CERES SW radiance - upwards",
        "sw_filt": "CERES SW filtered radiance - upwards", "sw_flux": "CERES SW TOA flux - upwards",
        "insol": "TOA Incoming Solar Radiation"}


def _r(f, name):
    s = f.select(name); v = s[:].astype(np.float64); a = s.attributes()
    fv = a.get("_FillValue")
    if fv is not None:
        v[v == fv] = np.nan
    v[np.abs(v) > 3.0e38] = np.nan
    return v


def unit(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1)


def candidates(sat, date, sc):
    """(date string, hour) pairs of CERES granules worth reading for this ScaRaB day (see module docstring, item 1)."""
    d0 = np.datetime64(f"{date[:4]}-{date[4:6]}-{date[6:]}")
    t = sc["t_pix"].values
    hrs = (t - d0.astype("datetime64[s]").astype(np.int64)) / 3600.0
    out = set()
    # unique (hour, cell) combinations of the ScaRaB footprints, both coordinate sets
    for lat, lon in ((sc["lat_toa"].values, sc["lon_toa"].values), (sc["lat_sfc"].values, sc["lon_sfc"].values)):
        fin = np.isfinite(lat) & np.isfinite(lon) & np.isfinite(hrs)
        iy = np.floor(lat[fin] + 30).astype(int); ix = np.floor(lon[fin]).astype(int) % 360
        key = np.unique(np.stack([np.floor(hrs[fin]).astype(int), iy, ix, np.round(hrs[fin] * 12).astype(int)], 1), axis=0)   # 5-min bins
        for dd in (0, 1):
            dday = d0 + np.timedelta64(dd, "D")
            f = H1D[sat] / f"{str(dday)[:4]}" / f"ssf1deg_hour_{sat}_{str(dday).replace('-', '')}.nc"
            if not f.exists():
                continue
            with xr.open_dataset(f) as c:
                A = c["all_toa_sw"].values[0]; G = c["gmt_cent_footprint"].values[0]
            for p in range(24):
                th = p + 24 * dd                                      # hours since d0 of CERES position p of file dd
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        y = np.clip(key[:, 1] + dy, 0, 59); x = (key[:, 2] + dx) % 360
                        v = np.isfinite(A[p, y, x])
                        if not v.any():
                            continue
                        g = G[p, y, x] + 24 * dd
                        hit = v & (np.abs(g - key[:, 3] / 12.0) <= CAND_DT_H + 2.5 / 60.0)   # 5-min bins add 2.5 min slack
                        if hit.any():
                            out.add((str(dday).replace("-", ""), p))
    return sorted(out)


def reduce_granule(path, sc_t, sc_xyz):
    """Keep CERES footprints within 15 km and 15 min of some ScaRaB footprint (any of the stacked position sets)."""
    from pyhdf.SD import SD, SDC
    from scipy.spatial import cKDTree
    f = SD(str(path), SDC.READ)
    d = {k: _r(f, v) for k, v in VARS.items()}
    sidx = f.select("Surface type index")[:].astype(np.int16)
    spct = f.select("Surface type percent coverage")[:].astype(np.int16)
    flags = f.select("Radiance and Mode flags")[:].astype(np.int64)
    adm = f.select("CERES SW ADM type for inversion process")[:].astype(np.int32)
    scan = f.select("Scan sample number")[:].astype(np.int16)
    imgcov = f.select("Imager percent coverage")[:].astype(np.int16)
    f.end()
    d["time"] = (d["time"] - J2000_UNIX) * 86400.0
    lat = 90.0 - d["colat"]
    ok = (np.abs(lat) <= 30.5) & (d["sza"] < 72) & (d["vza"] < 62) & np.isfinite(d["sw_rad"]) & np.isfinite(d["time"])
    idx = np.nonzero(ok)[0]
    if idx.size == 0:
        return None
    xyz = unit(lat[idx], d["lon"][idx])
    r = MAX_KM / R_EARTH
    chord = 2 * np.sin(r / 2)
    tree = cKDTree(sc_xyz)
    nb = tree.query_ball_point(xyz, chord)
    keep = np.zeros(idx.size, bool)
    for i, lst in enumerate(nb):
        if lst and np.any(np.abs(sc_t[lst] - d["time"][idx[i]]) <= MAX_DT):
            keep[i] = True
    sel = idx[keep]
    if sel.size == 0:
        return None
    s_idx, s_pct = sidx[sel], np.where(spct[sel] >= 0, spct[sel], 0)
    water = (np.where(s_idx == 17, s_pct, 0)).sum(1)
    land = (np.where((s_idx >= 1) & (s_idx != 17), s_pct, 0)).sum(1)
    main = np.take_along_axis(s_idx, np.argmax(s_pct, axis=1)[:, None], 1)[:, 0]
    rec = {k: ("fp", v[sel].astype(np.float64 if k == "time" else np.float32)) for k, v in d.items() if k != "colat"}
    rec["lat"] = ("fp", lat[sel].astype(np.float32))
    rec["rad_flags"] = ("fp", flags[sel]); rec["adm"] = ("fp", adm[sel]); rec["scan_sample"] = ("fp", scan[sel])
    rec["imager_cov"] = ("fp", imgcov[sel])
    rec["surf_idx"] = (("fp", "slot"), s_idx); rec["surf_pct"] = (("fp", "slot"), spct[sel])
    rec["water_pct"] = ("fp", water.astype(np.int16)); rec["land_pct"] = ("fp", land.astype(np.int16))
    rec["igbp_main"] = ("fp", main.astype(np.int16))
    return xr.Dataset(rec)


def download(url, dest, token):
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
            with urllib.request.urlopen(req, timeout=180) as r, open(dest, "wb") as fo:
                h = hashlib.sha256(); n = 0
                while chunk := r.read(1 << 22):
                    fo.write(chunk); h.update(chunk); n += len(chunk)
                cl = r.headers.get("Content-Length")
                if cl is not None and int(cl) != n:
                    raise IOError(f"truncated download: {n} of {cl} bytes")
            return n, h.hexdigest()
        except Exception as err:
            if attempt == 3:
                raise RuntimeError(f"download failed: {type(err).__name__}: {err}") from None
            time.sleep(2 ** (attempt + 1))


def do_day(sat, date):
    dest = OUT / sat / f"{date}.nc"
    if dest.exists():
        return sat, date, "skip", 0, 0
    sf = SCA / date[:4] / f"scarab_l2fp_{date}.nc"
    if not sf.exists():
        return sat, date, "no ScaRaB file", 0, 0
    with xr.open_dataset(sf) as sc:
        sc = sc.load()
    cand = candidates(sat, date, sc)
    sc_t = np.concatenate([sc["t_pix"].values] * 2)
    sc_xyz = np.concatenate([unit(sc["lat_toa"].values, sc["lon_toa"].values), unit(sc["lat_sfc"].values, sc["lon_sfc"].values)])
    fin = np.isfinite(sc_xyz).all(1) & np.isfinite(sc_t)
    sc_t, sc_xyz = sc_t[fin], sc_xyz[fin]
    d0 = np.datetime64(f"{date[:4]}-{date[4:6]}-{date[6:]}")
    ents = {}
    for dd in sorted({c[0] for c in cand}):
        tmp = f"{dd[:4]}-{dd[4:6]}-{dd[6:]}"
        for e in cmr_granules(SHORT[sat], "Edition4A", f"{tmp}T00:00:00Z,{tmp}T23:59:59Z"):
            k = (dd, int(e["time_start"][11:13]))
            if k not in ents or e["title"] > ents[k]["title"]:        # highest configuration code of the hour
                ents[k] = e
    token = secret("EARTHDATA_TOKEN")
    parts, man, nbytes = [], [], 0
    (OUT / sat).mkdir(parents=True, exist_ok=True); TMPD.mkdir(parents=True, exist_ok=True)
    for dd, hh in cand:
        e = ents.get((dd, hh))
        if e is None:
            man.append({"date": dd, "hour": hh, "missing_in_cmr": True}); continue
        url = data_url(e)
        tmp = TMPD / f"{sat}_{dd}{hh:02d}.part"
        try:
            n, sha = download(url, tmp, token)
            ds = reduce_granule(tmp, sc_t, sc_xyz)
        finally:
            tmp.unlink(missing_ok=True)
        nbytes += n
        man.append({"date": dd, "hour": hh, "url": url, "bytes": n, "sha256": sha, "n_kept": 0 if ds is None else int(ds.sizes["fp"]),
                    "config": re.search(r"_(\d{6})\.", url).group(1)})
        if ds is not None:
            ds["granule_hour"] = ("fp", np.full(ds.sizes["fp"], hh + 24 * (int(dd[6:]) != int(date[6:])), np.int16))
            ds["config"] = ("fp", np.full(ds.sizes["fp"], int(man[-1]["config"]), np.int32))
            parts.append(ds)
    out = xr.concat(parts, "fp") if parts else xr.Dataset(attrs={"empty": 1})
    out.attrs.update(satellite=sat, scarab_day=date, n_candidate_hours=len(cand), max_km=MAX_KM, max_dt_s=MAX_DT)
    part = dest.with_suffix(".part")
    out.to_netcdf(part, encoding={v: {"zlib": True, "complevel": 4} for v in out.data_vars})
    part.rename(dest)
    (OUT / sat / f"manifest_{date}.json").write_text(json.dumps(man))
    return sat, date, "done", len(cand), nbytes


def main():
    a = sys.argv[1:]
    sats = a[a.index("--sats") + 1].split(",") if "--sats" in a else ["aqua", "terra"]
    workers = int(a[a.index("--workers") + 1]) if "--workers" in a else 4
    if "--dates" in a:
        dates = a[a.index("--dates") + 1].split(",")
    else:
        dates = sorted(p.stem[-8:] for p in SCA.glob("*/scarab_l2fp_*.nc"))
    jobs = [(s, d) for d in dates for s in sats]
    t0, nd, nb, ng = time.time(), 0, 0, 0
    with ProcessPoolExecutor(workers) as ex:
        futs = {ex.submit(do_day, s, d): (s, d) for s, d in jobs}
        for f in as_completed(futs):
            try:
                s, d, st, nc, by = f.result()
            except Exception as err:
                print("FAILED", futs[f], repr(err), flush=True); continue
            if st != "skip":
                nd += 1; nb += by; ng += nc
                print(f"{s} {d} {st} {nc} granules {by / 1e6:.0f} MB  [{nd}/{len(jobs)} jobs {ng} granules {nb / 1e9:.2f} GB {(time.time() - t0) / 60:.1f} min]", flush=True)
    for s in sats:
        mans = sorted((OUT / s).glob("manifest_*.json"))
        (OUT / s / "MANIFEST.json").write_text(json.dumps({m.stem[9:]: json.loads(m.read_text()) for m in mans}))
    print("finished", flush=True)


if __name__ == "__main__":
    main()
