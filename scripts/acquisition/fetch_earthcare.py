"""Extract EarthCARE BBR unfiltered solar radiances (BM-RAD L2B, ESA MAAP) on the days of the CERES SSF extracts (G1f).

Collection EarthCAREL2Validated_MAAP, product BM__RAD_2B ("Full" group). Per day: list frames in the MAAP catalogue,
keep daytime frames (descending node), keep the latest processing baseline of each frame (several productions per
frame exist), download the zipped product with an access token exchanged from the MAAP offline token (ESA MAAP
documentation; `MAAP_OFFLINE_TOKEN` / `EarthCare` in .env), keep the fields below for all three views, delete the zip.
Usage: python scripts/acquisition/fetch_earthcare.py 2024-08 2025-12 [--day 15]
Output: data/extract/earthcare_bmrad/bmrad_YYYY-MM-DD.nc + MANIFEST.json (frame ids, product urls, sha256)
"""
import hashlib, io, json, sys, time, urllib.parse, urllib.request, zipfile

import h5py
import numpy as np
import pandas as pd
import xarray as xr

from darkening.config import ROOT, secret

OUT = ROOT / "data" / "extract" / "earthcare_bmrad"
CAT = "https://catalog.maap.eo.esa.int/catalogue/collections/EarthCAREL2Validated_MAAP/items"
IAM = "https://iam.maap.eo.esa.int/realms/esa-maap/protocol/openid-connect/token"
CLIENT = ("offline-token", "p1eL7uonXs6MDxtGbgKdPVRAmnGxHpVE")    # public client of the ESA MAAP offline-token flow (ESA docs)
FIELDS = ["latitude", "longitude", "time", "solar_radiance", "solar_radiance_error", "solar_radiance_quality_status",
          "solar_zenith_angle", "viewing_zenith_angle", "relative_azimuth_angle", "cloud_cover", "cloud_phase",
          "surface_type_unfiltering", "quality_status"]
_TOK = {"t": 0, "v": None}


def token():
    if time.time() - _TOK["t"] > 240:
        d = urllib.parse.urlencode({"client_id": CLIENT[0], "client_secret": CLIENT[1], "grant_type": "refresh_token",
                                    "refresh_token": secret("MAAP_OFFLINE_TOKEN"), "scope": "offline_access openid"}).encode()
        _TOK["v"] = json.loads(urllib.request.urlopen(urllib.request.Request(IAM, data=d), timeout=60).read())["access_token"]
        _TOK["t"] = time.time()
    return _TOK["v"]


def frames(day):
    """Latest-baseline daytime BM__RAD_2B frames starting on `day` (YYYY-MM-DD)."""
    feats, start = [], 1
    while True:
        q = urllib.parse.urlencode({"productType": "BM__RAD_2B", "datetime": f"{day}T00:00:00Z/{day}T23:59:59Z",
                                    "limit": 100, "startRecord": start})
        d = json.loads(urllib.request.urlopen(urllib.request.Request(f"{CAT}?{q}", headers={"Accept": "application/geo+json"}), timeout=120).read())
        feats += d["features"]
        if len(d["features"]) < 100:
            break
        start += 100
    best = {}
    for f in feats:
        p = f["properties"]
        if p.get("sat:orbit_state") != "descending":
            continue
        key = f["id"].split("_")[-1] + p["start_datetime"]                     # orbit+frame and sensing start
        prod = f["id"].split("_")[-2]                                            # production time stamp
        if key not in best or prod > best[key][0]:
            best[key] = (prod, f)
    return [f for _, f in best.values()]


def read_frame(b):
    z = zipfile.ZipFile(io.BytesIO(b))
    name = [n for n in z.namelist() if n.endswith(".h5")][0]
    with h5py.File(io.BytesIO(z.read(name)), "r") as h:
        g = h["ScienceData/Full"]
        out = {}
        for k in FIELDS:
            a = g[k][()]
            if a.dtype.kind == "f":
                a = np.where(np.abs(a) > 1e30, np.nan, a)
            out[k] = a
    return name, out


def day(d):
    dest = OUT / f"bmrad_{d}.nc"
    if dest.exists():
        return "skip"
    fl = frames(d)
    parts, man = [], {}
    for f in fl:
        url = f["assets"]["product"]["href"]
        for attempt in range(5):
            try:
                b = urllib.request.urlopen(urllib.request.Request(url, headers={"Authorization": "Bearer " + token()}), timeout=300).read()
                break
            except Exception as e:
                if attempt == 4:
                    raise
                time.sleep(20 * (attempt + 1))
        name, x = read_frame(b)
        n = x["latitude"].shape[0]
        parts.append(xr.Dataset({k: (("row", "view"), v) for k, v in x.items()}, coords={"view": ["fore", "nadir", "aft"]})
                     .assign(frame=("row", np.full(n, f["id"]))))
        man[f["id"]] = {"url": url, "sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b), "h5": name}
    if not parts:
        return "no frames"
    ds = xr.concat(parts, "row")
    ds.attrs.update({"source": "ESA MAAP EarthCAREL2Validated_MAAP BM__RAD_2B (ScienceData/Full)", "time_units": "seconds since 2000-01-01 00:00:00 UTC"})
    ds.to_netcdf(str(dest) + ".part")
    (OUT / (dest.name + ".part")).rename(dest)
    mp = OUT / "MANIFEST.json"
    m = json.loads(mp.read_text()) if mp.exists() else {}
    m[dest.name] = man
    mp.write_text(json.dumps(m, indent=1, sort_keys=True))
    return f"ok ({len(parts)} frames, {ds.sizes['row']} rows)"


def main():
    dd = int(sys.argv[sys.argv.index("--day") + 1]) if "--day" in sys.argv else 15
    OUT.mkdir(parents=True, exist_ok=True)
    for p in pd.period_range(sys.argv[1], sys.argv[2], freq="M"):
        d = f"{p.year:04d}-{p.month:02d}-{dd:02d}"
        print(d, day(d), flush=True)


if __name__ == "__main__":
    main()
