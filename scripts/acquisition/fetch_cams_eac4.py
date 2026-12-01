"""Fetch CAMS EAC4 monthly means (ADS) for the aerosol cross-checks (roadmap G3) and above-cloud absorbing aerosol.

Single levels: total, sulphate, black-carbon, organic-matter, dust and sea-salt AOD at 550 nm; vertically integrated
sulphate-aerosol and SO2 mass. Pressure levels 950/925/900/850/700 hPa (925 = Ceppi et al. 2026 log(s) level): sulphate, hydrophilic black-carbon and hydrophilic
organic-matter mixing ratios. Variable names taken from the ADS form of cams-global-reanalysis-eac4-monthly (2026-10-30).
Domain 60S-60N (all analyses), native 0.75 deg grid, 2003-2025.
Usage: python scripts/acquisition/fetch_cams_eac4.py 2003 2025 [--block 6]
Output: data/raw/cams_eac4/eac4_{sl,pl}_YYYY-YYYY.zip (netcdf_zip as delivered; read-only once written)
Requests are submitted one at a time, as for ERA5; a restart adopts a matching job already queued at ADS.
Needs ADSAPI_KEY in .env (an account that has accepted the ADS terms of use).
"""
import sys, time
import cdsapi
from ecmwf.datastores import Client

from darkening.config import RAW, secret

URL = "https://ads.atmosphere.copernicus.eu/api"
NAME = "cams-global-reanalysis-eac4-monthly"
OUT = RAW / "cams_eac4"
SL = ["total_aerosol_optical_depth_550nm", "sulphate_aerosol_optical_depth_550nm", "black_carbon_aerosol_optical_depth_550nm",
      "organic_matter_aerosol_optical_depth_550nm", "dust_aerosol_optical_depth_550nm", "sea_salt_aerosol_optical_depth_550nm",
      "vertically_integrated_mass_of_sulphate_aerosol", "vertically_integrated_mass_of_sulphur_dioxide"]
PL = ["sulphate_aerosol_mixing_ratio", "hydrophilic_black_carbon_aerosol_mixing_ratio", "hydrophilic_organic_matter_aerosol_mixing_ratio"]
LEVELS = ["700", "850", "900", "925", "950"]


def _adopt(req, dest):
    c = Client(url=URL, key=secret("ADSAPI_KEY"))
    same = lambda r: (r.collection_id == NAME and r.request.get("year") == req["year"]
                      and sorted(r.request.get("variable", [])) == sorted(req["variable"])
                      and sorted(r.request.get("pressure_level", [])) == sorted(req.get("pressure_level", [])))
    for rid in c.get_jobs(limit=50, sortby="created", status=["accepted", "running", "successful"]).request_ids:
        r = c.get_remote(rid)
        if same(r):
            print(f"{dest.name}: adopting ADS job {rid} ({r.status})", flush=True)
            r.download(str(dest) + ".part")
            return True
    return False


def get(kind, years):
    dest = OUT / f"eac4_{kind}_{years[0]}-{years[-1]}.zip"
    if dest.exists():
        return dest, "skip"
    req = {"product_type": ["monthly_mean"], "year": [str(y) for y in years], "month": [f"{m:02d}" for m in range(1, 13)],
           "data_format": "netcdf_zip", "area": [60, -180, -60, 180]}
    req |= {"variable": SL} if kind == "sl" else {"variable": PL, "pressure_level": LEVELS}
    c = cdsapi.Client(url=URL, key=secret("ADSAPI_KEY"), quiet=True)
    for attempt in range(48):
        if attempt == 0 and _adopt(req, dest):
            break
        try:
            c.retrieve(NAME, req, str(dest) + ".part")
            break
        except Exception as err:
            if "queued requests" not in str(err) or attempt == 47:
                raise
            print(f"{dest.name}: queue full at ADS, retry {attempt + 1} in 10 min", flush=True)
            time.sleep(600)
    (OUT / (dest.name + ".part")).rename(dest)
    return dest, "ok"


def main():
    y0, y1 = int(sys.argv[1]), int(sys.argv[2])
    block = int(sys.argv[sys.argv.index("--block") + 1]) if "--block" in sys.argv else 6
    OUT.mkdir(parents=True, exist_ok=True)
    blocks = [list(range(y, min(y + block, y1 + 1))) for y in range(y0, y1 + 1, block)]
    for kind in ("sl", "pl"):
        for yrs in blocks:
            dest, status = get(kind, yrs)
            print(f"{dest.name} {status}", flush=True)


if __name__ == "__main__":
    main()
