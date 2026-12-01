"""GRUAN reference-network temperature profiles (C3S GDP v2: RS92, RS-11G) from the CDS, month by month, reduced to the 1-5 km
segment of each sounding (for interpolation to the 700 hPa height in G89); the 140 MB monthly CSV is deleted after reduction.
CDS licence 'gruan-data-policy' accepted on the owner's account (2026-11-25). Credit: GRUAN (GCOS Reference Upper-Air Network), C3S.
Usage: .venv/bin/python scripts/acquisition/fetch_gruan.py [START_YYYYMM END_YYYYMM] [--workers 2]
Output: data/extract/gruan_t/gruan_YYYYMM.parquet (report_id, station, time, lat, lon, z_m, T_K, u_tot_K); resumable.
"""
import sys, time, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from darkening.config import secret  # noqa: E402

OUTD = ROOT / "data" / "extract" / "gruan_t"; TMP = ROOT / "data" / "raw" / "gruan"
ZLO, ZHI = 1000.0, 5000.0


def one(ym):
    dest = OUTD / f"gruan_{ym}.parquet"
    if dest.exists() or (OUTD / f"gruan_{ym}.nodata").exists():
        return ym, "exists"
    import cdsapi
    c = cdsapi.Client(url="https://cds.climate.copernicus.eu/api", key=secret("CDSAPI_KEY"), quiet=True, progress=False)
    zp = TMP / f"gruan_{ym}.zip"
    for a in range(4):
        try:
            c.retrieve("insitu-observations-gruan-reference-network",
                       {"version": "1_0_0", "variable": ["air_temperature"], "year": ym[:4], "month": ym[4:],
                        "day": [f"{d:02d}" for d in range(1, pd.Period(f"{ym[:4]}-{ym[4:]}", "M").days_in_month + 1)],
                        "data_format": "csv"}, str(zp))
            with zipfile.ZipFile(zp) as z:
                n = z.namelist()[0]
                d = pd.read_csv(z.open(n), comment="#", usecols=["report_id", "z_coordinate", "z_coordinate_type", "observation_value",
                                "primary_station_id", "report_timestamp", "latitude|station_configuration",
                                "longitude|station_configuration", "uncertainty_value5"])
            assert (d.z_coordinate_type == 0).all(), "unexpected z coordinate type"
            d = d[(d.z_coordinate >= ZLO) & (d.z_coordinate <= ZHI)]
            d = d.rename(columns={"primary_station_id": "station", "report_timestamp": "time", "latitude|station_configuration": "lat",
                                  "longitude|station_configuration": "lon", "z_coordinate": "z_m", "observation_value": "T_K",
                                  "uncertainty_value5": "u_tot_K"}).drop(columns=["z_coordinate_type"])
            OUTD.mkdir(parents=True, exist_ok=True)
            d.to_parquet(dest, index=False)
            zp.unlink(missing_ok=True)
            return ym, f"ok {d.report_id.nunique()} soundings, {d.station.nunique()} sites"
        except Exception as e:  # noqa
            last = e; zp.unlink(missing_ok=True)
            if any(k in str(e) for k in ("no data", "empty", "InvalidRequest", "observations API failed")):
                (OUTD / f"gruan_{ym}.nodata").write_text(str(e)[:300])           # record and skip (no GDP v2 data that month)
                return ym, f"no data: {str(e)[:120]}"
            time.sleep(60 * (a + 1))
    return ym, f"failed: {type(last).__name__}: {str(last)[:200]}"


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    a, b = (args[0], args[1]) if len(args) >= 2 else ("200601", "202003")
    w = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 2
    months = [p.strftime("%Y%m") for p in pd.period_range(f"{a[:4]}-{a[4:]}", f"{b[:4]}-{b[4:]}", freq="M")]
    TMP.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(w) as ex:
        for ym, st in ex.map(one, months):
            print(ym, st, flush=True)


if __name__ == "__main__":
    main()
