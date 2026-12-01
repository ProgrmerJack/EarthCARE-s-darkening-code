"""CloudSat R05 granules (CloudSat DPC, SFTP with the owner's account and key) -> daily daytime ocean band statistics; granules deleted
after reduction (raw HDF kept only while processing).

Products: 2B-GEOPROF (CPR_Cloud_mask >= 30 by height), 2C-PRECIP-COLUMN (Precip_flag), 2C-ICE (ice_water_path, optical_depth).
Profiles kept: ocean (Navigation_land_sea_flag == 2), daytime (local solar time 06-18 from UTC_start + Profile_time and longitude, so that
the 2006-2011 full-orbit record and the daylight-only record after 2011 are sampled alike), valid (Precip_flag != 9 for 2C-PRECIP-COLUMN,
a valid height profile for 2B-GEOPROF, finite IWP for 2C-ICE). Bands 40-60 S and 40-60 N.
Usage: .venv/bin/python scripts/acquisition/fetch_cloudsat.py YEAR[,YEAR...] DAY[,DAY...] [MONTH,...]   (pilot: 2008,2016 15 1,4,7,10)
Output: data/extract/cloudsat_daily/<product>_<YYYYMMDD>.json (one per product and date; resumable).
"""
import json, subprocess, sys, shutil
from pathlib import Path

import numpy as np
import pandas as pd
from pyhdf.HDF import HDF, HC
import pyhdf.VS  # noqa: F401  (registers HDF.vstart)
from pyhdf.SD import SD, SDC

ROOT = Path(__file__).resolve().parents[2]
OUTD = ROOT / "data" / "extract" / "cloudsat_daily"
TMP = ROOT / "data" / "raw" / "cloudsat_tmp"


def host():
    """SFTP login of the CloudSat DPC account (the account e-mail with '@' written as 'AT'), from CLOUDSAT_SFTP_USER in .env."""
    from darkening.config import secret
    return f"{secret('CLOUDSAT_SFTP_USER')}@www.cloudsat.cira.colostate.edu"


ALL_PRODUCTS = {"2B-GEOPROF": "2B-GEOPROF.P1_R05", "2C-PRECIP-COLUMN": "2C-PRECIP-COLUMN.P1_R05", "2C-ICE": "2C-ICE.P1_R05"}
_sel = next((a.split("=", 1)[1].split(",") for a in sys.argv if a.startswith("--products=")), ["2B-GEOPROF", "2C-PRECIP-COLUMN"])
PRODUCTS = {k: v for k, v in ALL_PRODUCTS.items() if k in _sel}     # default: no 2C-ICE (G79 covers ice; 2C-ICE is ~70 % of the volume)
BANDS = {"S": (-60.0, -40.0), "N": (40.0, 60.0)}


def vd(f, name):
    h = HDF(str(f), HC.READ); vs = h.vstart(); v = vs.attach(name)
    a = np.array(v[:]).squeeze(); v.detach(); vs.end(); h.close()
    return a


def sds(f, name):
    s = SD(str(f), SDC.READ); a = s.select(name)[:]; s.end()
    return a


def base_mask(f):
    lat, lon = vd(f, "Latitude").astype(float), vd(f, "Longitude").astype(float)
    utc = float(np.atleast_1d(vd(f, "UTC_start"))[0]) + vd(f, "Profile_time").astype(float)
    lst = (utc / 3600.0 + lon / 15.0) % 24.0
    ocean = vd(f, "Navigation_land_sea_flag") == 2
    day = (lst >= 6) & (lst < 18)
    return {b: ocean & day & (lat >= lo) & (lat <= hi) for b, (lo, hi) in BANDS.items()}


def reduce_granule(product, f):
    m = base_mask(f); out = {}
    if product == "2B-GEOPROF":
        h = sds(f, "Height").astype(float); cm = sds(f, "CPR_Cloud_mask")
        z = sds(f, "Radar_Reflectivity").astype(float) / 100.0                     # dBZe (stored x100; fill -8888)
        z[z < -80] = np.nan
        valid = (h > -9000).any(1)
        cld = cm >= 30
        lay = {"any": h > 1000, "low": (h > 1000) & (h <= 3000), "mid": (h > 3000) & (h <= 7000), "high": h > 7000}
        for b, mb in m.items():
            k = mb & valid
            r = {"n": int(k.sum())}
            for nm, L in lay.items():
                r[f"n_{nm}"] = int((cld & L)[k].any(1).sum())
                for thr in (-24, -20):                   # above the -30.5 -> -26 dBZ sensitivity drift (Marchand QS)
                    r[f"n_{nm}_z{-thr}"] = int((cld & L & (z >= thr))[k].any(1).sum())
            for thr in (-24, -20):                       # vertical structure (added 2026-11-24): layers, multi-layer, depths
                c = cld & lay["any"] & (z >= thr)
                start = c & ~np.concatenate([np.zeros((c.shape[0], 1), bool), c[:, :-1]], 1)   # bins ordered top -> bottom
                nl = start.sum(1)
                up = (c & (h > 3000)).any(1); lo = (c & (h <= 3000)).any(1)
                dz = np.abs(np.nanmedian(np.diff(np.where(h > -9000, h, np.nan), axis=1)))
                first = np.argmax(c, 1); topl = np.zeros(c.shape[0], int)
                for i in np.where(k & c.any(1))[0]:      # depth of the top layer: contiguous run from the first cloudy bin
                    run = c[i, first[i]:]; e = np.argmin(run) if not run.all() else run.size; topl[i] = e
                kk = k & c.any(1); sfx = f"_z{-thr}"
                r["n_cloudy" + sfx] = int(kk.sum())
                r["n_multilayer" + sfx] = int((k & (nl >= 2)).sum())
                r["n_low_under_upper" + sfx] = int((k & up & lo & (nl >= 2)).sum())
                r["sum_depth_m" + sfx] = float((c.sum(1)[kk] * dz).sum())
                r["sum_toplayer_depth_m" + sfx] = float((topl[kk] * dz).sum())
                r["sum_top_height_m" + sfx] = float(h[np.where(kk)[0], first[kk]].sum())
            low = lay["low"]
            r["n_low_drizzle_echo"] = int((cld & low & (z >= -15) & (z < 0))[k].any(1).sum())
            r["n_low_rain_echo"] = int((cld & low & (z >= 0))[k].any(1).sum())
            out[b] = r
    elif product == "2C-PRECIP-COLUMN":
        pf = vd(f, "Precip_flag")
        valid = pf != 9
        for b, mb in m.items():
            k = mb & valid
            out[b] = {"n": int(k.sum()), "n_rain": int(np.isin(pf[k], (2, 3)).sum()), "n_any": int(((pf[k] >= 1) & (pf[k] <= 7)).sum()),
                      "n_mixed": int(np.isin(pf[k], (6, 7)).sum()), "n_snow": int(np.isin(pf[k], (4, 5)).sum())}
    elif product == "2C-ICE":
        iwp = vd(f, "ice_water_path").astype(float); od = vd(f, "optical_depth").astype(float)
        valid = np.isfinite(iwp) & (iwp >= 0) & np.isfinite(od) & (od >= 0)
        for b, mb in m.items():
            k = mb & valid
            out[b] = {"n": int(k.sum()), "sum_iwp": float(iwp[k].sum()), "sum_od": float(od[k].sum()), "n_ice": int((iwp[k] > 0).sum()),
                      "sum_ln_od_ice": float(np.log(od[k][od[k] > 0]).sum()) if (od[k] > 0).any() else 0.0, "n_od_pos": int((od[k] > 0).sum())}
    return out


def sftp(cmds):
    r = subprocess.run(["sftp", "-o", "BatchMode=yes", "-o", "ConnectTimeout=30", "-b", "-", host()], input=cmds, text=True,
                       capture_output=True, timeout=3600)
    return r.returncode, r.stdout


def one_day(date):
    doy = date.day_of_year
    for prod, d in PRODUCTS.items():
        dest = OUTD / f"{prod}_{date:%Y%m%d}.json"
        if dest.exists():
            continue
        tmp = TMP / f"{prod}_{date:%Y%m%d}"; shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True)
        rc, _ = sftp(f"lcd {tmp}\nget Data/{d}/{date.year}/{doy:03d}/*\n")
        files = sorted(tmp.glob("*.hdf"))
        acc = {b: {} for b in BANDS}; ngr = 0; errs = []
        for f in files:
            try:
                r = reduce_granule(prod, f); ngr += 1
                for b, v in r.items():
                    for k, x in v.items():
                        acc[b][k] = acc[b].get(k, 0) + x
            except Exception as e:  # noqa
                errs.append(f"{f.name}: {type(e).__name__}: {str(e)[:120]}")
        shutil.rmtree(tmp, ignore_errors=True)
        rec = {"date": f"{date:%Y-%m-%d}", "product": prod, "granules": ngr, "sftp_rc": rc, "errors": errs, "bands": acc}
        OUTD.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(rec, indent=1))
        print(f"{date:%Y-%m-%d} {prod}: {ngr} granules, S n={acc['S'].get('n', 0)}, errors {len(errs)}", flush=True)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    years = [int(y) for y in args[0].split(",")]; days = [int(x) for x in args[1].split(",")]
    months = [int(x) for x in args[2].split(",")] if len(args) > 2 else list(range(1, 13))
    for y in years:
        for mo in months:
            for dd in days:
                one_day(pd.Timestamp(y, mo, dd))


if __name__ == "__main__":
    main()
