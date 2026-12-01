"""G14: robustness of the G13 headline to the target product (EBAF), the NOAA-20 merge (Terra+Aqua only) and the CCF
method's out-of-sample trend skill (pre-registered in docs/analysis_plan.md, 2026-11-10 04:02 UTC; sha256 in
docs/prereg_hashes.txt).

Code path: scripts/cloud_attribution/g13_global_allcloud.py fit_boxes (the G5 ridge, 40 members), with the G5 training / trend windows set
per test (g5 module globals TR0, TR1, TT0, TT1, read by g5.anomalies and g5.box_trend at call time).
Output: outputs/g14/robustness.json
Usage: python scripts/cloud_attribution/g14_robustness.py [--workers N]
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, sys
from pathlib import Path

import numpy as np
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g5_ccf_ensemble as g5
import g13_global_allcloud as g13
from g13_global_allcloud import fit_boxes, members, area, recon, frac60
from g10_sh_cloudtypes import merged
from g7_residual_aerosol import wcorr
from darkening.config import RAW, OUT
from darkening.stats import zone_weights
from darkening import runlog

OD = OUT / "g14"
PRIMARY, SOUNDER = ("era5", "merra2"), ("airs", "climcaps")
DEFAULT = (g5.TR0, g5.TR1, g5.TT0, g5.TT1)


def windows(tr0, tr1, tt0, tt1):
    g5.TR0, g5.TR1, g5.TT0, g5.TT1 = tr0, tr1, tt0, tt1


def allcloud_fbct(t_end=g5.T1):
    f, ins = merged(lambda d: {"cre": d.clr_sw - d.all_sw}, lat=(-60.0, 60.0))
    cre_n = f["cre"] * ins.sel(time=slice(g5.TT0, g5.TT1)).mean("time") / ins.where(ins > 0)
    return g5.to5(g5.month_index(cre_n.compute())).sel(time=slice(g5.T0, t_end))


def allcloud_ebaf():
    eb = xr.open_dataset(sorted((RAW / "ceres_ebaf_ed4.2.1").glob("CERES_EBAF_Edition4.2.1_*.nc"))[0])
    eb = eb.assign_coords(lon=eb.lon % 360).sortby("lon").sortby("lat")
    cre = eb.toa_sw_clr_c_mon - eb.toa_sw_all_mon
    cre_n = cre * eb.solar_mon.sel(time=slice(g5.TT0, g5.TT1)).mean("time") / eb.solar_mon.where(eb.solar_mon > 0)
    return g5.to5(g5.month_index(cre_n.sel(lat=slice(-60, 60)).compute())).sel(time=slice(g5.T0, g5.T1))


def summary(C, obs, lat, mem, sets):
    fr = frac60(lat); o = area(obs, lat) * fr
    out = {"observed": o}
    w = zone_weights(lat).values[:, None] * np.ones(obs.shape)
    for name, eis in sets.items():
        ms = [m for m in mem if m.split("|")[0] in eis]
        rec = np.array([area(recon(C[m]), lat) * fr for m in ms])
        mean_map = np.nanmean([recon(C[m]) for m in ms], 0)
        out[name] = {"n": len(ms), "reconstructed_mean": float(rec.mean()), "fraction": float(rec.mean() / o),
                     "fraction_min": float(np.min(rec / o)), "fraction_max": float(np.max(rec / o)),
                     "spatial_r_recon_vs_obs": wcorr(mean_map, obs, w)}
    return out


def minority(s):
    return s["fraction"] < 0.5 and s["fraction_max"] < 0.5


def main():
    OD.mkdir(parents=True, exist_ok=True)
    ccf = xr.open_dataset(g5.OD / "ccf5.nc"); t5 = xr.open_dataset(g5.OD / "target5.nc").swcre_low
    mem = members(); lat = t5.lat
    sets = {"primary_g6b": PRIMARY, "sounders": SOUNDER, "all_40": tuple(g5.EIS_SRC)}
    align = lambda x: x.reindex(lat=t5.lat, lon=t5.lon, method="nearest", tolerance=0.01)
    res = {}
    windows(*DEFAULT)
    tgt_all = align(allcloud_fbct())        # S-bar over the standard G13 window in every test (targets comparable)
    # T14a: EBAF target, standard windows
    C, obs = fit_boxes(align(allcloud_ebaf()), ccf, mem)
    res["T14a_ebaf"] = summary(C, obs, lat, mem, sets)
    res["T14a_ebaf"]["robust"] = minority(res["T14a_ebaf"]["primary_g6b"])
    print("T14a", json.dumps({k: (round(v["fraction"], 3) if isinstance(v, dict) else v) for k, v in res["T14a_ebaf"].items()}), flush=True)
    # T14b: Terra+Aqua only
    windows("2003-01", "2021-12", "2003-07", "2022-04")
    C, obs = fit_boxes(tgt_all.sel(time=slice(g5.T0, "2022-04")), ccf.sel(time=slice(g5.T0, "2022-04")), mem)
    res["T14b_terra_aqua"] = summary(C, obs, lat, mem, sets)
    res["T14b_terra_aqua"]["robust"] = minority(res["T14b_terra_aqua"]["primary_g6b"])
    print("T14b", json.dumps({k: (round(v["fraction"], 3) if isinstance(v, dict) else v) for k, v in res["T14b_terra_aqua"].items()}), flush=True)
    # T14c: out-of-sample (train 2003-2012, trend 2013-01 .. 2024-06)
    windows("2003-01", "2012-12", "2013-01", "2024-06")
    oos = {}
    C, obs = fit_boxes(t5, ccf, mem)
    oos["low_cloud"] = summary(C, obs, lat, mem, sets)
    windows("2003-01", "2012-12", "2013-01", "2024-06")
    C, obs = fit_boxes(tgt_all, ccf, mem)
    oos["all_cloud"] = summary(C, obs, lat, mem, sets)
    windows(*DEFAULT)
    # in-sample references from the saved G5 (low cloud) and G13 (all cloud) box maps
    ins = {}
    for name, path, var in (("low_cloud", g5.OD / "recon_boxes.nc", "recon_trend"), ("all_cloud", OUT / "g13" / "allcloud_boxes.nc", "recon_trend")):
        d = xr.open_dataset(path)
        Cs = {m: d[var].sel(member=m).values[:, :, None] for m in d.member.values}
        ins[name] = summary(Cs, d.obs_trend.values, lat, list(d.member.values), sets)
    oos["in_sample_reference"] = ins
    lo = oos["low_cloud"]
    if lo["sounders"]["fraction"] >= 0.5 and lo["primary_g6b"]["fraction"] < 0.5:
        reading = "method can produce large fractions; the low value is set by the stability input"
    elif lo["sounders"]["fraction"] < 0.25 and lo["primary_g6b"]["fraction"] < 0.25:
        reading = "little out-of-sample trend skill: restate headline as 'not reproduced by CCFs'"
    else:
        reading = "intermediate (values reported)"
    oos["reading"] = reading
    res["T14c_out_of_sample"] = oos
    print("T14c", json.dumps({t: {k: round(v["fraction"], 3) for k, v in oos[t].items() if isinstance(v, dict)} for t in ("low_cloud", "all_cloud")}), reading, flush=True)
    (OD / "robustness.json").write_text(json.dumps(res, indent=1, default=float))
    runlog.write(OD / "log", {"inputs": ["outputs/g5/ccf5.nc", "outputs/g5/target5.nc", "outputs/g5/recon_boxes.nc", "outputs/g13/allcloud_boxes.nc",
                                         "data/raw/ceres_ebaf_ed4.2.1", "data/extract/fbct42_ta_4a", "data/extract/fbct42_n20_1b"]})


if __name__ == "__main__":
    main()
