"""G4 Stage 2, E2 Red Sea re-routing (pre-registered in docs/analysis_plan.md, 2026-10-30 18:03 UTC, commit e81b886).

SE Atlantic corridor/control as E1. Event Jan 2024 - Dec 2025 against baseline Jan 2021 - Oct 2023 (both post-IMO2020).
NOAA-20 throughout: Y1 = ln N_d (CLDPROP NOAA-20 standard retrieval, Grosvenor eq. 11), Y2 = fixed-type low-cloud
albedo sum_b Lbar_b (R_b - Rbar_b) / I from the FBCT Ed1C low subset (baseline climatology), Y3 = EBAF albedo.
Noise: the Stage 1 E2 placebo distribution (same estimator and window lengths on the Terra/Aqua record before 2020;
no NOAA-20 placebos are possible), paired by start month for the S_obs ratio. Decision rules as E1, threshold 0.096.
Usage: .venv/bin/python scripts/low_cloud_dimming/g4_stage2_redsea.py    Output: outputs/g4/stage2_redsea.json (+ run_log)
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_d) for _d in sorted((ROOT / "scripts").iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g4_stage1_power as s1
import g4_stage2_imo2020 as s2
from darkening.config import RAW, OUT
from darkening.modis import droplet_number
from darkening import runlog

B0, B1, E0, E1_ = "2021-01", "2023-10", "2024-01", "2025-12"
N_BASE, N_EV, THR = 34, 24, 0.096


def n20_fields():
    cp = xr.open_mfdataset(sorted((ROOT / "data" / "extract" / "cldprop_n20").glob("cldprop_n20_*.nc")), combine="by_coords")
    nd = droplet_number(cp["Cloud_Optical_Thickness_Liquid_Mean_Mean"], cp["Cloud_Effective_Radius_Liquid_Mean_Mean"])
    y1 = s1.on_grid(np.log(nd.where(nd > 0))).sel(time=slice(B0, E1_)).compute()
    fb = xr.open_mfdataset(sorted((ROOT / "data" / "extract" / "fbct_n20_1c").glob("fbct_n20_1c_*.nc")), combine="by_coords").sel(time=slice(B0, E1_))
    L = fb.L.fillna(0); R = fb.Rcld_sw.where(L > 0)
    base = lambda x: x.sel(time=slice(B0, B1)).groupby("time.month").mean("time")
    Lc, Rc = base(L), base(R)
    at = lambda c: c.sel(month=fb["time.month"]).drop_vars("month")
    Rf = xr.where(R.isnull() & (L > 0), at(Rc), R)
    ok = fb.insol > 0
    y2 = s1.on_grid(((at(Lc) * (Rf - at(Rc)).fillna(0)).sum(("od_bin", "low_bin")) / fb.insol).where(ok)).compute()
    share = s1.on_grid(((at(Lc) * at(Rc).fillna(0)).sum(("od_bin", "low_bin")) / fb.insol).where(ok)).compute()
    eb = xr.open_dataset(RAW / "ceres_ebaf_ed4.2.1" / "CERES_EBAF_Edition4.2.1_200003-202605.nc").sel(time=slice(B0, E1_))
    y3 = s1.on_grid((eb.toa_sw_all_mon / eb.solar_mon).where(eb.solar_mon > 0)).compute()
    out = {"Y1": y1, "Y2": y2, "Y3": y3}
    for v in list(out.values()) + [share]:
        v["time"] = pd.to_datetime(v.time.values).to_period("M").to_timestamp()
    return out, share


def main():
    st1 = json.loads((OUT / "g4" / "stage1.json").read_text())
    S_std, S_NH = st1["predictions"]["S_std"], st1["predictions"]["S_NH"]
    ocean = s1.land_fraction_1deg().pipe(s1.on_grid) < 0.5
    flux = s1.ship_flux()
    F, share = n20_fields()
    corr, ctrl = s2.masks(F, flux, ocean, s1.E1_BOXES["SE_Atlantic"], (0.0, 0.5))
    # noise: Stage 1 E2 placebos on the Terra/Aqua record (cut 2020-01), same masks
    TA, _ = s1.load_fields("2020-01")
    c_ta, k_ta = s2.masks(TA, flux, ocean, s1.E1_BOXES["SE_Atlantic"], (0.0, 0.5))
    assert (c_ta == corr).all() and (k_ta == ctrl).all(), "corridor masks differ between the NOAA-20 and Terra/Aqua grids"
    res = {"S_std": S_std, "S_NH": S_NH, "windows": {"baseline": [B0, B1], "event": [E0, E1_]}}
    pl = {}
    for y in ("Y1", "Y2", "Y3"):
        s = s1.wmean(F[y], corr) - s1.wmean(F[y], ctrl); s.index = pd.DatetimeIndex(s.index)
        if not np.isfinite(s.values).all():
            raise ValueError(f"{y}: non-finite months in the NOAA-20 series")
        base = s[(s.index >= pd.Timestamp(B0)) & (s.index <= pd.Timestamp(B1))]; ev = s[(s.index >= pd.Timestamp(E0)) & (s.index <= pd.Timestamp(E1_))]
        assert len(base) == N_BASE and len(ev) == N_EV, (y, len(base), len(ev))
        obs = s1.did(base, ev)
        st = s1.wmean(TA[y], corr) - s1.wmean(TA[y], ctrl); st.index = pd.DatetimeIndex(st.index)
        p = s1.placebos(st, "2020-01", N_EV, N_BASE); pl[y] = p
        ref = st1["experiments"]["E2_RedSea"]["SE_Atlantic"][y]["se"]
        assert abs(float(p.std(ddof=1)) - ref) < 1e-9 * max(1, abs(ref)), (y, float(p.std(ddof=1)), ref)
        sd = float(p.std(ddof=1))
        res[y] = {"did": obs, "se": sd, "ci95": [obs - 1.96 * sd, obs + 1.96 * sd], "p_placebo": float((np.abs(p) >= abs(obs)).mean())}
    sh = float(s1.wmean(share.sel(time=slice(B0, B1)), corr).mean())
    Sd = (res["Y2"]["did"] + pl["Y2"]) / ((res["Y1"]["did"] + pl["Y1"]) * sh)
    S = res["Y2"]["did"] / (res["Y1"]["did"] * sh)
    res["share"] = sh
    res["S_obs"] = {"value": S, "ci95": [float(np.percentile(Sd, 2.5)), float(np.percentile(Sd, 97.5))]}
    lo, hi = res["Y1"]["ci95"]; Sl, Sh = res["S_obs"]["ci95"]
    informative = not (lo <= 0 <= hi) and abs(res["Y1"]["did"]) >= THR
    if not informative:
        dec = "uninformative"
    elif Sl > S_std:
        dec = "fixed-type albedo responds beyond standard RT"
    elif (Sl <= S_std <= Sh) and not (Sl <= S_NH <= Sh):
        dec = "standard RT suffices"
    else:
        dec = "inconclusive"
    res["informative"], res["decision"] = bool(informative), dec
    print(json.dumps(res, default=float), flush=True)
    (OUT / "g4" / "stage2_redsea.json").write_text(json.dumps(res, indent=1, default=float))
    runlog.write(OUT / "g4" / "stage2_redsea_log", {"cldprop_n20": "data/extract/cldprop_n20", "fbct_n20_1c": "data/extract/fbct_n20_1c",
                                                    "ebaf": "data/raw/ceres_ebaf_ed4.2.1", "stage1": "outputs/g4/stage1.json"}, {})


if __name__ == "__main__":
    main()
