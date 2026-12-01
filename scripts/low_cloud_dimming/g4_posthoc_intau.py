"""G4 Stage 2, POST-HOC (labelled; added 2026-10-30 after the Stage 2 result): how much of the IMO2020 corridor change in
fixed-type low-cloud albedo (Y2) is a shift of optical depth inside the wide FBCT tau bins (Twomey thinning), and how
much is a change at fixed tau?

Y2 = sum_b fbar_b (R_b - Rbar_b) / I splits, as in P1-C, into the in-bin tau part sum_b fbar_b (dR/dtau)_b (tau_b - taubar_b) / I
(stage0c dR_dtau) and the remainder (albedo change at fixed in-bin tau). Also reported: the DiD of the amount-weighted
low-cloud in-bin ln tau. Same boxes, masks, windows, placebo noise and pre-event climatology as Stage 2.
Usage: .venv/bin/python scripts/low_cloud_dimming/g4_posthoc_intau.py    Output: outputs/g4/posthoc_intau.json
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
from stage0c_diag_decomposition import dR_dtau
from darkening.config import OUT


def fields_tau(cut="2023-01", clim_end="2019-12"):
    t1 = (pd.Timestamp(cut) - pd.Timedelta(days=1)).strftime("%Y-%m")
    fb = xr.open_mfdataset(sorted((ROOT / "data" / "extract" / "fbct42_ta_4a").glob("*.nc")), combine="by_coords")[["amount", "sw", "insol", "od"]]
    fb = fb.sel(time=slice(s1.T_START, t1)).isel(press_layer=[0, 1])
    f = (fb.amount / 100).fillna(0); R = fb.sw.where(f > 0); tau = fb.od.where(f > 0)
    clim = lambda x: x.sel(time=slice(None, clim_end)).groupby("time.month").mean("time")
    fc, Rc, tc = clim(f), clim(R), clim(tau)
    at = lambda c: c.sel(month=fb["time.month"]).drop_vars("month")
    slope = at(dR_dtau(Rc, tc))
    Rf = xr.where(R.isnull() & (f > 0), at(Rc), R)
    ok = fb.insol > 0
    y2 = ((at(fc) * (Rf - at(Rc)).fillna(0)).sum(("od_bin", "press_layer")) / fb.insol).where(ok)
    y2t = ((at(fc) * (slope * (tau - at(tc))).fillna(0)).sum(("od_bin", "press_layer")) / fb.insol).where(ok)
    lnt = ((f * np.log(tau)).sum(("od_bin", "press_layer")) / f.sum(("od_bin", "press_layer"))).where(f.sum(("od_bin", "press_layer")) > 0)
    out = {"Y2": y2, "Y2_intau": y2t, "Y2_fixedtau": y2 - y2t, "lntau_low": lnt}
    out = {k: s1.on_grid(v).compute() for k, v in out.items()}
    for v in out.values():
        v["time"] = pd.to_datetime(v.time.values).to_period("M").to_timestamp()
    return out


def main():
    ocean = s1.land_fraction_1deg().pipe(s1.on_grid) < 0.5
    flux = s1.ship_flux()
    F = fields_tau()
    _, share = s1.load_fields("2023-01", clim_end="2019-12")
    st2 = json.loads((OUT / "g4" / "stage2_imo2020.json").read_text())
    res = {}
    for b, bb in s1.E1_BOXES.items():
        corr, ctrl = s2.masks(F, flux, ocean, bb, (0.0, 0.5))
        r = {}
        for k, fld in F.items():
            s = s1.wmean(fld.fillna(0) if k == "lntau_low" else fld, corr) - s1.wmean(fld.fillna(0) if k == "lntau_low" else fld, ctrl)
            s.index = pd.DatetimeIndex(s.index)
            base = s[(s.index >= pd.Timestamp("2015-01")) & (s.index < pd.Timestamp("2020-01"))]; ev = s[s.index >= pd.Timestamp("2020-01")]
            obs = s1.did(base, ev); p = s1.placebos(s, "2020-01", 36, 60)
            r[k] = {"did": obs, "se": float(p.std(ddof=1)), "p_placebo": float((np.abs(p) >= abs(obs)).mean())}
        assert abs(r["Y2"]["did"] - st2["boxes"][b]["Y2"]["did"]) < 1e-9, (b, r["Y2"]["did"], st2["boxes"][b]["Y2"]["did"])
        res[b] = r
        print(b, json.dumps(r, default=float), flush=True)
    (OUT / "g4" / "posthoc_intau.json").write_text(json.dumps({"posthoc": True, "boxes": res}, indent=1, default=float))


if __name__ == "__main__":
    main()
