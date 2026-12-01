"""G4 Stage 2, E1 IMO2020 (pre-registered in docs/analysis_plan.md, 2026-10-30 18:03 UTC, commit e81b886).

DiD (corridor minus control, event Jan 2020 - Dec 2022 vs baseline Jan 2015 - Dec 2019) of Y1 = ln N_d, Y2 = low-cloud
fixed-type albedo, Y3 = EBAF albedo, per box, with the Stage 1 placebo distribution as noise (paired by start month).
Fixed-type sensitivity S_obs = dY2 / (dlnN_d x low-albedo share), compared with S_std and S_NH from Stage 1.
Fields are defined exactly as in Stage 1 (Y2 climatology from pre-event months); the script asserts that its
pre-event placebo SDs reproduce outputs/g4/stage1.json.
Usage: .venv/bin/python scripts/low_cloud_dimming/g4_stage2_imo2020.py      Output: outputs/g4/stage2_imo2020.json (+ run_log)
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_d) for _d in sorted((ROOT / "scripts").iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g4_stage1_power as s1
from darkening.config import OUT
from darkening.grids import land_fraction_1deg
from darkening import runlog

EVENT, N_EV, N_BASE = "2020-01", 36, 60
THRESH = {"SE_Atlantic": 0.053, "NE_Pacific": 0.096, "N_Atlantic": None}      # Stage 1: N Atlantic fixed-type unpowered


def masks(fields, flux, ocean, bb, ctrl_q):
    lat, lon = fields["Y2"].lat.values, fields["Y2"].lon.values
    oc = ocean.reindex_like(fields["Y2"].isel(time=0, drop=True), method="nearest").values
    fl = flux.reindex(lat=lat, lon=lon, method="nearest").values
    inbox = s1.box_mask(lat, lon, bb) & oc & np.isfinite(fl)
    v = fl[inbox]
    corr = inbox & (fl >= np.quantile(v, 0.9))
    lo, hi = ctrl_q
    ctrl = inbox & (fl >= (np.quantile(v, lo) if lo > 0 else -np.inf)) & (fl <= np.quantile(v, hi))
    return corr, ctrl


def box_result(fields, share, corr, ctrl):
    out, pl = {}, {}
    t0, t1 = pd.Timestamp(EVENT), pd.Timestamp("2023-01")
    for y, fld in fields.items():
        s = s1.wmean(fld, corr) - s1.wmean(fld, ctrl); s.index = pd.DatetimeIndex(s.index)
        s = s[s.index < t1]
        if not np.isfinite(s.values).all():
            raise ValueError(f"{y}: non-finite months")
        base = s[(s.index >= pd.Timestamp("2015-01")) & (s.index < t0)]; ev = s[s.index >= t0]
        assert len(base) == N_BASE and len(ev) == N_EV, (len(base), len(ev))
        obs = s1.did(base, ev); p = s1.placebos(s, EVENT, N_EV, N_BASE)
        pl[y] = p
        out[y] = {"did": obs, "se": float(p.std(ddof=1)), "p_placebo": float((np.abs(p) >= abs(obs)).mean()),
                  "ci95": [obs - 1.96 * float(p.std(ddof=1)), obs + 1.96 * float(p.std(ddof=1))]}
    sh = float(s1.wmean(share.sel(time=slice("2015-01", "2019-12")), corr).mean())
    S = out["Y2"]["did"] / (out["Y1"]["did"] * sh)
    Sd = (out["Y2"]["did"] + pl["Y2"]) / ((out["Y1"]["did"] + pl["Y1"]) * sh)
    out["share"] = sh
    out["S_obs"] = {"value": S, "ci95": [float(np.percentile(Sd, 2.5)), float(np.percentile(Sd, 97.5))], "var": float(np.var(Sd))}
    return out, pl


def main():
    st1 = json.loads((OUT / "g4" / "stage1.json").read_text())
    S_std, S_NH = st1["predictions"]["S_std"], st1["predictions"]["S_NH"]
    ocean = s1.land_fraction_1deg().pipe(s1.on_grid) < 0.5
    flux = s1.ship_flux()
    fields, share = s1.load_fields("2023-01", clim_end="2019-12")
    res = {"S_std": S_std, "S_NH": S_NH, "boxes": {}, "ring_control": {}}
    for b, bb in s1.E1_BOXES.items():
        corr, ctrl = masks(fields, flux, ocean, bb, (0.0, 0.5))
        r, _ = box_result(fields, share, corr, ctrl)
        for y in ("Y1", "Y2", "Y3"):                                  # Stage 1 reproduction (pre-event part is identical)
            ref = st1["experiments"]["E1_IMO2020"][b][y]["se"]
            assert abs(r[y]["se"] - ref) < 1e-9 * max(1, abs(ref)), (b, y, r[y]["se"], ref)
        y1 = r["Y1"]; lo, hi = y1["ci95"]
        thr = THRESH[b]
        informative = thr is not None and not (lo <= 0 <= hi) and abs(y1["did"]) >= thr
        Sl, Sh = r["S_obs"]["ci95"]
        if not informative:
            dec = "uninformative"
        elif not (Sl <= S_std <= Sh) and Sl > S_std:
            dec = "fixed-type albedo responds beyond standard RT"
        elif (Sl <= S_std <= Sh) and not (Sl <= S_NH <= Sh):
            dec = "standard RT suffices"
        else:
            dec = "inconclusive"
        r["informative"], r["decision"] = bool(informative), dec
        res["boxes"][b] = r
        rc, _ = box_result(fields, share, corr, masks(fields, flux, ocean, bb, (0.5, 0.9))[1])
        res["ring_control"][b] = {k: rc[k] for k in ("Y1", "Y2", "Y3", "S_obs")}
        print(b, json.dumps({k: r[k] for k in ("Y1", "Y2", "Y3", "S_obs", "informative", "decision")}, default=float), flush=True)
        print(b, "ring control", json.dumps(res["ring_control"][b], default=float), flush=True)
    inf = [b for b, r in res["boxes"].items() if r["informative"]]
    if inf:
        w = np.array([1 / res["boxes"][b]["S_obs"]["var"] for b in inf]); v = np.array([res["boxes"][b]["S_obs"]["value"] for b in inf])
        Sp = float((w * v).sum() / w.sum()); se = float(np.sqrt(1 / w.sum()))
        res["pooled"] = {"boxes": inf, "S": Sp, "ci95": [Sp - 1.96 * se, Sp + 1.96 * se]}
        res["leave_one_out"] = {b: float(np.delete(w * v, i).sum() / np.delete(w, i).sum()) for i, b in enumerate(inf)} if len(inf) > 1 else {}
    print("pooled", json.dumps(res.get("pooled"), default=float), flush=True)
    (OUT / "g4" / "stage2_imo2020.json").write_text(json.dumps(res, indent=1, default=float))
    runlog.write(OUT / "g4" / "stage2_imo2020_log", {"stage1": "outputs/g4/stage1.json", "myd08": "data/extract/myd08_m3",
                                                     "fbct": "data/extract/fbct42_ta_4a", "ebaf": "data/raw/ceres_ebaf_ed4.2.1"}, {})


if __name__ == "__main__":
    main()
