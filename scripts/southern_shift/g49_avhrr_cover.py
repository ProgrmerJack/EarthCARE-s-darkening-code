"""G49: does an AVHRR cloud record (CLARA-A3) see the G44 cover changes? Ocean cloud fraction, G42's bands, step 2017-2020 (primary) and
2017-2022 against 2007-2014. Pre-registered in docs/analysis_plan.md, 2026-11-16T13:03:48Z (sha256 in docs/prereg_hashes.txt).

Inputs: data/extract/clara_a3_cfc/clara_cfc_YYYYMM.nc (scripts/acquisition/fetch_clara.py: 1-degree cos(lat)-weighted means of the 0.25-degree CLARA-A3 cells),
        ERA5 land fraction (land_fraction_1deg), G44's Aqua MODIS fields (verification only).
Statistic: exactly G44's (g44.field_series, g44.anom, g44.rel_step: ocean = land fraction < 0.1, cos(lat) weights over finite cells, relative step =
100 x step of the monthly anomaly / mean of the raw series in 2007-2014, interval g42.step_y = g36.step).

Implementation choices not fixed by the registration (CHOICE):
  - Anomalies are taken against the calendar-month means of the months of the analysed record (2007-2020 for the primary, 2007-2022 for the 2017-2022 secondary),
    so that the primary has no ICDR months in it at all. The full-record (2007-2022) anomaly version of the primary is stored as `primary_anom_2007_2022`.
  - Band ocean "nobs = 0 share": cos(lat)-weighted mean of frac_nobs0 (share of the 16 cells with nobs = 0 or masked) over the band's ocean 1-degree cells; a month is
    dropped in a band when it exceeds 0.20. A month absent from the files is dropped as well. The CDS record_status of every month is reported; months with
    record_status != 0 are NOT dropped (the registration does not say so) and are listed in `record_status_not_ok`.
  - "Decision" for the orbit-sampling comparison = the three-way classification (loss / gain / no change detected) of the primary and the 2017-2022 secondary.
  - 40-60 N with a gain (lower bound > 0) is "undecided" (the registration names only the cases loss, no change with lower bound > -1.0 %, and the rest).
Stages: .venv/bin/python scripts/southern_shift/g49_avhrr_cover.py verify  -> outputs/g49/verification.json
        .venv/bin/python scripts/southern_shift/g49_avhrr_cover.py run     -> outputs/g49/avhrr_cover.json (refuses unless verified)
Run as its own systemd unit with MemoryMax.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted(Path(__file__).resolve().parents[1].iterdir()) if _d.is_dir() and not _d.name.startswith(('.', '_'))]
import g42_lidar_closure_global as g42
import g44_cover_imager_vs_lidar as g44
import g34_ice_and_evenness as g34
from darkening.config import ROOT, OUT
from darkening.grids import land_fraction_1deg
from darkening import runlog

OD = OUT / "g49"
CL = ROOT / "data" / "extract" / "clara_a3_cfc"
M = g42.MONTHS3                                  # 2007-01 .. 2022-12
BEFORE = g42.BEFORE_Y
PRIMARY_AFTER, SECOND_AFTER = (2017, 2020), (2017, 2022)
BANDS = g42.BANDS6
NOBS0_MAX = 0.20
DROP_MAX = 0.10
LOW_LIMIT = -1.0            # %, registered: smaller than half the CERES low-cloud loss
FIELDS = ("cfc", "cfc_day", "cfc_night", "cfc_low", "cfc_middle", "cfc_high", "nobs", "nobs_day", "nobs_night", "frac_nobs0", "frac_cfc_missing")


def jd(o):
    return json.dumps(o, indent=1, default=float)


# ------------------------------------------------------------------------------------------------ data
def grid():
    lf = land_fraction_1deg().sortby("lat").sortby("lon")
    return {"lat": lf.lat.values.astype(float), "lon": lf.lon.values.astype(float), "lf": lf.values}


def lidar_lat():
    p = sorted((ROOT / "data" / "extract" / "calipso_occ3_n").glob("calipso_occ3_n_*.nc"))[0]
    with xr.open_dataset(p) as d:
        return d.lat.values.astype(float)


def load_clara(E):
    """dict field -> (192, 180, 360) float array on M (NaN for absent months); plus record_status per month and the list of absent months."""
    out = {k: np.full((len(M), 180, 360), np.nan) for k in FIELDS}
    status, absent = {}, []
    for i, t in enumerate(M):
        p = CL / f"clara_cfc_{t.year:04d}{t.month:02d}.nc"
        if not p.exists():
            absent.append(str(t.date())[:7]); continue
        with xr.open_dataset(p) as d:
            assert np.array_equal(d.lat.values, E["lat"]) and np.array_equal(d.lon.values, E["lon"]), p
            for k in FIELDS:
                out[k][i] = d[k].isel(time=0).values
            status[str(t.date())[:7]] = int(d.attrs["record_status"])
    return out, status, absent


# ------------------------------------------------------------------------------------------------ statistics
def band_rows(E, lo, hi, llat):
    r = llat[(llat >= lo) & (llat < hi)]
    return (E["lat"] >= float(r.min() - 1.0)) & (E["lat"] <= float(r.max() + 1.0))


def nobs0_share(E, F0, lo, hi, llat):
    """Monthly cos(lat)-weighted mean over the band's ocean cells of frac_nobs0."""
    w = np.cos(np.deg2rad(E["lat"]))[:, None] * (E["lf"] < g34.LAND_MAX) * band_rows(E, lo, hi, llat)[:, None] * np.ones((1, E["lon"].size))
    ok = np.isfinite(F0)
    den = (w * ok).sum((1, 2))
    return pd.Series(np.where(den > 0, (np.where(ok, F0, 0.0) * w).sum((1, 2)) / np.where(den > 0, den, 1.0), np.nan), index=M)


def band_series(E, C, field, lo, hi, llat):
    """Band ocean series of `field` with the months dropped by the nobs rule (and absent months) set to NaN; returns (series, dropped mask)."""
    s = g44.field_series(E, C[field], lo, hi, llat)
    share = nobs0_share(E, C["frac_nobs0"], lo, hi, llat)
    drop = (~np.isfinite(share.values)) | (share.values > NOBS0_MAX) | ~np.isfinite(s.values)
    return s.where(~drop), pd.Series(drop, index=M), share


def window_drop(drop, y0, y1):
    d = g42.win(drop, y0, y1)
    return float(d.mean()), int(d.sum()), int(d.size)


def rel(s, after, record_end):
    """G44's relative step with anomalies against the calendar-month means of the months up to `record_end` (year)."""
    return g44.rel_step(s.loc[:f"{record_end}-12-31"], after)


def classify(r):
    lo, hi = r["rel_pct"] - r["rel_ci95"], r["rel_pct"] + r["rel_ci95"]
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "no value"
    return "loss" if hi < 0 else ("gain" if lo > 0 else "no change detected")


def band_reading(name, prim_class, prim):
    """The registered reading of the primary per band (before the orbit-sampling flag / withholding)."""
    lo = prim["rel_pct"] - prim["rel_ci95"]
    if name == "20-40N":
        return "AVHRR confirms the loss" if prim_class == "loss" else "AVHRR does not confirm the loss"
    if name == "40-60N":
        if prim_class == "loss":
            return "AVHRR sides with CERES"
        if prim_class == "no change detected" and lo > LOW_LIMIT:
            return "AVHRR sides with the lidar"
        return "undecided"
    if name in ("40-60S", "20-40S"):
        return "contradicts G44's no loss" if prim_class == "loss" else "consistent with G44's no loss"
    return prim_class


def analyse_band(name, lo, hi, E, C, llat):
    R = {"lat_range": [lo, hi]}
    ser, drops = {}, {}
    for f in ("cfc", "cfc_day", "cfc_night", "cfc_low"):
        ser[f], drops[f], share = band_series(E, C, f, lo, hi, llat)
    R["mean_nobs0_share"] = float(np.nanmean(share.values))
    R["dropped_months"] = {f: [str(t.date())[:7] for t in M[drops[f].values]] for f in ser}
    wd = {}
    for lab, (y1, y2) in (("before_2007_2014", BEFORE), ("after_2017_2020", PRIMARY_AFTER), ("after_2017_2022", SECOND_AFTER)):
        wd[lab] = window_drop(drops["cfc"], y1, y2)
    R["dropped_share_cfc"] = {k: {"share": v[0], "dropped": v[1], "months": v[2]} for k, v in wd.items()}
    S = {"primary_cfc_2017_2020": rel(ser["cfc"], PRIMARY_AFTER, 2020), "secondary_cfc_2017_2022": rel(ser["cfc"], SECOND_AFTER, 2022),
         "primary_anom_2007_2022": g44.rel_step(ser["cfc"], PRIMARY_AFTER)}
    for f in ("cfc_day", "cfc_night", "cfc_low"):
        S[f"{f}_2017_2020"] = rel(ser[f], PRIMARY_AFTER, 2020)
        S[f"{f}_2017_2022"] = rel(ser[f], SECOND_AFTER, 2022)
    for k in S:
        S[k]["class"] = classify(S[k])
    R["steps"] = S
    prim, sec = S["primary_cfc_2017_2020"], S["secondary_cfc_2017_2022"]
    d, n = S["cfc_day_2017_2020"], S["cfc_night_2017_2020"]
    opposite = bool(np.sign(d["rel_pct"]) != np.sign(n["rel_pct"]) and d["class"] in ("loss", "gain") and n["class"] in ("loss", "gain"))
    disagree = bool(prim["class"] != sec["class"])
    withheld_b = wd["before_2007_2014"][0] > DROP_MAX
    withheld_a = wd["after_2017_2020"][0] > DROP_MAX
    R["orbit_sampling"] = {"day_night_opposite_both_excluding_0": opposite, "primary_vs_2017_2022_decision_differ": disagree}
    R["primary_class"] = prim["class"]
    R["reading"] = band_reading(name, prim["class"], prim)
    if withheld_b or withheld_a:
        R["decision"] = "withheld (more than 10 % of the months of a period dropped)"
    elif opposite or disagree:
        R["decision"] = "orbit-sampling suspected (not used)"
    else:
        R["decision"] = R["reading"]
    return R


# ------------------------------------------------------------------------------------------------ verification
def independent_band_mean(d025, field, E, lo, hi, llat):
    """Band ocean mean of one month recomputed without fetch_clara.reduce_1deg or g44.field_series: python loops over the 1-degree ocean cells of the band,
    each cell the cos(lat)-weighted mean of its finite 0.25-degree cells (np.average), then the cos(lat of the 1-degree centre)-weighted mean over cells with a value."""
    a = d025[field].isel(time=0).values.astype(float)
    lat, lon = d025.lat.values.astype(float), d025.lon.values.astype(float)
    rows = band_rows(E, lo, hi, llat)
    num = den = 0.0
    for i in np.where(rows)[0]:
        yc = E["lat"][i]
        ri = np.where((lat >= yc - 0.5) & (lat < yc + 0.5))[0]
        assert ri.size == 4
        for j in range(E["lon"].size):
            if not E["lf"][i, j] < g34.LAND_MAX:
                continue
            xc = E["lon"][j] if E["lon"][j] < 180 else E["lon"][j] - 360
            ci = np.where((lon >= xc - 0.5) & (lon < xc + 0.5))[0]
            assert ci.size == 4
            blk = a[np.ix_(ri, ci)]
            wb = np.broadcast_to(np.cos(np.deg2rad(lat[ri]))[:, None], blk.shape)
            ok = np.isfinite(blk)
            if not ok.any():
                continue
            v = np.average(blk[ok], weights=wb[ok])
            wc = np.cos(np.deg2rad(yc))
            num += v * wc; den += wc
    return num / den


def logic_tests():
    """Deterministic checks of the decision code on constructed steps."""
    mk = lambda p, c: {"rel_pct": p, "rel_ci95": c}
    t = {}
    t["loss"] = classify(mk(-1.4, 0.7)) == "loss"
    t["gain"] = classify(mk(0.5, 0.3)) == "gain"
    t["none"] = classify(mk(-0.3, 0.7)) == "no change detected"
    t["north_loss_cerres"] = band_reading("40-60N", "loss", mk(-1.0, 0.5)) == "AVHRR sides with CERES"
    t["north_lidar"] = band_reading("40-60N", "no change detected", mk(0.0, 0.9)) == "AVHRR sides with the lidar"
    t["north_undecided_wide"] = band_reading("40-60N", "no change detected", mk(0.0, 1.2)) == "undecided"
    t["south_contradicts"] = band_reading("20-40S", "loss", mk(-1.0, 0.5)) == "contradicts G44's no loss"
    t["20-40N_confirms"] = band_reading("20-40N", "loss", mk(-1.0, 0.5)) == "AVHRR confirms the loss"
    return {"cases": t, "passed": bool(all(t.values()))}


def verify():
    E = grid(); llat = lidar_lat()
    v = {}
    # item 1: hand check of one month per record type against the 0.25-degree file, and conservation of the area-weighted mean
    refs = {}
    ok1 = ok2 = True
    ref_dir = CL / "ref025"
    for ym in ("201001", "202106"):
        p025, p1 = ref_dir / f"clara_{ym}_0p25.nc", CL / f"clara_cfc_{ym}.nc"
        if not (p025.exists() and p1.exists()):
            refs[ym] = {"error": "missing file"}; ok1 = ok2 = False; continue
        d025 = xr.open_dataset(p025, decode_times=True).load()
        d1 = xr.open_dataset(p1).load()
        r = {"band_hand_check": {}, "conservation": {}}
        for f in ("cfc", "cfc_day"):
            for b, (lo, hi) in BANDS.items():
                hand = independent_band_mean(d025, f, E, lo, hi, llat)
                x = np.full((len(M), 180, 360), np.nan)
                x[0] = d1[f].isel(time=0).values
                prog = float(g44.field_series(E, x, lo, hi, llat).iloc[0])
                r["band_hand_check"][f"{f}_{b}"] = {"independent": hand, "pipeline": prog, "abs_diff": abs(hand - prog), "passed": bool(abs(hand - prog) < 1e-4)}
                ok1 &= r["band_hand_check"][f"{f}_{b}"]["passed"]
        lat025 = d025.lat.values.astype(float)
        w025 = np.cos(np.deg2rad(lat025))[:, None] * np.ones((1, d025.lon.size))
        for f in ("cfc", "cfc_day", "cfc_night", "cfc_low", "cfc_middle", "cfc_high", "nobs"):
            a = d025[f].isel(time=0).values.astype(float)
            fin = np.isfinite(a)
            m025 = (np.where(fin, a, 0) * w025).sum() / (w025 * fin).sum()
            # 1-degree file weighted with the weight of the finite 0.25-degree cells each cell stands for (computed here with xarray coarsen)
            wf = xr.DataArray(w025 * fin, dims=("lat", "lon"), coords={"lat": d025.lat, "lon": d025.lon}).coarsen(lat=4, lon=4).sum().values
            W1 = np.roll(wf, -180, axis=1)                       # lon -179.5.. -> 0.5..
            a1 = d1[f].isel(time=0).values.astype(float)
            ok = np.isfinite(a1)
            m1 = (np.where(ok, a1, 0) * W1).sum() / (W1 * ok).sum()
            c1 = np.cos(np.deg2rad(E["lat"]))[:, None] * np.ones((1, 360))
            m1c = (np.where(ok, a1, 0) * c1).sum() / (c1 * ok).sum()
            r["conservation"][f] = {"mean_025": float(m025), "mean_1deg_block_weights": float(m1), "rel_diff": float(abs(m1 - m025) / abs(m025)),
                                    "mean_1deg_cos_centre_weights": float(m1c), "rel_diff_cos_centre": float(abs(m1c - m025) / abs(m025)), "passed": bool(abs(m1 - m025) / abs(m025) < 1e-6)}
            ok2 &= r["conservation"][f]["passed"]
        refs[ym] = r
    v["item1_hand_check_bands"] = {ym: r.get("band_hand_check", r) for ym, r in refs.items()}
    v["item2_conservation"] = {ym: r.get("conservation", r) for ym, r in refs.items()}
    # item 3: G44 step reproduced on its Aqua 20-40 N input through the same functions the CLARA series use
    I = g44.load_imager("myd08_m3", E["lat"], E["lon"])
    s = g44.field_series(E, I["day"], 20.0, 40.0, llat)
    st = g44.rel_step(s, g42.AFTER_Y)
    ref = json.loads((OUT / "g44" / "cover_imager_vs_lidar.json").read_text())["regions"]["20-40N"]["steps"]["aqua_day"]
    v["item3_g44_step_aqua_20_40N"] = {"rel_pct": st["rel_pct"], "rel_ci95": st["rel_ci95"], "committed_rel_pct": ref["rel_pct"], "committed_rel_ci95": ref["rel_ci95"],
                                      "rounded": [round(st["rel_pct"], 1), round(st["rel_ci95"], 1)], "passed": bool(abs(st["rel_pct"] - ref["rel_pct"]) < 1e-6 and abs(st["rel_ci95"] - ref["rel_ci95"]) < 1e-6
                                                                          and round(st["rel_pct"], 1) == -1.4 and round(st["rel_ci95"], 1) == 0.7)}
    ok3 = v["item3_g44_step_aqua_20_40N"]["passed"]
    # item 4: the stored CLARA fields: completeness, grid, plausibility, record status
    C, status, absent = load_clara(E)
    mean_cfc = float(np.nanmean(C["cfc"][:, np.abs(E["lat"]) < 60]))
    v["item4_data"] = {"months_present": len(status), "months_expected": len(M), "absent": absent, "record_status_counts": {str(k): int(sum(1 for x in status.values() if x == k)) for k in sorted(set(status.values()))},
                       "record_status_not_ok": {k: x for k, x in status.items() if x != 0}, "mean_cfc_60S_60N_percent": mean_cfc,
                       "plausible": bool(40 < mean_cfc < 90), "complete": bool(not absent)}
    ok4 = v["item4_data"]["plausible"] and v["item4_data"]["complete"]
    v["item5_decision_logic"] = logic_tests()
    v["passed"] = bool(ok1 and ok2 and ok3 and ok4 and v["item5_decision_logic"]["passed"])
    v["sub_passed"] = {"hand_check": bool(ok1), "conservation": bool(ok2), "g44_step": bool(ok3), "data": bool(ok4), "logic": v["item5_decision_logic"]["passed"]}
    return v


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    OD.mkdir(parents=True, exist_ok=True)
    if stage == "verify":
        v = verify()
        (OD / "verification.json").write_text(jd(v)); print(jd(v), flush=True)
        print("VERIFY PASSED" if v["passed"] else "VERIFY FAILED", flush=True)
    elif stage == "run":
        vf = OD / "verification.json"
        if not (vf.exists() and json.loads(vf.read_text()).get("passed")):
            raise SystemExit("verification not stored as passed: run the verify stage first")
        E = grid(); llat = lidar_lat()
        C, status, absent = load_clara(E)
        g44r = json.loads((OUT / "g44" / "cover_imager_vs_lidar.json").read_text())["regions"]
        res = {"definitions": {"before": BEFORE, "primary_after": PRIMARY_AFTER, "secondary_after": SECOND_AFTER, "primary_field": "cfc",
                               "relative_step": "100 x step of the monthly anomaly / mean of the raw series in 2007-2014 (g44.rel_step)", "nobs0_max": NOBS0_MAX, "drop_max": DROP_MAX, "low_limit_pct": LOW_LIMIT},
               "record_status_not_ok": {k: x for k, x in status.items() if x != 0}, "absent_months": absent, "bands": {}, "g44_reference": {}}
        for name, (lo, hi) in BANDS.items():
            R = analyse_band(name, lo, hi, E, C, llat)
            res["bands"][name] = R
            res["g44_reference"][name] = {k: g44r[name]["steps"][k] for k in ("aqua_day", "proxy_pooled", "ebaf_cldarea")}
            p = R["steps"]["primary_cfc_2017_2020"]
            print(f"[{name:8s}] cfc 2017-20 {p['rel_pct']:+.2f}+-{p['rel_ci95']:.2f} %  2017-22 {R['steps']['secondary_cfc_2017_2022']['rel_pct']:+.2f}+-{R['steps']['secondary_cfc_2017_2022']['rel_ci95']:.2f}  "
                  f"day {R['steps']['cfc_day_2017_2020']['rel_pct']:+.2f} night {R['steps']['cfc_night_2017_2020']['rel_pct']:+.2f}  -> {R['decision']} ({R['reading']})", flush=True)
        res["verification"] = json.loads(vf.read_text())
        (OD / "avhrr_cover.json").write_text(jd(res))
        runlog.write(OD, {"inputs": ["data/extract/clara_a3_cfc", "data/raw/era5_invariant/era5_lsm.nc", "outputs/g44/cover_imager_vs_lidar.json"]})
        print("wrote", OD / "avhrr_cover.json", flush=True)
    else:
        raise SystemExit("usage: g49_avhrr_cover.py verify|run")


if __name__ == "__main__":
    main()
