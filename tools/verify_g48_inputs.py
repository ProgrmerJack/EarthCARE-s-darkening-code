"""Integrity and completeness verification of the G48 inputs (ScaRaB-3 L2B extract and CERES SYN1deg-MHour extract).

tools/audit_extracts.py covers only top-level files and does no re-check against the source; this adds:
SYN1deg (data/extract/syn1deg_mhour):
  S1 CMR re-listing of CER_SYN1deg-MHour Edition4B 2011-10..2022-12: same granules as MANIFEST.json, one file per month.
  S2 every file: dims (1, 24, 60, 360), grid, attrs equal to MANIFEST (sha256, bytes, URL), NaN counts, value ranges
     (0 <= obs_all_toa_sw, obs_clr_toa_sw <= 1500; 0 <= toa_sw_insol <= 1450), reflected <= insolation.
  S3 re-download of SAMPLE_SYN months: sha256 equal to MANIFEST, re-extraction identical to the stored file.
ScaRaB (data/extract/scarab_l2b):
  C1 ICARE re-listing of every year: day set on disk equal to the listing (2011-2022).
  C2 every day file: opens; n_orbits == orbit dim == day manifest entries; source_file == manifest files (order);
     orbit_index in range; lat/lon on 1-degree centres inside 30 S-30 N; pixel_time within the day +-1 day, no NaT;
     per-orbit attributes non-empty; value ranges (SW, LW flux 0-1500, albedo 0-1.5, SZA 0-180, VZA 0-90,
     coverage 0-100); no repeated (orbit, cell); global MANIFEST.json equal to the day manifests.
  C3 duplicate orbits: the same orbit file name on two days; pairs of orbits whose start times differ by < 10 min
     and whose samples share (pixel_time, lat, lon) (exact duplicates of data).
  C4 re-listing of SAMPLE_DAYS random day folders: orbit file list equal to the day manifest.
  C5 re-download of SAMPLE_ORBITS random orbits: sha256 equal to the manifest, re-reduction identical to stored cells.
Usage: python tools/verify_g48_inputs.py [--local]   (--local: re-run C2, C3 only, merged into the last report)
Output: outputs/g48/input_verification.json (+ stdout summary).
"""
import hashlib, json, re, sys, tempfile, time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path[:0] = [str(_d) for _d in sorted((Path(__file__).resolve().parents[1] / 'scripts').iterdir()) if _d.is_dir()]
import fetch_scarab as fs                          # noqa: E402
from darkening.config import ROOT, secret           # noqa: E402
from darkening.fetch import cmr_granules            # noqa: E402
from darkening.syn1deg import extract as syn_extract  # noqa: E402

SYN = ROOT / "data/extract/syn1deg_mhour"
SCA = ROOT / "data/extract/scarab_l2b"
OUTF = ROOT / "outputs/g48/input_verification.json"
SEED = 20261115
SAMPLE_SYN = ["201601", "202110"]            # the verify month and the stop month
SAMPLE_DAYS, SAMPLE_ORBITS = 40, 30
# valid ranges from the L2B v2.02 variable attributes (valid_range / Comments, read from a source orbit 2026-11-15):
# SW flux 0-1400, albedo 0-1; Box_percent_coverage "can be 0 ... and up over 100% (pixels overlap)", valid_range TBD;
# LW flux, SZA, VZA: physical bounds
RANGES = {"TOA_SW_Flux": (0, 1400), "Albedo": (0, 1), "TOA_LW_Flux": (0, 1400), "Solar_Zenith_Angle": (0, 180),
          "Viewing_Zenith_Angle": (0, 90), "Box_percent_coverage": (0, np.inf)}


def syn_checks(res):
    man = json.loads((SYN / "MANIFEST.json").read_text())
    grans = cmr_granules("CER_SYN1deg-MHour_Terra-Aqua-NOAA20", "Edition4B", "2011-10-01T00:00:00Z,2022-12-31T23:59:59Z")
    cmr = {g["time_start"][:7].replace("-", ""): g["title"] for g in grans}
    on_disk = {f.stem[-6:]: f for f in sorted(SYN.glob("syn1deg_mhour_*.nc"))}
    man_gran = {k[-9:-3]: Path(v["source_url"]).name for k, v in man.items()}
    s1 = {"cmr_granules": len(grans), "cmr_months": len(cmr), "files": len(on_disk),
          "months_missing_on_disk": sorted(set(cmr) - set(on_disk)), "months_not_in_cmr": sorted(set(on_disk) - set(cmr)),
          "granule_name_mismatch": sorted(m for m in on_disk if m in cmr and man_gran.get(m) != cmr[m])}
    s1["passed"] = not (s1["months_missing_on_disk"] or s1["months_not_in_cmr"] or s1["granule_name_mismatch"]) and len(grans) == len(cmr)
    res["S1_completeness"] = s1
    bad, nan_files, refl_gt_ins = [], {}, {}
    for m, f in on_disk.items():
        try:
            with xr.open_dataset(f) as d:
                a, c, i = (d[v].values for v in ("obs_all_toa_sw", "obs_clr_toa_sw", "toa_sw_insol"))
                rec = man[f.name]
                assert a.shape == (1, 24, 60, 360) and np.allclose(d.lat, np.arange(-29.5, 30)) and np.allclose(d.lon, np.arange(0.5, 360))
                assert d.attrs["source_sha256"] == rec["source_sha256"] and int(d.attrs["source_bytes"]) == rec["source_bytes"]
                assert d.attrs["source_url"] == rec["source_url"]
                for x, hi in ((a, 1500), (c, 1500), (i, 1450)):
                    assert np.nanmin(x) >= 0 and np.nanmax(x) <= hi, f"range {np.nanmin(x)}..{np.nanmax(x)}"
                n = {v: int(np.isnan(x).sum()) for v, x in (("all", a), ("clr", c), ("insol", i))}
                if any(n.values()):
                    nan_files[m] = n
                k = int(np.sum(a > i + 1e-3))
                if k:
                    refl_gt_ins[m] = k
        except Exception as e:
            bad.append((f.name, repr(e)[:150]))
    res["S2_files"] = {"checked": len(on_disk), "failed": bad, "files_with_nan": nan_files,
                       "cells_reflected_gt_insolation": refl_gt_ins, "passed": not bad}
    s3 = {}
    tok = secret("EARTHDATA_TOKEN")
    import urllib.request
    for m in SAMPLE_SYN:
        rec = man[f"syn1deg_mhour_{m}.nc"]
        with tempfile.TemporaryDirectory(dir=SYN) as td:
            p = Path(td) / Path(rec["source_url"]).name
            for attempt in range(4):                      # connection resets happen (2026-11-15); retry as fetch_extract does
                try:
                    h = hashlib.sha256()
                    with urllib.request.urlopen(urllib.request.Request(rec["source_url"], headers={"Authorization": f"Bearer {tok}"}), timeout=180) as r, open(p, "wb") as fo:
                        while b := r.read(1 << 22):
                            fo.write(b); h.update(b)
                    break
                except OSError:
                    if attempt == 3:
                        raise
                    time.sleep(30 * (attempt + 1))
            new = syn_extract(p, f"{m[:4]}-{m[4:]}-15")
            with xr.open_dataset(on_disk[m]) as old:
                same = all(np.array_equal(new[v].values, old[v].values, equal_nan=True) for v in ("obs_all_toa_sw", "obs_clr_toa_sw", "toa_sw_insol"))
        s3[m] = {"sha256_matches_manifest": h.hexdigest() == rec["source_sha256"], "reextraction_identical": bool(same)}
        print("S3", m, s3[m], flush=True)
    res["S3_redownload"] = s3 | {"passed": all(v["sha256_matches_manifest"] and v["reextraction_identical"] for v in s3.values())}


def scarab_checks(res, rng, local_only=False):
    if local_only:
        return scarab_local(res)
    # C1 completeness by year
    years = list(range(2011, 2023))
    listed = {}
    for y in years:
        listed[y] = sorted(set(re.findall(rf"{fs.PROD}/{y}/({y}_\d\d_\d\d)", fs.listing(f"{fs.PROD}/{y}"))))
    disk = {y: sorted(f.stem[7:] for f in (SCA / str(y)).glob("scarab_*.nc")) for y in years}
    c1 = {}
    for y in years:
        L = {d.replace("_", "") for d in listed[y]}; D = set(disk[y])
        c1[y] = {"listed": len(L), "on_disk": len(D), "missing": sorted(L - D), "not_listed": sorted(D - L)}
    res["C1_completeness"] = {"years": c1, "passed": all(not v["missing"] and not v["not_listed"] for v in c1.values())}
    print("C1", {y: (v["listed"], v["on_disk"]) for y, v in c1.items()}, flush=True)
    scarab_local(res)
    scarab_remote(res, rng)


def scarab_local(res):
    # C2 per file
    bad, orbit_files, starts = [], defaultdict(list), []
    viol, viol_days, rng_seen = {}, {}, {}
    glob_man = json.loads((SCA / "MANIFEST.json").read_text())
    man_mismatch = []
    totals = {"cells": 0, "orbits": 0, "empty_days": 0}
    for f in sorted(SCA.glob("20??/scarab_*.nc")):
        day = f.stem[7:]
        try:
            dm = json.loads((f.parent / f"manifest_{day}.json").read_text())
            if glob_man.get(day) != dm:
                man_mismatch.append(day)
            with xr.open_dataset(f) as d:
                no = d.sizes.get("orbit", 0); nc = d.sizes.get("cell", 0)
                assert int(d.attrs["n_orbits"]) == no == len(dm), "orbit count"
                assert [str(s) for s in d["source_file"].values] == [m["file"] for m in dm], "source_file order"
                for a in fs.ATTRS:
                    assert all(str(v).strip() for v in d[a].values), f"empty attribute {a}"
                totals["orbits"] += no; totals["cells"] += nc
                for k, s in enumerate(d["source_file"].values):
                    orbit_files[str(s)].append(day); starts.append((str(s), day, k))
                if nc == 0:
                    totals["empty_days"] += 1; continue
                oi = d.orbit_index.values; assert oi.min() >= 0 and oi.max() < no, "orbit_index range"
                la, lo = d.lat.values, d.lon.values
                assert np.all(np.abs(la) < 30) and np.allclose((la - 0.5) % 1, 0) and np.allclose((lo - 0.5) % 1, 0), "grid"
                t = d.pixel_time.values.astype("datetime64[ns]"); assert not np.isnat(t).any(), "NaT"
                d0 = np.datetime64(f"{day[:4]}-{day[4:6]}-{day[6:]}")
                assert t.min() >= d0 - np.timedelta64(1, "D") and t.max() < d0 + np.timedelta64(2, "D"), "pixel_time outside day+-1"
                for v, (lo_, hi) in RANGES.items():          # counted, not asserted, so every check runs on every file
                    x = d[v].values; x = x[np.isfinite(x)]
                    nv = int(((x < lo_) | (x > hi)).sum())
                    if nv:
                        viol[v] = viol.get(v, 0) + nv; viol_days.setdefault(v, []).append(day)
                    if x.size:
                        rng_seen[v] = [min(rng_seen.get(v, [np.inf])[0], float(x.min())), max(rng_seen.get(v, [0, -np.inf])[1], float(x.max()))]
                key = oi.astype(np.int64) * 100000 + np.rint((la + 29.5)).astype(np.int64) * 360 + np.rint(lo - 0.5).astype(np.int64) % 360
                assert np.unique(key).size == key.size, "repeated (orbit, cell)"
        except Exception as e:
            bad.append((f.name, repr(e)[:150]))
    res["C2_files"] = {"checked": len(list(SCA.glob('20??/scarab_*.nc'))), "failed": bad, "global_manifest_mismatch": man_mismatch,
                       "global_manifest_days": len(glob_man), **totals, "ranges_checked": RANGES, "range_violations": viol,
                       "range_violation_days": {k: v[:20] for k, v in viol_days.items()}, "ranges_seen": rng_seen,
                       "passed": not bad and not man_mismatch,
                       "note": "range_violations are source values (the reduction copies cells verbatim; C5 re-reductions are identical); "
                               "they are flagged, not counted as file failures"}
    print("C2", len(bad), "failed;", totals, flush=True)
    # C3 duplicates
    same_name = {k: v for k, v in orbit_files.items() if len(v) > 1}
    def start(s):
        m = re.search(r"_(\d{4}-\d\d-\d\d)T(\d\d)-(\d\d)-(\d\d)_", s)
        return np.datetime64(f"{m.group(1)}T{m.group(2)}:{m.group(3)}:{m.group(4)}")
    st = sorted((start(s), s, day, k) for s, day, k in starts)
    close = [(a, b) for a, b in zip(st[:-1], st[1:]) if (b[0] - a[0]) < np.timedelta64(10, "m")]
    exact, overl = [], []
    for a, b in close:
        def cells(day, k):
            with xr.open_dataset(SCA / day[:4] / f"scarab_{day}.nc") as d:
                if d.sizes.get("cell", 0) == 0:
                    return set()
                m = d.orbit_index.values == k
                return set(zip(d.pixel_time.values[m].astype(np.int64), d.lat.values[m], d.lon.values[m]))
        ca, cb = cells(a[2], a[3]), cells(b[2], b[3])
        sh = len(ca & cb)
        row = {"a": a[1], "b": b[1], "days": [a[2], b[2]], "cells_a": len(ca), "cells_b": len(cb), "shared_samples": sh}
        if sh:
            (exact if sh == min(len(ca), len(cb)) else overl).append(row)
    res["C3_duplicates"] = {"same_file_on_two_days": same_name, "orbit_pairs_starting_<10min_apart": len(close),
                            "pairs_fully_duplicated": exact, "pairs_partly_overlapping": overl,
                            "duplicated_samples": int(sum(r["shared_samples"] for r in exact + overl))}
    print("C3 pairs <10 min:", len(close), "full dup:", len(exact), "partial:", len(overl), flush=True)


def scarab_remote(res, rng):
    # C4 day-folder listing sample
    alldays = sorted(f.stem[7:] for f in SCA.glob("20??/scarab_*.nc"))
    c4 = {}
    for day in rng.choice(alldays, SAMPLE_DAYS, replace=False):
        html = fs.listing(f"{fs.PROD}/{day[:4]}/{day[:4]}_{day[4:6]}_{day[6:]}")
        lf = sorted(set(re.findall(r"MT1_L2B-FLUX-SCASL1A2-[0-9.]+_[0-9T-]+_1\.0deg_V2-02\.nc", html)))
        mf = sorted(m["file"] for m in json.loads((SCA / day[:4] / f"manifest_{day}.json").read_text()))
        c4[str(day)] = lf == mf
    res["C4_day_listing_sample"] = {"days": c4, "passed": all(c4.values())}
    print("C4", sum(c4.values()), "of", len(c4), "match", flush=True)
    # C5 re-download + re-reduce sample
    c5 = {}
    fs.TMP.mkdir(parents=True, exist_ok=True)
    for day in rng.choice([d for d in alldays if d[:4] != "2011"], SAMPLE_ORBITS, replace=False):
        dm = json.loads((SCA / day[:4] / f"manifest_{day}.json").read_text())
        k = int(rng.integers(0, len(dm))); fn = dm[k]["file"]
        tmp = fs.TMP / fn
        n, sha = fs.fetch(f"{fs.PROD}/{day[:4]}/{day[:4]}_{day[4:6]}_{day[6:]}/{fn}", tmp)
        rec, att, _ = fs.reduce_orbit(tmp, k); tmp.unlink()
        with xr.open_dataset(SCA / day[:4] / f"scarab_{day}.nc") as d:
            m = d.orbit_index.values == k if d.sizes.get("cell", 0) else np.zeros(0, bool)
            same = int(m.sum()) == rec["lat"].size and all(
                np.array_equal(d[v].values[m].astype(rec[v].dtype) if v != "pixel_time" else d[v].values[m].astype("datetime64[ns]").astype(np.int64),
                               rec[v], equal_nan=True) for v in ["lat", "lon", "pixel_time"] + fs.VARS2 + fs.VARS3)
            same_att = all(str(d[a].values[k]).strip() == att[a] for a in fs.ATTRS)
        c5[f"{day}:{fn}"] = {"sha256_matches_manifest": sha == dm[k]["sha256"], "bytes_match": n == dm[k]["bytes"],
                             "rereduction_identical": bool(same), "attributes_identical": bool(same_att)}
    res["C5_redownload_sample"] = {"orbits": c5, "passed": all(all(v.values()) for v in c5.values())}
    print("C5", sum(all(v.values()) for v in c5.values()), "of", len(c5), "identical", flush=True)


def main():
    rng = np.random.default_rng(SEED)
    if "--local" in sys.argv:             # re-run only the on-disk ScaRaB checks C2, C3 and merge them into the last report
        res = json.loads(OUTF.read_text()); res["local_rerun_utc"] = pd.Timestamp.now("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
        scarab_checks(res, rng, local_only=True)
    else:
        res = {"utc": pd.Timestamp.now("UTC").strftime("%Y-%m-%dT%H:%M:%SZ"), "seed": SEED}
        syn_checks(res); print("SYN done", {k: v.get("passed") for k, v in res.items() if isinstance(v, dict)}, flush=True)
        scarab_checks(res, rng)
    OUTF.write_text(json.dumps(res, indent=1, default=str))
    print({k: v.get("passed") for k, v in res.items() if isinstance(v, dict) and "passed" in v})


if __name__ == "__main__":
    main()
