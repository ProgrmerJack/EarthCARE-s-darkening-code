"""Audit every extract directory: files open, match MANIFEST.json, and cover their months without gaps.

For SSF footprint extracts, also counts empty granules (no footprint passed the selection) and footprints per class.
Usage: python tools/audit_extracts.py [DATASET ...]   (default: every directory under data/extract)
Output: outputs/logs/audit_extracts.json, and a one-line summary per dataset on stdout.
"""
import json, re, sys
from concurrent.futures import ProcessPoolExecutor

import netCDF4
import pandas as pd

from darkening.config import ROOT

EX = ROOT / "data" / "extract"


def check(path):
    try:
        with netCDF4.Dataset(path) as d:
            nfp = d.dimensions["fp"].size if "fp" in d.dimensions else None
            nlow = int((d["cls"][:] == 1).sum()) if nfp else 0
            return path.name, "ok", int(getattr(d, "empty", 0)), nfp, nlow
    except Exception as e:
        return path.name, repr(e)[:120], None, None, None


def audit(name):
    d = EX / name
    files = sorted(d.glob("*.nc"))
    manifest = json.loads((d / "MANIFEST.json").read_text()) if (d / "MANIFEST.json").exists() else {}
    if not files:                                   # e.g. an acquisition that has not written its first file yet
        return {"n_files": 0, "n_manifest": len(manifest), "unreadable": [], "first": "-", "last": "-", "n_months": 0,
                "missing_months": [], "extra_tmp_files": sorted(p.name for p in d.iterdir() if p.suffix == ".part")}
    with ProcessPoolExecutor(4) as ex:
        res = list(ex.map(check, files, chunksize=32))
    bad = [r for r in res if r[1] != "ok"]
    # date key: YYYYMM[DD[HH]] (most extracts) or YYYY-MM[-DD] (cuon_t700, earthcare_bmrad), normalised to digits;
    # an extract of undated files (e.g. iap_ohc, one series) gets the file checks only
    m = [re.search(r"_(\d{6,10}|\d{4}-\d{2}(?:-\d{2})?)\.nc$", r[0]) for r in res]
    if not all(m):
        return {"n_files": len(files), "n_manifest": len(manifest), "unreadable": bad, "first": "undated", "last": "-",
                "n_months": 0, "missing_months": [], "extra_tmp_files": sorted(p.name for p in d.iterdir() if p.suffix == ".part")}
    keys = sorted(x.group(1).replace("-", "") for x in m)
    months = sorted({k[:6] for k in keys})
    full = pd.period_range(f"{months[0][:4]}-{months[0][4:]}", f"{months[-1][:4]}-{months[-1][4:]}", freq="M").strftime("%Y%m")
    out = {"n_files": len(files), "n_manifest": len(manifest), "unreadable": bad, "first": months[0], "last": months[-1],
           "n_months": len(months), "missing_months": sorted(set(full) - set(months)),
           "extra_tmp_files": sorted(p.name for p in d.iterdir() if p.suffix == ".part")}
    if name.startswith("ssf"):
        per_month = pd.Series([k[:6] for k in keys]).value_counts()
        out.update(empty_granules=sum(1 for r in res if r[2]), footprints=sum(r[3] or 0 for r in res),
                   low_footprints=sum(r[4] or 0 for r in res),
                   granules_per_month={"min": int(per_month.min()), "median": int(per_month.median()), "max": int(per_month.max())})
    return out


def main():
    names = sys.argv[1:] or sorted(p.name for p in EX.iterdir() if p.is_dir())
    report = {}
    for n in names:
        r = report[n] = audit(n)
        extra = (f" | empty {r['empty_granules']}, footprints {r['footprints'] / 1e6:.2f} M (low {r['low_footprints'] / 1e6:.2f} M),"
                 f" granules/month {r['granules_per_month']}") if "footprints" in r else ""
        print(f"{n:14s} {r['first']}-{r['last']} months {r['n_months']} missing {len(r['missing_months'])} {r['missing_months'][:6]}"
              f" | files {r['n_files']} manifest {r['n_manifest']} unreadable {len(r['unreadable'])} tmp {len(r['extra_tmp_files'])}{extra}",
              flush=True)
    (ROOT / "outputs" / "logs" / "audit_extracts.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
