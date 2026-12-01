"""BSRN station-month radiation (PANGAEA, owner's token in .env as PANGAEA_TOKEN) -> monthly means of SWD (global shortwave down,
W m-2, 24-h mean over the minutes present) with coverage, one CSV per station; the raw monthly files are deleted after reduction.

Datasets are found with the PANGAEA search API ("Basic measurements of radiation at station <Name> (YYYY-MM)").
Usage: .venv/bin/python scripts/acquisition/fetch_bsrn.py "<Station name>" CODE [START_YEAR END_YEAR]
Output: data/extract/bsrn_monthly/<CODE>.csv (month, swd_mean, minutes_valid, minutes_total, doi); resumable.
"""
import csv, io, json, re, sys, time, urllib.parse, urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUTD = ROOT / "data" / "extract" / "bsrn_monthly"


def token():
    for line in (ROOT / ".env").read_text().splitlines():
        if line.startswith("PANGAEA_TOKEN="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("PANGAEA_TOKEN missing in .env")


def search(name):
    out, off = {}, 0
    while True:
        q = urllib.parse.quote(f'"Basic measurements of radiation at station {name}"')
        with urllib.request.urlopen(f"https://www.pangaea.de/advanced/search.php?q={q}&count=500&offset={off}", timeout=120) as r:
            d = json.load(r)
        for x in d["results"]:
            t = re.sub("<[^>]+>", "", x["html"])
            m = re.search(rf"at station {re.escape(name)}\s*\((\d{{4}})-(\d{{2}})\)", t)
            if m:
                out[f"{m[1]}-{m[2]}"] = x["URI"].replace("doi:", "")
        off += 500
        if off >= d.get("totalCount", 0):
            return out


def reduce(text):
    lines = text.splitlines()
    i = next(k for k, l in enumerate(lines) if l.startswith("*/"))
    hdr = lines[i + 1].split("\t")
    js = [k for k, h in enumerate(hdr) if h.startswith("SWD [W/m**2]")]
    if not js:                                    # month published without global SWD (direct and diffuse only): missing
        return float("nan"), 0, 0
    j = js[0]
    vals = []
    for l in lines[i + 2:]:
        p = l.split("\t")
        if len(p) > j:
            vals.append(float(p[j]) if p[j] not in ("", "NaN") else np.nan)
    v = np.array(vals, float)
    return float(np.nanmean(v)) if np.isfinite(v).any() else float("nan"), int(np.isfinite(v).sum()), int(v.size)


def main():
    name, code = sys.argv[1], sys.argv[2]
    y0, y1 = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (2000, 2026)
    OUTD.mkdir(parents=True, exist_ok=True)
    dest = OUTD / f"{code}.csv"
    done = {}
    if dest.exists():
        with open(dest) as f:
            done = {r["month"]: r for r in csv.DictReader(f)}
    sets = search(name)
    print(f"{name}: {len(sets)} station-month datasets found", flush=True)
    tok = token()
    for mon in sorted(sets):
        if mon in done or not (y0 <= int(mon[:4]) <= y1):
            continue
        url = f"https://doi.pangaea.de/{sets[mon]}?format=textfile"
        for a in range(4):
            try:
                req = urllib.request.Request(url, headers={"Authorization": f"Bearer {tok}"})
                with urllib.request.urlopen(req, timeout=300) as r:
                    txt = r.read().decode("utf-8", "replace")
                m, nv, _ = reduce(txt)
                nt = pd.Period(mon, "M").days_in_month * 1440          # calendar minutes (fix 2026-11-24: was the rows present)
                done[mon] = {"month": mon, "swd_mean": m, "minutes_valid": nv, "minutes_total": nt, "doi": sets[mon]}
                break
            except Exception as e:  # noqa
                if a == 3:
                    print(f"{mon} failed: {type(e).__name__}: {str(e)[:100]}", flush=True)
                time.sleep(10 * (a + 1))
        with open(dest, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["month", "swd_mean", "minutes_valid", "minutes_total", "doi"])
            w.writeheader(); [w.writerow(done[k]) for k in sorted(done)]
        if mon in done:
            print(mon, round(done[mon]["swd_mean"], 1), done[mon]["minutes_valid"], flush=True)


if __name__ == "__main__":
    main()
