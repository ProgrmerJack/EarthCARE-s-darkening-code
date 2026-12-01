"""Archive data extracts and versioned source snapshots to Zenodo draft records, for reviewer reproduction.

Constraints measured in the cloud container (2026-10-29):
  - Zenodo ingests ~70 kB/s per upload connection; throughput scales with parallel connections.
  - The container's network proxy periodically drains its egress tunnels and the container restarts every ~40-50 min, killing any
    upload in flight. Zenodo has no resumable upload for this storage class (multipart init returns 403).
So data are cut into small parts (PART_BYTES, ~12 min each at the measured rate), each uploaded in one PUT:
  - a directory -> standalone tar files of consecutive (sorted) files: NAME.partKKKofNNN.tar
  - a single large file -> byte ranges: NAME.partKKKofNNN.bin (restore: cat the parts in order)
Zenodo allows 100 files per record, so parts fill draft records in order (PER_RECORD each, leaving room for the
README, SHA256SUMS and restore script that go into every record). A part keeps its record once uploaded.
Tars are deterministic (sorted names, fixed mtime/owner, GNU format): pass 1 measures size + md5 + sha256 without a
local copy (the disk is near full), pass 2 streams the same bytes and must reproduce the md5, which Zenodo's returned
checksum must also match. Parts already uploaded with the same md5 are skipped, so a killed run resumes.
Live state and checksums: docs/zenodo_deposition.json (gitignored, rewritten after every part); `finalize` commits a
snapshot as docs/zenodo/deposition.json (no secrets).

Usage:
  python tools/zenodo_archive.py upload NAME=PATH [NAME=PATH ...] [--jobs 32]   # PATH: a directory or one file
  python tools/zenodo_archive.py finalize      # superseded drafts only (refuses once the two-record snapshot is in docs/zenodo/)
  python tools/zenodo_archive.py status | metadata
  python tools/zenodo_archive.py main | jra3q    # the two current records (RECORDS): upload, own state file, README, SHA256SUMS
  python tools/zenodo_archive.py main-add      # add the open-licence public records (PUBLIC_RECORDS) to the main record
  python tools/zenodo_archive.py snapshot [--upload-readme]   # docs/zenodo/ restore snapshot + record READMEs (licence, citation)
  python tools/zenodo_archive.py recmeta         # rewrite the two records' metadata (description, licence, citation); files untouched
Publishing is deliberately not automated (public and irreversible): publish in the Zenodo web UI.
"""
import hashlib, json, os, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from darkening.config import ROOT, secret

API = "https://zenodo.org/api/deposit/depositions"
STATE = ROOT / "docs" / "zenodo_deposition.json"
PART_BYTES = int(os.environ.get("ZENODO_PART_MB", "60")) * 1_000_000   # 60 MB for the cloud container; larger on a stable link
PER_RECORD = 96
RATE = float(os.environ.get("ZENODO_RATE", "70000")) or None   # bytes/s per connection pacing for the container proxy; 0 = unpaced
TAR = ["tar", "--format=gnu", "--mtime=2026-10-29 00:00Z", "--owner=0", "--group=0", "--numeric-owner",
       "--mode=u+rw,go+r", "--no-recursion", "-cf", "-"]
LOCK = threading.Lock()

TITLE = "Earth's 21st-century darkening, forcing versus feedback: satellite and reanalysis extracts for reproduction"
METADATA = {
    "upload_type": "dataset",
    "description": (
        "<p>Data extracts and versioned source snapshots used by the analysis code at "
        "https://github.com/ProgrmerJack/EarthCARE-s-darkening (study of how much of the 21st-century trend in "
        "absorbed shortwave radiation is aerosol forcing and how much is cloud feedback).</p>"
        "<p>Granule-heavy NASA products were streamed and reduced to the variables the analysis uses; every extract "
        "file carries the source granule name, URL and sha256 in its attributes and in the MANIFEST.json of its "
        "directory, so each extract can be re-derived with scripts/acquisition/fetch_extract.py. Monthly-updated products "
        "(CERES EBAF, NOAA OISST) are archived as downloaded because the provider files are overwritten each month.</p>"
        "<p>The archive is split into parts of at most 60 MB spread over several records (Zenodo allows 100 files per "
        "record). Restore: download every file of every record listed in README.md into one directory and run "
        "<code>bash zenodo_restore.sh DIR</code> from the repository root; files land in data/extract/&lt;dataset&gt;/ "
        "and data/raw/&lt;source&gt;/ as the scripts expect, and every part and reassembled file is checked against "
        "SHA256SUMS.</p>"
        "<p>Sources and licences: CERES (NASA LaRC ASDC), MODIS MYD08_M3 C6.1 (NASA LAADS), MERRA-2 (NASA GMAO/GES DISC), "
        "NOAA OISST v2.1 (NOAA PSL), ERA5 (Copernicus Climate Change Service, Copernicus licence; contains modified "
        "Copernicus Climate Change Service information). Users should cite the original data products.</p>"),
    "creators": [{"name": "Ashuraliyev, Abduxoliq", "affiliation": "Independent researcher, Tashkent, Uzbekistan",
                  "orcid": "0009-0003-5482-5526"}],
    "access_right": "open",
    "license": "cc-by-4.0",
    "keywords": ["Earth energy imbalance", "shortwave radiation", "cloud feedback", "aerosol forcing", "CERES",
                 "FluxByCldTyp", "SSF", "MODIS", "MERRA-2", "ERA5", "EBAF", "low clouds"],
    "related_identifiers": [{"identifier": "https://github.com/ProgrmerJack/EarthCARE-s-darkening",
                             "relation": "isSupplementTo", "scheme": "url"}],
}


def _h():
    return {"Authorization": f"Bearer {secret('ZENODO_API_TOKEN')}"}


def _state():
    s = json.loads(STATE.read_text()) if STATE.exists() else {}
    s.setdefault("records", []); s.setdefault("parts", {})
    return s


def _save(s):
    STATE.write_text(json.dumps(s, indent=1) + "\n")


def _remote(rec):
    r = requests.get(f"{API}/{rec['id']}", headers=_h(), timeout=120); r.raise_for_status()
    return {f["filename"]: f["checksum"].removeprefix("md5:") for f in r.json()["files"]}


def _new_record(s):
    md = {**METADATA, "title": f"{TITLE} (archive {len(s['records']) + 1})", "prereserve_doi": True}
    r = requests.post(API, headers=_h(), json={"metadata": md}, timeout=120); r.raise_for_status()
    d = r.json()
    rec = {"id": d["id"], "bucket": d["links"]["bucket"], "html": d["links"]["html"],
           "reserved_doi": d["metadata"].get("prereserve_doi", {}).get("doi")}
    s["records"].append(rec); _save(s)
    print("created draft record", rec["id"], rec["reserved_doi"], flush=True)
    return rec


def _assign(s, parts):
    """Record index for every part: kept if already assigned, else the first record with a free slot."""
    used = [sum(1 for p in s["parts"].values() if p.get("record") == i) for i in range(len(s["records"]))]
    for p in parts:
        if p["name"] in s["parts"] and "record" in s["parts"][p["name"]]:
            p["record"] = s["parts"][p["name"]]["record"]; continue
        i = next((i for i, u in enumerate(used) if u < PER_RECORD), None)
        if i is None:
            _new_record(s); used.append(0); i = len(used) - 1
        p["record"] = i; used[i] += 1
        s["parts"][p["name"]] = {"record": i, "pending": True}
    _save(s)


def metadata():
    s = _state(); n = len(s["records"])
    for i, rec in enumerate(s["records"]):
        siblings = [{"identifier": r["reserved_doi"], "relation": "references", "scheme": "doi"}
                    for j, r in enumerate(s["records"]) if j != i]
        md = {**METADATA, "title": f"{TITLE} (archive {i + 1} of {n})", "doi": rec["reserved_doi"],
              "related_identifiers": METADATA["related_identifiers"] + siblings}
        r = requests.put(f"{API}/{rec['id']}", headers=_h(), json={"metadata": md}, timeout=120); r.raise_for_status()
    print(f"metadata updated on {n} records")


class _Source:
    """File-like, hashing, known-length view of one part: a tar of `members` or a byte range of one file."""

    def __init__(self, part, length=None, rate=None):
        self.len, self.n, self.md5, self.sha, self.proc = length, 0, hashlib.md5(), hashlib.sha256(), None
        self.rate, self.t0 = rate, time.time()
        if part["kind"] == "tar":
            self.proc = subprocess.Popen(TAR + part["members"], cwd=ROOT, stdout=subprocess.PIPE)
            self.f, self.left = self.proc.stdout, None
        else:
            self.f = open(ROOT / part["file"], "rb"); self.f.seek(part["offset"]); self.left = part["size"]

    def read(self, k=-1):
        k = 1 << 20 if k is None or k < 0 else max(k, 1 << 16)
        if self.rate:                    # pace to the relay's drain rate: a deep queue starves the tunnel and it is closed
            k = 1 << 16
            wait = self.n / self.rate - (time.time() - self.t0)
            if wait > 0:
                time.sleep(wait)
        if self.left is not None:
            k = min(k, self.left)
        b = self.f.read(k) if k else b""
        if self.left is not None:
            self.left -= len(b)
        self.n += len(b); self.md5.update(b); self.sha.update(b)
        return b

    def close(self, check=True):
        self.f.close()
        if self.proc and self.proc.wait() and check:
            raise RuntimeError("tar failed")


def _measure(part):
    src = _Source(part)
    while src.read():
        pass
    src.close()
    return src.n, src.md5.hexdigest(), src.sha.hexdigest()


def plan(name, path):
    """Deterministic list of parts for a directory (file-subset tars) or a single file (byte ranges)."""
    p = ROOT / path
    if p.is_file():
        size = p.stat().st_size; n = -(-size // PART_BYTES)
        return [{"name": f"{name}.part{k + 1:03d}of{n:03d}.bin", "kind": "range", "file": path, "offset": k * PART_BYTES,
                 "size": min(PART_BYTES, size - k * PART_BYTES), "restore_to": path} for k in range(n)]
    files = sorted(f for f in p.rglob("*") if f.is_file() and not f.name.endswith(".part"))
    groups, cur, cur_b = [], [], 0
    for f in files:
        b = f.stat().st_size
        if cur and cur_b + b > PART_BYTES:
            groups.append(cur); cur, cur_b = [], 0
        cur.append(str(f.relative_to(ROOT))); cur_b += b
    groups.append(cur)
    n = len(groups)
    return [{"name": f"{name}.part{k + 1:03d}of{n:03d}.tar", "kind": "tar", "members": g} for k, g in enumerate(groups)]


def plan_multi(name, paths):
    """Deterministic tar parts over the files of several directories (sorted by path), each part up to PART_BYTES (a single file
    larger than that is its own part). Used for the consolidated archive, where per-directory parts would exceed 100 files."""
    files = sorted(f for p in paths for f in ([ROOT / p] if (ROOT / p).is_file() else (ROOT / p).rglob("*"))
                   if f.is_file() and not f.name.endswith(".part") and "__pycache__" not in f.parts)
    groups, cur, cur_b = [], [], 0
    for f in files:
        b = f.stat().st_size
        if cur and cur_b + b > PART_BYTES:
            groups.append(cur); cur, cur_b = [], 0
        cur.append(str(f.relative_to(ROOT))); cur_b += b
    groups.append(cur)
    n = len(groups)
    return [{"name": f"{name}.part{k + 1:03d}of{n:03d}.tar", "kind": "tar", "members": g} for k, g in enumerate(groups)]


# Inputs that are open-licence records of their own, added to the main record (group `public_records`) so that the code repository and
# the two records suffice: Kramer et al. kernel decomposition (CC BY 4.0), Zelinka et al. CCF code (BSD-3; LICENSE inside the zip),
# Myhre et al. 2025 Fig. 3b,c (CC BY 4.0), RHARM subset (CC BY 4.0). Uploaded 2026-12-01 with ZENODO_PART_MB=2000 (three parts).
PUBLIC_RECORDS = ["data/raw/kramer_kernel_decomp", "data/raw/myhre2025", "data/raw/rharm_zenodo",
                  "data/raw/zelinka_ccf/CCF_analysis-v1.0.zip", "data/raw/zelinka_ccf/MANIFEST.json"]


def _upload_part(s, part, remote, delay=0):
    time.sleep(delay)                    # stagger the first wave of requests (Zenodo answers bursts with 429)
    rec = s["records"][part["record"]]
    n, md5, sha = _measure(part)
    if remote[part["record"]].get(part["name"]) != md5:
        for attempt in range(8):
            src = _Source(part, n, RATE)
            try:
                try:
                    r = requests.put(f"{rec['bucket']}/{part['name']}", data=src, timeout=(600, 3600),
                                     headers={**_h(), "Content-Length": str(n), "Content-Type": "application/octet-stream"})
                finally:
                    src.close(check=False)
                r.raise_for_status()
                got = r.json().get("checksum", "").removeprefix("md5:")
                if src.n == n and src.md5.hexdigest() == md5 and got == md5:
                    break
                print(f"{part['name']}: checksum mismatch (local {md5}, zenodo {got}), retrying", flush=True)
            except (requests.RequestException, RuntimeError) as e:
                print(f"{part['name']}: attempt {attempt + 1} failed: {type(e).__name__}", flush=True)
                time.sleep(30 * (attempt + 1))                # also covers Zenodo 429 rate limiting
        else:
            raise RuntimeError(f"{part['name']}: upload failed 8 times")
    entry = {k: v for k, v in part.items() if k != "name"}
    entry.update(bytes=n, md5=md5, sha256=sha)
    with LOCK:
        st = _state(); st["parts"][part["name"]] = entry; _save(st)
    print(f"{part['name']}: ok ({n / 1e6:.0f} MB) -> record {part['record'] + 1}", flush=True)


def upload(groups, jobs, skip=()):
    """groups: list of (NAME, PATH) in priority order; all parts go through one pool of `jobs` connections.
    skip: part names never to upload (e.g. a single-file tar too large to finish through the proxy, archived instead as
    byte-range parts of a single-file group); a skipped part that was only assigned (pending) is dropped from the state."""
    s = _state()
    for _, path in groups:
        if not (ROOT / path).exists():
            sys.exit(f"missing {path}")
    parts = [p for name, path in groups for p in plan(name, path) if p["name"] not in skip]
    for n in skip:
        if s["parts"].get(n, {}).get("pending"):
            del s["parts"][n]
    _save(s)
    _assign(s, parts)
    remote = [_remote(r) for r in s["records"]]
    todo = [p for p in parts if s["parts"][p["name"]].get("pending") or remote[p["record"]].get(p["name"]) is None]
    print(f"{len(groups)} groups, {len(parts)} parts ({len(todo)} to upload) over {len(s['records'])} records, "
          f"{jobs} parallel", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(jobs) as ex:
        futs = [ex.submit(_upload_part, s, p, remote, 2 * i if i < jobs else 0) for i, p in enumerate(todo)]
        errs = [f.exception() for f in futs if f.exception()]
    print(f"done in {(time.time() - t0) / 60:.1f} min, {len(errs)} failed parts", flush=True)
    if errs:
        sys.exit(f"failures: {errs}")


def upload_file(rec, path):
    p = ROOT / path; b = p.read_bytes(); md5 = hashlib.md5(b).hexdigest()
    r = requests.put(f"{rec['bucket']}/{p.name}", headers=_h(), data=b, timeout=(600, 3600)); r.raise_for_status()
    if r.json().get("checksum", "").removeprefix("md5:") != md5:
        sys.exit("checksum mismatch")
    print(f"{p.name}: ok -> record {rec['id']}")


RESTORE_HEAD = """#!/usr/bin/env bash
# Restore the archived data into a clone of https://github.com/ProgrmerJack/EarthCARE-s-darkening.
# Usage (from the repository root): bash zenodo_restore.sh DIR
#   DIR = one directory holding the downloaded files of ALL archive records listed in README.md
set -euo pipefail
D=$(cd "$1" && pwd)
echo "checking part checksums"; (cd "$D" && grep -E '\\.part[0-9]+of[0-9]+\\.(tar|bin)$' SHA256SUMS | sha256sum -c --quiet -)
for t in "$D"/*.part*of*.tar; do tar -xf "$t"; done
echo "tar parts extracted"
"""


def finalize():
    """Write README.md, SHA256SUMS and zenodo_restore.sh to docs/zenodo/ (git-tracked) and upload them to every record."""
    if json.loads((ROOT / "docs" / "zenodo" / "deposition.json").read_text())["records"][0].get("reserved_doi") == "10.5281/zenodo.24645643":
        sys.exit("finalize describes the superseded multi-record drafts and would overwrite the two-record snapshot; use `snapshot`")
    s = _state(); out = ROOT / "docs" / "zenodo"; out.mkdir(exist_ok=True)
    parts = {n: p for n, p in sorted(s["parts"].items()) if not p.get("pending")}
    sums = [f"{p['sha256']}  {n}" for n, p in parts.items()]
    stems = {}
    for n, p in parts.items():
        if p["kind"] == "range":
            stems.setdefault(n.split(".part")[0], p["restore_to"])
    restore = [RESTORE_HEAD]
    prev = {}                                    # whole-file hashes already published (a file may be absent locally,
    if (out / "SHA256SUMS").exists():            # e.g. restore skips NOAA OISST): reuse them instead of failing
        for line in (out / "SHA256SUMS").read_text().splitlines():
            if line.strip():
                hx, name = line.split(None, 1); prev[name.strip()] = hx
    for stem, dest in stems.items():
        if not (ROOT / dest).exists():
            if dest not in prev:
                sys.exit(f"{dest} is absent and has no published whole-file hash")
            sums.append(f"{prev[dest]}  {dest}")
        else:
            h = hashlib.sha256()
            with open(ROOT / dest, "rb") as f:
                while b := f.read(1 << 24):
                    h.update(b)
            if dest in prev and prev[dest] != h.hexdigest():
                sys.exit(f"{dest}: local file differs from the published whole-file hash")
            sums.append(f"{h.hexdigest()}  {dest}")
        restore.append(f'mkdir -p "$(dirname {dest})"; cat "$D"/{stem}.part*of*.bin > {dest}\n')
    restore.append('echo "checking reassembled files"; grep -v -E \'\\.part[0-9]+of[0-9]+\\.(tar|bin)$\' "$D/SHA256SUMS" | sha256sum -c -\n'
                   'echo "restore complete"\n')
    (out / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    (out / "zenodo_restore.sh").write_text("".join(restore))
    groups = {}
    for n, p in parts.items():
        g = groups.setdefault(n.split(".part")[0], {"parts": 0, "bytes": 0, "files": 0, "where": set(), "records": set()})
        g["parts"] += 1; g["bytes"] += p["bytes"]; g["records"].add(p["record"] + 1)
        if p["kind"] == "tar":
            g["files"] += len(p["members"]); g["where"].add(str(Path(p["members"][0]).parent))
        else:
            g["files"] = 1; g["where"].add(p["restore_to"])
    rows = "\n".join(f"| `{k}` | {v['parts']} | {v['bytes'] / 1e9:.2f} | {v['files']} | "
                     f"{', '.join(map(str, sorted(v['records'])))} | `{', '.join(sorted(v['where']))}` |" for k, v in groups.items())
    recs = "\n".join(f"{i + 1}. https://doi.org/{r['reserved_doi']}" for i, r in enumerate(s["records"]))
    (out / "README.md").write_text(f"""# Data archive: Earth's 21st-century darkening, forcing versus feedback

Code: https://github.com/ProgrmerJack/EarthCARE-s-darkening (the analysis scripts read these files at the paths below).
The archive spans {len(s['records'])} Zenodo records (100-file limit per record); download all of them:

{recs}

## Contents

| Group | Parts | GB | Files | Record(s) | Restores to |
|---|---|---|---|---|---|
{rows}

- `extract_*`: reduced extracts of NASA granule products (CERES FluxByCldTyp, CERES SSF, MODIS MYD08_M3, MERRA-2).
  Each directory's `MANIFEST.json` lists every source granule with URL and sha256; each extract file repeats them in
  its attributes, so `scripts/acquisition/fetch_extract.py` can re-derive any file from the provider archive.
- `raw_*`: provider files that are overwritten as new months are added (CERES EBAF Ed4.2.1, NOAA OISST v2.1),
  archived byte-for-byte as downloaded on 2026-10-29, and ERA5 monthly means from the Copernicus CDS.
- Run `python tools/audit_extracts.py` after restoring to check every extract opens, matches its manifest and has no
  month gaps.

## Restore

Download every file of every record into one directory `DIR`, then from the repository root:

    bash DIR/zenodo_restore.sh DIR

The script checks every part against `SHA256SUMS`, extracts the tar parts in place, reassembles the byte-split raw
files and checks their sha256.

## Inputs held outside these records

| Input | Where | Why |
|---|---|---|
| CERES SSF1deg-Hour every-day LW/WN extracts, Aqua and Terra (G101e-G104) | https://doi.org/10.5281/zenodo.24620065 (Aqua), https://doi.org/10.5281/zenodo.24620067 (Terra) | own records (size) |
| JRA-3Q monthly and pressure-level extracts | https://doi.org/10.5281/zenodo.24645074 | licence CC BY-NC-SA 4.0 (JMA), kept apart from the CC-BY records |
| Kramer et al. kernel decomposition | https://doi.org/10.5281/zenodo.17825264 | already a public Zenodo record |
| Zelinka et al. CCF code | https://doi.org/10.5281/zenodo.18896195 | already a public Zenodo record |
| Myhre et al. (2025) CMIP6 EEI trends | https://doi.org/10.5281/zenodo.15087491 | already a public Zenodo record |
| RHARM homogenised radiosondes (subset) | https://doi.org/10.5281/zenodo.5524729 | already a public Zenodo record |
| Indicators of Global Climate Change 2025 | https://doi.org/10.5281/zenodo.21494229 | already a public Zenodo record |
| Observed-SST atmosphere ensembles (CESM2, NorESM2, HadGEM3; GFDL AM4) | NIRD Sigma2 archive (doi:10.11582/2024.00024) and GFDL; `scripts/southern_shift/g66_ensembles.py` | streamed and reduced; reduced series are in the code repository |
| ScaRaB-3 (Megha-Tropiques) L2B and footprints | ICARE/AERIS; `scripts/acquisition/fetch_scarab.py`, `fetch_scarab_l2fp.py` | redistribution not granted by the provider: file manifests only (group `manifests_restricted`) |
| EarthCARE BM-RAD | ESA MAAP; `scripts/acquisition/fetch_earthcare.py` | ESA terms: manifest only |
| UCAR CDAAC GNSS-RO gridded climate data record (release 2026-08) | UCAR COSMIC; `scripts/acquisition/fetch_public_series.py ucar_ro_cdr` | redistribution not stated by the provider: manifest only |
| RSS microwave cloud liquid water (AMSR-E, AMSR2, F16, F17, GMI, WindSat) | Remote Sensing Systems; `scripts/acquisition/fetch_rss_mw.py` | redistribution not stated by the provider: manifests only |
| CM SAF CLARA-A3 cloud fraction | EUMETSAT CM SAF; `scripts/acquisition/fetch_clara.py` | EUMETSAT data policy: manifest only |
| BSRN monthly surface fluxes | WRMC/PANGAEA; `scripts/acquisition/fetch_bsrn.py` | BSRN data must not be passed to third parties: checksums only |

Each manifest lists every source file with its URL and sha256, so the fetch script re-obtains byte-identical inputs with
the user's own provider account. One series shared privately by the CERES science team (G63) is not reproducible from public data.

## Sources and licences

NASA (CERES, MODIS, MISR, CALIPSO, CloudSat, AIRS, CLIMCAPS, OMI, MERRA-2), NOAA (OISST, IGRA, NCEI), Copernicus (ERA5, CAMS,
CUON; contains modified Copernicus Climate Change Service and Atmosphere Monitoring Service information), GRUAN, CMIP6
(CC BY 4.0), EDGAR-HTAP, IAP, HadCRUT5, GISTEMP. These records are released under CC-BY-4.0; cite the original products
when using them.
""")
    (out / "deposition.json").write_text(json.dumps(s, indent=1) + "\n")
    for rec in s["records"]:
        for f in ("README.md", "SHA256SUMS", "zenodo_restore.sh"):
            upload_file(rec, str((out / f).relative_to(ROOT)))
    metadata()


def status():
    s = _state()
    for i, rec in enumerate(s["records"]):
        remote = _remote(rec)
        mine = {n: p for n, p in s["parts"].items() if p.get("record") == i}
        done = [n for n, p in mine.items() if not p.get("pending") and remote.get(n) == p.get("md5")]
        print(f"record {i + 1}: {rec['reserved_doi']} {rec['html']} | {len(done)}/{len(mine)} parts done, "
              f"{len(remote)} files in bucket")


CODE_REPO = "https://github.com/ProgrmerJack/EarthCARE-s-darkening-code"
PAPER = "Hidden record drifts behind the darkening constraint on climate sensitivity"
JRA3Q_NOTE = ("Contains JRA-3Q reanalysis data from the Japan Meteorological Agency (doi:10.20783/DIAS.645), obtained from NCAR GDEX "
              "(d640000/d640002), redistributed under its licence CC BY-NC-SA 4.0 for non-commercial use. This record carries the same licence.")
# The two records of the archive: tag -> (licence, title, note). `main` and `jra3q` upload them; `snapshot` and `recmeta` describe them.
# Part sizes used (a rerun must use the same, or the part names change): `main` ZENODO_PART_MB=1900 (65 parts, checked 2026-12-01),
# `main-add` 2000 (3 parts).
RECORDS = {
    "main": ("cc-by-4.0", f"{PAPER}: data archive",
             "Every redistributable input in one record. Directory list: "
             "docs/zenodo/archive_dirs.txt in the code repository. JRA-3Q extracts are in a separate CC BY-NC-SA 4.0 record "
             "(doi:10.5281/zenodo.24645074); inputs that may not be redistributed are represented by their file manifests "
             "(data/manifests_restricted). Open-licence inputs that are records of their own are included unchanged as the public_records "
             "parts, under their own licences (Sources)."),
    "jra3q": ("cc-by-nc-sa-4.0", f"{PAPER}: JRA-3Q reanalysis extracts", JRA3Q_NOTE),
}
LICENCE_TEXT = {
    "cc-by-4.0": "This compilation is released under the Creative Commons Attribution 4.0 International licence (CC BY 4.0, "
                 "https://creativecommons.org/licenses/by/4.0/): anyone may share and adapt it for any purpose, including commercially, "
                 "provided they give appropriate credit by citing this record (below) and indicate if changes were made. The original "
                 "data products remain subject to their providers' terms (Sources, below), which also ask that the products be cited.",
    "cc-by-nc-sa-4.0": "This record is released under the licence of JRA-3Q itself, Creative Commons Attribution-NonCommercial-ShareAlike "
                       "4.0 International (CC BY-NC-SA 4.0, https://creativecommons.org/licenses/by-nc-sa/4.0/): anyone may share and adapt "
                       "it for non-commercial purposes, provided they give appropriate credit by citing this record (below) and JRA-3Q "
                       "(doi:10.20783/DIAS.645), indicate if changes were made, and distribute adaptations under the same licence.",
}
SOURCES = ("NASA (CERES EBAF, SSF, SSF1deg, SYN1deg and FluxByCldTyp; MODIS; MISR; CALIPSO; CloudSat; AIRS; CLIMCAPS; OMI; MERRA-2), "
           "NOAA (OISST v2.1, IGRA v2.2, NCEI ocean heat content), Copernicus (ERA5, also via NCAR GDEX; CAMS EAC4; CUON radiosondes), "
           "GERB (RMIB, CEDA), GRUAN, RHARM, CMIP6 (CC BY 4.0), EDGAR-HTAP, IAP ocean heat content, HadCRUT5, GISTEMP v4, Indicators of "
           "Global Climate Change 2025; open-licence records of their own, included unchanged (group public_records): Kramer et al. CERES "
           "kernel decomposition (CC BY 4.0, doi:10.5281/zenodo.17825264), Zelinka et al. CCF analysis code (BSD-3-Clause, licence file in the "
           "zip, doi:10.5281/zenodo.18896195), Myhre et al. (2025) Fig. 3b,c data (CC BY 4.0, doi:10.5281/zenodo.15087491), RHARM subset "
           "(CC BY 4.0, doi:10.5281/zenodo.5524729). Contains modified Copernicus Climate Change Service and Copernicus Atmosphere Monitoring Service "
           "information (2026); neither the European Commission nor ECMWF is responsible for any use of it. HadCRUT5 contains public "
           "sector information licensed under the Open Government Licence v3.0.")


def citation(tag, doi):
    name = METADATA["creators"][0]["name"]
    surname, given = (x.strip() for x in name.split(","))
    return (f"{surname}, {given[0]}. {RECORDS[tag][1]} [Data set]. Zenodo. https://doi.org/{doi}",
            "Please also cite the paper this archive belongs to once it is published, and the original data products you use.")


def record_readme(tag, rec):
    """README.md of one record (outputs/logs/zenodo_<tag>/README.md): what it holds, licence, how to cite, restore."""
    lic, title, note = RECORDS[tag]
    cite, also = citation(tag, rec["reserved_doi"])
    out = ROOT / "outputs" / "logs" / f"zenodo_{tag}"; out.mkdir(parents=True, exist_ok=True)
    (out / "README.md").write_text(
        f"# {title}\n\nData archive of the study \"{PAPER}\" ({" ".join(reversed(METADATA["creators"][0]["name"].split(", ")))}). Code: {CODE_REPO} "
        f"(its docs/zenodo/README.md lists both records of the archive).\n\n{note}\n\n"
        f"## Licence\n\n{LICENCE_TEXT[lic]}\n\n## How to cite\n\n{cite}\n\n{also}\n\n"
        "## Restore\n\nFrom the root of the code repository: `python tools/zenodo_restore.py`, or download every file, "
        "`sha256sum -c SHA256SUMS`, then `tar -xf` each part. Every part is a tar file whose members are paths under `data/`.\n"
        + (f"\n## Sources\n\n{SOURCES}\n" if tag == "main" else ""))
    return out


def record_metadata():
    """Rewrite the metadata of the two records (description, licence, related identifiers, citation note); files are untouched."""
    recs = {tag: json.loads((ROOT / "outputs" / "logs" / f"zenodo_{tag}_state.json").read_text())["record"] for tag in RECORDS}
    for tag, rec in recs.items():
        lic, title, note = RECORDS[tag]
        other = [r["reserved_doi"] for t, r in recs.items() if t != tag]
        cite, also = citation(tag, rec["reserved_doi"])
        desc = (f"<p>Data archive of the study \"{PAPER}\": " +
                ("every input of the analysis code that its provider allows to be redistributed, as reduced extracts of satellite, "
                 "reanalysis, radiosonde, ocean and model products and as provider files archived as downloaded. Each directory's "
                 "MANIFEST.json lists the source URL and sha256 of every original file.</p>" if tag == "main" else
                 "JRA-3Q monthly and pressure-level extracts read by the analysis code.</p>") +
                f"<p>{note}</p>"
                f"<p>Code: {CODE_REPO}. Restore from its root with <code>python tools/zenodo_restore.py</code>, or download every "
                "file, run <code>sha256sum -c SHA256SUMS</code> and <code>tar -xf</code> each part (members are paths under data/).</p>"
                f"<p>Licence: {LICENCE_TEXT[lic]}</p>"
                + (f"<p>Sources: {SOURCES}</p>" if tag == "main" else "")
                + f"<p>How to cite: {cite} {also}</p>")
        r = requests.get(f"{API}/{rec['id']}", headers=_h(), timeout=120); r.raise_for_status(); md = r.json()["metadata"]
        md.update({"title": title, "license": lic, "description": desc, "notes": f"{cite} {also}",
                   "related_identifiers": [{"identifier": CODE_REPO, "relation": "isSupplementTo", "scheme": "url"}] +
                                          [{"identifier": d, "relation": "references", "scheme": "doi"} for d in other]})
        r = requests.put(f"{API}/{rec['id']}", headers=_h(), json={"metadata": md}, timeout=120)
        if not r.ok:
            raise RuntimeError(f"{tag}: {r.status_code} {r.text[:500]}")
        got = r.json()["metadata"]
        assert got["prereserve_doi"]["doi"] == rec["reserved_doi"] and got["license"] == lic, (tag, got.get("prereserve_doi"))
        print(tag, rec["id"], "metadata updated;", got["title"], "|", got["license"], flush=True)


def snapshot(upload_readme=False):
    """After `main` and `jra3q` have finished: write the restore snapshot for the two records (docs/zenodo/deposition.json in the
    format tools/zenodo_restore.py reads, SHA256SUMS of every part, README.md); optionally upload the README to both records."""
    recs, parts = [], {}
    for i, tag in enumerate(("main", "jra3q")):
        st = json.loads((ROOT / "outputs" / "logs" / f"zenodo_{tag}_state.json").read_text())
        recs.append(st["record"])
        for n, p in st["parts"].items():
            parts[n] = {**p, "record": i}
    out = ROOT / "docs" / "zenodo"
    (out / "deposition.json").write_text(json.dumps({"records": recs, "parts": parts}, indent=1) + "\n")
    (out / "SHA256SUMS").write_text("".join(f"{p['sha256']}  {n}\n" for n, p in sorted(parts.items())))
    tot = {i: sum(p["bytes"] for p in parts.values() if p["record"] == i) for i in (0, 1)}
    (out / "README.md").write_text(f"""# Data archive

Two Zenodo records hold every input the code reads that may be redistributed:

| Record | DOI | Licence | Parts | Size |
|---|---|---|---|---|
| Main archive | {recs[0]['reserved_doi']} | CC BY 4.0 | {sum(p['record'] == 0 for p in parts.values())} | {tot[0] / 1e9:.1f} GB |
| JRA-3Q extracts (Japan Meteorological Agency) | {recs[1]['reserved_doi']} | CC BY-NC-SA 4.0 | {sum(p['record'] == 1 for p in parts.values())} | {tot[1] / 1e9:.2f} GB |

Each part is a tar file whose members are paths under `data/`; `SHA256SUMS` lists every part. Restore, from the repository root:
`python tools/zenodo_restore.py` (download, sha256 check, unpack, delete, part by part; resumable), or by hand: download every part
of both records, `sha256sum -c SHA256SUMS`, then `tar -xf <part>` for each. Then run `python tools/audit_extracts.py`.
The directories of the main archive are listed in `archive_dirs.txt`. Inputs that may not be redistributed are represented by their
file manifests (`data/manifests_restricted/`). Open-licence inputs that are records of their own (Kramer et al., Zelinka et al. code,
Myhre et al., RHARM subset) are in the main archive as the `public_records` parts, under their own licences. Code: {CODE_REPO}.

## Licence and citation

Main archive: CC BY 4.0, free to share and adapt for any purpose with credit. JRA-3Q record: CC BY-NC-SA 4.0 (the licence of JRA-3Q),
free to share and adapt for non-commercial purposes with credit, adaptations under the same licence. Credit means citing the record:

- {citation("main", recs[0]["reserved_doi"])[0]}
- {citation("jra3q", recs[1]["reserved_doi"])[0]}

{citation("main", recs[0]["reserved_doi"])[1]} The original products remain under their providers' terms (each record's README lists
them).
""")
    print(len(parts), "parts;", {k: round(v / 1e9, 2) for k, v in tot.items()}, "GB", flush=True)
    for tag, rec in (("main", recs[0]), ("jra3q", recs[1])):
        out = record_readme(tag, rec)
        if upload_readme:
            upload_file(rec, str((out / "README.md").relative_to(ROOT)))


def licensed(tag, groups, jobs=4):
    """Upload groups to ONE dedicated draft record under its own licence (e.g. CC-BY-NC-SA data that must not share the CC-BY
    records). Own state file (outputs/logs/zenodo_<tag>_state.json); same deterministic parts and checksum checks; writes and
    uploads its own README.md and SHA256SUMS. Licence, title and note: RECORDS[tag]. Never publishes."""
    lic, title, note = RECORDS[tag]
    sp = ROOT / "outputs" / "logs" / f"zenodo_{tag}_state.json"
    st = json.loads(sp.read_text()) if sp.exists() else {"parts": {}}
    if "record" not in st:
        md = {**METADATA, "title": title, "license": lic, "prereserve_doi": True,
              "description": METADATA["description"] + f"<p>{note}</p>"}
        r = requests.post(API, headers=_h(), json={"metadata": md}, timeout=120); r.raise_for_status(); d = r.json()
        st["record"] = {"id": d["id"], "bucket": d["links"]["bucket"], "html": d["links"]["html"],
                        "reserved_doi": d["metadata"].get("prereserve_doi", {}).get("doi")}
        sp.write_text(json.dumps(st, indent=1)); print("created draft record", st["record"]["id"], st["record"]["reserved_doi"], flush=True)
    rec = st["record"]; remote = _remote(rec)
    parts = [p for name, path in groups for p in (plan_multi(name, path) if isinstance(path, list) else plan(name, path))]

    def one(part):
        n, md5, sha = _measure(part)
        if remote.get(part["name"]) != md5:
            for attempt in range(8):
                src = _Source(part, n, RATE)
                try:
                    try:
                        r = requests.put(f"{rec['bucket']}/{part['name']}", data=src, timeout=(600, 3600),
                                         headers={**_h(), "Content-Length": str(n), "Content-Type": "application/octet-stream"})
                    finally:
                        src.close(check=False)
                    r.raise_for_status()
                    if r.json().get("checksum", "").removeprefix("md5:") == md5 and src.md5.hexdigest() == md5:
                        break
                except (requests.RequestException, RuntimeError) as e:
                    print(f"{part['name']}: attempt {attempt + 1} failed: {type(e).__name__}", flush=True); time.sleep(30 * (attempt + 1))
            else:
                raise RuntimeError(f"{part['name']}: upload failed")
        with LOCK:
            st["parts"][part["name"]] = {**{k: v for k, v in part.items() if k != "name"}, "bytes": n, "md5": md5, "sha256": sha}
            sp.write_text(json.dumps(st, indent=1))
        print(f"{part['name']}: ok ({n / 1e6:.0f} MB)", flush=True)
    with ThreadPoolExecutor(jobs) as ex:
        list(ex.map(one, parts))
    out = record_readme(tag, rec)
    (out / "SHA256SUMS").write_text("".join(f"{p['sha256']}  {n}\n" for n, p in sorted(st["parts"].items())))
    for f in ("README.md", "SHA256SUMS"):
        upload_file(rec, str((out / f).relative_to(ROOT)))
    print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    argv = sys.argv[1:]
    jobs = int(argv.pop(argv.index("--jobs") + 1)) if "--jobs" in argv else 32
    skip = argv.pop(argv.index("--skip") + 1).split(",") if "--skip" in argv else []
    cmd, args = argv[0], [a for a in argv[1:] if a not in ("--jobs", "--skip")]
    {"metadata": metadata, "status": status, "finalize": finalize, "snapshot": lambda: snapshot("--upload-readme" in args),
     "upload": lambda: upload([tuple(a.split("=", 1)) for a in args], jobs, skip),
     "recmeta": record_metadata,
     "main-add": lambda: licensed("main", [("public_records", PUBLIC_RECORDS)], jobs),
     "main": lambda: licensed("main", [("archive", (ROOT / "docs" / "zenodo" / "archive_dirs.txt").read_text().split())], jobs),
     "jra3q": lambda: licensed("jra3q", [("extract_jra3q_mon", "data/extract/jra3q_mon"), ("extract_jra3q_tlev", "data/extract/jra3q_tlev")],
                               jobs)}[cmd]()
