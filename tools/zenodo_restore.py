"""Restore data/ from the Zenodo archive into a fresh clone (streaming: download -> verify -> unpack -> delete).

Reads docs/zenodo/deposition.json (git-tracked: record ids, part names, kinds, offsets, sha256). For each part:
download it, check its sha256, then either extract the tar part into the repository root or write the byte range
into its raw file at its offset; the downloaded part is deleted at once, so peak disk use is about the size of
data/ itself. Progress is kept in outputs/logs/restore_progress.json, so an interrupted run resumes. Finally the
reassembled raw files are checked against docs/zenodo/SHA256SUMS. Run `python tools/audit_extracts.py` afterwards.

Access: with ZENODO_API_TOKEN in .env (owner) the draft records are read through the deposit API; once the
records are published, no token is needed (public file URLs).
Usage (repository root):
  python tools/zenodo_restore.py [--only PREFIX ...] [--workers 8] [--root DIR]
  --only extract_ssf_aqua   restore just the groups whose names start with these prefixes
  --root DIR                restore under DIR instead of the repository root (for testing)
"""
import hashlib, json, sys, tarfile, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from darkening.config import ROOT, load_env
import os

SNAP = ROOT / "docs" / "zenodo" / "deposition.json"
SUMS = ROOT / "docs" / "zenodo" / "SHA256SUMS"
LOCK = threading.Lock()


def _url_and_headers(rec, name):
    load_env()
    tok = os.environ.get("ZENODO_API_TOKEN")
    if tok:                                                # owner: works for drafts and published records
        return f"{rec['bucket']}/{name}", {"Authorization": f"Bearer {tok}"}
    return f"https://zenodo.org/records/{rec['id']}/files/{name}?download=1", {}


def _safe_members(tf, root):
    root = root.resolve()
    for m in tf.getmembers():
        dest = (root / m.name).resolve()
        if not str(dest).startswith(str(root) + os.sep) or not m.name.startswith("data/"):
            raise RuntimeError(f"refusing unsafe tar member {m.name!r}")
    return tf.getmembers()


def restore_part(name, p, rec, root, tmpdir, progress, progress_path):
    if progress.get(name) == "done":
        return name, "skip"
    url, hdr = _url_and_headers(rec, name)
    tmp = tmpdir / name
    for attempt in range(5):
        try:
            h = hashlib.sha256()
            with urllib.request.urlopen(urllib.request.Request(url, headers=hdr), timeout=300) as r, open(tmp, "wb") as f:
                while b := r.read(1 << 22):
                    f.write(b); h.update(b)
            if h.hexdigest() != p["sha256"]:
                raise RuntimeError("sha256 mismatch")
            break
        except Exception as e:
            if attempt == 4:
                raise RuntimeError(f"{name}: {type(e).__name__}: {e}") from None
            time.sleep(10 * (attempt + 1))
    if p["kind"] == "tar":
        with tarfile.open(tmp) as tf:
            tf.extractall(root, members=_safe_members(tf, root))
    else:                                                  # byte range of one raw file
        dest = root / p["restore_to"]; dest.parent.mkdir(parents=True, exist_ok=True)
        with LOCK:
            if not dest.exists():
                dest.touch()
        with open(dest, "r+b") as f:
            f.seek(p["offset"]); f.write(tmp.read_bytes())
    tmp.unlink()
    with LOCK:
        progress[name] = "done"; progress_path.write_text(json.dumps(progress))
    return name, "ok"


def main():
    args = sys.argv[1:]
    workers = int(args[args.index("--workers") + 1]) if "--workers" in args else 8
    root = Path(args[args.index("--root") + 1]).resolve() if "--root" in args else ROOT
    only = [a for i, a in enumerate(args) if not a.startswith("--") and (i == 0 or args[i - 1] not in ("--workers", "--root"))]
    s = json.loads(SNAP.read_text())
    parts = {n: p for n, p in sorted(s["parts"].items()) if not only or any(n.startswith(o) for o in only)}
    tmpdir = root / "data" / ".restore_tmp"; tmpdir.mkdir(parents=True, exist_ok=True)
    progress_path = root / "outputs" / "logs" / "restore_progress.json"; progress_path.parent.mkdir(parents=True, exist_ok=True)
    progress = json.loads(progress_path.read_text()) if progress_path.exists() else {}
    print(f"{len(parts)} parts from {len(s['records'])} records -> {root}", flush=True)
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(restore_part, n, p, s["records"][p["record"]], root, tmpdir, progress, progress_path)
                for n, p in parts.items()]
        for i, f in enumerate(futs, 1):
            name, status = f.result()
            print(f"[{i}/{len(futs)}] {name} {status}", flush=True)
    # whole-file checks for reassembled raw files, only where every byte range of the file has been restored
    complete = {p["restore_to"] for n, p in s["parts"].items() if p["kind"] == "range"}
    complete -= {p["restore_to"] for n, p in s["parts"].items() if p["kind"] == "range" and progress.get(n) != "done"}
    for line in SUMS.read_text().splitlines():
        sha, path = line.split("  ", 1)
        if path not in complete:
            continue
        h = hashlib.sha256()
        with open(root / path, "rb") as f:
            while b := f.read(1 << 24):
                h.update(b)
        print(f"{path}: {'OK' if h.hexdigest() == sha else 'SHA256 MISMATCH'}", flush=True)
    tmpdir.rmdir() if not any(tmpdir.iterdir()) else None
    print("restore complete; now run: python tools/audit_extracts.py")


if __name__ == "__main__":
    main()
