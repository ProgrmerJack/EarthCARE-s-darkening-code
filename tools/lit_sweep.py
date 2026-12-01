"""Reproducible OpenAlex literature sweep for the novelty check.

Usage: python tools/lit_sweep.py [--since 2024-01-01] [--per-query 25]
Writes docs/lit/openalex_sweep_<today>.csv. Needs OPENALEX_API_KEY in .env.
"""
import argparse, csv, datetime, json, os, time, urllib.parse, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUERIES = [
    "aerosol forcing cloud feedback energy imbalance trend",
    "planetary albedo decline clouds",
    "low cloud feedback observed trend CERES",
    "IMO2020 shipping sulfur regulation cloud radiative forcing",
    "cloud droplet number concentration trend MODIS emission reduction",
    "volcanic eruption aerosol cloud interaction droplet number liquid water path",
    "COVID-19 emission reduction aerosol cloud radiative effect",
    "China sulfur dioxide reduction cloud radiative effect",
    "cloud controlling factor analysis aerosol sensitivity",
    "observational constraint climate sensitivity energy imbalance trend",
    "EarthCARE cloud aerosol observations",
    "Hunga Tonga radiative forcing",
    "ship tracks aerosol cloud adjustment liquid water path cloud fraction",
    "aerosol cloud regression bias satellite retrieval error",
    "pattern effect energy imbalance trend radiative feedback",
    "effective radiative forcing aerosol cloud interactions trend satellite",
    # added 2026-10-31 (G5-G7)
    "estimated inversion strength trend observations reanalysis",
    "lower tropospheric stability trend radiosonde",
    "AIRS temperature trend drift radiosonde",
    "Southern Hemisphere midlatitude low cloud decrease trend",
    "cloud controlling factor reconstruction low cloud trend energy imbalance",
    "MODIS cloud optical thickness trend drift MISR",
    # added 2026-11-24 (pre-draft sweep for the reframed manuscript)
    "radiosonde temperature trend satellite sounder stability cloud controlling factors",
    "Southern Ocean shortwave cloud radiative effect trend darkening",
    "Earth albedo decline attribution observational uncertainty",
    "AMIP atmosphere model observed sea surface temperature cloud radiative effect trend 2000s",
    "cloud droplet number concentration trend remote ocean sulfate",
    "CERES calibration drift ocean heat content energy imbalance consistency",
    "regime shift 2015 2016 Southern Hemisphere clouds absorbed solar radiation",
]

def load_env():
    for line in (ROOT / ".env").read_text().splitlines():
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1); os.environ.setdefault(k.strip(), v.strip())

def query(q, since, n, key):
    params = {"search": q, "filter": f"from_publication_date:{since}", "per_page": n, "api_key": key}
    url = "https://api.openalex.org/works?" + urllib.parse.urlencode(params)
    for a in range(5):                                       # OpenAlex returns transient 5xx (HTTP 520 seen 2026-11-24)
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return json.load(r)["results"]
        except Exception:  # noqa
            if a == 4:
                raise
            time.sleep(10 * (a + 1))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--since", default="2024-01-01"); ap.add_argument("--per-query", type=int, default=25)
    ap.add_argument("--force", action="store_true", help="overwrite an existing sweep file")
    a = ap.parse_args(); load_env()
    import sys as _s; _s.path.insert(0, str(ROOT / "src"))
    from darkening.config import secret                     # maps the owner's local .env names (e.g. OpenAlex)
    key = os.environ.get("OPENALEX_API_KEY") or secret("OPENALEX_API_KEY")
    out = ROOT / "docs" / "lit" / f"openalex_sweep_{datetime.date.today()}.csv"
    if out.exists() and not a.force:
        raise SystemExit(f"{out.relative_to(ROOT)} exists; pass --force to overwrite")
    rows = []
    for q in QUERIES:
        for rank, w in enumerate(query(q, a.since, a.per_query, key), 1):
            src = (w.get("primary_location") or {}).get("source") or {}
            auth = [x["author"]["display_name"] for x in w.get("authorships", [])]
            rows.append({"query": q, "rank": rank, "date": w.get("publication_date"), "title": w.get("title"),
                         "authors": "; ".join(auth[:4]) + ("; et al." if len(auth) > 4 else ""),
                         "venue": src.get("display_name"), "doi": w.get("doi"), "cited_by": w.get("cited_by_count"),
                         "openalex_id": w.get("id")})
        time.sleep(0.2)
    with out.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    print(f"{len(rows)} rows, {len({r['openalex_id'] for r in rows})} unique works -> {out.relative_to(ROOT)}")

if __name__ == "__main__":
    main()
