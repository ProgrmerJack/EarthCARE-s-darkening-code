# Data archive

Two Zenodo records hold every input the code reads that may be redistributed:

| Record | DOI | Licence | Parts | Size |
|---|---|---|---|---|
| Main archive | 10.5281/zenodo.24645643 | CC BY 4.0 | 68 | 120.7 GB |
| JRA-3Q extracts (Japan Meteorological Agency) | 10.5281/zenodo.24645074 | CC BY-NC-SA 4.0 | 2 | 0.16 GB |

Each part is a tar file whose members are paths under `data/`; `SHA256SUMS` lists every part. Restore, from the repository root:
`python tools/zenodo_restore.py` (download, sha256 check, unpack, delete, part by part; resumable), or by hand: download every part
of both records, `sha256sum -c SHA256SUMS`, then `tar -xf <part>` for each. Then run `python tools/audit_extracts.py`.
The directories of the main archive are listed in `archive_dirs.txt`. Inputs that may not be redistributed are represented by their
file manifests (`data/manifests_restricted/`). Open-licence inputs that are records of their own (Kramer et al., Zelinka et al. code,
Myhre et al., RHARM subset) are in the main archive as the `public_records` parts, under their own licences. Code: https://github.com/ProgrmerJack/EarthCARE-s-darkening-code.

## Licence and citation

Main archive: CC BY 4.0, free to share and adapt for any purpose with credit. JRA-3Q record: CC BY-NC-SA 4.0 (the licence of JRA-3Q),
free to share and adapt for non-commercial purposes with credit, adaptations under the same licence. Credit means citing the record:

- Ashuraliyev, A. Hidden record drifts behind the darkening constraint on climate sensitivity: data archive [Data set]. Zenodo. https://doi.org/10.5281/zenodo.24645643
- Ashuraliyev, A. Hidden record drifts behind the darkening constraint on climate sensitivity: JRA-3Q reanalysis extracts [Data set]. Zenodo. https://doi.org/10.5281/zenodo.24645074

Please also cite the paper this archive belongs to once it is published, and the original data products you use. The original products remain under their providers' terms (each record's README lists
them).
