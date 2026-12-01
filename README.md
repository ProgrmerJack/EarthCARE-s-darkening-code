# Code for "Hidden record drifts behind the darkening constraint on climate sensitivity"

Every result is produced by one script, with fixed seeds, from the archived inputs; each writes `outputs/<stage>/*.json` and a
`run_log.json` (inputs, versions, commit). The committed result files are the reference values, and `docs/claim_ledger.md` links
every number of the paper to its file and key path.

## Verify the results
What is needed: this repository and the two Zenodo records below (plus, for 30 of the 321 ledger numbers, the inputs listed under
Data, step 3, which their providers do not allow to be redistributed).
1. Every number from the committed result files (this repository alone): `.venv/bin/python tools/claim_ledger.py` re-reads all
   321 numbers of the paper from `outputs/` and rewrites `docs/claim_ledger.md`; `git diff` then shows changes only in the commit
   anchors (which name this repository's commits instead of the development history), none in a value.
2. Every result from the data: restore the records (Data, step 1), build the intermediates (Run order), then run the script of any
   result and compare its JSON with the committed one; `docs/claim_ledger.md` names the file and key of each number, and the script
   that writes a file is listed in `scripts/INDEX.md`.

## Layout
- `scripts/<folder>/`: one script per job, catalogued in `scripts/INDEX.md` (acquisition, reproductions, low-cloud dimming,
  temperature records, cloud attribution, southern shift, radiometry, statistics, figures).
- `src/darkening/`: shared package (configuration and credentials, Earthdata fetch, extractors, cloud-controlling-factor regression,
  trend statistics, bootstrap, run logs).
- `tools/`: archive and restore, extract audit, claim ledger, job relaunch.
- `outputs/<stage>/`: committed results (large `.nc` intermediates and the figures are regenerated).
- `docs/analysis_plan.md`: the dated registrations of every test, results, corrections and withdrawals, in the order they were decided
  (`docs/prereg_hashes.txt`: sha256 of each registration); `docs/findings.md`: the current state of each claim; `FAILURES.md`: what
  failed and the rule it produced.
- `data/`: empty here; the scripts read `data/raw/<source>/` and `data/extract/<dataset>/` (see `data/README.md`).

## Setup
```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/pip install -e .
```
Python 3.13. The radiative-transfer stage (`scripts/low_cloud_dimming/p1d_rt_sensitivities.py`) needs climlab 0.9.2 with
climlab-rrtmg 0.4.2 (conda-forge, Python 3.12). Credentials for re-fetching from providers go in `.env` at the repository root
(never committed; names in `src/darkening/config.py`).

## Data
1. Main archive (doi:10.5281/zenodo.24645643, CC BY 4.0) and JRA-3Q record (doi:10.5281/zenodo.24645074, CC BY-NC-SA 4.0; both
   DOIs are reserved and resolve once the records are published): `.venv/bin/python tools/zenodo_restore.py` downloads every part,
   checks its sha256, unpacks it at the paths the scripts read and deletes it (resumable). By hand: download every part of both
   records, `sha256sum -c SHA256SUMS`, `tar -xf <part>` from the repository root. Then run `.venv/bin/python tools/audit_extracts.py`.
2. The main archive also holds the inputs that are open-licence records of their own (Kramer et al. kernel decomposition, Zelinka et
   al. CCF code, Myhre et al. 2025, RHARM subset, Zelinka et al. ECS, Indicators of Global Climate Change 2025). Unpack the Zelinka code
   once after restoring (offline; nothing is downloaded when the file is present): `.venv/bin/python
   scripts/acquisition/fetch_public_series.py zelinka_ccf`. The observed-ocean atmosphere ensembles (NIRD Sigma2, GFDL) are used as the
   reduced series committed in `outputs/g66/series/`; `scripts/southern_shift/g66_ensembles.py fetch_*` re-derives them from the providers.
3. Inputs whose providers do not allow (or do not state that they allow) redistribution: the archive holds their manifests
   (`data/manifests_restricted/`), and the fetch scripts in `scripts/acquisition/` re-create each from the provider. They enter 30 of the
   321 ledger numbers: UCAR radio occultation (G102, 22 numbers; anonymous download, fetched and unpacked by
   `scripts/acquisition/fetch_public_series.py ucar_ro_cdr`), ScaRaB-3 (G50, G50-P, 5; G50-P also uses RSS microwave), CM SAF CLARA-A3 (G49, 2) and
   BSRN (G86, 1); EarthCARE BM-RAD enters none. ScaRaB-3, EarthCARE, CLARA-A3 and BSRN need a free account with the provider; UCAR and
   RSS do not. Each fetch writes its own `MANIFEST.json` (or checksum list) in the data
   directory with the source URL and sha256 of every file it downloaded; comparing it with the archived manifest shows whether the same
   provider files were obtained (BSRN: `sha256sum -c data/manifests_restricted/bsrn_monthly_SHA256SUMS.txt` in the BSRN directory).
   EarthCARE and CLARA-A3 manifests describe the provider granules from which the extracts were reduced.

## Run order for the derived intermediates
Large intermediates (`.nc`) are not committed; they are written by these scripts and read by later ones, so run these first, in order:
1. `scripts/reproductions/g5_ccf_ensemble.py prep`, then `fit` (`outputs/g5/ccf5.nc`, `target5.nc`, `recon_boxes.nc`); then
   `scripts/temperature_records/g6_sonde_t700.py` (and `--posthoc`), `scripts/cloud_attribution/g7_residual_aerosol.py`,
   `g7_zonal_target.py`, `g8_sh_residual.py`.
2. `scripts/cloud_attribution/g9_sh_candidates.py prep`, then `fit` (`outputs/g9/extra5.nc`, `base_residual_map.nc`).
3. `scripts/cloud_attribution/g13_global_allcloud.py` (`outputs/g13/allcloud_boxes.nc`, read by later stages and by
   `scripts/figures/fig_paper.py`).
4. `scripts/cloud_attribution/g23_perfect_model.py prep` (`outputs/g23/ccf_<model>.nc`).
5. `scripts/cloud_attribution/g59_zelinka_target.py build` (`outputs/g59/maps.nc`), then `g62_class_feedback.py build`
   (`outputs/g62/maps.nc`). `g62_class_feedback.py run` also needs `outputs/g62/dccf/*.nc`, written by
   `scripts/acquisition/fetch_cmip6_dccf.py`, which reads the CMIP6 cloud stores online (the archived `cmip6_dccf_cache` alone is not
   enough); no number in the paper depends on that stage.

Every other result runs from its own script; most registered analyses have stages `verify` and `run`, and `run` refuses to start
unless `verify` passed. `scripts/temperature_records/g98_sonde_side.py` copies arm C into `result.json` when `outputs/g98/arm_c.json`
exists: the committed file was written before arm C, so run the main stage before `--arm-c`. Footprint analyses need 4-8 GB of memory
each: run them one at a time, preferably each as its own systemd unit with a memory cap
(`systemd-run --user --collect -p MemoryMax=8G --working-directory=$PWD .venv/bin/python scripts/...`). HDF4/HDF5 readers are not
thread-safe, so the scripts use process pools with one BLAS thread per worker.

## Licence and citation
The code, documentation and result files in this repository are released under the MIT licence (`LICENSE`): anyone may use, copy,
modify and redistribute them for any purpose, provided the copyright and licence notice is kept. If you use them in published work,
please cite this repository (`CITATION.cff`; GitHub's "Cite this repository" gives the formats) and the data archive. The Zenodo
records have their own licences: the main archive CC BY 4.0, the JRA-3Q record CC BY-NC-SA 4.0 (the licence of JRA-3Q); the original
data products remain under their providers' terms (`docs/zenodo/README.md`).

## Check
`.venv/bin/python tools/claim_ledger.py` re-reads every number from the result files and rewrites `docs/claim_ledger.md`.
Commit anchors in the ledger and in `run_log.json` files refer to the history of the development repository, from which this
repository was built (`tools/build_public_repo.py` there); the files are identical except for the changes listed in that tool.
