# Failure log

## 2026-10-29 — Novelty sweep in plan.md was stale
Tried: relying on docs/plan.md's novelty claim ("no published study combines …") for the top pick.
Failed: a 2026-10-29 OpenAlex sweep found ≥10 papers from Nov 2025 to Oct 2026 covering every claimed component (see docs/novelty_sweep.md).
Rule: in this field, rerun `tools/lit_sweep.py` plus targeted searches before any commitment, and at least monthly.

## 2026-10-29 — Reference recalled from memory was wrong
Tried: writing "Watson-Parris et al. 2024" for the multi-model IMO2020 ERF paper from memory.
Failed: the OpenAlex lookup shows Skeie et al. 2024, ACP 24:13361.
Rule: every citation must be looked up (OpenAlex/DOI) at the time before it is written down.

## 2026-10-29 — Verdict overstated relative to the evidence
Tried: declaring kill criterion (d) "met" because each plan component appeared in some paper.
Failed: separate review showed no single paper is near-identical, and one hypothesis inverted Yuan's own statement ("more conservative" CF function).
Rule: judge "near-identical" paper by paper, and quote the source's own words for any claim about a method's direction or size.

## 2026-10-29 — Parallel HDF4 reads crashed the fetch silently
Tried: six threads, each downloading and extracting MODIS L3 HDF4 granules with pyhdf.
Failed: the process died after 4 granules with no traceback (HDF4 is not thread-safe), and `cmd; tail` masked the exit code.
Rule: serialise HDF4 reads behind a lock, and never chain a long job with `;`: check its own exit status.

## 2026-10-29 — Guessed variable name filled the disk
Tried: extracting MERRA-2 M2TMNXAER with the variable list written from memory ("SUSMASS").
Failed: every granule raised KeyError; the failure path kept each 80 MB temp file, 16 GB in total, and the disk hit 100 %.
Rule: list a sample granule's variables before writing an extractor; delete temp files in `finally`.

## 2026-10-29 — Pattern-matched signal stopped my own shell (third time)
Tried: `kill -STOP $(pgrep -f "fetch_extract.py|fetch_era5")` to pause downloads for an upload-speed test.
Failed: the pattern matched my own shell's command line, so the shell stopped itself mid-command along with the fetches.
Rule: never signal by pattern from a shell whose command contains the pattern; list PIDs first (`ps -eo pid,args`), then signal the explicit PIDs.

## 2026-10-29 — Stalled LAADS connections froze a fetch for 12 minutes
Tried: CLDPROP downloads with a 900 s socket timeout and a process pool.
Failed: LAADS stalled the connections (no bytes, no error). The pool workers sat in poll; killing the parent orphaned the workers, which kept the resume script from relaunching (their command line still matched).
Rule: use per-read timeouts of minutes, not a quarter-hour; when stopping a pooled job, list and stop its workers (ppid) as well, then relaunch.

## 2026-10-30 — resume_jobs.sh in a fresh clone would relaunch everything
Tried: the setup notes' "run tools/resume_jobs.sh after each restart" in a new container after restoring data from Zenodo.
Failed: (found on reading, not run) "done" was keyed on gitignored job logs, so every archived fetcher and the Zenodo upload would relaunch; re-tarred restored files could upload as new parts.
Rule: a job's "done" must not depend on files a fresh clone lacks; archived fetchers need --legacy and uploads need --archive.

## 2026-10-30 — CMR listed several production versions of the same MISR orbit
Tried: taking every MIL2TCAL granule CMR returned for a day.
Failed: up to three versions per orbit (F04_0007, F04_0008, F05_0011) were all used: footprints duplicated and versions mixed (found from an orbit count of 29 for one day).
Rule: dedupe granules by their physical key (orbit, hour) and use one production version for the whole record; log how many lack it.

## 2026-10-30 — "Untrusted certificate" for UCAR was a missing root, not a network block
Tried: earlier attempts treated UCAR's TLS failure as an owner-side network problem and stopped there (adding the system's standard roots changed nothing).
Failed: the proxy passes UCAR's own chain through, and it ends at emSign Root CA - G1. That root is in certifi (Mozilla) but not in the container bundle.
Rule: on a TLS failure, read the served chain (`openssl s_client -showcerts -proxy`) and look for its root in certifi before calling the host blocked; never turn verification off.

## 2026-10-30 — IAP land fill values counted as ocean heat
Tried: integrating IAP OHC with xarray's default masking.
Failed: land is 1e30 with a float64 `_FillValue` on float32 data, so nothing was masked. All nine layers summed to the same 1.5e23 "ZJ" over the whole Earth's area.
Rule: after reading any new gridded product, check the integrated area and the layer ordering; mask fill values explicitly by magnitude.

## 2026-10-30 — Polar-night inf in EBAF albedo turned box means into NaN
Tried: EBAF all-sky albedo as toa_sw_all_mon / solar_mon, box-averaged with xarray `.weighted`.
Failed: at polar night 0/0 and x/0 give inf; inf times a zero weight is NaN inside the weighted sum, even for cells outside the box. pandas `.mean()` then skipped those months silently (E1, E3), and E4 came out NaN.
Rule: mask divisions by insolation with `where(solar > 0)`; make series functions raise on non-finite input instead of skipping it.

## 2026-10-30 — Detached jobs died when the cloud container was reclaimed
Tried: setsid/nohup jobs plus a detached watchdog loop, with an hourly cron check to restart them.
Failed: the cloud container is reclaimed a few minutes after its last foreground task ends, so jobs ran only ~5 min per hour (MISR 99→101 in an hour).
Rule: in that container, keep a foreground task running (≤ 2 h, relaunched on exit) while long jobs must progress; a detached loop does not keep the container alive.

## 2026-10-31 — Write-up claimed more robustness than the checks gave
Tried: summarising G6 as "holds for medians and marine stations" after looking at point values.
Failed: in those samples the pre-registered CI rule made ERA5 and MERRA-2 inconsistent, so the verdict there was "undecided"; only the sounder rejection survived. A tropical ratio was also rounded into the wrong group (JRA-3Q 0.99 written as 1.1), and a claim cited a check with no committed output.
Rule: apply the pre-registered decision rule to every sensitivity sample before writing "robust"; every number in findings must trace to a committed output file; label post-hoc checks where they are cited.

## 2026-10-31 — Empty histogram bins weighted into a split
Tried: K(t) with gaps set to 0, safe in Σ K·L(t) because L = 0 there.
Failed: in Σ L̄·K(t) (brightness term) those zeros are weighted by the climatological L̄, and bins emptying over time created a spurious −0.011 W m⁻² dec⁻¹ trend.
Rule: when a fill value is safe only because it is multiplied by zero, re-check it in every new product it enters; fill with the climatology, not 0.

## 2026-11-04 — Pre-registration header times typed by hand were wrong (third time)
Tried: typing the UTC time into the "# Gx (pre-registered … UTC)" header while writing the text (G9: 08:10, G6b: 08:20).
Failed: the actual write times were 08:00 and 08:01 (as in a338c8a earlier); a future-dated header undermines the ordering claim.
Rule: insert the header time from `date -u +%H:%M` in the same command that appends the text, and hash the text into outputs/logs/prereg_hashes.txt.

## 2026-11-04 — zsh aborted whole command lines on an unmatched glob (three times)
Tried: `rm -f dir/*.part; <launch job>` and `for r in "a b c"; do set -- $r; …` in the local zsh shell.
Failed: zsh's "no matches found" aborts the entire command (jobs silently not launched), and zsh does not word-split `$r`.
Rule: on this machine wrap launch commands in `bash -c '…'` (or use `rm -f -- dir/*(N)`); check `ps` after every launch.

## 2026-11-05 — GDEX THREDDS returned another request's result
Tried: accepting any NCSS response that starts with a netCDF signature (ERA5 v850 day pieces).
Failed: one 2017 piece held geopotential for 1995-12-18 over another region; it was found only because the year assembly hit duplicate times.
Rule: validate every subset response against the request (variable, level, grid, exact times) before accepting it; re-validate cached pieces on restart.

## 2026-11-10 — CMIP6 fetch checks rejected valid stores, and a verification limit was set without looking at the observations
Tried: requiring identical time axes for rsut/rsutcs/rsdt, a 0–500 W m⁻² range check on all three, and |rsdt band trend| < 0.05 as a calendar check (G20); then 0–1000 and RH ≤ 150 % range checks in the G23 fetch.
Failed: axes differ only outside the window; band-mean rsdt reaches 510; EBAF insolation itself trends +0.08 and Gregorian-calendar models carry a leap-year pattern, so 7 of 22 valid models "failed"; 15 of 273 G23 files were rejected, 9 of them for a −0.004 W m⁻² minimum or 158 % RH.
Rule: apply integrity checks inside the analysis window; set every tolerance from the observed value of the same quantity (or from the registration's own defect list) before the fetch, and treat a rejection as a question to diagnose, not as a drop.

## 2026-11-11 — A relative verification tolerance was set for a quantity that can be near zero
Tried: G23 verification (iii), "reconstructed band trend within 10 % of the true one" for a synthetic target with white noise.
Failed: the true band trends were +0.07 and −0.03 W m⁻² dec⁻¹, so noise errors of 0.06–0.07 failed the rule although recovery without noise is exact (5.9e-5).
Rule: state verification tolerances in absolute units scaled to the decision quantity, and register the noise-free and the noisy case separately.

## 2026-11-11 — G26 synthetic test imposed the trend relative to a different mean than the estimator divides by
Tried: G26 verification item 2, three synthetic sensors with offsets, imposed -2 % dec-1 defined against the unoffset level W0 = 100.
Failed: the estimator normalises by the mean over sensors of their record means (offsets included), so it returned -1.93 and missed the 0.02 tolerance although the estimator was exact.
Rule: in a synthetic recovery test, define the imposed trend against the same normaliser the estimator reports in (here solved exactly, g26 `synth_slope_for_pct`), then expect agreement to the tolerance.

## 2026-11-12 — G30 synthetic test compared the estimator with the imposed fraction instead of the realised one
Tried: G30 verification item 2, an AR(1) weather series plus an imposed CERES trend, of which the band shows a fraction f; expected the estimator to return f.
Failed: in a 102-month record the weather series has a trend of its own, which the band shows in full, so the estimator returned 0.22 for f = 0 while being exact.
Rule: in a synthetic test with noise shared between the two series, compute the expected value from the realised series (here trend(x + f TC t) / trend(x + TC t)), not from the imposed parameter.

## 2026-11-12 — G32 step bootstrap returned NaN intervals
Tried: by-calendar-year bootstrap of a two-window step (Mar 2013-Feb 2016 vs Mar 2016-Feb 2019) with np.percentile on all 1000 draws.
Failed: 6 of 1000 draws resample only years that hold one window, so the slope is 0/0 and every step interval printed NaN (point values and trends were unaffected).
Rule: for a contrast between windows, drop and count draws with an undefined estimate (np.isfinite mask) before taking percentiles, and print the count.

## 2026-11-14 — G43 registration stated a per-decade divisor that the windows do not give
Tried: registering "step ÷ 0.95" for the windows 2007–2014 and 2017–2022, with a pass limit (sub-box spread ≤ 1.0 % per decade) on the scaled value.
Failed: the window centres are 9.0 years apart; the script computed 0.90, the spread came out 1.02 (0.97 with 0.95), so the verdict hinged on my arithmetic and neither version could be used.
Rule: in a registration, write derived constants as formulas of the registered windows (and check them with one line of code before hashing); avoid pass limits within a few per cent of the expected value.

## 2026-11-14 — G45 synthetic pass limit equal to the nominal coverage
Tried: registering "closed in >= 95 % of 500 trials" as the synthetic pass condition for a nominal 95 % interval.
Failed: the expected share is 0.95 itself, so the check fails by chance about half the time (0.948); corrected before the run to 0.93.
Rule: a coverage check passes at nominal coverage minus two binomial sd (sqrt(p(1-p)/n)); never set it at the nominal value.

## 2026-11-14 — G46 registered a detection-power pass limit and an 80-month minimum that two of its own pairs could not meet
Tried: registering "drifting sensor named in >= 0.93 of trials" and "no drift names a sensor <= 0.08" for a trend arbitration, plus a blanket 80-month pair minimum with GMI (from 2014-03) against WindSat (to 2019-12).
Failed: at the real difference noise (sd 1.1 %, r1 0.6) power is about 0.5 whatever the interval, the false-positive limit equals the nominal rate again, and one pair has 70 months; found by the first verify, before any data was read.
Rule: before registering a pass limit, simulate it at the real noise; gate calibration (coverage, false positives with slack), report power; compute pair overlaps from the data catalogues first.

## 2026-11-15 — ScaRaB fetcher segfaulted in libhdf5 from threads
Tried: `fetch_scarab.py` with a 4-thread pool that opened, reduced and wrote netCDF files in every thread.
Failed: the process died twice within 20 minutes (kernel log: segfault in libhdf5), no traceback, killed mid-run.
Rule: in a threaded fetcher, serialise every netCDF/HDF open and write behind one lock (downloads stay parallel); check every output file opens before analysis.

## 2026-11-15 — G48 per-month hour-check stop triggered by a sparse month, not by a clock error
Tried: registering "the run stops at the first month where the F-C correlation is not maximal at k = 0" for every processed month (G48 correction), without checking how sparse ScaRaB gets late in the mission.
Failed: ScaRaB samples fall ~25x from 2018 to 2021; 2021-10 (19 days, 30 orbits) gave corr(0) - corr(+1) = -0.011, day-bootstrap 95 % [-0.054, +0.030], while pixel_time is consistent to 1.2 min in every orbit; the run stopped with no T.
Rule: before registering a hard stop on an argmax or ranking, bootstrap its margin in the sparsest month the data catalogue shows, and apply it only where it has power (e.g. valid months, or pooled), stating which.

## 2026-11-16 — G48: an unflagged ScaRaB product defect decided the registered trend
Tried: registering G48 with geometry and coverage filters only, trusting Quality_Index/QF_Product to mark bad ScaRaB data.
Failed: 134 orbits in 2021-03..07 carry non-physical fields (median LW 5.7 W m-2, SW near 0) with normal flags; T came out +24 %/dec.
Rule: before registering a test on an external record, scan every orbit/file for physically impossible values in its own fields and register the screen.

## 2026-11-18 — G57: a ratio test whose signal was not detected in its own sample
Tried: deciding "MODIS confirms half the step" by comparing the CERES/MODIS ratio step Q with C/2, C = the CERES step on the same sampled footprints (four days a month); power was checked for Q only.
Failed: Q was precise (±0.12-0.5 %) but C carried the weather sampling of those days (±1-2 %), so both primaries returned "no step to test".
Rule: when a decision compares a precise quantity with a signal, power-check the signal in the same sample too, or fix the signal from a full-sampling record in the registration.

## 2026-11-18 — G61: a step test on a record that starts 3.5 years before the step
Tried: registering a CCF prediction of the 2015-16 microwave-water step with AMSR2 (from 2012-07) as the observed record.
Failed: the pre-step window is 42 months; ENSO-driven tropical water (sd 3.9 % monthly) and southern noise gave median half-widths 1.0-3.1 % against a 1.0 % gate.
Rule: check the pre-step length and the band's monthly sd against the step size before writing a step registration; a synthetic coefficient test must use coefficients bounded away from zero.

## 2026-11-18 — G62 fetch: six parallel CMIP6 workers exhausted memory and took the owner's terminal down
Tried: 6 workers each holding ten 30-year monthly fields on a 1-degree grid, MemoryMax 14 GB, no on-disk cache.
Failed: OOM kill after 31 min with nothing saved; the owner's terminal crashed at the same time.
Rule: cap heavy jobs at <= 6-8 GB with Nice/CPUWeight lowered, cache every remote read on disk before processing, and process long records in blocks.

## 2026-11-18 — G63/G63b: a step test on a difference series that is red noise
Tried: testing the 2015-16 southern step in the CERES PI's MODIS-minus-CERES monthly series, first by window means, then with a joint trend.
Failed: the difference is strongly autocorrelated even after detrending; the reachable interval half-widths exceeded the 0.5 needed.
Rule: before asking for or registering a test on a difference series, estimate its lag-1 and sd from the pre-step years and compute the reachable half-width first.

## 2026-11-18 — G67/G67b: OMI UV radiative cloud fraction too noisy for a 1 % step
Tried: the OMI (collection 4, OMTO3d) 331 nm radiative cloud fraction over 40-60° S, first directly, then paired with CERES (G35 design).
Failed: relative monthly sd 2.9 % (lag-1 0.73); after removing the CERES-shared part still 2.3 % (lag-1 0.84); half-widths 2.7 % and 2.5 %.
Rule: before registering a test on a new independent record, compute its pre-step monthly sd and its residual against CERES from a few years first (a two-minute check) and compare with the step size.

## 2026-11-19 — G70 break-dating interval failed its coverage check
- What: percentile intervals of the break month from an H1 parametric bootstrap covered the true month in 0.995 of runs (registered 0.88-0.99); Part B void.
- Why: the interval of a break date is skewed and wide for shifts of ~0.5 sd; the percentile bootstrap over-covers.
- Rule: register the coverage band of a break-date interval from a pilot simulation, or use a likelihood-ratio confidence set; keep date tests in their own registration so a failure does not void other parts.

## 2026-11-24 — G73b ridge refit oversubscribed BLAS threads (3.4 h, no result)
- What: 4 pool workers ran 24 OpenBLAS threads each (~600 % CPU each); fits that take minutes ran for hours.
- Why: the new script imported numpy before importing g21/g5, whose `OPENBLAS_NUM_THREADS=1` setting then came too late.
- Rule: any script that runs ridge fits sets the BLAS thread variables at its very top, before `import numpy`; check `ls /proc/<pid>/task | wc -l` on a worker after launch.

## 2026-11-24 — MERRA-2 station sampling returned NaN for most months at one station (G6)
- What: `load_merra2_met` → `interp_periodic` gave NaN in 229 of 259 months at Urumqi although the native MERRA-2 cells are finite; `ols_trend` fitted the 30 left (D -1.71 instead of -0.17).
- Why: no minimum product coverage per station; the interpolation leaks NaN from a neighbouring cell (cause inferred, not proven).
- Rule: require ≥ 90 % of months finite for every product at a station before its trend is used, and report stations dropped by this rule.

## 2026-11-24 — G85b script printed a decision after its verification failed
- What: v2 (estimator equivalence) failed by 0.004 beyond tolerance, but the script wrote and printed the registered decision anyway.
- Why: the decision block did not check the verification flag; the tolerance for two different trend estimators was not derived.
- Rule: every run function gates its decision on all verification items; derive tolerances for estimator-equivalence checks from a synthetic series before registering them.

## 2026-11-24 — Zenodo single-stream downloads at ~0.15 MB/s
- What: the G81 AM4 file (2.7 GB) from Zenodo 4784726 would have taken ~5 h per file over one connection.
- Cause: per-connection throttling; Zenodo honours byte ranges (HTTP 206) but sends no Accept-Ranges header, so a HEAD check misses it.
- Rule: probe with `Range: bytes=0-0` and download large files in 8 parallel ranges (`g66_ensembles.download`, ~3.7 MB/s); check the md5.

## 2026-11-24 — G81 reading claimed models "reproduce" a trend the observations could not pin down
- What: I read "all four atmospheres reproduce the global trend" as support for the SST-pattern explanation of G20; the observed 2003-2019 global trend's interval includes zero, so fixed-forcing runs "reproduced" it too.
- Why: the model-agreement label was read without first checking whether the observed interval excludes zero over the same window and domain.
- Rule: before interpreting agreement or disagreement with models, state whether the observed trend is detected over the exact window/domain; agreement with a non-detected observation confirms nothing; to refute a model, test the observed-minus-model difference, which can exclude zero even when the observed trend does not (G81).

## 2026-11-25 — Registration text damaged by shell substitution
- What: a registration appended with an unquoted heredoc (`<<EOF`) lost two code names written in backticks: the shell ran them as commands and inserted empty output; the first hash covered the damaged text.
- Why: unquoted heredocs perform command substitution on backticks and `$( )`.
- Rule: append registrations with a quoted heredoc (`<<'EOF'`) and insert the timestamp by a separate edit, or write through Python; grep the result for "()" and empty clauses before hashing.

## 2026-11-25 — G90 registration committed together with its result
- What: the G90 registration, script and result went into one commit, so git cannot show the registration preceded the run (file times do).
- Why: registration and run were done in one step without an intermediate commit.
- Rule: commit each registration (text + hash line) on its own before the script that computes its outcome is run.

## 2026-11-25 — G93: an established construction re-implemented differently
- What failed: G93 rebuilt G6/G6b's sonde series by hand: raw 00/12 UTC hours mixed, missing CUON adjustments set to 0, and models averaged over 170 stations against 154 observed.
- Effect: the registered decision came out "beyond every model". Found by review: with G6/G6b's construction and matched samples it is "not confirmed".
- Rule: import the established series builders (G6 per-hour anomalies, G6b adjustment trend) instead of re-coding them, and apply one station mask to every series compared.

## 2026-11-27 — G101: a CERES product's "obs_" fields assumed to be observations only
- What: G101 binned SYN1deg-MHour `obs_all_toa_lw` by local time to isolate Aqua overpasses; the field is filled at all 24 hours (GEO-derived between overpasses), so the bins did not select CERES measurements.
- Why it recurred-risk: a variable name ("obs_") and an old docstring were trusted instead of a fill-fraction check on the data.
- Rule: before registering a sampling-based design, measure the fill pattern of the exact field (null fraction by hour/cell/month) and state it in "Known before registration".

## 2026-11-28 — G101e post hoc: every-day CERES arrays loaded whole into memory
- What: the post-hoc contrast re-ran `series()` on fully loaded every-day Aqua/Terra arrays; float64 `where`/weighted temporaries peaked at ~20 GB and the job thrashed in swap (twice, at 12 GB and 20 GB caps).
- Why it recurred-risk: the 4-day design's in-memory pattern was reused on 25 times more data while other processes held ~10 GB.
- Rule: for every-day extracts, stream one year at a time (regional daily means and regression sums), and verify the streamed result reproduces the registered numbers before using it.

## 2026-11-29 — Fixed-region mean compared with a daily-valid-cell mean (G101e/G104)
- What: EBAF was averaged over the fixed region while the CERES terms were averaged over the cells observed each day; the sample's composition drift (+0.07 W m⁻² dec⁻¹) appeared as an "offset" that was read as a property of EBAF/SYN1deg for two days.
- Why: the two sides of a trend difference were built on different spatial samples; the registration did not require a common mask.
- Rule: difference two gridded records only on the same cells and weights for every time step; when one side has gaps, sample the other on that side's mask before averaging.

## 2026-12-01 — Data folder renamed, one reader not updated (G101c)
- What: when the G101e every-day extracts were restored into `ssf1deg_hour_aqua_lwwn`, the 4-day G101c/d sample was moved to `_4day`; G101d was updated, G101c was not, so a fresh run read the every-day set and changed 5 of its 7 ledger values (found by the reproducibility audit).
- Why: the rename was checked against the script being worked on, not against every script reading the folder.
- Rule: before renaming or moving a data folder, `git grep` its name across scripts/ and src/ and update or rerun every reader; rerun each from a clean state and compare with its committed result.
