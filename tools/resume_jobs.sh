#!/usr/bin/env bash
# Relaunch every unfinished long-running job after a container restart. Idempotent: a job whose log ends in EXIT=0
# is done, and a job whose command line is already running is left alone. Each job is detached (setsid/nohup),
# resumes from what is on disk (fetchers skip finished files; the Zenodo uploader skips parts whose md5 is already
# in the bucket), and logs to outputs/logs/.
# Usage (repo root): bash tools/resume_jobs.sh [--status] [--legacy] [--archive]
#   default    restore data/ from Zenodo (if unfinished) and run the acquisitions added after the archive (2026-10-30)
#   --legacy   also the original fetchers, whose outputs are in the Zenodo archive (normally restored, not re-fetched)
#   --archive  also upload to the Zenodo drafts; never automatic: in a fresh clone the job logs are absent, and
#              re-tarred restored data would upload as new parts
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
STATUS_ONLY=0; LEGACY=0; ARCHIVE=0
for a in "$@"; do case $a in --status) STATUS_ONLY=1;; --legacy) LEGACY=1;; --archive) ARCHIVE=1;; esac; done

done_log() { [ -f "$1" ] && [ "$(tail -n 1 "$1")" = "EXIT=0" ]; }
running() { ps -eo args= | grep -F -- "$1" | grep -vq -e "resume_jobs" -e "grep -F"; }
job() {  # job NAME LOG CMD
  local name=$1 log=$2 cmd=$3
  if done_log "$log"; then echo "$name: done"; return; fi
  if running "$cmd"; then echo "$name: running"; return; fi
  if [ "$STATUS_ONLY" = 1 ]; then echo "$name: stopped (would relaunch)"; return; fi
  [ -f "$log" ] && echo "--- relaunch $(date -u +%FT%TZ)" >> "$log"
  setsid nohup bash -c "$cmd >> $log 2>&1; echo EXIT=\$? >> $log" > /dev/null 2>&1 < /dev/null &
  echo "$name: launched"
}

# leftovers of a killed run (granule downloads are never resumed mid-file)
[ "$STATUS_ONLY" = 0 ] && ! running "scripts/fetch_" && rm -f data/extract/*/*.part data/raw/era5_monthly/*.part

# Restore of the archived data: every part of the two records in docs/zenodo/deposition.json
job restore outputs/logs/restore.log "$PY tools/zenodo_restore.py --workers 8"

# Acquisitions after the archive (roadmap G1-G5); each resumes from what is on disk
job cams_eac4 outputs/logs/fetch_cams_eac4.log "$PY scripts/acquisition/fetch_cams_eac4.py 2003 2025 --block 6"
job airs outputs/logs/fetch_airs3stm.log "$PY scripts/acquisition/fetch_extract.py AIRS3STM 2003-01 2025-12 --workers 3"
job climcaps outputs/logs/fetch_climcaps_aqua.log "$PY scripts/acquisition/fetch_extract.py CLIMCAPS_AQUA 2003-01 2025-12 --workers 3"
# GERB collocations need every SSF extract on disk (a day is written once, with the footprints present then)
restored() { [ -f outputs/logs/restore.log ] && grep -q "^restore complete" outputs/logs/restore.log; }
restored && job gerb outputs/logs/fetch_gerb.log "$PY scripts/acquisition/fetch_gerb.py g2 g1 g4 --workers 3"
job fbct_c400 outputs/logs/fetch_fbct_ta_4a_c400.log "$PY scripts/acquisition/fetch_extract.py FBCT_TA_4A_C400 2002-07 2023-02 --workers 3"
job jra3q outputs/logs/fetch_jra3q.log "$PY scripts/acquisition/fetch_jra3q.py 2003-01 2025-12 --workers 3"
job m2so4 outputs/logs/fetch_merra2_so4_910.log "$PY scripts/acquisition/fetch_merra2_so4_910.py 2003-01 2025-12 --workers 4"
restored && job misr outputs/logs/fetch_misr.log "$PY scripts/acquisition/fetch_misr.py --workers 3"

[ "$LEGACY" = 1 ] || { echo "legacy fetchers: skipped (outputs restored from Zenodo; --legacy to run)"; SKIP_LEGACY=1; }
if [ "${SKIP_LEGACY:-0}" = 0 ]; then
job ssf_terra outputs/logs/fetch_ssf_terra.log "$PY scripts/acquisition/fetch_extract.py SSF_TERRA 2003-01 2022-12 --days 15 --workers 12"
job ssf_n20 outputs/logs/fetch_ssf_n20.log "$PY scripts/acquisition/fetch_extract.py SSF_N20 2018-05 2025-12 --days 15 --workers 12"
# P1-F clear-ocean footprints: one satellite at a time after NOAA-20 (network and memory are shared)
done_log outputs/logs/fetch_ssf_n20.log && job ssf_aqua_clr outputs/logs/fetch_ssf_aqua_clr.log "$PY scripts/acquisition/fetch_extract.py SSF_AQUA_CLR 2003-01 2022-12 --days 15 --workers 12"
done_log outputs/logs/fetch_ssf_aqua_clr.log && job ssf_terra_clr outputs/logs/fetch_ssf_terra_clr.log "$PY scripts/acquisition/fetch_extract.py SSF_TERRA_CLR 2003-01 2022-12 --days 15 --workers 12"
# Terra MODIS L3 for the N_d cross-check of Stage 0b-swap (small; runs alongside)
job mod08 outputs/logs/fetch_mod08_m3.log "$PY scripts/acquisition/fetch_extract.py MOD08_M3 2002-07 2026-09 --workers 6"
# P1-G continuity product (765 MB per month; one dataset at a time, 3 workers, for disk)
job cldprop_aqua outputs/logs/fetch_cldprop_aqua.log "$PY scripts/acquisition/fetch_extract.py CLDPROP_AQUA 2012-02 2023-12 --workers 3"
done_log outputs/logs/fetch_cldprop_aqua.log && job cldprop_snpp outputs/logs/fetch_cldprop_snpp.log "$PY scripts/acquisition/fetch_extract.py CLDPROP_SNPP 2012-02 2023-12 --workers 3"
done_log outputs/logs/fetch_cldprop_snpp.log && job cldprop_n20 outputs/logs/fetch_cldprop_n20.log "$PY scripts/acquisition/fetch_extract.py CLDPROP_N20 2018-05 2025-12 --workers 3"
job era5 outputs/logs/fetch_era5_monthly.log "$PY scripts/acquisition/fetch_era5_monthly.py 2002 2025 --block 6"

fi

[ "$ARCHIVE" = 1 ] || { echo "zenodo upload: skipped (--archive to run)"; exit 0; }
# Zenodo: archive groups in priority order; footprint extracts first (costliest to re-derive), raw snapshots last.
TERRA=0; done_log outputs/logs/fetch_ssf_terra.log && TERRA=1
ERA5=0; done_log outputs/logs/fetch_era5_monthly.log && ERA5=1
G="extract_ssf_aqua=data/extract/ssf_aqua"
[ $TERRA = 1 ] && G="$G extract_ssf_terra=data/extract/ssf_terra"
done_log outputs/logs/fetch_ssf_n20.log && G="$G extract_ssf_n20=data/extract/ssf_n20"
done_log outputs/logs/fetch_ssf_aqua_clr.log && G="$G extract_ssf_aqua_clr=data/extract/ssf_aqua_clr"
done_log outputs/logs/fetch_ssf_terra_clr.log && G="$G extract_ssf_terra_clr=data/extract/ssf_terra_clr"
done_log outputs/logs/fetch_mod08_m3.log && G="$G extract_mod08_m3=data/extract/mod08_m3"
for c in aqua snpp n20; do done_log outputs/logs/fetch_cldprop_$c.log && G="$G extract_cldprop_$c=data/extract/cldprop_$c"; done
G="$G extract_myd08_m3x=data/extract/myd08_m3x extract_myd08_m3=data/extract/myd08_m3 extract_m2tmnxaer=data/extract/m2tmnxaer"
G="$G extract_m2tmnxslv=data/extract/m2tmnxslv extract_m2imnpasm=data/extract/m2imnpasm extract_fbct_n20_1b=data/extract/fbct_n20_1b"
G="$G extract_fbct_n20_1c=data/extract/fbct_n20_1c extract_fbct_ta_4a=data/extract/fbct_ta_4a"
G="$G extract_fbct42_n20_1b=data/extract/fbct42_n20_1b extract_fbct42_ta_4a=data/extract/fbct42_ta_4a"
[ $ERA5 = 1 ] && G="$G raw_era5_monthly=data/raw/era5_monthly"
G="$G raw_ceres_ebaf=data/raw/ceres_ebaf_ed4.2.1/CERES_EBAF_Edition4.2.1_200003-202605.nc"
G="$G raw_noaa_oisst=data/raw/noaa_oisst_v2.1/sst.mon.mean.nc"
# added 2026-10-30 (post-archive acquisitions); growing extracts (misr_tc, jra3q_mon, m2_so4_910) only once their fetch is done,
# because tar parts are cut from the sorted file list and would renumber as files are added
G="$G extract_airs3stm=data/extract/airs3stm extract_climcaps_aqua=data/extract/climcaps_aqua raw_cams_eac4=data/raw/cams_eac4"
G="$G extract_gerb_g2=data/extract/gerb_g2 extract_gerb_g1=data/extract/gerb_g1 extract_gerb_g4=data/extract/gerb_g4 raw_gerb_geo=data/raw/gerb_geo"
G="$G extract_iap_ohc=data/extract/iap_ohc raw_edgar_htap_v32_so2=data/raw/edgar_htap_v32_so2 raw_era5_invariant=data/raw/era5_invariant"
G="$G raw_ncei_ohc=data/raw/ncei_ohc raw_hadcrut5=data/raw/hadcrut5 raw_gistemp=data/raw/gistemp raw_igcc2025=data/raw/igcc2025 raw_igra2=data/raw/igra2"
done_log outputs/logs/fetch_fbct_ta_4a_c400.log && G="$G extract_fbct_ta_4a_c400=data/extract/fbct_ta_4a_c400"
done_log outputs/logs/fetch_misr.log && G="$G extract_misr_tc=data/extract/misr_tc"
done_log outputs/logs/fetch_jra3q.log && G="$G extract_jra3q_mon=data/extract/jra3q_mon"
done_log outputs/logs/fetch_merra2_so4_910.log && G="$G extract_m2_so4_910=data/extract/m2_so4_910"
# One log per group set (hash of the list), so a finished run does not mark later-added groups as done; parts
# already in Zenodo are skipped by md5, so a follow-up run uploads only what is new.
TAG=$(printf '%s' "$G" | md5sum | cut -c1-8)
if running "tools/zenodo_archive.py upload"; then echo "zenodo: running"
else job "zenodo ($TAG)" "outputs/logs/zenodo_upload_$TAG.log" "$PY tools/zenodo_archive.py upload $G --jobs 32"
fi
