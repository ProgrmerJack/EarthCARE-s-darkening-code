#!/usr/bin/env bash
# In-container watchdog: every 10 min, relaunch any long job that died (tools/resume_jobs.sh is idempotent) and the
# Zenodo upload of the post-archive datasets if it stopped before finishing. A container restart kills this loop too;
# an hourly cron check can restart it (`bash tools/watchdog.sh --start`).
# Usage (repo root): bash tools/watchdog.sh --start | --status | --stop
set -uo pipefail
cd "$(dirname "$0")/.."
LOG=outputs/logs/watchdog.log; PIDF=outputs/logs/watchdog.pid
mkdir -p outputs/logs
alive() { [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; }
case "${1:-}" in
  --status) alive && echo "watchdog: running (pid $(cat "$PIDF"))" || echo "watchdog: not running"; tail -n 5 "$LOG" 2>/dev/null; exit 0;;
  --stop) alive && kill "$(cat "$PIDF")" && echo "watchdog stopped"; rm -f "$PIDF"; exit 0;;
  --start) alive && { echo "watchdog: already running (pid $(cat "$PIDF"))"; exit 0; }
           setsid nohup bash "$0" --loop >> "$LOG" 2>&1 < /dev/null & echo $! > "$PIDF"; echo "watchdog started (pid $!)"; exit 0;;
  --loop) ;;
  *) echo "usage: $0 --start|--status|--stop"; exit 1;;
esac
ZLOG=outputs/logs/zenodo_upload_new.log
ZGROUPS="extract_airs3stm=data/extract/airs3stm extract_climcaps_aqua=data/extract/climcaps_aqua raw_cams_eac4=data/raw/cams_eac4 extract_gerb_g2=data/extract/gerb_g2 extract_gerb_g1=data/extract/gerb_g1 extract_gerb_g4=data/extract/gerb_g4 raw_gerb_geo=data/raw/gerb_geo extract_iap_ohc=data/extract/iap_ohc raw_edgar_htap_v32_so2=data/raw/edgar_htap_v32_so2 raw_era5_invariant=data/raw/era5_invariant raw_ncei_ohc=data/raw/ncei_ohc raw_hadcrut5=data/raw/hadcrut5 raw_gistemp=data/raw/gistemp raw_igcc2025=data/raw/igcc2025 raw_cams_eac4_pl_2015_2020=data/raw/cams_eac4/eac4_pl_2015-2020.zip raw_igra2=data/raw/igra2 extract_fbct_ta_4a_c400=data/extract/fbct_ta_4a_c400"
# raw_cams_eac4.part003 is that one 201 MB file as a single tar: it never finished through the proxy, so it is archived
# as 60 MB byte-range parts of its own group instead
ZSKIP="--skip raw_cams_eac4.part003of008.tar"
done_log() { [ -f "$1" ] && [ "$(tail -n 1 "$1")" = "EXIT=0" ]; }
while true; do
  # growing extracts join the upload once their fetch has finished (tar parts are cut from the sorted file list)
  G="$ZGROUPS"
  done_log outputs/logs/fetch_misr.log && G="$G extract_misr_tc=data/extract/misr_tc"
  done_log outputs/logs/fetch_jra3q.log && G="$G extract_jra3q_mon=data/extract/jra3q_mon"
  done_log outputs/logs/fetch_merra2_so4_910.log && G="$G extract_m2_so4_910=data/extract/m2_so4_910"
  echo "--- $(date -u +%FT%TZ) $(df -h / | awk 'NR==2{print $4" free"}')"
  bash tools/resume_jobs.sh 2>&1 | grep -vE "done$|skipped"
  # relaunch when the upload is not running and either it has not finished or a newly completed extract is not in it yet
  if ! ps -eo args= | grep -F "tools/zenodo_archive.py upload" | grep -vq grep && \
     { [ "$(tail -n 1 "$ZLOG" 2>/dev/null)" != "EXIT=0" ] || [ "$G" != "$(cat outputs/logs/zenodo_groups_done 2>/dev/null)" ]; }; then
    echo "zenodo upload of post-archive datasets: relaunched"
    printf '%s' "$G" > outputs/logs/zenodo_groups_running
    setsid nohup bash -c ".venv/bin/python tools/zenodo_archive.py upload $G $ZSKIP --jobs 16 >> $ZLOG 2>&1; r=\$?; echo EXIT=\$r >> $ZLOG; [ \$r = 0 ] && cp outputs/logs/zenodo_groups_running outputs/logs/zenodo_groups_done" > /dev/null 2>&1 < /dev/null &
  fi
  sleep 600
done
