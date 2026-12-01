#!/usr/bin/env bash
# Rerun every P1-E/P1-F result affected by the 2026-10-29 code review (per-band validity fix), plus the
# bin x calendar-month sensitivity. Sequential (memory); log in outputs/logs/rerun_after_review.log.
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
run() { echo "=== $* ($(date -u +%H:%M))"; $PY "$@" 2>&1 | grep -v -i warn; echo "--- exit ${PIPESTATUS[0]}"; }
run scripts/low_cloud_dimming/p1e_ssf_test.py ssf_aqua ssf_terra
run scripts/low_cloud_dimming/p1e_diag_components.py ssf_aqua ssf_terra
run scripts/low_cloud_dimming/p1e_diag_components.py ssf_aqua ssf_terra --season
run scripts/low_cloud_dimming/p1f_clear_ocean.py aqua terra
run scripts/low_cloud_dimming/p1f_clear_ocean.py aqua terra --season
run scripts/low_cloud_dimming/p1e_diag_nb2bb.py ssf_aqua ssf_terra
echo "ALL DONE"
