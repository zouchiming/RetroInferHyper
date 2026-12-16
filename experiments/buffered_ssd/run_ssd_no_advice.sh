#!/usr/bin/env bash
set -euo pipefail

job=$(cd -- "$(dirname -- "$0")" && pwd)
repo=$(cd -- "$job/../.." && pwd)
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export RETROINFER_DISK_DIR=${RETROINFER_DISK_DIR:-"$job/kv"}
export RETROINFER_PROFILE_WALL=1 RETROINFER_PROFILE_LAYERS=1
unset RI_HP_TRACE RI_HP_STORAGE
mkdir -p "$RETROINFER_DISK_DIR"

TMPDIR="$RETROINFER_DISK_DIR" python -u "$job/test_compact_kv_pages.py"
if [[ ${1:-} == --test-only ]]; then
    exit 0
fi

exec python -u "$job/benchmark_ssd_no_advice.py" --repo "$repo" \
    --plans "${RI_HP_PLAN_DIR:-$repo/experiments/plans}" \
    --out "${RI_SSD_RESULTS:-$job/results}" "$@"
