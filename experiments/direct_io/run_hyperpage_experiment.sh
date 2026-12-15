#!/usr/bin/env bash
set -euo pipefail

job=$(cd -- "$(dirname -- "$0")" && pwd)
repo=$(cd -- "$job/../.." && pwd)
phase=${1:-matrix}
if (( $# )); then shift; fi
results=${RI_RESULTS_DIR:-"$job/results"}
export RETROINFER_DISK_DIR=${RETROINFER_DISK_DIR:-"$job/kv"}
mkdir -p "$RETROINFER_DISK_DIR" "$results"
if [[ $phase == test ]]; then
    export TMPDIR="$RETROINFER_DISK_DIR"
fi
export RETROINFER_PROFILE_WALL=1 RETROINFER_PROFILE_LAYERS=1

if [[ $phase == upstream ]]; then
    official=${RI_UPSTREAM_DIR:?Set RI_UPSTREAM_DIR to the separate upstream experiment directory}
    export PYTHONPATH="$official/python:$official/deps:$official/upstream"
    exec python -u "$job/benchmark_retroinfer.py" --repo "$official/upstream" --out "$results" --mode upstream "$@"
fi

sandbox=$(mktemp -d)
trap 'rm -rf -- "$sandbox"' EXIT
for part in attn_hub config model_hub throughput_eval; do
    ln -s "$repo/$part" "$sandbox/$part"
done
cp -R "$repo/cache_hub" "$sandbox/"
cp -R "$job/overlay/cache_hub/." "$sandbox/cache_hub/"
export PYTHONPATH="$sandbox"
export PYTHONDONTWRITEBYTECODE=1

case $phase in
    train)
        python -u "$job/benchmark_retroinfer.py" --repo "$sandbox" --out "$results" --mode train --repeats 2 "$@"
        ;;
    fit)
        python -u - "$results" <<'PY'
from pathlib import Path
import sys

from cache_hub.hyperpage_kv import learn_layout

results = Path(sys.argv[1])
for context in (30000, 60000):
    paths = sorted(results.glob(f'trace_{context}_*.npz'))
    if len(paths) != 2:
        raise ValueError(f'Expected two training traces for {context}, got {len(paths)}')
    learn_layout(paths, results / f'plan_{context}.json')
PY
        ;;
    matrix|fork_ram|padded|sequential|learned)
        python -u "$job/benchmark_retroinfer.py" --repo "$sandbox" --out "$results" --mode "$phase" "$@"
        ;;
    fixed)
        python -u "$job/benchmark_retroinfer.py" --repo "$sandbox" --out "$results/fixed" --mode padded --round 1 --capture "$@"
        python -u "$job/replay_fixed_kv.py" "$results" > "$results/fixed_replay.json"
        ;;
    test)
        python -u "$job/test_hyperpage_kv.py"
        ;;
    *)
        printf 'Usage: %s [upstream|fork_ram|train|fit|matrix|padded|sequential|learned|fixed|test] [benchmark options]\n' "$0" >&2
        exit 2
        ;;
esac
