"""Run producer and fresh decoder subprocesses for each RetroInfer disk layout."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

MODES = ("split", "paired", "hyperpage", "pq50")


def run_logged(command, log):
    with log.open("w", encoding="utf-8") as f:
        subprocess.run(command, stdout=f, stderr=subprocess.STDOUT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--contexts", default="30000,60000")
    parser.add_argument("--modes", default=",".join(MODES))
    parser.add_argument("--cold-repeats", type=int, default=2)
    parser.add_argument("--pressure-context", type=int, default=60000)
    parser.add_argument("--pressure-repeats", type=int, default=1)
    parser.add_argument("--keep-checkpoints", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Resume an interrupted matrix in its own output directory")
    args = parser.parse_args()

    contexts = tuple(map(int, args.contexts.split(",")))
    modes = tuple(args.modes.split(","))
    if not modes or not all(mode in MODES for mode in modes):
        parser.error("Unknown layout in --modes")
    if min(args.cold_repeats, args.pressure_repeats) < 0 or args.cold_repeats < 1:
        parser.error("At least one cold repetition is required")
    args.output.mkdir(parents=True, exist_ok=args.resume)
    benchmark = args.repo / "experiments/buffered_ssd/benchmark_kv_restart.py"
    result = args.output / "restart_results.jsonl"
    completed = set()
    if args.resume and result.exists():
        for line in result.read_text().splitlines():
            row = json.loads(line)
            completed.add((row["nominal_context"], row["layout"], row["policy"], row["repetition"]))
    for cont_index, context in enumerate(contexts):
        shift = cont_index % len(modes)
        for mode in modes[shift:]+modes[:shift]:
            case = args.output / f"{context}_{mode}"
            case.mkdir(exist_ok=args.resume)
            checkpoint = case / "checkpoint"
            policies = (("cold-start", args.cold_repeats),
                        ("step-evict", args.pressure_repeats if context == args.pressure_context else 0))
            pending = [(policy, trial) for policy, reps in policies for trial in range(1, reps+1)
                       if (context, mode, policy, trial) not in completed]
            if not pending:
                continue
            options = ["--repo", str(args.repo), "--checkpoint", str(checkpoint),
                       "--layout", mode, "--context", str(context), "--tokens", "33"]
            if not (checkpoint / "manifest.json").exists():
                print(f"PRODUCING {context} {mode}", flush=True)
                run_logged([sys.executable, "-u", str(benchmark), "produce", *options], case / "produce.log")
            manifest = json.loads((checkpoint / "manifest.json").read_text())
            (case / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            for policy, trial in pending:
                key = f"{policy}_{trial}"
                shard = case / f"{key}.jsonl"
                start = time.perf_counter()
                run_logged([sys.executable, "-u", str(benchmark), "decode", *options,
                            "--policy", policy, "--result", str(shard)], case / f"{key}.log")
                row = json.loads(shard.read_text())
                row.update(repetition=trial, decoder_process_wall_s=time.perf_counter()-start)
                with result.open("a", encoding="utf-8") as f:
                    print(json.dumps(row, ensure_ascii=False), file=f, flush=True)
                print(f"MEASURED {context} {mode} {key} {row['decode_s']:.3f}s "
                      f"{row['metrics']['profile_decode_proc_read_bytes']/2**20:.1f} MiB",
                      flush=True)
            if not args.keep_checkpoints:
                # The runner owns this freshly created case directory and its temporary checkpoint.
                shutil.rmtree(checkpoint)
    print("MATRIX_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
