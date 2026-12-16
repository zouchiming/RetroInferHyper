"""Compare a bounded host KV read cache on the same-process buffered-AIO path."""
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

import numpy as np
import torch

from benchmark_kv_restart import LAYOUTS, descriptors, evict, resident_bytes
from benchmark_retroinfer import MODEL, Capture, result_metrics, seed_prefill
from benchmark_ssd_no_advice import install_measurement
from config import generate_config
from model_hub import load_model, load_tokenizer

POLICIES = ("ram0", "ram5")


def configure(args):
    for key in ("RI_HP_TRACE", "RI_HP_STORAGE", "RI_KV_RESTORE_DIR"):
        os.environ.pop(key, None)
    os.environ.update(
        RETROINFER_DISK_DIR=str(args.kv_dir),
        RETROINFER_PROFILE_WALL="1",
        RETROINFER_PROFILE_LAYERS="1",
        RI_SSD_REQUIRE_CPP="1",
        RI_SSD_LOOKUP_MODE="optimized",
        RI_SSD_LOOKUP_PROFILE="1",
        RI_HP_MODE="learned",
        RI_HP_PQ_CACHE="page",
        RI_HP_PQ_PROTECT="4",
        RI_HP_PAGE_CACHE_ONLY="0",
    )
    install_measurement()


def seal_and_evict(fds):
    start = time.perf_counter()
    for fd in fds:
        os.fdatasync(fd)
    sync_s = time.perf_counter() - start

    start = time.perf_counter()
    for attempt in range(5):
        evict(fds)
        resident = resident_bytes(fds)
        if not resident or attempt == 4:
            break
        time.sleep(0.08)
    if resident > 2**20:
        raise RuntimeError(f"Cold-start KV residency exceeds 1 MiB: {resident}")
    return sync_s, time.perf_counter() - start, resident


@torch.inference_mode()
def trial(args, model, tokenizer, inputs, expected, context, mode, policy, rep, warmup=False):
    pipeline_start = time.perf_counter()
    layout, pq = LAYOUTS[mode]
    ram_percent = int(policy[3:])
    os.environ.update(
        RETROINFER_KV_DISK_LAYOUT=layout,
        RI_HP_PQ_KEEP=str(pq),
        RI_HP_PLAN=str(args.repo / "experiments/plans" / f"plan_{context}.json"),
    )
    input_len = inputs.input_ids.shape[1]
    valid_start = (inputs.attention_mask.shape[1] - inputs.attention_mask.sum(-1)).tolist()
    tokens = 2 if warmup else 33
    model.attention_type = "RetroInfer"
    model.batch_size = 1
    model.input_length = input_len
    model.max_new_length = tokens
    model.prefill_bsz = 1
    model.prefill_method = "full"
    seed_prefill()
    cfg = generate_config(args.model, input_len, "RetroInfer", 0.018, 0.232, 0.05, False, False)
    cfg["RetroInfer"]["core"] = 16
    init_start = time.perf_counter()
    model.init_kv_cache(np.asarray(valid_start), cfg)
    cache = model.kv_cache
    cache_init_s = time.perf_counter() - init_start
    if not cache.disk_kv or cache._native_disk is None or cache.will_update_index:
        raise RuntimeError("Expected native buffered disk KV, with no index appends in this decode")
    fds = descriptors(cache)
    try:
        gpu_inputs = inputs.input_ids.to("cuda:0")
        torch.cuda.synchronize()
        start = time.perf_counter()
        with cache.measure_phase("prefill"):
            with cache.measure_wall("forward_dispatch"):
                logits = model.prefill_forward(gpu_inputs)
            with cache.measure_wall("sampling"):
                output_ids = model.sampling(logits, do_sample=False)
                outputs = [output_ids]
            with cache.measure_wall("prepare_cache"):
                model.move()
            with cache.measure_wall("cuda_sync"):
                torch.cuda.synchronize()
        prefill_s = time.perf_counter() - start

        sync_s, initial_evict_s, resident_start = seal_and_evict(fds)
        if model.kv_cache is not cache or cache.context != input_len:
            raise RuntimeError("Decode must continue from the same cache and Prefill position")
        fd_snapshot = tuple(fds)
        kv_payload_bytes = cache.layer_num * cache.batch_groups * cache.disk_stride * cache.head_dim * 2 * cache.stage_keys.element_size()
        budget = kv_payload_bytes * ram_percent // 100
        cache._native_disk.configure_host_read_cache(budget)
        peak_sample = 0
        instrumentation_s = 0.0
        start = time.perf_counter()
        with cache.measure_phase("decode"):
            for step in range(tokens-1):
                with cache.measure_wall("forward_dispatch"):
                    logits = model.decode_forward(output_ids)
                with cache.measure_wall("sampling"):
                    output_ids = model.sampling(logits, do_sample=False)
                    outputs.append(output_ids)
                if step == 0:
                    torch.cuda.synchronize()
                    first_step_s = time.perf_counter() - start
                if not warmup and step in (0, (tokens-1)//2, tokens-2):
                    sample_begin = time.perf_counter()
                    peak_sample = max(peak_sample, resident_bytes(fds))
                    instrumentation_s += time.perf_counter() - sample_begin
            with cache.measure_wall("cuda_sync"):
                torch.cuda.synchronize()
        finish = time.perf_counter()
        decode_s = finish-start-instrumentation_s
        end_to_end_s = finish-pipeline_start-instrumentation_s
        if tuple(descriptors(cache)) != fd_snapshot or model.kv_cache is not cache:
            raise RuntimeError("KV handles or cache changed between Prefill and Decode")
        resident_end = resident_bytes(fds)
        if warmup:
            return
        stream = Capture(sys.stdout)
        with contextlib.redirect_stdout(stream):
            print(f"Prefilling latency: {prefill_s:.9f} s")
            print(f"Decoding latency: {decode_s:.9f} s")
            cache.report_profile(prefill_s, decode_s, model._model_weight_bytes())
        metrics = result_metrics(stream.getvalue())
        if metrics["profile_decode_proc_read_bytes"] <= 0:
            raise RuntimeError("Cold Decode did not read data from the backing device")
        host = dict(cache._native_disk.host_read_stats())
        if (host["peak_bytes"] > budget or host["miss_ops"] != int(metrics["profile_disk_read_ops"])
                or host["miss_bytes"] != int(metrics["profile_io_read_bytes"]) or host["kernel_evict_calls"] == 0):
            raise RuntimeError("Host read-cache capacity, SSD accounting or eviction did not match")
        ids = torch.cat(outputs, dim=-1).cpu().reshape(-1).tolist()
        decoded = tokenizer.decode(ids, skip_special_tokens=True)
        answer = re.search(r"(?<!\d)\d+(?!\d)", decoded)
        row = dict(
            context=context, actual_tokens=input_len, layout=mode, policy=policy,
            repetition=rep, pid=os.getpid(), decode_steps=tokens-1,
            cache_init_s=cache_init_s, prefill_s=prefill_s, initial_flush_s=sync_s, initial_evict_s=initial_evict_s,
            decode_s=decode_s, end_to_end_s=end_to_end_s, inference_only_s=prefill_s+decode_s,
            first_step_s=first_step_s, ram_percent=ram_percent, logical_kv_payload_bytes=kv_payload_bytes, host_cache=host,
            resident_start_bytes=resident_start, resident_end_bytes=resident_end,
            sampled_step_peak_bytes=peak_sample, correct=bool(answer and answer[0]==expected),
            output_hash=hashlib.sha256(np.asarray(ids,dtype="<i8").tobytes()).hexdigest(),
            output=decoded, expected=expected, metrics=metrics,
        )
        with args.output.open("a", encoding="utf-8") as f:
            print(json.dumps(row, ensure_ascii=False), file=f, flush=True)
        print(f"MEASURED {context} {mode} {policy} {rep} prefill={prefill_s:.3f}s decode={decode_s:.3f}s "
              f"e2e={end_to_end_s:.3f}s disk={metrics['profile_decode_proc_read_bytes']/2**20:.1f} MiB "
              f"hits={host['hit_ops']} peak={host['peak_bytes']/2**20:.1f}MiB correct={row['correct']}", flush=True)
    finally:
        cache.close_disk_kv()
        model.kv_cache = None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--kv-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--control-repeats", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.control_repeats <= args.repeats:
        parser.error("Require 1 <= control repeats <= test repeats")
    if args.output.exists() and not args.resume:
        parser.error("Choose an unused output file or use --resume")
    completed = set()
    if args.output.exists():
        for line in args.output.read_text().splitlines():
            record = json.loads(line)
            completed.add((record["context"],record["layout"],record["policy"],record["repetition"]))

    configure(args)
    tokenizer = load_tokenizer(args.model)
    cases = {}
    for context in (30000, 60000):
        fixture = json.loads((args.repo / "throughput_eval/test_data" / f"NIAH_{context}.json").read_text())[0]
        cases[context] = tokenizer([fixture["input"]], return_tensors="pt"), str(fixture["answer"])
    max_len = max(inputs.input_ids.shape[1] for inputs, _ in cases.values())+33
    model = load_model(args.model, max_len, torch.bfloat16, "cuda:0", tokenizer)
    print(f"MODEL_READY PID={os.getpid()}", flush=True)
    for context, (inputs, expected) in cases.items():
        trial(args, model, tokenizer, inputs, expected, context, "split", "ram0", 0, warmup=True)
        print(f"WARMUP_COMPLETE {context}", flush=True)
    for rep in range(1,args.repeats+1):
        for context in (cases if rep%2 else reversed(cases)):
            inputs, expected = cases[context]
            modes = list(LAYOUTS)
            shift = (rep-1) % len(modes)
            for index, mode in enumerate(modes[shift:]+modes[:shift]):
                order = POLICIES if (rep+index)%2 else POLICIES[::-1]
                for policy in order:
                    if (policy == "ram0" and rep > args.control_repeats) or (context,mode,policy,rep) in completed:
                        continue
                    print(f"RUN {context} {mode} {policy} {rep}", flush=True)
                    trial(args, model, tokenizer, inputs, expected, context, mode, policy, rep)
    print("RAM_CACHE_MATRIX_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
