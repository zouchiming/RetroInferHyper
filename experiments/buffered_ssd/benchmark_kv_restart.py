"""Persist a RetroInfer prefix and decode it in a fresh Linux process."""
import argparse
import contextlib
import ctypes
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import sys
import time

import numpy as np
import torch

from benchmark_retroinfer import MODEL, Capture, result_metrics, seed_prefill
from benchmark_ssd_no_advice import install_measurement
from config import generate_config
from model_hub import load_model, load_tokenizer

LAYOUTS = {
    "split": ("split", 100),
    "paired": ("paired_compact", 100),
    "hyperpage": ("hyperpage", 100),
    "pq50": ("hyperpage", 50),
}
TENSORS = ("centroids", "value_sum", "centroids_mask", "cluster_size", "steady_zone_keys", "steady_zone_values")
EVICT = os.posix_fadvise
PAGE_BYTES = os.sysconf("SC_PAGE_SIZE")
LIBC = ctypes.CDLL(None, use_errno=True)
LIBC.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
LIBC.mmap.restype = ctypes.c_void_p
LIBC.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
LIBC.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]


def resident_bytes(fds):
    total = 0
    for fd in fds:
        size = os.fstat(fd).st_size
        pages = (size + PAGE_BYTES - 1) // PAGE_BYTES
        if not pages:
            continue
        # PROT_NONE and MAP_SHARED allow residency inspection without page faults.
        address = LIBC.mmap(None, size, 0, 1, fd, 0)
        if address == ctypes.c_void_p(-1).value:
            raise OSError(ctypes.get_errno(), "mmap for mincore")
        try:
            vector = np.empty(pages, dtype=np.uint8)
            if LIBC.mincore(address, size, vector.ctypes.data) != 0:
                raise OSError(ctypes.get_errno(), "mincore")
            total += int(np.count_nonzero(vector & 1)) * PAGE_BYTES
        finally:
            LIBC.munmap(address, size)
    return total


def evict(fds):
    for fd in fds:
        EVICT(fd, 0, 0, os.POSIX_FADV_DONTNEED)


def fsync_dir(path):
    fd = os.open(path, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_manifest(path, obj):
    pending = path.with_suffix(".tmp")
    with pending.open("x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    pending.replace(path)
    fsync_dir(path.parent)


def setup_environment(args):
    backend, pq = LAYOUTS[args.layout]
    os.environ["RETROINFER_KV_DISK_LAYOUT"] = backend
    os.environ["RETROINFER_DISK_DIR"] = str(args.checkpoint / "scratch")
    os.environ["RETROINFER_PROFILE_WALL"] = "1"
    os.environ["RETROINFER_PROFILE_LAYERS"] = "1"
    os.environ["RI_HP_MODE"] = "learned"
    os.environ["RI_HP_PLAN"] = str(args.repo / "experiments/plans" / f"plan_{args.context}.json")
    os.environ["RI_HP_PQ_KEEP"] = str(pq)
    os.environ["RI_HP_PQ_CACHE"] = "page"
    os.environ["RI_HP_PQ_PROTECT"] = "4"
    os.environ["RI_HP_PAGE_CACHE_ONLY"] = "0"
    os.environ["RI_SSD_REQUIRE_CPP"] = "1"
    os.environ["RI_SSD_LOOKUP_MODE"] = "optimized"
    os.environ["RI_SSD_LOOKUP_PROFILE"] = "1"
    for key in ("RI_HP_TRACE", "RI_HP_STORAGE", "RI_KV_RESTORE_DIR"):
        os.environ.pop(key, None)
    if args.action == "decode":
        os.environ["RI_KV_RESTORE_DIR"] = str(args.checkpoint / "kv")
    install_measurement()


def prepare_model(args, actual_tokens, valid_start):
    start = time.perf_counter()
    tokenizer = load_tokenizer(args.model)
    model = load_model(args.model, actual_tokens + args.tokens, torch.bfloat16, "cuda:0", tokenizer)
    torch.cuda.synchronize()
    model_load = time.perf_counter() - start
    model.attention_type = "RetroInfer"
    model.batch_size = 1
    model.input_length = actual_tokens
    model.max_new_length = args.tokens
    model.prefill_bsz = 1
    model.prefill_method = "full"
    cfg = generate_config(args.model, actual_tokens, "RetroInfer", 0.018, 0.232, 0.05, False, False)
    cfg["RetroInfer"]["core"] = 16
    model.init_kv_cache(np.asarray(valid_start), cfg)
    cache = model.kv_cache
    if not cache.disk_kv or cache._native_disk is None or cache.will_update_index:
        raise RuntimeError("Expected native disk KV and a decode without appends")
    return model, tokenizer, model_load


def descriptors(cache, read_only=False):
    fds = [fd for group in cache._disk_fds for fd in group]
    if not fds:
        raise RuntimeError("Checkpoint KV descriptors are missing")
    for fd in fds:
        flags = fcntl.fcntl(fd, fcntl.F_GETFL)
        if flags & os.O_DIRECT or (read_only and flags & os.O_ACCMODE != os.O_RDONLY):
            raise RuntimeError("Expected buffered descriptors with the correct read-only flag")
    return fds


@torch.inference_mode()
def producer(args):
    fixture = json.loads((args.repo / "throughput_eval/test_data" / f"NIAH_{args.context}.json").read_text())[0]
    tokenizer = load_tokenizer(args.model)
    inputs = tokenizer([fixture["input"]], return_tensors="pt")
    count = inputs.input_ids.shape[1]
    valid_start = (inputs.attention_mask.shape[1] - inputs.attention_mask.sum(-1)).tolist()
    seed_prefill()
    model, _, load_s = prepare_model(args, count, valid_start)
    cache = model.kv_cache
    original_sync = cache.sync
    groups = {}

    def capture_sizes(layer, start_batch):
        if start_batch != 0 or layer in groups:
            raise RuntimeError("Expected one batch for the prefix checkpoint")
        groups[layer] = cache.cluster_size_cpu.clone()
        original_sync(layer, start_batch)

    cache.sync = capture_sizes
    fds = descriptors(cache)
    try:
        device_inputs = inputs.input_ids.to("cuda:0")
        torch.cuda.synchronize()
        start = time.perf_counter()
        with cache.measure_phase("prefill"):
            with cache.measure_wall("forward_dispatch"):
                logits = model.prefill_forward(device_inputs)
            with cache.measure_wall("sampling"):
                first_token = model.sampling(logits, do_sample=False)
            with cache.measure_wall("prepare_cache"):
                model.move()
            with cache.measure_wall("cuda_sync"):
                torch.cuda.synchronize()
        prefill_s = time.perf_counter() - start

        start = time.perf_counter()
        metadata_path = args.checkpoint / "metadata"
        metadata_path.mkdir()
        meta_bytes = 0
        for layer, wave in enumerate(cache.wave_buffer):
            data = {name: getattr(cache, name)[layer].cpu() for name in TENSORS}
            data["sizes"] = groups[layer]
            data["locations"] = wave.save_disk_locations() if cache._hyperpage else torch.empty(0, dtype=torch.int32)
            if cache._pq_books is not None:
                data["pq_codes"] = wave.save_pq_codes()
                data["pq_books"] = cache._pq_books[layer]
            layer_file = metadata_path / f"{layer:02d}.pt"
            with layer_file.open("xb") as f:
                torch.save(data, f)
                f.flush()
                os.fsync(f.fileno())
            meta_bytes += layer_file.stat().st_size
        fsync_dir(metadata_path)
        for fd in fds:
            os.fdatasync(fd)
        kv_allocated = sum(os.fstat(fd).st_blocks * 512 for fd in fds)
        kv_logical = sum(os.fstat(fd).st_size for fd in fds)
        snapshot_dir = args.checkpoint / "kv"
        Path(cache.disk_dir).rename(snapshot_dir)
        fsync_dir(snapshot_dir)
        evict(fds)
        data = dict(
            format=1, layout=args.layout, nominal_context=args.context, input_tokens=count, tokens=args.tokens,
            model=args.model, valid_start=valid_start, context=cache.context,
            static_pattern_total=cache.static_pattern_total, layers=cache.layer_num,
            first_token=first_token.cpu().tolist(), expected=str(fixture["answer"]), producer_pid=os.getpid(),
            prefill_s=prefill_s, model_load_s=load_s, persist_s=time.perf_counter()-start,
            kv_allocated_bytes=kv_allocated, kv_file_bytes=kv_logical, metadata_bytes=meta_bytes,
        )
        write_manifest(args.checkpoint / "manifest.json", data)
        print("PRODUCED " + json.dumps(data), flush=True)
    finally:
        cache.close_disk_kv()


def load_snapshot(cache, args, header):
    groups = cache.batch_groups
    if cache.layer_num != header["layers"] or cache.static_pattern_total != header["static_pattern_total"]:
        raise ValueError("Checkpoint geometry does not match model/cache configuration")
    for layer, wave in enumerate(cache.wave_buffer):
        data = torch.load(args.checkpoint / "metadata" / f"{layer:02d}.pt", map_location="cpu", weights_only=True)
        for name in TENSORS:
            destination = getattr(cache, name)[layer]
            source = data[name]
            if destination.shape != source.shape or destination.dtype != source.dtype:
                raise ValueError(f"Invalid checkpoint tensor {name}, layer {layer}")
            destination.copy_(source)
        sizes = data["sizes"]
        if sizes.shape != (groups, cache.n_centroids):
            raise ValueError(f"Invalid checkpoint cluster dimensions, layer {layer}")
        wave.load_disk_index(sizes, data["locations"])
        if cache._pq_books is not None:
            cache._pq_books[layer] = data["pq_books"]
            wave.load_pq_codes(data["pq_codes"], data["pq_books"])
    cache.context = header["context"]
    cache.static_pattern_total = header["static_pattern_total"]
    cache.attn_func = cache.sparse_attention


@torch.inference_mode()
def consumer(args):
    header = json.loads((args.checkpoint / "manifest.json").read_text())
    if (header["format"], header["layout"], header["nominal_context"], header["tokens"], header["model"]) != (
            1, args.layout, args.context, args.tokens, args.model):
        raise ValueError("Checkpoint does not match command line")
    if header["producer_pid"] == os.getpid():
        raise RuntimeError("Decode must run in a distinct process")
    start = time.perf_counter()
    model, tokenizer, model_load = prepare_model(args, header["input_tokens"], header["valid_start"])
    cache = model.kv_cache
    fds = descriptors(cache, read_only=True)
    try:
        init_s = time.perf_counter() - start - model_load
        start = time.perf_counter()
        load_snapshot(cache, args, header)
        model.move()
        output_ids = torch.tensor(header["first_token"], device="cuda:0", dtype=torch.int64)
        outputs = [output_ids]
        torch.cuda.synchronize()
        restore_s = time.perf_counter() - start

        start = time.perf_counter()
        # The prior process can leave asynchronous readahead briefly in flight.
        for attempt in range(5):
            evict(fds)
            resident_start = resident_bytes(fds)
            if not resident_start or attempt == 4:
                break
            time.sleep(0.08)
        cold_setup_s = time.perf_counter() - start
        if resident_start > 2**20:
            raise RuntimeError(f"Cold restart left more than 1 MiB of KV file pages resident: {resident_start}")
        cache.bench_proc, cache.bench_aio = {}, {}
        peak_sample = 0
        evict_s = 0.0
        residency_check_s = 0.0
        first_step_s = None
        stream = Capture(sys.stdout)
        start = time.perf_counter()
        with contextlib.redirect_stdout(stream), cache.measure_phase("decode"):
            for step in range(args.tokens - 1):
                with cache.measure_wall("forward_dispatch"):
                    logits = model.decode_forward(output_ids)
                with cache.measure_wall("sampling"):
                    output_ids = model.sampling(logits, do_sample=False)
                    outputs.append(output_ids)
                if step == 0:
                    torch.cuda.synchronize()
                    first_step_s = time.perf_counter()-start
                if args.policy == "step-evict":
                    if step in (0, (args.tokens-1)//2, args.tokens-2):
                        sample_begin = time.perf_counter()
                        peak_sample = max(peak_sample, resident_bytes(fds))
                        residency_check_s += time.perf_counter() - sample_begin
                    if step < args.tokens-2:
                        eviction_start = time.perf_counter()
                        evict(fds)
                        evict_s += time.perf_counter() - eviction_start
            with cache.measure_wall("cuda_sync"):
                torch.cuda.synchronize()
        decode_raw_s = time.perf_counter()-start
        decode_s = decode_raw_s-residency_check_s
        resident_end = resident_bytes(fds)
        with contextlib.redirect_stdout(stream):
            print(f"Prefilling latency: {header['prefill_s']:.9f} s")
            print(f"Decoding latency: {decode_s:.9f} s")
            cache.report_profile(header["prefill_s"], decode_s, model._model_weight_bytes())
        metrics = result_metrics(stream.getvalue())
        read_bytes = int(metrics["profile_decode_proc_read_bytes"])
        if not read_bytes:
            raise RuntimeError("Decode did not observe backing-device reads")
        tokens = torch.cat(outputs, dim=-1).cpu().reshape(-1).tolist()
        decoded = tokenizer.decode(tokens, skip_special_tokens=True)
        first_number = re.search(r"(?<!\d)\d+(?!\d)", decoded)
        data = dict(
            **header, decoder_pid=os.getpid(), decoder_model_load_s=model_load,
            decoder_init_s=init_s, restore_s=restore_s, cold_setup_s=cold_setup_s,
            decode_s=decode_s, first_step_s=first_step_s, eviction_s=evict_s, policy=args.policy,
            resident_start_bytes=resident_start, resident_end_bytes=resident_end, peak_sample_bytes=peak_sample,
            process_max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            correct=bool(first_number and first_number[0] == header["expected"]), output=decoded,
            output_hash=hashlib.sha256(np.asarray(tokens,dtype="<i8").tobytes()).hexdigest(),
            metrics=metrics,
        )
        print("RESTART_RESULT " + json.dumps(data, ensure_ascii=False), flush=True)
        if args.result:
            with args.result.open("a", encoding="utf-8") as f:
                print(json.dumps(data, ensure_ascii=False), file=f)
    finally:
        cache.close_disk_kv()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("produce", "decode"))
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--layout", choices=LAYOUTS, required=True)
    p.add_argument("--context", type=int, choices=(30000,60000), required=True)
    p.add_argument("--tokens", type=int, default=33)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--policy", choices=("cold-start","step-evict"), default="cold-start")
    p.add_argument("--result", type=Path)
    args=p.parse_args()
    if not 2 <= args.tokens <= 1025:
        p.error("A read-only checkpoint supports 1 to 1024 decode steps")
    args.checkpoint = args.checkpoint.resolve()
    args.repo = args.repo.resolve()
    if args.action == "produce":
        args.checkpoint.mkdir(parents=True, exist_ok=False)
    setup_environment(args)
    if args.action == "produce":
        producer(args)
    else:
        consumer(args)


if __name__ == "__main__":
    main()
