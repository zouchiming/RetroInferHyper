"""Trace and compare GPU-bound token filtering on Direct I/O HyperPage."""
import argparse
from collections import Counter, defaultdict
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
from time import perf_counter, sleep

import numpy as np
import torch

from benchmark_kv_restart import evict, resident_bytes
from benchmark_retroinfer import MODEL, Capture, result_metrics, seed_prefill
from benchmark_ssd_no_advice import proc_io
from config import generate_config
from model_hub import load_model, load_tokenizer


MODES = ("buffered_pq50", "direct_pq50", "direct_threshold", "direct_coaccess")
BUFFERED_LAYOUTS = {"buffered_split": "split", "buffered_paired": "paired_compact"}
COACCESS_MODES = ("direct_coaccess", "direct_coaccess_overlap",
                  "direct_coaccess_top50_overlap", "direct_coaccess_top10_overlap")
TOKEN_KEEP_PERCENT = {
    "direct_top50_overlap": 50,
    "direct_coaccess_top50_overlap": 50,
    "direct_top10_overlap": 10,
    "direct_coaccess_top10_overlap": 10,
}
OVERLAP_MODES = ("direct_coaccess_overlap", *TOKEN_KEEP_PERCENT)
LAYOUT_TRAINING_STEPS = 32


def seal_and_evict(fds):
    start = perf_counter()
    for fd in fds:
        os.fdatasync(fd)
    flushed = perf_counter()
    for attempt in range(5):
        evict(fds)
        resident = resident_bytes(fds)
        if not resident or attempt == 4:
            break
        sleep(0.08)
    if resident > 2**20:
        raise RuntimeError(f"Cold-start KV cache still contains {resident} bytes")
    return flushed - start, perf_counter() - flushed, resident


def save_baseline_locations(cache, path):
    shape = (cache.layer_num, cache.batch_groups, cache.disk_stride)
    output = np.lib.format.open_memmap(path, mode="w+", dtype=np.int32, shape=shape)
    positions = np.arange(shape[-1], dtype=np.int32)
    for layer, wave in enumerate(cache.wave_buffer):
        coords = wave.save_disk_locations().numpy()
        for head, row in enumerate(coords):
            chunks = np.flatnonzero(row >= 0)
            lengths = np.diff(chunks, append=shape[-1])
            if chunks[0] != 0 or (lengths < 1).any() or (lengths > 8).any():
                raise ValueError("Original HyperPage layout does not cover the token stride")
            offsets = np.repeat(chunks, lengths)
            output[layer, head] = row[offsets] + positions - offsets
    output.flush()


def group_nearby_tokens(positions, histories):
    """Exchange similar tokens with unused lanes when the trace loses a page touch."""
    values = histories.tolist()
    occupants = [-1] * (8 * (int(positions.max()) // 8 + 1))
    for i, place in enumerate(positions):
        occupants[int(place)] = i
    by_history = defaultdict(list)
    for i in np.flatnonzero(histories):
        by_history[values[int(i)]].append(int(i))
    total_saved = 0
    moves = 0
    for signature, tokens in sorted(by_history.items(), key=lambda pair: (-pair[0].bit_count(), -len(pair[1]))):
        if len(tokens) < 2:
            continue
        pages = Counter(int(positions[t]) // 8 for t in tokens)
        if len(pages) < 2:
            continue
        donors = iter(sorted(tokens, key=lambda t: pages[int(positions[t]) // 8]))
        placed = set()
        for target, _ in pages.most_common():
            lanes = range(target * 8, target * 8 + 8)
            if not any(occupants[i] >= 0 and values[occupants[i]] == signature for i in lanes):
                continue
            placed.add(target)
            # Each target already contains at least one token with this access history.
            for lane in lanes:
                cold = occupants[lane]
                if cold < 0 or values[cold]:
                    continue
                for hot in donors:
                    source = int(positions[hot])
                    source_page = source // 8
                    if source_page in placed:
                        continue
                    union = 0
                    for i in range(source_page * 8, source_page * 8 + 8):
                        token = occupants[i]
                        if token >= 0 and token != hot:
                            union |= values[token]
                    gain = (signature & ~union).bit_count()
                    if not gain:
                        continue
                    positions[hot], positions[cold] = lane, source
                    occupants[lane], occupants[source] = hot, cold
                    total_saved += gain
                    moves += 1
                    break
    return moves, total_saved


def fit_token_pages(path, traces, layers, heads, stride, gap, base=None):
    if len(traces) > 2:
        raise ValueError("Token layout fitting supports at most 64 captured steps")
    masks = np.zeros((layers, heads, stride), dtype=np.uint64)
    for rep, trace in enumerate(traces):
        calls = [0] * layers
        with trace.open("rb") as file:
            while len(header := np.fromfile(file, dtype="<i4", count=2)):
                layer, count = map(int, header)
                assert 0 <= layer < layers and 0 <= count <= heads * stride
                data = np.fromfile(file, dtype="<i4", count=2 * count).reshape(-1, 2)
                assert len(data) == count and (data >= 0).all()
                assert (data[:, 0] < heads).all() and (data[:, 1] < stride).all()
                step = calls[layer]
                assert step < LAYOUT_TRAINING_STEPS, (layer, step)
                masks[layer, data[:, 0], data[:, 1]] |= np.uint64(1 << (LAYOUT_TRAINING_STEPS * rep + step))
                calls[layer] += 1
        assert calls == [LAYOUT_TRAINING_STEPS] * layers, calls
    order_map = np.lib.format.open_memmap(path, mode="w+", dtype=np.int32, shape=masks.shape)
    indexes = np.arange(stride, dtype=np.int32)
    baseline = np.load(base, mmap_mode="r", allow_pickle=False) if base else None
    moves, pages_saved = 0, 0
    for ldx in range(layers):
        for head in range(heads):
            if baseline is None:
                # Identical access histories go together, with input order breaking ties.
                order = np.argsort(masks[ldx, head], kind="stable")
                order_map[ldx, head, order] = indexes
            else:
                order_map[ldx, head] = baseline[ldx, head]
                swaps, saved = group_nearby_tokens(order_map[ldx, head], masks[ldx, head])
                moves += swaps
                pages_saved += saved
    order_map.flush()
    del order_map
    print(f"FITTED {path.name} traces={len(traces)} active_tokens={np.count_nonzero(masks)} gap={gap} "
          f"swaps={moves} training_page_touches_saved={pages_saved}", flush=True)


@contextlib.contextmanager
def instrument(cache, name, result):
    before = proc_io()
    backend = cache._native_disk
    submit, events = backend.submit_s, backend.getevents_s
    with cache.measure_phase(name):
        yield
    after = proc_io()
    result[f"{name}_ssd_read_bytes"] = after["read_bytes"] - before["read_bytes"]
    result[f"{name}_ssd_write_bytes"] = after["write_bytes"] - before["write_bytes"]
    result[f"{name}_io_submit_s"] = backend.submit_s - submit
    result[f"{name}_io_getevents_s"] = backend.getevents_s - events


@torch.inference_mode()
def trial(args, model, tokenizer, context, case, mode, rep, train=False, warm=False):
    start = perf_counter()
    inputs, expected = case
    keep_percent = TOKEN_KEEP_PERCENT.get(mode)
    threshold = keep_percent is None and (mode == "direct_threshold" or mode in COACCESS_MODES)
    disk_layout = BUFFERED_LAYOUTS.get(mode, "hyperpage")
    use_hyperpage = disk_layout == "hyperpage"
    direct = use_hyperpage and mode != "buffered_pq50"
    async_prefill = mode in OVERLAP_MODES
    token_plan = args.out / f"token_plan_{context}.npy"
    cluster_plan = args.repo / "experiments/plans" / f"plan_{context}.json"
    os.environ.update(
        RETROINFER_KV_DISK_LAYOUT=disk_layout,
        RI_KV_DIRECT_IO=str(int(direct)),
        RI_KV_ASYNC_PREFILL=str(int(async_prefill)),
        RI_HP_PQ_KEEP="50" if mode in ("buffered_pq50", "direct_pq50") else "100",
        RI_HP_MODE="learned" if cluster_plan.is_file() else "sequential",
        RI_HP_PLAN=str(cluster_plan),
    )
    for var in ("RI_HP_TOKEN_SCORE_GAP", "RI_HP_TOKEN_KEEP_PERCENT", "RI_HP_TOKEN_PLAN"):
        os.environ.pop(var, None)
    if threshold:
        os.environ["RI_HP_TOKEN_SCORE_GAP"] = str(args.gap)
    if keep_percent is not None:
        os.environ["RI_HP_TOKEN_KEEP_PERCENT"] = str(keep_percent)
    if mode in COACCESS_MODES:
        os.environ["RI_HP_TOKEN_PLAN"] = str(token_plan)

    input_len = inputs.input_ids.shape[1]
    decode_steps = args.decode_steps
    if warm:
        decode_steps = 2
    elif train:
        decode_steps = LAYOUT_TRAINING_STEPS
    tokens = decode_steps + 1
    model.attention_type, model.batch_size = "RetroInfer", 1
    model.input_length, model.max_new_length = input_len, tokens
    model.prefill_bsz, model.prefill_method = 1, "full"
    seed_prefill()
    rng = torch.Generator(device="cuda:0").manual_seed(40301 + rep)

    def sample(logits):
        if not train:
            return model.sampling(logits, do_sample=False)
        # Sample a continuation for layout fitting. Evaluation uses separate greedy generation.
        logits = logits.reshape(-1, logits.shape[-1]).float()
        scores, ids = logits.topk(5, dim=-1)
        return ids.gather(-1, torch.multinomial((scores / 0.9).softmax(-1), 1, generator=rng))

    cfg = generate_config(args.model, input_len, "RetroInfer", 0.018, 0.232, 0.05, False, False)
    cfg["RetroInfer"]["core"] = 16
    cfg_cache = cfg["RetroInfer"]
    stride = input_len - cfg_cache["static_pattern_start"] - cfg_cache["static_pattern_end"]
    shape = (model.num_layers, model.num_key_value_heads, stride)
    expected_kv = None
    if not use_hyperpage:
        expected_kv = shape[0] * shape[1] * stride * model.head_dim * 4
    if args.packing == "dense" and (train or mode in COACCESS_MODES):
        if train:
            # Training starts from dense cluster order so even the trace pass uses bounded SSD space.
            identity_path = args.out / f"training_locations_{context}.npy"
            if not identity_path.is_file():
                identity = np.lib.format.open_memmap(identity_path, mode="w+", dtype=np.int32, shape=shape)
                identity[:] = np.arange(stride, dtype=np.int32)
                identity.flush()
                del identity
            os.environ["RI_HP_TOKEN_PLAN"] = str(identity_path)
        expected_kv = shape[0] * shape[1] * ((stride + 7) // 8) * 4096
    if expected_kv is not None and shutil.disk_usage(args.out).free < expected_kv + 2**30:
        raise RuntimeError(f"Need {expected_kv:,} bytes for KV plus 1 GiB of SSD headroom")
    valid = (inputs.attention_mask.shape[1] - inputs.attention_mask.sum(-1)).tolist()
    init_start = perf_counter()
    model.init_kv_cache(np.asarray(valid), cfg)
    cache = model.kv_cache
    init_s = perf_counter() - init_start
    stats = {}
    try:
        backend = cache._native_disk
        fds = [fd for group in cache._disk_fds for fd in group]
        files_per_layer = 2 if disk_layout == "split" else 1
        assert not cache.will_update_index and backend is not None and len(fds) == cache.layer_num * files_per_layer
        assert all(bool(fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_DIRECT) == direct for fd in fds)
        trace = args.out / f"token_trace_{context}_{rep}.bin"
        if train:
            backend.capture_tokens(str(trace))
        gpu_inputs = inputs.input_ids.to("cuda:0")
        torch.cuda.synchronize()
        writes_before = proc_io()["write_bytes"]
        start_prefill = perf_counter()
        with instrument(cache, "prefill", stats):
            output_ids = sample(model.prefill_forward(gpu_inputs))
            outputs = [output_ids]
            with cache.measure_wall("prepare_cache"):
                model.move()
            torch.cuda.synchronize()
        prefill_s = perf_counter() - start_prefill
        drain_s = 0.0
        if async_prefill:
            start_drain = perf_counter()
            cache.finish_prefill_writes()
            drain_s = perf_counter() - start_drain
        write_batches, buffer_wait_s, write_submit_s, write_getevents_s = backend.async_prefill_write_stats()
        if async_prefill:
            assert write_batches == cache.layer_num, write_batches
            stats["prefill_io_submit_s"] += write_submit_s
            stats["prefill_io_getevents_s"] += write_getevents_s
        if train and rep == 0 and args.packing == "anchored":
            save_baseline_locations(cache, args.out / f"baseline_locations_{context}.npy")
        if direct:
            start_flush = perf_counter()
            for fd in fds:
                os.fdatasync(fd)
            sync_s, evict_s = perf_counter() - start_flush, 0.0
            initial_resident = resident_bytes(fds)
            assert initial_resident <= 2**20, initial_resident
        else:
            sync_s, evict_s, initial_resident = seal_and_evict(fds)
        stats["prefill_ssd_write_bytes"] = proc_io()["write_bytes"] - writes_before
        raw_bytes = cache.layer_num * cache.batch_groups * cache.disk_stride * cache.head_dim * 4
        allocated_kv_bytes = sum(os.fstat(fd).st_blocks * 512 for fd in fds)
        backend.configure_host_read_cache(raw_bytes // 20)
        start_decode = perf_counter()
        with instrument(cache, "decode", stats):
            for _ in range(decode_steps):
                output_ids = sample(model.decode_forward(output_ids))
                outputs.append(output_ids)
            torch.cuda.synchronize()
        finish = perf_counter()
        if warm:
            return None
        stream = Capture(os.sys.stdout)
        with contextlib.redirect_stdout(stream):
            print(f"Prefilling latency: {prefill_s:.9f} s")
            print(f"Decoding latency: {finish - start_decode:.9f} s")
            cache.report_profile(prefill_s, finish - start_decode, model._model_weight_bytes())
        metrics = result_metrics(stream.getvalue())
        host = dict(backend.host_read_stats())
        staged, prepared, submitted = backend.token_io_stats()
        candidates, selected = map(sum, zip(*(wave.token_selection_stats() for wave in cache.wave_buffer)))
        assert stats["decode_ssd_read_bytes"] > 0
        assert host["peak_bytes"] <= raw_bytes // 20
        assert host["miss_ops"] == backend.read_ops and host["miss_bytes"] == backend.read_bytes
        if use_hyperpage:
            assert submitted == host["miss_ops"] and host["miss_bytes"] == submitted * 4096
            assert prepared == submitted + host["hit_ops"]
        assert not (threshold or keep_percent is not None) or 0 < staged <= selected <= candidates
        if keep_percent is not None:
            queries = decode_steps * cache.layer_num * cache.batch_groups
            scaled_candidates = candidates * keep_percent
            assert (scaled_candidates + 99) // 100 <= selected <= (scaled_candidates + 99 * queries) // 100, (
                candidates, selected, keep_percent)
        assert bool(host["kernel_evict_calls"]) != direct
        end_resident = resident_bytes(fds)
        if direct:
            assert end_resident <= 2**20, end_resident
        ids = torch.cat(outputs, dim=-1).cpu().reshape(-1).tolist()
        assert len(ids) == tokens
        output = tokenizer.decode(ids, skip_special_tokens=True)
        answer = re.search(r"(?<!\d)\d+(?!\d)", output)
        correct = bool(answer and answer[0] == expected)
        row = dict(mode=mode, repetition=rep, context=context, input_len=input_len, pid=os.getpid(),
                   training=train, direct=direct, score_gap=args.gap if threshold else None,
                   token_keep_percent=keep_percent, disk_layout=disk_layout, packing=args.packing,
                   decode_steps=decode_steps, output_tokens=tokens,
                   prefill_s=prefill_s, decode_s=finish-start_decode, end_to_end_s=finish-start,
                   drain_s=drain_s, flush_s=sync_s, evict_s=evict_s,
                   prefill_ready_s=prefill_s+drain_s+sync_s,
                   async_write_batches=write_batches, prefill_write_buffer_wait_s=buffer_wait_s,
                   async_write_submit_s=write_submit_s, async_write_getevents_s=write_getevents_s,
                   cache_init_s=init_s, raw_kv_bytes=raw_bytes, allocated_kv_bytes=allocated_kv_bytes,
                   logical_kv_file_bytes=backend.file_bytes() * len(fds),
                   initial_resident_bytes=initial_resident, end_resident_bytes=end_resident,
                   candidate_tokens=candidates, selected_tokens=selected, h2d_kv_bytes=staged*512,
                   prepared_pages=prepared if use_hyperpage else None,
                   submitted_pages=submitted if use_hyperpage else None, host_cache=host,
                   output_hash=hashlib.sha256(np.asarray(ids,dtype="<i8").tobytes()).hexdigest(),
                   correct=correct, output=output, expected=expected, metrics=metrics, **stats)
        name = "training.jsonl" if train else "trials.jsonl"
        with (args.out / name).open("a", encoding="utf-8") as file:
            print(json.dumps(row, ensure_ascii=False), file=file)
        print(f"MEASURED {context} {mode} {rep} train={train} prefill={prefill_s:.3f}s "
              f"drain={drain_s:.3f}s flush={sync_s:.3f}s "
              f"decode={row['decode_s']:.3f}s steps={decode_steps} aio_ops={host['miss_ops']} "
              f"ssd={stats['decode_ssd_read_bytes']/2**20:.1f}MiB "
              f"h2d={row['h2d_kv_bytes']/2**20:.1f}MiB correct={correct}", flush=True)
        if train:
            backend.finish_token_trace()
            return trace, (cache.layer_num, cache.batch_groups, cache.disk_stride)
    finally:
        cache.close_disk_kv()
        model.kv_cache = None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--gap", type=float, default=4.0)
    parser.add_argument("--contexts", default="30000,60000")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--decode-steps", type=int, default=99,
                        help="Timed Decode steps; Prefill generates the first output token")
    parser.add_argument("--training-repeats", type=int, default=2)
    parser.add_argument("--skip-warmup", action="store_true")
    parser.add_argument("--modes", default=",".join(MODES))
    parser.add_argument("--packing", choices=("anchored", "dense"), default="anchored")
    args = parser.parse_args()
    modes = args.modes.split(",")
    if not set(modes).issubset((*MODES, *BUFFERED_LAYOUTS, *COACCESS_MODES, *TOKEN_KEEP_PERCENT)):
        parser.error("unknown benchmark mode")
    if not 1 <= args.decode_steps <= 1024:
        parser.error("--decode-steps must be 1..1024 for the fixed-index benchmark")
    args.out.mkdir(exist_ok=True, parents=True)
    kv_dir = args.out / "kv"
    kv_dir.mkdir(exist_ok=True)
    previous = args.out / "trials.jsonl"
    rows = list(map(json.loads, previous.read_text().splitlines())) if previous.exists() else []
    if any(row.get("decode_steps", LAYOUT_TRAINING_STEPS) != args.decode_steps for row in rows):
        parser.error("use a separate output directory for each Decode step count")
    done = {(row["context"], row["mode"], row["repetition"]) for row in rows}
    for key in ("RI_HP_TRACE", "RI_HP_STORAGE", "RI_KV_RESTORE_DIR"):
        os.environ.pop(key, None)
    os.environ.update(
        RETROINFER_DISK_DIR=str(kv_dir), RETROINFER_PROFILE_WALL="1", RETROINFER_PROFILE_LAYERS="1",
        RI_SSD_REQUIRE_CPP="1", RI_SSD_LOOKUP_MODE="optimized", RI_SSD_LOOKUP_PROFILE="1",
        RI_HP_MODE="learned", RI_HP_PQ_CACHE="page", RI_HP_PQ_PROTECT="4", RI_HP_PAGE_CACHE_ONLY="0",
    )
    tokenizer = load_tokenizer(args.model)
    cases = {}
    for context in map(int, args.contexts.split(",")):
        fixture = json.loads((args.repo / "throughput_eval/test_data" / f"NIAH_{context}.json").read_text())[0]
        cases[context] = tokenizer([fixture["input"]], return_tensors="pt"), str(fixture["answer"])
    max_steps = max(args.decode_steps, LAYOUT_TRAINING_STEPS)
    model = load_model(args.model, max(x.input_ids.shape[1] for x, _ in cases.values()) + max_steps + 1,
                       torch.bfloat16, "cuda:0", tokenizer)
    print(f"MODEL_READY PID={os.getpid()}", flush=True)
    training_percent = next((TOKEN_KEEP_PERCENT[mode] for mode in modes if mode in TOKEN_KEEP_PERCENT), None)
    training_mode = "direct_threshold" if training_percent is None else f"direct_top{training_percent}_overlap"
    for context, case in cases.items():
        if not args.skip_warmup:
            warmup_mode = modes[0] if modes[0] in BUFFERED_LAYOUTS else "direct_pq50"
            trial(args, model, tokenizer, context, case, warmup_mode, 0, warm=True)
        plan = args.out / f"token_plan_{context}.npy"
        if any(m in COACCESS_MODES for m in modes) and not plan.exists():
            traces = []
            for rep in range(args.training_repeats):
                trace, shape = trial(args, model, tokenizer, context, case, training_mode, rep, train=True)
                traces.append(trace)
            base = args.out / f"baseline_locations_{context}.npy"
            fit_token_pages(plan, traces, *shape, args.gap, base if args.packing == "anchored" else None)
    for rep in range(1, args.repeats + 1):
        for context, case in (cases.items() if rep % 2 else reversed(cases.items())):
            for mode in (modes if rep % 2 else reversed(modes)):
                if (context, mode, rep) in done:
                    continue
                print(f"RUN {context} {mode} {rep}", flush=True)
                trial(args, model, tokenizer, context, case, mode, rep)
    print("TOKEN_DIRECT_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
