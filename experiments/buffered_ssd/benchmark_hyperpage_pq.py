"""Compare HyperPage against compressed-key page selection with buffered Linux AIO."""
import argparse
import contextlib
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import sys
import time

import numpy as np
import torch

from benchmark_retroinfer import MODEL, Capture, result_metrics, seed_prefill
from benchmark_ssd_no_advice import install_measurement
from config import generate_config
from model_hub import load_model, load_tokenizer


def install_cold_start(posix_fadvise):
    """Flush and evict only the just-created benchmark KV files."""
    cache_type = importlib.import_module("cache_hub.retroinfer_cache").retroinfer_cache
    phase = cache_type.measure_phase
    report = cache_type.report_profile

    @contextlib.contextmanager
    def measured_phase(cache, name):
        if name == "decode":
            start = time.perf_counter()
            for group in cache._disk_fds:
                for fd in group:
                    os.fdatasync(fd)
                    posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            cache.pq_cold_setup_s = time.perf_counter() - start
        with phase(cache, name):
            yield

    def measured_report(cache, *args):
        report(cache, *args)
        print(f"PROFILE pq_cold_setup_s {cache.pq_cold_setup_s:.9f}")

    cache_type.measure_phase = measured_phase
    cache_type.report_profile = measured_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--plans", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--contexts", default="30000,60000")
    parser.add_argument("--keep", default="100,75,50")
    parser.add_argument("--protect", type=int, default=4)
    parser.add_argument("--pq-cache", choices=("page", "cluster"), default="page")
    parser.add_argument("--page-cache-control", action="store_true")
    parser.add_argument("--cold-start", action="store_true",
                        help="fdatasync and advise eviction before decode, with separate setup timing")
    parser.add_argument("--tokens", type=int, default=33)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--layout", choices=("learned", "sequential"), default="learned")
    parser.add_argument("--needles", default="", help="Replacement needles, comma-separated, with sequential layout")
    parser.add_argument("--depths", default="", help="Optional comma-separated insertion depths as percentages")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    result_file = args.out / "hyperpage_pq.jsonl"
    if result_file.exists():
        parser.error("Choose a new output directory.")
    if args.needles and args.layout != "sequential":
        parser.error("Alternative prefixes require the sequential HyperPage layout.")
    if "RETROINFER_DISK_DIR" not in os.environ:
        parser.error("Set RETROINFER_DISK_DIR to a writable SSD location.")
    os.environ["RI_SSD_REQUIRE_CPP"] = "1"
    os.environ["RI_SSD_LOOKUP_PROFILE"] = "1"
    os.environ["RI_SSD_LOOKUP_MODE"] = "optimized"
    os.environ["RETROINFER_PROFILE_WALL"] = "1"
    os.environ["RETROINFER_PROFILE_LAYERS"] = "1"
    os.environ["RETROINFER_KV_DISK_LAYOUT"] = "hyperpage"
    os.environ["RI_HP_MODE"] = args.layout
    os.environ["RI_HP_PQ_PROTECT"] = str(args.protect)
    os.environ["RI_HP_PQ_CACHE"] = args.pq_cache
    os.environ.pop("RI_HP_TRACE", None)
    os.environ.pop("RI_HP_STORAGE", None)
    posix_fadvise = os.posix_fadvise
    install_measurement()
    if args.cold_start:
        install_cold_start(posix_fadvise)

    contexts = tuple(map(int, args.contexts.split(",")))
    variants = [(keep, False) for keep in map(int, args.keep.split(","))]
    if args.page_cache_control:
        variants.insert(1, (100, True))
    needles = args.needles.split(",") if args.needles else [None]
    depths = tuple(map(float, args.depths.split(","))) if args.depths else ()
    if depths and (not args.needles or len(depths) != len(needles) or not all(0 < d < 100 for d in depths)):
        parser.error("--depths needs one percentage between 0 and 100 for each alternate needle")
    tokenizer = load_tokenizer(args.model)
    prompts = {}
    for context in contexts:
        path = args.repo / "throughput_eval" / "test_data" / f"NIAH_{context}.json"
        fixture = json.loads(path.read_text())[0]
        expected = str(fixture["answer"])
        for case, needle in enumerate(needles):
            prompt = fixture["input"]
            answer = expected if needle is None else needle
            depth = fixture.get("depth_percent")
            if needle is not None and depths:
                needle_line = f"\nThe special magic Dubai number is: {expected}\n"
                if prompt.count(needle_line) != 1:
                    raise ValueError(f"Expected exactly one needle line in context {context}")
                prompt = prompt.replace(needle_line, "\n")
                question = prompt.rindex("\nQuestion:")
                depth = depths[case]
                pos = prompt.find("\n", int(question * depth / 100), question)
                if pos < 0:
                    raise ValueError("No line break near needle insertion point")
                prompt = prompt[:pos] + needle_line.replace(expected, needle) + prompt[pos + 1:]
            elif needle is not None:
                prompt, found = re.subn(rf"(?<!\d){re.escape(expected)}(?!\d)", needle, prompt)
                if found != 1:
                    raise ValueError(f"Expected exactly one needle in context {context}")
            prompts[context, needle] = tokenizer([prompt], return_tensors="pt"), answer, depth
    length = max(x.input_ids.shape[1] for x, _, _ in prompts.values())
    model = load_model(args.model, length + args.tokens, torch.bfloat16, "cuda:0")

    def run(key, variant, trial, warmup=False):
        keep, page_only = variant
        context, needle = key
        inputs, expected, depth = prompts[key]
        input_len = inputs.input_ids.shape[1]
        os.environ["RI_HP_PQ_KEEP"] = str(keep)
        os.environ["RI_HP_PAGE_CACHE_ONLY"] = "1" if page_only else "0"
        if args.layout == "learned":
            os.environ["RI_HP_PLAN"] = str(args.plans / f"plan_{context}.json")
        else:
            os.environ.pop("RI_HP_PLAN", None)
        seed_prefill()
        cfg = generate_config(args.model, input_len, "RetroInfer", 0.018, 0.232, 0.05, False, False)
        cfg["RetroInfer"]["core"] = 16
        stream = Capture(sys.stdout)
        start = time.perf_counter()
        with contextlib.redirect_stdout(stream):
            tokens = model.generate(
                attention_type="RetroInfer", inputs_ids=inputs.input_ids.to("cuda:0"),
                attention_masks=inputs.attention_mask, max_new_length=2 if warmup else args.tokens,
                attn_config=cfg, do_sample=False, ignore_eos=True, prefill_bsz=1, prefill_method="full",
            )[0]
        call_s = time.perf_counter() - start
        if warmup:
            return
        output = tokenizer.decode(tokens, skip_special_tokens=True)
        number = re.search(r"(?<!\d)\d+(?!\d)", output)
        metrics = result_metrics(stream.getvalue())
        assert metrics["profile_pq_keep_percent"] == keep and metrics["profile_disk_implementation"] == "cpp"
        assert metrics["profile_io_advice"] == "off"
        if keep < 100:
            assert metrics["profile_pq_scored_pages"] > metrics["profile_pq_kept_scored_pages"] > 0
        decode_s = metrics["decoding_s"] - metrics.get("profile_pq_cold_setup_s", 0)
        if args.cold_start and metrics["profile_decode_proc_read_bytes"] <= 0:
            raise RuntimeError("Cold-start run did not observe backing-device reads")
        row = dict(context=context, actual_context=input_len, needle=needle, depth=depth, pct=keep, protect=args.protect,
                   layout=args.layout, pq_cache="page_only" if page_only else (args.pq_cache if keep < 100 else "original"),
                   cache_start="evicted" if args.cold_start else "warm",
                   trial=trial, generated_tokens=len(tokens), decode_steps=len(tokens)-1, decode_s=decode_s,
                   call_s=call_s, end_to_end_s=metrics["prefilling_s"]+decode_s,
                   expected=expected, correct=bool(number and number[0] == expected), output=output,
                   output_sha256=hashlib.sha256(np.asarray(tokens,dtype="<i8").tobytes()).hexdigest(),
                   metrics=metrics)
        print("PQRESULT " + json.dumps(row, ensure_ascii=False), flush=True)
        with result_file.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    keys = list(prompts)
    for context in contexts:
        run((context, needles[0]), variants[0], 0, warmup=True)
    for trial in range(args.repeats):
        for case, key in enumerate(keys if trial % 2 == 0 else keys[::-1]):
            shift = (trial + case) % len(variants)
            for variant in variants[shift:]+variants[:shift]:
                run(key, variant, trial)


if __name__ == "__main__":
    main()
