"""Compare three 8-vector SSD layouts with buffered AIO and advice disabled."""

import argparse
from collections import Counter
import contextlib
import fcntl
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
from cache_hub.kv_iouring import LinuxAIO
from config import generate_config
from model_hub import load_model, load_tokenizer


MODES = ('split', 'paired_compact', 'hyperpage')


def proc_io():
    fields = ('read_bytes', 'write_bytes', 'cancelled_write_bytes')
    parsed = dict(line.split(':') for line in Path('/proc/self/io').read_text().splitlines())
    return {field: int(parsed[field]) for field in fields}


def install_measurement():
    module = importlib.import_module('cache_hub.retroinfer_cache')
    cache_type = module.retroinfer_cache
    original_phase = cache_type.measure_phase
    original_report = cache_type.report_profile
    original_syscall = LinuxAIO._syscall

    def reject_advice(*args, **kwargs):
        raise RuntimeError('Unexpected posix_fadvise in no-advice comparison')

    os.posix_fadvise = reject_advice

    @contextlib.contextmanager
    def phase(cache, name):
        if name == 'prefill':
            if not cache.disk_kv or cache.page_size != 8:
                raise RuntimeError('Expected SSD storage and exactly 8 vectors per logical chunk')
            for descriptors in cache._disk_fds:
                for fd in descriptors:
                    if fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_DIRECT:
                        raise RuntimeError('Expected buffered I/O for all layouts')
            cache.bench_proc = {}
            cache.bench_aio = {}
        before = proc_io()
        counter = Counter()
        native = cache._native_disk
        if os.environ.get("RI_SSD_REQUIRE_CPP") == "1" and native is None:
            raise RuntimeError("Expected native C++ buffered KV")
        if native is None:
            cache._aio.bench_counter = counter
        else:
            submit_before, getevents_before = native.submit_s, native.getevents_s
        try:
            with original_phase(cache, name):
                yield
        finally:
            if native is None:
                cache._aio.bench_counter = None
            else:
                counter["io_submit"] = (native.submit_s - submit_before) * 1e9
                counter["io_getevents"] = (native.getevents_s - getevents_before) * 1e9
            after = proc_io()
            cache.bench_proc[name] = {field: after[field] - before[field] for field in before}
            cache.bench_aio[name] = counter

    def syscall(aio, number, name, *args):
        counter = getattr(aio, 'bench_counter', None)
        if counter is None or name not in ('io_submit', 'io_getevents'):
            return original_syscall(aio, number, name, *args)
        start = time.perf_counter_ns()
        try:
            return original_syscall(aio, number, name, *args)
        finally:
            counter[name] += time.perf_counter_ns() - start

    def report(cache, prefill, decode, model_bytes):
        original_report(cache, prefill, decode, model_bytes)
        print('PROFILE io_advice off')
        for phase_name, values in cache.bench_proc.items():
            for field, value in values.items():
                print(f'PROFILE {phase_name}_proc_{field} {value}')
            for name in ('io_submit', 'io_getevents'):
                print(f'PROFILE {phase_name}_{name}_s {cache.bench_aio[phase_name][name] / 1e9:.9f}')

    cache_type.measure_phase = phase
    cache_type.report_profile = report
    LinuxAIO._syscall = syscall


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', required=True, type=Path)
    parser.add_argument('--plans', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--contexts', default='30000,60000')
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--tokens', type=int, default=33)
    parser.add_argument('--model', default=MODEL)
    lookup_args = parser.add_mutually_exclusive_group()
    lookup_args.add_argument('--compare-lookups', action='store_true',
                             help='Compare both lookups in the same model process')
    lookup_args.add_argument('--lookup-only', choices=('baseline', 'optimized'),
                             help='Profile just one lookup variant')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if any((args.out / f'bench_{mode}.jsonl').exists() for mode in MODES):
        parser.error('Choose an output directory with no existing benchmark JSONL files')
    if args.compare_lookups or args.lookup_only:
        os.environ['RI_SSD_REQUIRE_CPP'] = '1'
        os.environ['RI_SSD_LOOKUP_PROFILE'] = '1'
    install_measurement()
    tokenizer = load_tokenizer(args.model)
    contexts = tuple(map(int, args.contexts.split(',')))
    prompts = {}
    for context in contexts:
        fixture_path = args.repo / 'throughput_eval' / 'test_data' / f'NIAH_{context}.json'
        fixture = json.loads(fixture_path.read_text())[0]
        prompts[context] = tokenizer([fixture['input']], return_tensors='pt'), str(fixture['answer'])
    length = max(inputs.input_ids.shape[1] for inputs, _ in prompts.values())
    model = load_model(args.model, length + args.tokens, torch.bfloat16, 'cuda:0')

    def run(context, mode, trial, warmup=False, lookup=None):
        if lookup is not None:
            os.environ['RI_SSD_LOOKUP_MODE'] = lookup
        inputs, expected = prompts[context]
        input_len = inputs.input_ids.shape[1]
        seed_prefill()
        os.environ['RETROINFER_KV_DISK_LAYOUT'] = mode
        os.environ['RI_HP_MODE'] = 'learned'
        os.environ['RI_HP_PLAN'] = str(args.plans / f'plan_{context}.json')
        cfg = generate_config(args.model, input_len, 'RetroInfer', 0.018, 0.232, 0.05, False, False)
        cfg['RetroInfer']['core'] = 16
        stream = Capture(sys.stdout)
        start = time.perf_counter()
        with contextlib.redirect_stdout(stream):
            tokens = model.generate(attention_type='RetroInfer', inputs_ids=inputs.input_ids.to('cuda:0'),
                                    attention_masks=inputs.attention_mask, max_new_length=2 if warmup else args.tokens,
                                    attn_config=cfg, do_sample=False, ignore_eos=True, prefill_bsz=1, prefill_method='full')[0]
        call_s = time.perf_counter() - start
        if warmup:
            return
        output = tokenizer.decode(tokens, skip_special_tokens=True)
        number = re.search(r'(?<!\d)\d+(?!\d)', output)
        metrics = result_metrics(stream.getvalue())
        if any('cache_advice' in key for key in metrics):
            raise RuntimeError('SSD advice instrumentation still active')
        row = dict(mode=mode, context=context, actual_context=input_len, trial=trial,
                   generated_tokens=len(tokens), decode_steps=len(tokens)-1, call_s=call_s,
                   end_to_end_s=metrics['prefilling_s']+metrics['decoding_s'], expected=expected,
                   correct=bool(number and number[0] == expected), output=output,
                   output_sha256=hashlib.sha256(np.asarray(tokens, dtype='<i8').tobytes()).hexdigest(), metrics=metrics)
        if lookup is not None:
            row['lookup_mode'] = lookup
        print('BENCHRESULT ' + json.dumps(row, ensure_ascii=False), flush=True)
        with (args.out / f'bench_{mode}.jsonl').open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')

    lookups = ('baseline', 'optimized') if args.compare_lookups else (args.lookup_only,)
    for context in contexts:
        for lookup in lookups:
            run(context, 'split', 0, warmup=True, lookup=lookup)
    for trial in range(args.repeats):
        order = MODES[trial % len(MODES):] + MODES[:trial % len(MODES)]
        ordered_contexts = contexts if trial % 2 == 0 else contexts[::-1]
        for context in ordered_contexts:
            for mode in order:
                variant_order = lookups
                if (trial + MODES.index(mode) + contexts.index(context)) % 2:
                    variant_order = lookups[::-1]
                for lookup in variant_order:
                    run(context, mode, trial, lookup=lookup)


if __name__ == '__main__':
    main()
