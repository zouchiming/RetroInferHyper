"""Benchmark fixed-context RetroInfer continuations and record numbered phases."""

import argparse
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import random
import re
import sys
import time

import numpy as np
import torch

from config import generate_config
from model_hub import load_model, load_tokenizer


MODEL = os.environ.get('RI_MODEL', 'gradientai/Llama-3-8B-Instruct-Gradient-1048k')


class Capture(io.StringIO):
    def __init__(self, stream):
        super().__init__()
        self.stream = stream

    def write(self, message):
        self.stream.write(message)
        return super().write(message)

    def flush(self):
        self.stream.flush()


def scalar(value):
    try:
        return float(value)
    except ValueError:
        return value


def result_metrics(log):
    phases = {}
    for label in ('Prefilling', 'Decoding'):
        match = re.search(rf'{label} latency: ([0-9.]+) s', log)
        if match is None:
            raise ValueError(f'{label} timing not reported')
        phases[label.lower() + '_s'] = float(match[1])
    for kind, name, value in re.findall(r'^(PROFILE|WALL) (\S+) (\S+)$', log, re.M):
        phases[f'{kind.lower()}_{name}'] = scalar(value)
    return phases


def seed_prefill():
    random.seed(2025)
    np.random.seed(2025)
    torch.manual_seed(2025)


def sampling_protocol(model):
    # Keep the clustering RNG identical. The per-trajectory RNG only samples tokens.
    sampler = model.sampling

    def sample(logits, **kwargs):
        if model.bench_seed is None:
            return sampler(logits, **kwargs)
        scores, indices = logits[:, -1, :].float().topk(12, dim=-1)
        choices = torch.multinomial((scores / 0.9).softmax(dim=-1), 1, generator=model.bench_rng)
        return indices.gather(-1, choices)

    model.sampling = sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--mode', choices=('upstream', 'fork_ram', 'train', 'matrix', 'padded', 'sequential', 'learned'), required=True)
    parser.add_argument('--contexts', default='30000,60000')
    parser.add_argument('--tokens', type=int, default=33)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--round', type=int)
    parser.add_argument('--capture', action='store_true', help='Record the evaluated SSD request stream')
    parser.add_argument('--model', default=MODEL)
    args = parser.parse_args()
    if not 2 <= args.tokens <= 1024:
        parser.error('--tokens must be in [2, 1024]')
    if args.mode == 'upstream' and args.round is not None:
        parser.error('--round is for SSD modes')
    if args.capture and args.mode != 'padded':
        parser.error('--capture requires --mode padded')
    args.out.mkdir(parents=True, exist_ok=True)
    contexts = [int(value) for value in args.contexts.split(',')]
    tokenizer = load_tokenizer(args.model)
    prompts = {}
    for context in contexts:
        fixture = json.loads((args.repo / 'throughput_eval' / 'test_data' / f'NIAH_{context}.json').read_text())[0]
        prompts[context] = tokenizer([fixture['input']], return_tensors='pt', padding=True), str(fixture['answer'])
    limit = max(inputs.input_ids.shape[1] for inputs, _ in prompts.values()) + args.tokens
    model = load_model(args.model, limit, torch.bfloat16, 'cuda:0')
    sampling_protocol(model)
    repeats = [args.round] if args.round is not None else list(range(args.repeats))
    jobs = [(rep, context) for rep in repeats for context in (contexts if rep % 2 == 0 else contexts[::-1])]

    def run(rep, context, mode, warmup=False):
        inputs, expected = prompts[context]
        actual_context = inputs.input_ids.shape[1]
        seed_prefill()
        seed = 10001 + rep if mode == 'train' else (None if rep == 0 else 20001 + rep)
        model.bench_seed = None if warmup else seed
        model.bench_rng = torch.Generator(device='cuda:0').manual_seed(seed or 0)
        os.environ.pop('RI_HP_TRACE', None)
        os.environ.pop('RI_HP_PLAN', None)
        if mode == 'train' and not warmup:
            os.environ['RI_HP_TRACE'] = str(args.out / f'trace_{context}_{rep}.npz')
        if args.capture:
            os.environ['RI_HP_TRACE'] = str(args.out / f'fixed_trace_{context}_{rep}.npz')
        if mode == 'learned' and not warmup:
            os.environ['RI_HP_PLAN'] = str(args.out / f'plan_{context}.json')
        if mode != 'upstream':
            os.environ['RETROINFER_KV_DISK_LAYOUT'] = 'hyperpage'
            os.environ['RI_HP_STORAGE'] = 'ram' if mode == 'fork_ram' else 'ssd'
            os.environ['RI_HP_MODE'] = 'padded' if warmup or mode in ('train', 'fork_ram') else mode
        cfg = generate_config(args.model, actual_context, 'RetroInfer', 0.018, 0.232, 0.05, False, False)
        cfg['RetroInfer']['core'] = 16
        stream = Capture(sys.stdout)
        start = time.perf_counter()
        with contextlib.redirect_stdout(stream):
            result = model.generate(attention_type='RetroInfer', inputs_ids=inputs.input_ids.to('cuda:0'),
                                    attention_masks=inputs.attention_mask, max_new_length=2 if warmup else args.tokens,
                                    attn_config=cfg, do_sample=False, ignore_eos=True, prefill_bsz=1, prefill_method='full')
        call_s = time.perf_counter() - start
        if warmup:
            return
        output = tokenizer.decode(result[0], skip_special_tokens=True)
        first_number = re.search(r'(?<!\d)\d+(?!\d)', output)
        pred = first_number[0] if first_number else None
        metrics = result_metrics(stream.getvalue())
        if mode == 'upstream' and 'KV offloading: True' not in stream.getvalue():
            raise RuntimeError('Upstream must use the CPU-offload path')
        row = dict(mode=mode, context=context, actual_context=actual_context, trial=rep, seed=seed,
                   generated_tokens=len(result[0]), decode_steps=len(result[0])-1, call_s=call_s,
                   end_to_end_s=metrics['prefilling_s'] + metrics['decoding_s'],
                   output_sha256=hashlib.sha256(np.asarray(result[0], dtype='<i8').tobytes()).hexdigest(),
                   expected=expected, predicted=pred, correct=pred == expected, output=output, metrics=metrics)
        print('BENCHRESULT ' + json.dumps(row, ensure_ascii=False), flush=True)
        with (args.out / f'bench_{mode}.jsonl').open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')

    if args.mode in ('upstream', 'fork_ram', 'matrix'):
        for context in contexts:
            run(0, context, 'padded' if args.mode == 'matrix' else args.mode, warmup=True)
    for rep, context in jobs:
        modes = ('padded', 'sequential', 'learned') if args.mode == 'matrix' else (args.mode,)
        shift = rep % len(modes)
        for mode in modes[shift:] + modes[:shift]:
            run(rep, context, mode)


if __name__ == '__main__':
    main()
