"""Count SSD pages for identical recorded KV requests under every layout."""

import argparse
import json
from pathlib import Path

import numpy as np

from cache_hub.hyperpage_kv import chunk_positions, fingerprint, sequential_bins


def replay(trace_path, plan_path):
    layout = json.loads(plan_path.read_text())['layout']
    counts = dict(padded=0, sequential=0, learned=0)
    logical = 0
    with np.load(trace_path, allow_pickle=False) as trace:
        for layer in sorted(int(name[2:]) for name in trace.files if name.startswith('b_')):
            groups = {int(name.split('_')[-1]): trace[name]
                      for name in trace.files if name.startswith(f's_{layer}_')}
            rows = trace[f'r_{layer}']
            boundaries = trace[f'b_{layer}']
            logical += len(rows)
            maps = {mode: np.full((len(groups), max(int(sizes.sum()) for sizes in groups.values())),
                                  -1, dtype=np.int64) for mode in counts}
            for group, sizes in groups.items():
                whole, tails = chunk_positions(sizes)
                entry = layout[f'{layer}_{group}']
                if entry['signature'] != fingerprint(sizes):
                    raise ValueError('Recorded context differs from learned layout')
                bins = dict(padded=[[offset] for offset in tails], sequential=sequential_bins(tails),
                            learned=entry['pages'])
                for mode, pages in bins.items():
                    start = group << 32
                    table = maps[mode][group]
                    table[whole] = start + np.arange(len(whole), dtype=np.int64)
                    for index, members in enumerate(pages, start=len(whole)):
                        table[members] = start + index
            for mode, mapping in maps.items():
                addresses = mapping[rows[:, 0], rows[:, 1]]
                if np.any(addresses < 0):
                    raise ValueError(f'Trace requests a chunk outside the fitted prefix in layer {layer}')
                counts[mode] += sum(np.unique(addresses[left:right]).size
                                    for left, right in zip(boundaries, boundaries[1:]))
    return dict(logical_chunks=logical, physical_pages=counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    args = parser.parse_args()
    directory = args.results / 'fixed'
    results = []
    for line in (directory / 'bench_padded.jsonl').read_text().splitlines():
        measured = json.loads(line)
        context, trial = measured['context'], measured['trial']
        counts = replay(directory / f'fixed_trace_{context}_{trial}.npz', args.results / f'plan_{context}.json')
        assert counts['physical_pages']['padded'] == measured['metrics']['profile_hyperpage_physical_pages']
        assert counts['logical_chunks'] == measured['metrics']['profile_hyperpage_logical_chunks']
        results.append(dict(context=measured['actual_context'], trial=trial, **counts))
    assert len(results) == 2, results
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
