"""Verify benchmark coverage, token parity, direct I/O and layout accounting."""

from collections import defaultdict
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    args = parser.parse_args()
    modes = ('upstream', 'fork_ram', 'padded', 'sequential', 'learned')
    workloads = defaultdict(dict)
    for mode in modes:
        file = args.data / f'bench_{mode}.jsonl'
        for line in file.read_text(encoding='utf-8').splitlines():
            row = json.loads(line)
            pair = (row['actual_context'], row['trial'])
            if mode in workloads[pair]:
                raise ValueError(f'Duplicate {mode}: {pair}')
            workloads[pair][mode] = row
    coverage = {context: sum(pair[0] == context for pair in workloads) for context, _ in workloads}
    assert coverage == {29956: 3, 59957: 3}, coverage
    results = []
    for (context, trial), rows in sorted(workloads.items()):
        assert rows.keys() == set(modes), (context, trial, rows.keys())
        assert {row['decode_steps'] for row in rows.values()} == {32}
        assert len({row['seed'] for row in rows.values()}) == 1
        ssd = [rows[mode]['metrics'] for mode in modes[2:]]
        assert all(m['profile_disk_backend'] == 'linux_aio_direct' for m in ssd)
        assert all(m['profile_io_read_bytes'] == 4096 * m['profile_hyperpage_physical_pages'] for m in ssd)
        assert all(m['profile_hyperpage_plan_groups'] == 256 for m in ssd[2:])
        assert ssd[1]['profile_io_write_bytes'] == ssd[2]['profile_io_write_bytes']
        results.append(dict(context=context, trial=trial,
                            upstream_tokens_match=rows['upstream']['output_sha256'] == rows['learned']['output_sha256'],
                            fork_tokens_match=rows['fork_ram']['output_sha256'] == rows['learned']['output_sha256'],
                            all_ssd_tokens_match=len({rows[mode]['output_sha256'] for mode in modes[2:]}) == 1,
                            exact_answer={mode: row['correct'] for mode, row in rows.items()},
                            logical_chunks={mode: rows[mode]['metrics']['profile_hyperpage_logical_chunks'] for mode in modes[2:]},
                            ssd_pages={mode: rows[mode]['metrics']['profile_hyperpage_physical_pages'] for mode in modes[2:]}))
    print(json.dumps(dict(passed=True, checks=results), indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
