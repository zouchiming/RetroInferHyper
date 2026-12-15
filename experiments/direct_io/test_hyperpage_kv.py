"""Check physical page deduplication, exact KV restoration, and appended chunks."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from cache_hub.hyperpage_kv import HyperPageKV, fingerprint, improve_bins, sequential_bins
from cache_hub.kv_iouring import LinuxAIO


def main():
    with TemporaryDirectory(dir=os.environ.get('TMPDIR')) as tmp:
        root = Path(tmp)
        tails = {0: 3, 3: 5, 8: 3, 11: 5}
        initial = sequential_bins(tails)
        learned, stats = improve_bins(tails, initial, [{0, 11}, {3, 8}])
        assert (stats['sequential'], stats['learned']) == (4, 2), stats
        sizes = np.array([[3, 5, 3, 5]])
        plan = root / 'plan.json'
        plan.write_text(json.dumps({'layout': {'0_0': {'signature': fingerprint(sizes[0]), 'pages': learned}}}))
        kv = HyperPageKV(1, 1, 32, 6, 8, 128, 32, 'learned', plan_path=plan)
        fd = os.open(root / 'kv.bin', os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_DIRECT, 0o600)
        aio = LinuxAIO()
        keys = np.arange(32 * 128, dtype=np.uint16).reshape(1, 32, 128)
        values = ~keys
        try:
            for counts, start in ((sizes, 0), (np.array([[10, 4]]), 16)):
                ops, buffers, updates = kv.pack(0, 0, counts, np.array([start]), keys, values, (fd,))
                try:
                    aio.transfer(ops)
                    kv.commit(0, updates)
                finally:
                    for buffer in buffers:
                        buffer.close()
            source = np.array([11, 0, 16, 24, 26])
            widths = np.array([5, 3, 8, 2, 4])
            target = np.cumsum(widths) - widths
            groups = np.zeros_like(source)
            ops, placement = kv.read_operations((fd,), 0, groups, source, widths)
            assert len(ops) == 3  # one shared initial page, then two append pages
            aio.transfer(ops)
            actual_keys, actual_values = np.zeros_like(keys), np.zeros_like(values)
            kv.unpack(groups, target, widths, actual_keys, actual_values, placement)
            expected = np.concatenate([keys[:, offset:offset+size] for offset, size in zip(source, widths)], axis=1)
            assert np.array_equal(actual_keys[:, :target[-1]+widths[-1]], expected)
            assert np.array_equal(actual_values[:, :target[-1]+widths[-1]], ~expected)
            print('PASS: direct SSD reads, shared tails, bit-identical K/V, and index append')
        finally:
            aio.close()
            os.close(fd)
            kv.close()


if __name__ == '__main__':
    main()
