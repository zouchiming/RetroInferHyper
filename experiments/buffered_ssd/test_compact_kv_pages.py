"""Verify variable-size buffered reads recover both planes without disk padding."""

import os
from tempfile import TemporaryFile

import numpy as np

from cache_hub.compact_kv_pages import CompactKVPages
from cache_hub.kv_iouring import LinuxAIO


def main():
    keys = np.arange(2 * 29 * 128, dtype=np.uint16).reshape(2, 29, 128)
    values = ~keys
    store = CompactKVPages(1, 2, 29, 8, 128, 24)
    aio = LinuxAIO()
    with TemporaryFile(dir=os.environ.get('TMPDIR')) as stream:
        fds = (stream.fileno(),)
        try:
            for counts, filled in (([[11, 5], [0, 9]], [0, 0]), ([[6, 3], [11, 4]], [16, 9])):
                operations, buffers, updates = store.pack(0, 0, np.array(counts), np.array(filled), keys, values, fds)
                aio.transfer(operations)
                store.commit(0, updates)
                assert sum(len(buffer) for buffer in buffers) == 2 * np.sum(counts)
            groups, source, sizes, destinations = map(np.array, ([0, 0, 1, 1], [11, 8, 8, 17], [5, 3, 1, 3], [0, 5, 0, 1]))
            ops, placement = store.read_operations(fds, 0, groups, source, sizes)
            assert [op[-1] for op in ops] == [2560, 1536, 512, 1536]
            assert ops[0][2] % 4096 != 0
            aio.transfer(ops)
            unpacked = [np.zeros_like(keys), np.zeros_like(values)]
            store.unpack(groups, destinations, sizes, *unpacked, placement)
            for group, start, size, target in zip(groups, source, sizes, destinations):
                for actual, expected in zip(unpacked, (keys, values)):
                    np.testing.assert_array_equal(actual[group, target:target+size], expected[group, start:start+size])
            print('PASS: unaligned buffered paired reads, exact K/V, incremental append')
        finally:
            aio.close()
            store.close()


if __name__ == '__main__':
    main()
