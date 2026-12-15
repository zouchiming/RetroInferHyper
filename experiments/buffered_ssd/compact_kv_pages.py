"""One read per WaveBuffer chunk with tightly packed K and V planes."""

import mmap

import numpy as np

from .hyperpage_kv import CAPACITY, HEAD_DIM, LANES, PAGE_BYTES, chunk_positions
from .kv_iouring import IOCB_CMD_PREAD, IOCB_CMD_PWRITE


class CompactKVPages:
    """Store [K0..Kn, V0..Vn] for n<=8 without per-chunk padding."""

    def __init__(self, layers, groups, stride, page_size, head_dim, stage_stride):
        if (page_size, head_dim) != (CAPACITY, HEAD_DIM):
            raise ValueError('Expected WaveBuffer chunks of 8 paired 128-dimensional vectors')
        self.stride = stride
        self.vector_bytes = HEAD_DIM * np.dtype(np.uint16).itemsize
        self.file_bytes = groups * stride * 2 * self.vector_bytes
        self.next_slot = np.zeros((layers, groups), dtype=np.int64)
        self.read_count = 0
        self.logical_count = 0
        self.layout_hits = 0
        self.mode = 'paired_compact'
        self.slots = []
        self.read_buffer = mmap.mmap(-1, groups * stage_stride * PAGE_BYTES)
        self.records = np.ndarray((groups * stage_stride, 2 * CAPACITY, HEAD_DIM),
                                  dtype=np.uint16, buffer=self.read_buffer)
        self.read_address = self.records.ctypes.data

    def pack(self, layer, first_group, sizes, filled, keys, values, fds):
        ops, buffers, updates = [], [], []
        for index, counts in enumerate(sizes):
            group = first_group + index
            width = int(counts.sum())
            if not width:
                continue
            begin = int(filled[index])
            if begin + width > self.stride:
                raise ValueError('Packed KV exceeds head stride')
            whole, tails = chunk_positions(counts)
            starts = np.concatenate((whole, np.fromiter(tails, dtype=np.int64)))
            lengths = np.concatenate((np.full(len(whole), CAPACITY), np.fromiter(tails.values(), dtype=np.int64)))
            active = LANES < lengths[:, None]
            record, lane = np.nonzero(active)
            offsets = 2 * starts[record] + lane
            source = begin + starts[record] + lane
            packed = np.empty((2 * width, HEAD_DIM), dtype=np.uint16)
            packed[offsets] = keys[group, source]
            packed[offsets + lengths[record]] = values[group, source]
            byte_offset = (group * self.stride + begin) * 2 * self.vector_bytes
            ops.append((IOCB_CMD_PWRITE, fds[0], byte_offset, packed.ctypes.data, packed.nbytes))
            buffers.append(packed)
            updates.append((group, len(starts)))
        return ops, buffers, updates

    def commit(self, layer, updates):
        for group, chunks in updates:
            self.next_slot[layer, group] += chunks

    def read_operations(self, fds, layer, groups, source, sizes):
        if len(sizes) > len(self.records) or np.any(sizes > CAPACITY):
            raise ValueError('Packed staging overflow')
        offsets = ((groups * self.stride + source) * 2 * self.vector_bytes).tolist()
        widths = (sizes * 2 * self.vector_bytes).tolist()
        self.logical_count += len(widths)
        self.read_count += len(widths)
        return [(IOCB_CMD_PREAD, fds[0], offset, self.read_address + i * PAGE_BYTES, width)
                for i, (offset, width) in enumerate(zip(offsets, widths))], None

    def unpack(self, groups, destinations, sizes, keys, values, locations):
        request, lane = np.nonzero(LANES < sizes[:, None])
        positions = destinations[request] + lane
        keys[groups[request], positions] = self.records[request, lane]
        values[groups[request], positions] = self.records[request, lane + sizes[request]]

    def close(self):
        self.records = None
        self.read_buffer.close()
