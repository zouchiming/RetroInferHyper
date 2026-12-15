"""Buffered Linux AIO layouts built from aligned 4 KiB records."""

import mmap

import numpy as np

from .kv_iouring import IOCB_CMD_PREAD, IOCB_CMD_PWRITE

RECORD_BYTES = 4096


class AlignedKVPages:
    """Map compact cluster offsets to paired or split aligned records."""

    def __init__(self, layers, groups, stride, clusters, page_size, head_dim, stage_stride,
                 *, split_files=False):
        self.files_per_page = 2 if split_files else 1
        self.page_bytes = 2 * page_size * head_dim * np.dtype(np.uint16).itemsize
        if self.page_bytes != RECORD_BYTES * self.files_per_page:
            raise ValueError("Each file must hold exactly one 4 KiB record per logical KV page")
        self.groups = groups
        self.stride = stride
        self.page_size = page_size
        self.head_dim = head_dim
        # A nonempty cluster can add at most page_size - 1 padding vectors.
        self.slots_per_group = (stride + (page_size - 1) * clusters) // page_size
        self.file_bytes = groups * self.slots_per_group * RECORD_BYTES
        self.slots = [None] * layers
        self.next_slot = np.zeros((layers, groups), dtype=np.int64)
        self.offsets = np.arange(page_size)
        # At most one nonempty page for each vector that fits the staging area.
        max_records = groups * stage_stride
        self._read_buffer = mmap.mmap(-1, max_records * self.page_bytes)
        self.records = np.ndarray(
            (max_records, 2, page_size, head_dim), dtype=np.uint16, buffer=self._read_buffer
        )
        self.read_address = self.records.ctypes.data

    def close(self):
        self.records = None
        self._read_buffer.close()

    def pack(self, layer, first_group, sizes, filled, keys, values, fds):
        """Pack each cluster's pages, including a zero-padded final record."""
        if self.slots[layer] is None:
            self.slots[layer] = np.full((self.groups, self.stride), -1, dtype=np.int32)
        slot_map = self.slots[layer]
        ops = []
        buffers = []
        updates = []
        for local_group, cluster_sizes in enumerate(sizes):
            group = first_group + local_group
            cluster_sizes = np.asarray(cluster_sizes, dtype=np.int64)
            cluster_sizes = cluster_sizes[cluster_sizes > 0]
            if not cluster_sizes.size:
                continue
            cluster_starts = np.cumsum(cluster_sizes) - cluster_sizes
            counts = (cluster_sizes + self.page_size - 1) // self.page_size
            count = int(counts.sum())
            first_slot = self.next_slot[layer, group]
            if first_slot + count > self.slots_per_group:
                raise RuntimeError("Aligned KV records exceed the reserved head range")
            cluster_ids = np.repeat(np.arange(cluster_sizes.size), counts)
            page_starts = np.cumsum(counts) - counts
            step = self.page_size * (np.arange(count) - page_starts[cluster_ids])
            logical = filled[local_group] + cluster_starts[cluster_ids] + step
            indices = logical[:, None] + self.offsets
            valid = self.offsets < (cluster_sizes[cluster_ids] - step)[:, None]
            if indices[valid].max() >= self.stride:
                raise RuntimeError("Aligned KV data exceeds the logical head stride")

            valid_indices = indices[valid]
            if self.files_per_page == 1:
                packed = np.zeros((count, 2, self.page_size, self.head_dim), dtype=np.uint16)
                packed[:, 0][valid] = keys[group, valid_indices]
                packed[:, 1][valid] = values[group, valid_indices]
                file_buffers = (packed,)
            else:
                shape = (count, self.page_size, self.head_dim)
                key_pages = np.zeros(shape, dtype=np.uint16)
                value_pages = np.zeros(shape, dtype=np.uint16)
                key_pages[valid] = keys[group, valid_indices]
                value_pages[valid] = values[group, valid_indices]
                file_buffers = (key_pages, value_pages)
            offset = (group * self.slots_per_group + int(first_slot)) * RECORD_BYTES
            for fd, buffer in zip(fds, file_buffers, strict=True):
                ops.append((IOCB_CMD_PWRITE, fd, offset, buffer.ctypes.data, buffer.nbytes))
            buffers.extend(file_buffers)
            slots = np.arange(first_slot, first_slot + count, dtype=np.int32)
            updates.append((group, logical, slots))
        return ops, buffers, updates

    def commit(self, layer, updates):
        for group, logical, slots in updates:
            self.slots[layer][group, logical] = slots
            self.next_slot[layer, group] += slots.size

    def read_operations(self, fds, layer, groups, source):
        slots = self.slots[layer][groups, source]
        if np.any(slots < 0):
            raise RuntimeError("A missing KV page has no aligned disk record")
        if slots.size > self.records.shape[0]:
            raise RuntimeError("Aligned AIO staging buffer overflow")
        file_offsets = (groups * self.slots_per_group + slots) * RECORD_BYTES
        return [
            (IOCB_CMD_PREAD, fd, int(offset),
             self.read_address + index * self.page_bytes + plane * RECORD_BYTES, RECORD_BYTES)
            for index, offset in enumerate(file_offsets)
            for plane, fd in enumerate(fds)
        ]

    def unpack(self, groups, destinations, sizes, keys, values):
        valid = self.offsets < sizes[:, None]
        group_ids, within = np.nonzero(valid)
        records = self.records[group_ids, :, within]
        positions = destinations[group_ids] + within
        keys[groups[group_ids], positions] = records[:, 0]
        values[groups[group_ids], positions] = records[:, 1]
