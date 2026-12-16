"""Exercise fused WaveBuffer construction, buffered AIO, and appended KV."""
import fcntl
import os
import tempfile

import torch
from retroinfer_kernels import BufferedDiskKV, ThreadPool, WaveBufferCPU

DIM, STRIDE, STAGE, REQUESTS = 128, 64, 64, 16


def cases(mode, baseline, heads):
    layout = "paired_compact" if mode == "paired_compact" else "hyperpage"
    disk = BufferedDiskKV(layout, 1, heads, STRIDE, 12, DIM, STAGE)
    disk.configure_lookup(baseline, True)
    pool = ThreadPool(heads)
    wave = WaveBufferCPU(1, heads, DIM, 3, 1, 8, 12, REQUESTS, 16, heads, pool.get())
    wave.attach_buffered_disk(disk, 0)

    def matrix():
        return torch.zeros((heads, REQUESTS), dtype=torch.int32)

    def counts():
        return torch.zeros(heads, dtype=torch.int32)

    ids, sizes, starts, nums = matrix(), matrix(), matrix(), counts()
    searched = torch.zeros((heads, 3), dtype=torch.int64)
    hit = (matrix(), matrix(), matrix(), counts())
    update = (matrix(), matrix(), matrix(), counts())
    wave.set_indices(*hit, ids, sizes, starts, nums, *update, searched)
    dummy = torch.empty((1, heads, 0, DIM), dtype=torch.bfloat16)
    expected_keys = [[] for _ in range(heads)]
    expected_values = [[] for _ in range(heads)]
    chunks = [[] for _ in range(heads)]

    def batch(cluster_widths, seed):
        generator = torch.Generator().manual_seed(seed)
        length = sum(cluster_widths)
        shape = (heads, length, DIM)
        keys = (torch.arange(heads * length * DIM, dtype=torch.int32).reshape(shape) + seed)
        values = keys + 10000
        keys, values = keys.to(torch.uint16), values.to(torch.uint16)
        cluster_ids = torch.zeros((heads, len(cluster_widths), max(cluster_widths)), dtype=torch.int32)
        cluster_sizes = torch.tensor([cluster_widths] * heads, dtype=torch.int32)
        for head in range(heads):
            order = torch.randperm(length, generator=generator)
            offset = 0
            for cluster, count in enumerate(cluster_widths):
                cluster_ids[head, cluster, :count] = order[offset:offset + count]
                logical = len(expected_keys[head]) + offset
                chunks[head].extend((logical + i, min(8, count - i)) for i in range(0, count, 8))
                offset += count
            expected_keys[head].extend(keys[head].to(torch.int32)[order])
            expected_values[head].extend(values[head].to(torch.int32)[order])
        return keys.view(torch.bfloat16), values.view(torch.bfloat16), cluster_ids, cluster_sizes

    stage_keys = torch.empty((heads, STAGE, DIM), dtype=torch.uint16)
    stage_values = torch.empty_like(stage_keys)

    def check_reads(fd, expected_ops):
        before = disk.read_ops
        for head, group_chunks in enumerate(chunks):
            destination = 0
            nums[head] = len(group_chunks)
            for index, (offset, width) in enumerate(reversed(group_chunks)):
                ids[head, index] = offset
                starts[head, index] = destination
                sizes[head, index] = width
                destination += width
        assert wave.prepare_disk_reads(fd, fd, stage_keys.data_ptr(), stage_values.data_ptr())
        disk.read()
        disk.unpack(stage_keys.data_ptr(), stage_values.data_ptr())
        assert disk.read_ops - before == expected_ops
        for head, group_chunks in enumerate(chunks):
            for index, (offset, width) in enumerate(reversed(group_chunks)):
                destination = starts[head, index].item()
                assert ids[head, index].item() == destination
                assert torch.equal(stage_keys[head, destination:destination + width].to(torch.int32),
                                   torch.stack(expected_keys[head][offset:offset + width]))
                assert torch.equal(stage_values[head, destination:destination + width].to(torch.int32),
                                   torch.stack(expected_values[head][offset:offset + width]))

    with tempfile.TemporaryFile() as file:
        fd = file.fileno()
        assert not fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_DIRECT
        os.ftruncate(fd, disk.file_bytes())
        keys, values, clusters, cluster_sizes = batch([10, 3, 1], 123)
        wave.set_kv(dummy, dummy, keys, values)
        plan = [[[13, 8, 10]]] * heads if mode == "learned" else []
        wave.prepare_disk_write(0, cluster_sizes, mode, plan)
        wave.async_construction(clusters, cluster_sizes, 0)
        wave.construction_sync()
        disk.write_fused(0, 0, heads, fd)
        prefill_ops = heads * (4 if mode in ("paired_compact", "padded") else 2)
        check_reads(fd, prefill_ops)
        add_keys, add_values, add_clusters, add_sizes = batch([9, 2], 321)
        wave.prepare_disk_write(0, add_sizes, mode, [])
        wave.update_kv(add_keys, add_values, add_clusters, add_sizes, searched)
        disk.write_fused(0, 0, heads, fd)
        append_ops = heads * (3 if mode in ("paired_compact", "padded") else 2)
        check_reads(fd, prefill_ops + append_ops)
        if layout == "hyperpage":
            assert disk.full_pages_written == 2 * heads
            assert disk.plan_groups == (heads if mode == "learned" else 0)
        # Exercise genuine page-table queries and asynchronous LRU updates.
        # Two consecutive queries check misses, admission, then GPU-cache hits.
        searched[:] = torch.tensor([[0, 2, 3], [1, 0, 4]] * (heads // 2))
        snapshots = []
        for _ in range(2):
            wave.batch_access()
            wave.sync()
            snapshots.append(tuple(tensor.tolist() for tensor in (*hit, ids, sizes, starts, nums, *update)))
        assert sum(snapshots[0][7]) > 0
        assert sum(snapshots[1][3]) > 0
        stats = disk.lookup_stats()
        assert stats["page_pool_batches"] == 2
    disk.close()
    del wave
    return snapshots


if __name__ == "__main__":
    torch.set_num_threads(1)
    for mode in ("paired_compact", "padded", "sequential", "learned"):
        assert cases(mode, baseline=True, heads=2) == cases(mode, baseline=False, heads=2)
    assert cases("learned", baseline=True, heads=8) == cases("learned", baseline=False, heads=8)
    print("PASS: C++ WaveBuffer buffered KV is bit-exact through construction, shared-page reads, append, page lookup and cache admission")
