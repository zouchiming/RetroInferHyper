"""Check page scoring, partial-cluster admission and staged K/V bits."""

import os
import tempfile

import torch
from retroinfer_kernels import BufferedDiskKV, ThreadPool, WaveBufferCPU


def test_selection(page_cache):
    pool = ThreadPool(2)
    width = 32
    capacity = 32
    dim = 128
    disk = BufferedDiskKV("hyperpage", 1, 1, 64, 4, dim, 64)
    wave = WaveBufferCPU(1, 1, dim, 3, 0, 8, 4, width, capacity, 1, pool.get())
    wave.attach_buffered_disk(disk, 0)
    wave.enable_pq(64, 2, 50, 0, page_cache)

    def matrices():
        return (*[torch.zeros((1, width), dtype=torch.int32) for _ in range(3)],
                torch.zeros(1, dtype=torch.int32))

    hit, miss, update = matrices(), matrices(), matrices()
    searched = torch.tensor([[0, 1, 2]], dtype=torch.int64)
    wave.set_indices(*hit, *miss, *update, searched)
    keys = torch.arange(32 * dim).reshape(1, 32, dim).to(torch.bfloat16)
    values = keys + 9
    dummy = torch.empty(1, 1, 0, dim, dtype=torch.bfloat16)
    wave.set_kv(dummy, dummy, keys, values)
    clusters = torch.zeros(1, 3, 16, dtype=torch.int32)
    clusters[0, 0] = torch.arange(16)
    clusters[0, 1, :8] = torch.arange(16, 24)
    clusters[0, 2, :8] = torch.arange(24, 32)
    sizes = torch.tensor([[16, 8, 8]], dtype=torch.int32)

    books = torch.zeros(1, 16, 16, 8)
    books[:, :, 1, :] = 1
    codes = torch.zeros(1, 32, 8, dtype=torch.uint8)
    codes[:, 8:16] = 0x11
    wave.prepare_disk_write(0, sizes, "sequential", [])
    wave.set_pq_input(codes, books)
    wave.async_construction(clusters, sizes, 0)
    wave.construction_sync()
    wave.clear_pq_input()
    with tempfile.TemporaryFile() as storage:
        fd = storage.fileno()
        os.ftruncate(fd, disk.file_bytes())
        disk.write_fused(0, 0, 1, fd)
        query = torch.ones(1, 2, dim)
        wave.set_pq_query(query)
        wave.batch_access()
        wave.sync()
        assert int(hit[3].item()) == 0
        assert int(miss[3].item()) == 3
        assert miss[0][0, :3].tolist() == [8, 16, 24]
        assert miss[2][0, :3].tolist() == [0, 8, 16]
        if page_cache:
            assert int(update[3].item()) == 3
            assert update[0][0, :3].tolist() == [0, 8, 16]
        else:
            assert int(update[3].item()) == 2
            assert update[0][0, :2].tolist() == [8, 16], "admission must skip positions from the partial cluster"

        stage_k = torch.empty((1, 64, dim), dtype=torch.bfloat16)
        stage_v = torch.empty_like(stage_k)
        assert wave.prepare_disk_reads(fd, fd, stage_k.data_ptr(), stage_v.data_ptr())
        disk.read()
        disk.unpack(stage_k.data_ptr(), stage_v.data_ptr())
        assert torch.equal(stage_k[:, :24], keys[:, 8:])
        assert torch.equal(stage_v[:, :24], values[:, 8:])

        wave.set_pq_query(query)
        wave.batch_access()
        wave.sync()
        if page_cache:
            assert int(hit[3].item()) == 3 and int(miss[3].item()) == 0
        else:
            assert int(hit[3].item()) == 2
            assert int(miss[3].item()) == 1 and int(miss[0][0, 0].item()) == 8
        assert int(update[3].item()) == 0
        assert wave.pq_stats()[:3] == [2.0, 4.0, 2.0]

        # Subsequent decode segments get stable logical IDs and use the same codebooks.
        new_keys = keys[:, :16].clone() + 4096
        new_values = new_keys + 7
        new_codes = codes[:, :16].clone()
        new_members = torch.arange(16, dtype=torch.int32).reshape(1, 1, 16)
        new_counts = torch.tensor([[16]], dtype=torch.int32)
        wave.prepare_disk_write(0, new_counts, "sequential", [])
        wave.set_pq_input(new_codes, books)
        searched[0] = torch.tensor([3, 0, 1])
        wave.update_kv(new_keys, new_values, new_members, new_counts, searched)
        wave.clear_pq_input()
        disk.write_fused(0, 0, 1, fd)
        wave.set_pq_query(query)
        wave.batch_access()
        wave.sync()
        assert int(miss[0][0, 0]) == 40
        assert int(miss[3].item()) == (1 if page_cache else 2)
        assert wave.prepare_disk_reads(fd, fd, stage_k.data_ptr(), stage_v.data_ptr())
        disk.read()
        disk.unpack(stage_k.data_ptr(), stage_v.data_ptr())
        assert torch.equal(stage_k[:, :8], new_keys[:, 8:])
        assert torch.equal(stage_v[:, :8], new_values[:, 8:])


if __name__ == "__main__":
    test_selection(False)
    test_selection(True)
    print("PASS: PQ ranking, exact staged K/V, full-cluster safety and page-level reuse")
