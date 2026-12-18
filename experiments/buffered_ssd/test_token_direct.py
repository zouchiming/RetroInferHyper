"""Exercise bit-exact token gather, Direct I/O deduplication and mask-aware cache."""
import fcntl
import os
from pathlib import Path
import sys
import tempfile

import torch
from retroinfer_kernels import BufferedDiskKV, ThreadPool, WaveBufferCPU


def indexes(width):
    return (*[torch.zeros((1, width), dtype=torch.int32) for _ in range(3)],
            torch.zeros(1, dtype=torch.int32))


def verify(directory, coaccess, holes=False):
    pool = ThreadPool(1)
    dim, stride, width = 128, 64, 8
    disk = BufferedDiskKV("hyperpage", 1, 1, stride, 4, dim, stride)
    disk.set_direct_io(True)
    disk.configure_host_read_cache(0)
    wave = WaveBufferCPU(1, 1, dim, 3, 0, 8, 4, width, 4, 1, pool.get())
    wave.attach_buffered_disk(disk, 0)
    wave.enable_token_pq(stride, 2, 1)

    hits, misses, updates = indexes(width), indexes(width), indexes(width)
    searched = torch.tensor([[0, 1, 2]], dtype=torch.int64)
    wave.set_indices(*hits, *misses, *updates, searched)
    raw = torch.arange(32 * dim, dtype=torch.int32).reshape(1, 32, dim)
    keys = raw.to(torch.uint16)
    values = (raw + 25_000).to(torch.uint16)
    tmp = torch.empty(1, 1, 0, dim, dtype=torch.bfloat16)
    wave.set_kv(tmp, tmp, keys.view(torch.bfloat16), values.view(torch.bfloat16))
    members = torch.zeros((1, 3, 16), dtype=torch.int32)
    members[0, 0] = torch.arange(16)
    members[0, 1, :8] = torch.arange(16, 24)
    members[0, 2, :8] = torch.arange(24, 32)
    sizes = torch.tensor([[16, 8, 8]], dtype=torch.int32)
    key_ids = [2, 9, 17, 25]
    other_ids = [i for i in range(32) if i not in key_ids]

    books = torch.zeros(1, 16, 16, 8)
    books[:, :, 1, :] = 1
    codes = torch.zeros(1, 32, 8, dtype=torch.uint8)
    codes[0, key_ids] = 0x11
    if coaccess:
        physical_order = torch.tensor(key_ids + other_ids + list(range(32, stride)))
        slots = torch.argsort(physical_order).to(torch.int32).reshape(1, stride)
        if holes:
            slots[0, :32] += 16
        wave.set_token_locations(0, slots)
    wave.set_pq_input(codes, books)
    wave.prepare_disk_write(0, sizes, "sequential", [])
    wave.async_construction(members, sizes, 0)
    wave.construction_sync()
    wave.clear_pq_input()
    with tempfile.TemporaryDirectory(dir=directory) as test:
        fd = os.open(Path(test) / "kv", os.O_CREAT | os.O_RDWR | os.O_DIRECT, 0o600)
        try:
            assert fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_DIRECT
            os.ftruncate(fd, disk.file_bytes())
            disk.write_fused(0, 0, 1, fd)
            stage_k = torch.full((1, stride, dim), 43690, dtype=torch.uint16)
            stage_v = torch.full_like(stage_k, 43690)

            def submit(query, selected, expected_pages):
                previous = disk.read_ops
                wave.set_pq_query(query)
                wave.batch_access()
                wave.sync()
                assert int(hits[3].item()) == 0
                assert wave.prepare_disk_reads(fd, fd, stage_k.data_ptr(), stage_v.data_ptr())
                stage_k.fill_(43690)
                stage_v.fill_(43690)
                disk.read()
                disk.unpack(stage_k.data_ptr(), stage_v.data_ptr())
                assert disk.read_ops - previous == expected_pages
                n = len(selected)
                assert torch.equal(stage_k[0, :n].int(), keys[0].int()[selected])
                assert torch.equal(stage_v[0, :n].int(), values[0].int()[selected])
                assert (stage_k[0, n:].int() == 43690).all()
                assert (stage_v[0, n:].int() == 43690).all()

            query = torch.ones(1, 2, dim)
            submit(query, key_ids, 1 if coaccess else 4)
            wave.set_pq_query(query)
            wave.batch_access()
            wave.sync()
            assert int(hits[3].item()) == 4 and int(misses[3].item()) == 0
            submit(-query, other_ids, 4)
            submit(query, key_ids, 1 if coaccess else 4)
            assert disk.token_io_stats()[0] == 36
            assert disk.host_read_stats()["kernel_evict_calls"] == 0
            if holes:
                os.fdatasync(fd)
                with open(Path(test) / "kv", "rb", buffering=0) as file:
                    assert file.read(8192) == bytes(8192), "Unused lanes must never expose buffer contents"
        finally:
            disk.close()
            os.close(fd)


def verify_token_percent(directory, keep_percent, selected):
    pool = ThreadPool(1)
    dim, stride, width = 128, 32, 2
    disk = BufferedDiskKV("hyperpage", 1, 1, stride, 4, dim, width * 8)
    disk.set_direct_io(True)
    wave = WaveBufferCPU(1, 1, dim, 3, 0, 8, 4, width, 2, 1, pool.get())
    wave.attach_buffered_disk(disk, 0)
    wave.enable_token_pq(stride, 2, 0, keep_percent)
    hits, misses, updates = indexes(width), indexes(width), indexes(width)
    searched = torch.tensor([[0, 1, 2]], dtype=torch.int64)
    wave.set_indices(*hits, *misses, *updates, searched)

    keys = torch.arange(15 * dim, dtype=torch.int32).reshape(1, 15, dim).to(torch.uint16)
    values = (keys.to(torch.int32) + 25000).to(torch.uint16)
    temporary = torch.empty((1, 1, 0, dim), dtype=torch.bfloat16)
    wave.set_kv(temporary, temporary, keys.view(torch.bfloat16), values.view(torch.bfloat16))
    sizes = torch.tensor([[9, 0, 6]], dtype=torch.int32)
    members = torch.zeros((1, 3, 9), dtype=torch.int32)
    members[0, 0] = torch.arange(9)
    members[0, 2, :6] = torch.arange(9, 15)
    books = torch.zeros(1, 16, 16, 8)
    books[:, :, 1, :] = 1
    codes = torch.zeros(1, 15, 8, dtype=torch.uint8)
    codes[0, 9:] = 0x11
    physical_order = selected + [i for i in range(stride) if i not in selected]
    slots = torch.argsort(torch.tensor(physical_order)).to(torch.int32).reshape(1, stride)
    wave.set_token_locations(0, slots)
    wave.set_pq_input(codes, books)
    wave.prepare_disk_write(0, sizes, "sequential", [])
    wave.async_construction(members, sizes, 0)
    wave.construction_sync()
    wave.clear_pq_input()

    with tempfile.TemporaryDirectory(dir=directory) as work:
        fd = os.open(Path(work) / "kv", os.O_CREAT | os.O_RDWR | os.O_DIRECT, 0o600)
        try:
            os.ftruncate(fd, disk.file_bytes())
            disk.write_fused(0, 0, 1, fd)
            query = torch.ones(1, 2, dim)
            wave.set_pq_query(query)
            wave.batch_access()
            wave.sync()
            # Three unfiltered logical pages exceed the two-page staging budget.
            # The final cluster must still participate in the global ranking.
            count = len(selected)
            assert tuple(wave.token_selection_stats()) == (15, count)
            stage_k = torch.full((1, 16, dim), 43690, dtype=torch.uint16)
            stage_v = torch.full_like(stage_k, 43690)
            assert wave.prepare_disk_reads(fd, fd, stage_k.data_ptr(), stage_v.data_ptr())
            disk.read()
            disk.unpack(stage_k.data_ptr(), stage_v.data_ptr())
            assert disk.read_ops == 1
            assert torch.equal(stage_k[0, :count].int(), keys[0].int()[selected])
            assert torch.equal(stage_v[0, :count].int(), values[0].int()[selected])
            assert (stage_k[0, count:].int() == 43690).all()
        finally:
            disk.close()
            os.close(fd)


if __name__ == "__main__":
    for coaccess, holes in ((False, False), (True, False), (True, True)):
        verify(sys.argv[1], coaccess, holes)
    verify_token_percent(sys.argv[1], 50, [0, 1, *range(9, 15)])
    verify_token_percent(sys.argv[1], 10, [9, 10])
    print("PASS: O_DIRECT; shared tokens read in 1 page instead of 4; exact masked K/V; changed-mask cache safety")
    print("PASS: top 10% and top 50% across all selected clusters, including ties and odd candidate counts")
