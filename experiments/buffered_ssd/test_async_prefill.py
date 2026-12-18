"""Check alternating Direct I/O buffers and write error propagation without CUDA."""
import os
from pathlib import Path
import sys
import tempfile

import torch
from retroinfer_kernels import BufferedDiskKV, ThreadPool, WaveBufferCPU


def make_layer(disk, pool, layer, seed):
    dimension, stride, width = 128, 1024, 128
    wave = WaveBufferCPU(1, 1, dimension, 1, 0, 8, 4, width, 8, 1, pool.get())
    wave.attach_buffered_disk(disk, layer)
    raw = torch.arange(stride * dimension, dtype=torch.int32).reshape(1, stride, dimension)
    keys = (raw ^ seed).to(torch.uint16).view(torch.bfloat16)
    values = (raw ^ (seed + 32000)).to(torch.uint16).view(torch.bfloat16)
    dummy = torch.empty((1, 1, 0, dimension), dtype=torch.bfloat16)
    wave.set_kv(dummy, dummy, keys, values)
    count = stride
    slots = torch.arange(stride)
    if layer % 2:
        count -= 11
        slots = slots.flip(0)
        wave.set_token_locations(0, slots.to(torch.int32).reshape(1, stride))
    sizes = torch.tensor([[count]], dtype=torch.int32)
    wave.prepare_disk_write(0, sizes, "sequential", [])
    members = torch.arange(stride, dtype=torch.int32).reshape(1, 1, stride)
    wave.async_construction(members, sizes, 0)
    wave.construction_sync()
    packed = torch.zeros((stride, 2, dimension), dtype=torch.int32)
    packed[slots[:count], 0] = keys.view(torch.uint16).to(torch.int32)[0, :count]
    packed[slots[:count], 1] = values.view(torch.uint16).to(torch.int32)[0, :count]
    return wave, packed.reshape(width, 8, 2, dimension).transpose(1, 2).contiguous().to(torch.uint16)


def check_success(directory):
    disk = BufferedDiskKV("hyperpage", 7, 1, 1024, 4, 128, 1024)
    pool = ThreadPool(1)
    disk.set_direct_io(True)
    disk.enable_async_prefill_writes()
    fds, expected, waves = [], [], []
    try:
        for layer in range(7):
            fd = os.open(directory / f"layer-{layer}", os.O_CREAT | os.O_RDWR | os.O_DIRECT, 0o600)
            fds.append(fd)
            os.ftruncate(fd, disk.file_bytes())
            wave, key_values = make_layer(disk, pool, layer, 1979 * layer + 17)
            expected.append(key_values.numpy().tobytes())
            waves.append(wave)
            disk.write_fused(layer, 0, 1, fd)
        try:
            disk.read()
        except RuntimeError as exc:
            assert "Drain Prefill writes" in str(exc)
        else:
            raise AssertionError("AIO read admitted before drain")
        disk.finish_prefill_writes()
        disk.finish_prefill_writes()
        assert disk.async_prefill_write_stats()[0] == 7
        assert disk.write_ops == disk.operations == 7
        for layer, (fd, reference) in enumerate(zip(fds, expected, strict=True)):
            os.fdatasync(fd)
            with (directory / f"layer-{layer}").open("rb") as file:
                assert file.read(len(reference)) == reference, f"write-slot reuse damaged layer {layer}"
    finally:
        try:
            disk.close()
        finally:
            for fd in fds:
                os.close(fd)


def check_failure(directory):
    path = directory / "read-only"
    path.touch()
    disk = BufferedDiskKV("hyperpage", 1, 1, 1024, 4, 128, 1024)
    pool = ThreadPool(1)
    disk.set_direct_io(True)
    disk.enable_async_prefill_writes()
    fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
    try:
        wave, _ = make_layer(disk, pool, 0, 19)
        disk.write_fused(0, 0, 1, fd)
        try:
            disk.finish_prefill_writes()
        except RuntimeError as exc:
            assert "AIO" in str(exc) or "io_submit" in str(exc)
        else:
            raise AssertionError("Async write failures must reach the caller")
    finally:
        try:
            disk.close()
        except RuntimeError:
            pass  # The failed writer still closes its AIO context.
        finally:
            os.close(fd)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=sys.argv[1]) as path:
        check_success(Path(path))
        check_failure(Path(path))
    print("PASS: two-buffer reuse, drain barrier, exact K/V bytes and write failure propagation")
