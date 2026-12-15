"""Install the HyperPage KV backend into the server's existing SSD RetroInfer fork."""

import argparse
from pathlib import Path
import shutil


def integrate(repo):
    cache = repo / 'cache_hub' / 'retroinfer_cache.py'
    source = cache.read_text()
    if 'from .hyperpage_kv import HyperPageKV' in source:
        raise ValueError('HyperPage KV is already integrated')

    def change(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError(f'Expected a unique integration point: {old!r}')
        source = source.replace(old, new)

    change('from .aligned_kv_pages import AlignedKVPages\n',
           'from .aligned_kv_pages import AlignedKVPages\nfrom .hyperpage_kv import HyperPageKV\n')
    change('        if self._disk_layout not in {"split", "paired_4k", "split_4k_16", "split_16"}:\n'
           '            raise ValueError("RETROINFER_KV_DISK_LAYOUT must be split, paired_4k, split_4k_16 or split_16")',
           '        self._hyperpage = self._disk_layout == "hyperpage"\n'
           '        if self._disk_layout not in {"split", "paired_4k", "split_4k_16", "split_16", "hyperpage"}:\n'
           '            raise ValueError("Unsupported RETROINFER_KV_DISK_LAYOUT")')
    change('        self.disk_kv = self.disk_stride > 0',
           '        ram_control = self._hyperpage and os.environ.get("RI_HP_STORAGE") == "ram"\n'
           '        self.disk_kv = self.disk_stride > 0 and not ram_control')
    change('                if self._disk_layout in {"paired_4k", "split_4k_16"}:\n',
           '                if self._hyperpage:\n'
           '                    mode = os.environ.get("RI_HP_MODE", "sequential")\n'
           '                    if mode not in {"padded", "sequential", "learned"}:\n'
           '                        raise ValueError("Unsupported RI_HP_MODE")\n'
           '                    if self.use_cuda_graph:\n'
           '                        raise ValueError("HyperPage KV requires host I/O outside a CUDA graph")\n'
           '                    self._aligned_pages = HyperPageKV(\n'
           '                        self.layer_num, self.batch_groups, self.disk_stride,\n'
           '                        self.n_centroids + self.n_centroids_new, self.page_size,\n'
           '                        self.head_dim, self.stage_stride, mode,\n'
           '                        os.environ.get("RI_HP_PLAN"), os.environ.get("RI_HP_TRACE"),\n'
           '                    )\n'
           '                    self._disk_backend = "linux_aio_direct"\n'
           '                    nbytes = self._aligned_pages.file_bytes\n'
           '                elif self._disk_layout in {"paired_4k", "split_4k_16"}:\n')
    change('                    kinds = ("kv",) if self._disk_layout == "paired_4k" else ("k", "v")',
           '                    kinds = ("kv",) if self._disk_layout in {"paired_4k", "hyperpage"} else ("k", "v")')
    change('            kinds = ("pair",) if self._disk_layout == "paired_4k" else ("key", "value")',
           '            kinds = ("pair",) if self._disk_layout in {"paired_4k", "hyperpage"} else ("key", "value")')
    change('        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)',
           '        flags = os.O_RDWR | os.O_CREAT | os.O_TRUNC\n'
           '        if self._hyperpage:\n'
           '            flags |= os.O_DIRECT\n'
           '        fd = os.open(path, flags, 0o644)')
    change('    def _advise_dontneed(self, fd, offset, nbytes):\n        try:',
           '    def _advise_dontneed(self, fd, offset, nbytes):\n'
           '        if self._hyperpage:\n'
           '            return\n'
           '        try:')
    change('        self._write_disk_operations(ops, profile_key)\n        self._aligned_pages.commit(layer, updates)',
           '        try:\n'
           '            self._write_disk_operations(ops, profile_key)\n'
           '            self._aligned_pages.commit(layer, updates)\n'
           '        finally:\n'
           '            if self._hyperpage:\n'
           '                for buffer in buffers:\n'
           '                    buffer.close()')
    change('            if self._aligned_pages is not None:\n'
           '                ops = self._aligned_pages.read_operations(self._disk_fds[layer_idx], layer_idx, groups, source)',
           '            if self._hyperpage:\n'
           '                ops, locations = self._aligned_pages.read_operations(\n'
           '                    self._disk_fds[layer_idx], layer_idx, groups, source, sizes\n'
           '                )\n'
           '            elif self._aligned_pages is not None:\n'
           '                ops = self._aligned_pages.read_operations(self._disk_fds[layer_idx], layer_idx, groups, source)')
    change('            if self._aligned_pages is not None:\n'
           '                self._aligned_pages.unpack(groups, destinations, sizes, *self._stage_numpy)',
           '            if self._hyperpage:\n'
           '                self._aligned_pages.unpack(groups, destinations, sizes, *self._stage_numpy, locations)\n'
           '            elif self._aligned_pages is not None:\n'
           '                self._aligned_pages.unpack(groups, destinations, sizes, *self._stage_numpy)')
    change('        if self._aio is not None:\n            print(f"PROFILE aio_operations {self._aio.operations}")',
           '        if self._hyperpage and self._aligned_pages is not None:\n'
           '            print(f"PROFILE hyperpage_mode {self._aligned_pages.mode}")\n'
           '            print(f"PROFILE hyperpage_plan_groups {self._aligned_pages.layout_hits}")\n'
           '            print(f"PROFILE hyperpage_physical_pages {self._aligned_pages.read_count}")\n'
           '            print(f"PROFILE hyperpage_logical_chunks {self._aligned_pages.logical_count}")\n'
           '        if self._aio is not None:\n'
           '            print(f"PROFILE aio_operations {self._aio.operations}")')
    shutil.copyfile(Path(__file__).with_name('hyperpage_kv.py'), cache.with_name('hyperpage_kv.py'))
    cache.write_text(source)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repo', type=Path)
    integrate(parser.parse_args().repo)
