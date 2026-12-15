"""Prepare the isolated RetroInfer tree for the three-mode buffered comparison."""

import argparse
from pathlib import Path
import shutil


def install(repo):
    cache = repo / 'cache_hub' / 'retroinfer_cache.py'
    source = cache.read_text()

    def replace_once(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError(f'Cannot locate unique integration point: {old!r}')
        source = source.replace(old, new)

    replace_once('from .hyperpage_kv import HyperPageKV',
                 'from .hyperpage_kv import HyperPageKV\nfrom .compact_kv_pages import CompactKVPages')
    replace_once('        self._hyperpage = self._disk_layout == "hyperpage"',
                 '        self._hyperpage = self._disk_layout == "hyperpage"\n'
                 '        self._paired_compact = self._disk_layout == "paired_compact"')
    replace_once('{"split", "paired_4k", "split_4k_16", "split_16", "hyperpage"}',
                 '{"split", "paired_4k", "split_4k_16", "split_16", "hyperpage", "paired_compact"}')
    replace_once('                    self._disk_backend = "linux_aio_direct"\n'
                 '                    nbytes = self._aligned_pages.file_bytes\n'
                 '                elif self._disk_layout in {"paired_4k", "split_4k_16"}:',
                 '                    nbytes = self._aligned_pages.file_bytes\n'
                 '                elif self._paired_compact:\n'
                 '                    self._aligned_pages = CompactKVPages(\n'
                 '                        self.layer_num, self.batch_groups, self.disk_stride,\n'
                 '                        self.page_size, self.head_dim, self.stage_stride,\n'
                 '                    )\n'
                 '                    nbytes = self._aligned_pages.file_bytes\n'
                 '                elif self._disk_layout in {"paired_4k", "split_4k_16"}:')
    for kind in ('kv', 'pair'):
        replace_once(f'("{kind}",) if self._disk_layout in {{"paired_4k", "hyperpage"}}',
                     f'("{kind}",) if self._disk_layout in {{"paired_4k", "hyperpage", "paired_compact"}}')
    replace_once('        if self._hyperpage:\n            flags |= os.O_DIRECT\n', '')
    advice_begin = source.index('    def _advise_dontneed(')
    advice_end = source.index('    def _write_disk_operations(', advice_begin)
    source = source[:advice_begin] + source[advice_end:]
    for name in ('write_cache_advice', 'read_cache_advice'):
        replace_once(f'        with self.measure_wall("{name}"):\n'
                     '            for _, fd, offset, _, nbytes in ops:\n'
                     '                self._advise_dontneed(fd, offset, nbytes)\n', '')
    replace_once('            if self._hyperpage:\n                ops, locations =',
                 '            if self._hyperpage or self._paired_compact:\n                ops, locations =')
    replace_once('            if self._hyperpage:\n                self._aligned_pages.unpack',
                 '            if self._hyperpage or self._paired_compact:\n                self._aligned_pages.unpack')
    replace_once('        if self._hyperpage and self._aligned_pages is not None:\n',
                 '        if (self._hyperpage or self._paired_compact) and self._aligned_pages is not None:\n')
    if 'posix_fadvise' in source or 'O_DIRECT' in source:
        raise ValueError('This benchmark requires buffered I/O with no cache advice')
    shutil.copyfile(Path(__file__).with_name('compact_kv_pages.py'), cache.with_name('compact_kv_pages.py'))
    cache.write_text(source)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repo', type=Path)
    install(parser.parse_args().repo)
