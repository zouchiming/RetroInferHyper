"""Summarize exactly three SSD layouts, including every recorded timing stage."""

import argparse
import csv
from html import escape
import json
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np


MODES = ('split', 'paired_compact', 'hyperpage')
LABELS = {'split': 'K/V 分读', 'paired_compact': 'K/V 合读', 'hyperpage': 'HyperPage'}
COLORS = {'split': '#536987', 'paired_compact': '#218578', 'hyperpage': '#b17137'}
TITLES = {
    'prefilling_s': 'Prefill 总耗时', 'decoding_s': 'Decode 总耗时', 'end_to_end_s': 'Prefill + Decode',
    'call_s': 'generate() 总墙钟耗时', 'decode_per_step': 'Decode 每步耗时',
    'wall_prefill_qkv': 'QKV 投影提交', 'wall_prefill_attention': '注意力提交',
    'wall_prefill_out_projection': '输出投影提交', 'wall_prefill_mlp': 'MLP 提交',
    'wall_prefill_kv_management': 'KV 管理其余部分', 'wall_prefill_kv_offload_schedule': 'KV 卸载调度',
    'wall_prefill_clustering': '聚类', 'wall_prefill_offload_wait': '等待 KV 卸载',
    'wall_prefill_organize_submit': '提交 KV 重排', 'wall_prefill_organize_wait': '等待 KV 重排',
    'wall_prefill_pack_pages': '打包 KV 和准备写入', 'wall_prefill_aio_write': 'AIO 写入',
    'wall_prefill_prepare_cache': '准备缓存', 'wall_prefill_index_materialization': '索引物化',
    'wall_prefill_cuda_sync': 'CUDA 同步等待', 'wall_prefill_sampling': '选取首个 token',
    'wall_prefill_forward_dispatch': '前向调度其余部分', 'wall_prefill_phase_control': '阶段其余部分',
    'wall_decode_steady_zone_update': '近期 KV 更新', 'wall_decode_qkv': 'QKV 投影提交',
    'wall_decode_centroid': '簇打分与选择', 'wall_decode_estimate': '近似注意力',
    'wall_decode_page_table': 'GPU 缓存查表', 'wall_decode_prepare_read': '准备读请求',
    'wall_decode_aio_read': 'AIO 读取', 'wall_decode_unpack_pages': '解包与 staging 索引更新',
    'wall_decode_gather_attention': 'KV 搬运与精确注意力', 'wall_decode_cache_admission': '写入 GPU 缓存',
    'wall_decode_attention_dispatch': '注意力调度其余部分', 'wall_decode_output_mlp': '输出投影与 MLP 提交',
    'wall_decode_cuda_sync': 'CUDA 同步等待', 'wall_decode_sampling': '选取 token',
    'wall_decode_forward_dispatch': '前向调度其余部分', 'wall_decode_phase_control': '阶段其余部分',
    'profile_prefill_io_submit_s': 'Prefill io_submit', 'profile_prefill_io_getevents_s': 'Prefill io_getevents',
    'profile_decode_io_submit_s': 'Decode io_submit', 'profile_decode_io_getevents_s': 'Decode io_getevents',
    'profile_io_read_bytes': '应用请求读取量', 'profile_io_write_bytes': '应用提交写入量',
    'profile_decode_proc_read_bytes': 'Decode 内核计入进程的底层读取量',
    'profile_prefill_proc_read_bytes': 'Prefill 内核计入进程的底层读取量',
    'profile_prefill_proc_write_bytes': 'Prefill 内核计入进程的写入量',
    'profile_decode_proc_write_bytes': 'Decode 内核计入进程的写入量',
    'profile_disk_read_pages': '逻辑 KV chunk 请求数', 'profile_disk_read_ops': 'AIO 读请求数',
    'profile_disk_write_ops': 'AIO 写请求数',
}
TOTALS = ('prefilling_s', 'decoding_s', 'decode_per_step', 'end_to_end_s', 'call_s')
IO_FIELDS = tuple(field for field in TITLES if field.startswith('profile_') and field.endswith(('_bytes', '_ops', '_pages')))
WALL_ZERO = {'wall_prefill_pack_pages'}


def load(data):
    groups = {}
    for mode in MODES:
        path = data / f'bench_{mode}.jsonl'
        for line in path.read_text(encoding='utf-8').splitlines():
            row = json.loads(line)
            groups.setdefault((row['actual_context'], mode), []).append(row)
            metrics = row['metrics']
            assert metrics['profile_io_advice'] == 'off' and metrics['profile_disk_backend'] == 'linux_aio'
            assert metrics['profile_kv_page_vectors'] == 8 and row['decode_steps'] == 32
            assert row['correct'], (mode, row['actual_context'], row['trial'])
    contexts = sorted({context for context, _ in groups})
    for context in contexts:
        hashes = set()
        for mode in MODES:
            rows = groups[(context, mode)]
            assert sorted(row['trial'] for row in rows) == [0, 1, 2]
            hashes.update(row['output_sha256'] for row in rows)
        print(f'{context} tokens: {len(hashes)} distinct output hashes over {3*len(MODES)} runs', flush=True)
    return groups, contexts


def value(row, field):
    metrics = row['metrics']
    if field == 'decode_per_step':
        return metrics['decoding_s'] * 1000 / row['decode_steps']
    result = row.get(field, metrics.get(field, 0 if field in WALL_ZERO else None))
    if isinstance(result, (float, int)):
        return result / 2**20 if field.endswith('_bytes') else result
    return None


def unit(field):
    if field == 'decode_per_step':
        return 'ms/步'
    if field.endswith('_bytes'):
        return 'MiB'
    if field in IO_FIELDS and field.endswith(('_ops', '_pages')):
        return '次'
    return 's'


def observations(groups, context, mode, field):
    return [point for row in groups[context, mode] if (point := value(row, field)) is not None]


def sections(groups):
    keys = set().union(*(row['metrics'].keys() for runs in groups.values() for row in runs))
    gpu_fields = (
        'profile_prefill_attention', 'profile_prefill_qkv', 'profile_prefill_out_projection', 'profile_prefill_mlp',
        'profile_prefill_kmeans', 'profile_prefill_offload_wait', 'profile_prefill_organize_wait',
        'profile_prefill_gpu_alloc', 'profile_prefill_aio_write', 'profile_decode_centroid', 'profile_decode_estimate',
        'profile_decode_pagetable', 'profile_decode_aio_read', 'profile_decode_attn', 'profile_decode_admit',
        'profile_decode_aio_update', 'profile_decode_qkv', 'profile_decode_output_mlp',
    )
    by_prefix = lambda prefix: tuple(field for field in TITLES if field.startswith(prefix) and field in keys) + tuple(
        sorted(field for field in keys if field.startswith(prefix) and field not in TITLES))
    return {
        '阶段总耗时': TOTALS,
        'Prefill 主机墙钟细项': by_prefix('wall_prefill_'),
        'Decode 主机墙钟细项': by_prefix('wall_decode_'),
        'AIO 系统调用时间（包含于上面的 AIO 各项）': tuple(field for field in TITLES if '_io_submit_' in field or '_io_getevents_' in field),
        'GPU 事件及带同步的计时（与主机墙钟重叠）': gpu_fields,
        '应用请求与进程 I/O 计数器': IO_FIELDS,
    }


def format_num(point, field):
    if point is None:
        return '—'
    if unit(field) == '次':
        return f'{point:,.0f}'
    return f'{point:,.6f}' if unit(field) == 's' else f'{point:,.3f}'


def write_tables(groups, contexts, out):
    detail_rows = []
    html_rows = []
    for section, fields in sections(groups).items():
        html_rows.append(f'<h2>{escape(section)}</h2><table><thead><tr><th rowspan="2">指标</th><th rowspan="2">单位</th>'
                         + ''.join(f'<th colspan="3">{c:,} token</th>' for c in contexts)
                         + '</tr><tr>' + ''.join(f'<th>{LABELS[m]}</th>' for _ in contexts for m in MODES) + '</tr></thead><tbody>')
        for field in fields:
            name = TITLES.get(field, field)
            cells = [f'<th>{escape(name)}<small>{escape(field)}</small></th><td>{unit(field)}</td>']
            for context in contexts:
                reference = observations(groups, context, 'split', field)
                base = median(reference) if reference else None
                for mode in MODES:
                    obs = observations(groups, context, mode, field)
                    point = median(obs) if obs else None
                    delta = point-base if point is not None and base is not None else None
                    cells.append(f'<td>{format_num(point, field)}</td>')
                    detail_rows.append(dict(section=section, context_tokens=context, mode=mode, metric=field,
                                            unit=unit(field), median=point, min=min(obs) if obs else None,
                                            max=max(obs) if obs else None, samples=len(obs), delta_vs_split=delta))
            html_rows.append('<tr>' + ''.join(cells) + '</tr>')
        html_rows.append('</tbody></table>')
    with (out / 'ssd_no_advice_timing.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(detail_rows[0]))
        writer.writeheader()
        writer.writerows(detail_rows)
    header = '''<!doctype html><html lang="zh"><meta charset="utf-8"><title>RetroInfer SSD 分项耗时</title>
<style>body{font-family:system-ui,"Microsoft YaHei",sans-serif;max-width:1180px;margin:2.5rem auto;padding:0 1rem;color:#17233c}h2{margin-top:2rem}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}thead{background:#e8eff7}th,td{padding:0.48rem 0.6rem;border-bottom:1px solid #dfe5ec;text-align:right}th:first-child{text-align:left}tbody th{font-weight:500}small{display:block;color:#546476}tr:nth-child(even){background:#f5f8fb}</style>
<h1>RetroInfer SSD 分项耗时</h1><p>每个上下文和布局各 3 次，表内为中位数。三种方案的逻辑块都是 8 个 KV，均使用缓冲 AIO，关闭 posix_fadvise。</p>
<p>分读方案分别读取 K/V，合读方案按块连续打包 K/V。两者都没有 4 KiB 磁盘对齐约束。HyperPage 使用 4 KiB 页共享簇尾。</p>
<p>主机墙钟细项是互斥计时。AIO 系统调用是 AIO 时间的子项。GPU 事件及带同步的阶段计时可能重叠，请分别阅读。应用读请求可能命中系统页缓存。</p>'''
    (out / 'ssd_no_advice_timing.html').write_text(header + ''.join(html_rows) + '</html>', encoding='utf-8')


def plot(groups, contexts, out):
    known = {font.name for font in font_manager.fontManager.ttflist}
    fonts = ('Microsoft YaHei', 'Noto Sans CJK SC', 'Noto Sans SC', 'SimHei')
    font = next((name for name in fonts if name in known), None)
    if font:
        plt.rcParams['font.family'] = font
    else:
        raise RuntimeError('Install a Chinese font such as Noto Sans CJK SC to render the chart')
    for filename, title, fields in (
        ('ssd_no_advice_latency.png', '关闭 SSD I/O 提示后的三种布局', ('prefilling_s', 'decode_per_step', 'end_to_end_s')),
        ('ssd_no_advice_stages.png', 'SSD 布局分项耗时', ('wall_prefill_pack_pages', 'wall_prefill_aio_write', 'wall_decode_prepare_read',
                                                 'wall_decode_aio_read', 'wall_decode_unpack_pages', 'profile_io_read_bytes')),
    ):
        fig, axes = plt.subplots(len(fields)//3, 3, figsize=(13.5, 4.8 if len(fields) == 3 else 7.7), layout='constrained')
        for ax, field in zip(axes.flat, fields):
            for i, (context, mode) in enumerate((context, mode) for context in contexts for mode in MODES):
                obs = observations(groups, context, mode, field)
                if not obs:
                    continue
                color = COLORS[mode]
                center = median(obs)
                ax.barh(i, center, height=0.56, color=color)
                ax.scatter(obs, np.full(len(obs), i), s=8, c='#17233c', zorder=4)
                ax.annotate(f'{center:.2f}', (max(obs), i), xytext=(5, 0), textcoords='offset points', va='center', color='#17233c', fontsize=8)
            ax.set_yticks(range(len(contexts)*len(MODES)), [f'{ctx:,} · {LABELS[mode]}' for ctx in contexts for mode in MODES], fontsize=8)
            ax.invert_yaxis()
            ax.set_xlim(0, ax.get_xlim()[1] * 1.12)
            ax.set_xlabel(unit(field), loc='right')
            ax.set_title(TITLES[field], loc='left', fontweight='bold')
            ax.spines[['left', 'top', 'right']].set_visible(False)
            ax.grid(axis='x', color='#c9d4e4', alpha=0.6)
            ax.set_axisbelow(True)
        fig.suptitle(title, fontweight='bold', fontsize=16)
        fig.savefig(out / filename, dpi=160, facecolor='white')
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--tables-only', action='store_true')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    groups, contexts = load(args.data)
    write_tables(groups, contexts, args.out)
    if not args.tables_only:
        plot(groups, contexts, args.out)


if __name__ == '__main__':
    main()
