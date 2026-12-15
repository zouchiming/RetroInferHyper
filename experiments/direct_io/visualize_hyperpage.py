"""Build PNG figures and a CSV of paired timing comparisons from measured JSONL."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np


MODES = ('upstream', 'fork_ram', 'padded', 'sequential', 'learned')
LABELS = {
    'upstream': ('原版 · RAM', 'Upstream · RAM'),
    'fork_ram': ('同分支 · RAM', 'Same fork · RAM'),
    'padded': ('SSD · 簇尾独占', 'SSD · padded'),
    'sequential': ('SSD · 顺序拼页', 'SSD · sequential'),
    'learned': ('SSD · 日志布局', 'SSD · learned'),
}
COLORS = dict(zip(MODES, ('#4c5971', '#8c9bb0', '#bc744e', '#5b8c92', '#2156a9')))
METRICS = {
    'prefill': ('Prefill 总耗时', 'Prefill latency', 's', 'prefilling_s', 1),
    'decode': ('Decode 总耗时', 'Decode latency', 's', 'decoding_s', 1),
    'end_to_end': ('Prefill + Decode', 'Prefill + decode', 's', 'end_to_end_s', 1),
    'ms_per_token': ('每步 Decode', 'Decode per step', 'ms', 'ms_per_token', 1),
    'generate_call': ('generate() 总耗时', 'generate() wall time', 's', 'call_s', 1),
    'kmeans': ('Prefill 聚类', 'Prefill clustering', 's', 'wall_prefill_clustering', 1),
    'full_attention': ('Prefill 全注意力 (GPU)', 'Prefill full attention (GPU)', 's', 'profile_prefill_attention', 1),
    'pack': ('Prefill 打包', 'Prefill packing', 's', 'wall_prefill_pack_pages', 1),
    'aio_write': ('Prefill 写 SSD', 'Prefill SSD writes', 's', 'wall_prefill_aio_write', 1),
    'centroid': ('Decode 簇选择', 'Decode centroid selection', 'ms/step', 'wall_decode_centroid', 1000),
    'estimate': ('Decode 近似注意力', 'Decode attention estimation', 'ms/step', 'wall_decode_estimate', 1000),
    'page_table': ('Decode 缓存查表', 'Decode cache lookup', 'ms/step', 'wall_decode_page_table', 1000),
    'prepare_read': ('Decode 读前映射 / 去重', 'Decode mapping / deduplication', 'ms/step', 'wall_decode_prepare_read', 1000),
    'aio_read': ('Decode SSD AIO', 'Decode SSD AIO', 'ms/step', 'wall_decode_aio_read', 1000),
    'unpack': ('Decode 解包装载', 'Decode unpack / stage', 'ms/step', 'wall_decode_unpack_pages', 1000),
    'attention': ('Decode 搬运与注意力', 'Decode gather + attention', 'ms/step', 'wall_decode_gather_attention', 1000),
    'cache_admit': ('Decode 缓存写入', 'Decode cache admission', 'ms/step', 'wall_decode_cache_admission', 1000),
    'pages': ('SSD 读取量', 'SSD pages read', 'k pages', 'profile_hyperpage_physical_pages', 0.001),
    'read_bytes': ('SSD 读取字节数', 'SSD bytes read', 'MiB', 'profile_io_read_bytes', 1/2**20),
    'write_bytes': ('SSD 写入字节数', 'SSD bytes written', 'GiB', 'profile_io_write_bytes', 1/2**30),
    'disk_allocated': ('磁盘分配容量', 'Disk space allocated', 'GiB', 'profile_disk_allocated', 1/2**30),
}


def load(data):
    groups = defaultdict(dict)
    for mode in MODES:
        path = data / f'bench_{mode}.jsonl'
        if not path.exists():
            continue
        for line in path.read_text(encoding='utf-8').splitlines():
            row = json.loads(line)
            trials = groups[row['actual_context'], mode]
            if row['trial'] in trials:
                raise ValueError(f'Duplicate trial in {path}: {row["trial"]}')
            trials[row['trial']] = row
    if not groups:
        raise ValueError(f'No benchmark JSONL files in {data}')
    return groups


def point(row, name):
    _, _, unit, field, scale = METRICS[name]
    if field == 'ms_per_token':
        return row['metrics']['decoding_s'] * 1000 / row['decode_steps']
    value = row.get(field, row['metrics'].get(field))
    if value is None:
        return None
    return value * scale / (row['decode_steps'] if unit == 'ms/step' else 1)


def medians(groups, contexts):
    output = []
    for context in contexts:
        for mode in MODES:
            trials = groups.get((context, mode), {})
            for name, (_, _, unit, _, _) in METRICS.items():
                measured = {key: point(row, name) for key, row in trials.items()}
                measured = {key: value for key, value in measured.items() if value is not None}
                if not measured:
                    continue
                for reference in ('upstream', 'fork_ram', 'padded', 'sequential'):
                    baseline = groups.get((context, reference), {})
                    if not baseline or (mode != 'learned' and mode != reference):
                        continue
                    diffs, pct = [], []
                    for trial in measured.keys() & baseline.keys():
                        value, base = measured[trial], point(baseline[trial], name)
                        if base is not None:
                            diffs.append(value - base)
                            if base:
                                pct.append((value - base) / base * 100)
                    output.append(dict(context_tokens=context, mode=mode, metric=name, unit=unit,
                                       trials=len(measured), minimum=min(measured.values()), median=median(measured.values()),
                                       maximum=max(measured.values()), reference=reference,
                                       median_paired_delta=median(diffs) if diffs else None,
                                       median_paired_delta_pct=median(pct) if pct else None))
    return output


def panel(ax, groups, contexts, metric, modes, language):
    local, english, unit, _, _ = METRICS[metric]
    display = [(context, mode) for context in contexts for mode in modes if (context, mode) in groups]
    observed = {key: [value for row in groups[key].values() if (value := point(row, metric)) is not None]
                for key in display}
    upper = max((value for values in observed.values() for value in values), default=1)
    ys = list(range(len(display)))[::-1]
    ticks, labels = [], []
    for y, (context, mode) in zip(ys, display):
        values = observed[context, mode]
        if not values:
            continue
        center = median(values)
        ticks.append(y)
        labels.append(f'{context:,}  {LABELS[mode][language]}')
        ax.barh(y, center, color=COLORS[mode], alpha=0.86, height=0.58)
        ax.plot(values, [y]*len(values), '.', color='#17253c', markersize=4, zorder=5)
        inside = center >= upper * 0.12
        ax.annotate(f'{center:,.2f}', (center, y), xytext=(-6 if inside else 5, 0),
                    textcoords='offset points', va='center', ha='right' if inside else 'left',
                    fontsize=8, color='white' if inside else '#17253c', zorder=6)
    ax.set_yticks(ticks, labels)
    ax.set_xlim(0, upper * 1.25 or 1)
    ax.grid(axis='x', color='#dee6ef', linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.spines['bottom'].set_color('#c3cddd')
    ax.tick_params(axis='y', length=0, labelsize=8)
    ax.tick_params(axis='x', labelsize=8)
    ax.set_title(english if language else local, loc='left', fontsize=12, fontweight='bold', color='#152540')
    ax.set_xlabel(unit, fontsize=9, loc='right')


def figures(groups, contexts, output, language):
    for filename, metrics, modes, title in (
        ('retroinfer_latency.png', ('prefill', 'decode', 'end_to_end'), MODES,
         ('RetroInfer 阶段耗时', 'RetroInfer latency by phase')),
        ('retroinfer_ssd_breakdown.png', ('aio_read', 'prepare_read', 'unpack', 'pages', 'pack', 'aio_write'), MODES[2:],
         ('SSD 布局对照：读页与各阶段耗时', 'SSD layouts: reads and stage timings')),
    ):
        rows = len(metrics)//3
        fig, axes = plt.subplots(rows, 3, figsize=(15.5, 5.7 if rows == 1 else 8.5), squeeze=False, layout='constrained')
        for ax, name in zip(axes.flat, metrics):
            panel(ax, groups, contexts, name, modes, language)
        note = ('柱长为中位数，圆点为单次实测。', 'Bars show medians; dots show measured trials.')[language]
        handle = Line2D([], [], color='#17253c', marker='.', linestyle='None')
        fig.legend([handle], [note], loc='outside lower center', frameon=False, fontsize=9)
        fig.suptitle(title[language], fontsize=17, fontweight='bold', color='#152540')
        fig.savefig(output / filename, dpi=165, facecolor='white')
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--language', choices=('zh', 'en'), default='en')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    language = int(args.language == 'en')
    if not language:
        known = {font.name for font in font_manager.fontManager.ttflist}
        fonts = ['Microsoft YaHei', 'Noto Sans CJK SC', 'Source Han Sans SC', 'SimHei', 'WenQuanYi Zen Hei']
        available = next((font for font in fonts if font in known), None)
        if not available:
            parser.error('No Chinese font found. Use --language en or install a CJK font.')
        plt.rcParams['font.family'] = available
    plt.rcParams['axes.unicode_minus'] = False
    groups = load(args.data)
    contexts = sorted({context for context, _ in groups})
    stats = medians(groups, contexts)
    with (args.out / 'timing_comparison.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(stats[0]))
        writer.writeheader()
        writer.writerows(stats)
    figures(groups, contexts, args.out, language)


if __name__ == '__main__':
    main()
