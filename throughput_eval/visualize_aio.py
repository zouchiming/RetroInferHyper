"""Plot the RetroInfer Linux AIO benchmark from the supplied aio_results.json.

Run: python visualize_aio.py aio_results.json --out-dir figures
Requires matplotlib.
"""

import argparse
import json
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

GIB = 1024 ** 3
COLORS = ["#315C86", "#D78C40", "#76A398", "#9073A7", "#6D8095",
          "#BD7062", "#8F9C56", "#8FB6D8", "#A38771", "#6DAEB4", "#D5DDE5"]
PREFILL = [
    ("prefill_attention", "Full attention (GPU events)"),
    ("prefill_mlp", "MLP / post-attention norm"),
    ("prefill_qkv", "QKV / RoPE / input norm"),
    ("prefill_out_projection", "Attention output projection"),
    ("prefill_kmeans", "K-means indexing"),
    ("prefill_aio_write", "KV AIO write"),
    ("prefill_offload_wait", "D2H offload wait"),
    ("prefill_organize_wait", "KV organization wait"),
    ("prefill_gpu_alloc", "GPU buffer allocation"),
]
DECODE = [
    ("decode_qkv", "QKV / RoPE / input norm"),
    ("decode_output_mlp", "Output projection / MLP"),
    ("decode_centroid", "Centroid scoring / Top-K"),
    ("decode_estimate", "Estimated attention"),
    ("decode_pagetable", "Page lookup"),
    ("decode_aio_read", "KV AIO reads"),
    ("decode_attn", "Staging / retrieved attention"),
    ("decode_admit", "GPU cache admission"),
    ("decode_aio_update", "AIO index update writes"),
]
GPU = [
    ("model_bytes", "Model weights"),
    ("gpu_centroids_bytes", "Centroids / summaries"),
    ("gpu_block_cache_bytes", "KV block cache"),
    ("gpu_steady_bytes", "Resident KV"),
    ("gpu_exec_bytes", "Execution buffers"),
]


def grouped_runs(data):
    groups = {}
    for row in data["runs"]:
        groups.setdefault(row["target_context"], []).append(row)
    return dict(sorted(groups.items()))


def labels_for(groups):
    return [f"{context // 1000}k" for context in groups]


def summarize(groups, key):
    return [median(row[key] for row in rows) for rows in groups.values()]


def accuracy_for(data, groups):
    return [
        [row for row in data["accuracy"] if row["target_context"] == context]
        for context in groups
    ]


def style(axis, ylabel):
    axis.set_ylabel(ylabel)
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", alpha=0.18)
    axis.set_axisbelow(True)


def save(fig, path):
    fig.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_overview(data, groups, out):
    labels = labels_for(groups)
    fig, (perf, accuracy) = plt.subplots(1, 2, figsize=(8.2, 3.25), layout="constrained")
    rates = summarize(groups, "decode_tokens_per_s")
    perf.bar(labels, rates, color=COLORS[0], width=.50)
    for index, rows in enumerate(groups.values()):
        observed = [row["decode_tokens_per_s"] for row in rows]
        perf.scatter([index] * len(rows), observed,
                     marker="_", s=160, color="#13191F", zorder=3)
        perf.annotate(f"{rates[index]:.2f}", (index, max(observed)), xytext=(0, 8),
                      textcoords="offset points", ha="center", va="bottom")
    perf.set_ylim(0, max(row["decode_tokens_per_s"] for rows in groups.values() for row in rows) * 1.25)
    perf.set_title("Decode throughput")
    style(perf, "Tokens / s")

    accuracy_rows = accuracy_for(data, groups)
    hits = [sum(item["correct"] for item in rows) for rows in accuracy_rows]
    scores = [hit / len(rows) if rows else 0 for hit, rows in zip(hits, accuracy_rows)]
    bars = accuracy.bar(labels, scores, color=COLORS[2], width=.50)
    accuracy.bar_label(bars, labels=[f"{hit}/{len(rows)}" if rows else "No samples"
                                        for hit, rows in zip(hits, accuracy_rows)], padding=5)
    accuracy.set_ylim(0, 1.18)
    accuracy.yaxis.set_major_formatter(PercentFormatter(1))
    accuracy.set_title("NIAH answer accuracy")
    style(accuracy, "Accuracy")
    save(fig, out / "overview.png")


def plot_latency(groups, out):
    labels = labels_for(groups)
    fig, panels = plt.subplots(1, 2, figsize=(8.2, 4.15), layout="constrained")
    for axis, phase, components in zip(panels, ("Prefill", "Decode"), (PREFILL, DECODE)):
        total_key = phase.lower() + "_total_s"
        heights = [summarize(groups, key) for key, _ in components]
        totals = summarize(groups, total_key)
        remainder = [total - sum(values) for total, values in zip(totals, zip(*heights))]
        if min(remainder) < -0.01:
            raise ValueError(f"{phase} components exceed total. Check timer overlap.")
        bottom = [0.0] * len(labels)
        for index, (_, label) in enumerate(components + [("", "Other / uninstrumented")]):
            values = heights[index] if index < len(heights) else [max(0, value) for value in remainder]
            axis.bar(labels, values, bottom=bottom, width=.56,
                     color=COLORS[-1] if index == len(heights) else COLORS[index], label=label)
            bottom = [prev + value for prev, value in zip(bottom, values)]
        axis.set_title(phase)
        axis.legend(loc="upper center", bbox_to_anchor=(.5, -.13), frameon=False, fontsize=8)
        style(axis, "Seconds per request")
    save(fig, out / "latency.png")


def plot_resources(groups, out):
    labels = labels_for(groups)
    positions = list(range(len(labels)))
    fig, (disk, gpu) = plt.subplots(1, 2, figsize=(8.2, 4.30), layout="constrained")
    key_disk = [v / GIB for v in summarize(groups, "disk_key_allocated")]
    value_disk = [v / GIB for v in summarize(groups, "disk_value_allocated")]
    disk.bar(positions, key_disk, width=.55, color=COLORS[0], label="K files")
    disk.bar(positions, value_disk, bottom=key_disk, width=.55, color=COLORS[1], label="V files")
    disk.set_xticks(positions, labels)
    disk.set_title("Allocated KV disk blocks")
    disk.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.14), fontsize=8, ncol=2)
    style(disk, "GiB")

    allocated = [n / GIB for n in summarize(groups, "cuda_allocated")]
    bottom = [0.0] * len(labels)
    for index, (field, label) in enumerate(GPU):
        values = [n / GIB for n in summarize(groups, field)]
        gpu.bar(positions, values, bottom=bottom, width=.55, color=COLORS[index], label=label)
        bottom = [prev + value for prev, value in zip(bottom, values)]
    gpu.bar(positions, [max(0.0, n - b) for n, b in zip(allocated, bottom)], bottom=bottom,
            width=.55, color=COLORS[-1], label="Other live tensors")
    prefill_peak = [v / GIB for v in summarize(groups, "prefill_cuda_peak")]
    gpu.scatter(positions, prefill_peak, color="#172B3F", marker="D", s=22,
                zorder=3, label="Prefill allocated peak")
    gpu.set_xticks(positions, labels)
    gpu.set_title("PyTorch GPU allocations")
    gpu.legend(loc="upper center", bbox_to_anchor=(.5, -.14), frameon=False, fontsize=8, ncol=2)
    style(gpu, "GiB")
    save(fig, out / "resources.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("figures"))
    args = parser.parse_args()
    data = json.loads(args.results.read_text(encoding="utf-8"))
    groups = grouped_runs(data)
    if not groups:
        raise ValueError("No successful runs found")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titleweight": "bold"})
    args.out_dir.mkdir(parents=True, exist_ok=True)
    plot_overview(data, groups, args.out_dir)
    plot_latency(groups, args.out_dir)
    plot_resources(groups, args.out_dir)


if __name__ == "__main__":
    main()
