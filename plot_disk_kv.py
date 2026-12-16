"""Plot a small Full Attention vs RetroInfer disk-KV throughput comparison.

Reads throughput_eval/test.py logs. A RetroInfer run is tagged as disk storage
when the log contains "RetroInfer KV on disk"; otherwise it is the in-memory path.
Full Attention never uses that disk store.

Example:
  python plot_disk_kv.py \
      --disk-logs throughput_eval/disk_kv_logs \
      --memory-logs throughput_eval/different_lengths_logs \
      --output compare_plots/disk_kv
"""

import argparse
import csv
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
NAMESPACE_RE = re.compile(
    r"batch_size=(?P<bsz>\d+).*?context_len=(?P<ctx>\d+).*?attn_type='(?P<attn>[^']+)'"
    r"|attn_type='(?P<attn2>[^']+)'.*?context_len=(?P<ctx2>\d+).*?batch_size=(?P<bsz2>\d+)",
    re.S,
)
PREFILL_RE = re.compile(r"Prefilling latency:\s*([0-9.]+)\s*s")
DECODE_RE = re.compile(
    r"Decoding latency:\s*([0-9.]+)\s*s\s*\(([0-9.]+)\s*ms/step\),\s*Throughput:\s*([0-9.]+)\s*tokens/s"
)
E2E_RE = re.compile(r"End2End Latency:\s*([0-9.]+)\s*s")
DISK_RE = re.compile(r"RetroInfer KV on disk:.*\(stride\s+(\d+),\s*stage\s+(\d+)\)")
BYTES_RE = re.compile(r"RetroInfer disk KV bytes:\s*(\d+)")
INPUT_RE = re.compile(r"Input length:\s*(\d+),\s*Gen length:\s*(\d+)")

METHOD_ORDER = ["Full_Flash_Attn", "RetroInfer_Memory", "RetroInfer_Disk"]
METHOD_LABEL = {
    "Full_Flash_Attn": "Full Attention",
    "RetroInfer_Memory": "RetroInfer (memory)",
    "RetroInfer_Disk": "RetroInfer (disk)",
}
METHOD_COLOR = {
    "Full_Flash_Attn": "#4C78A8",
    "RetroInfer_Memory": "#F58518",
    "RetroInfer_Disk": "#54A24B",
}


def strip_ansi(text):
    return ANSI_RE.sub("", text)


def canonical_attn(name):
    key = name.strip().lower().replace("-", "_")
    if key in {"full_flash_attn", "full_attn", "full", "fullattention", "full_attention"}:
        return "Full_Flash_Attn"
    if key in {"retroinfer", "retro"}:
        return "RetroInfer"
    return name.strip()


def read_text(path):
    with open(path, "r", errors="replace") as handle:
        return strip_ansi(handle.read())


def iter_logs(paths):
    for raw in paths:
        if not raw or not os.path.exists(raw):
            continue
        if os.path.isfile(raw):
            yield raw
            continue
        for dirpath, _, filenames in os.walk(raw):
            for name in sorted(filenames):
                if name.endswith((".log", ".txt", ".out")):
                    yield os.path.join(dirpath, name)


def parse_log(path, storage_hint):
    text = read_text(path)
    records = []
    cursor = 0
    for decode in DECODE_RE.finditer(text):
        window = text[cursor:decode.start()]
        namespaces = list(NAMESPACE_RE.finditer(window))
        if not namespaces:
            cursor = decode.end()
            continue
        ns = namespaces[-1]
        attn = canonical_attn(ns.group("attn") or ns.group("attn2"))
        ctx = int(ns.group("ctx") or ns.group("ctx2"))
        bsz = int(ns.group("bsz") or ns.group("bsz2"))
        if attn == "RetroInfer":
            method = "RetroInfer_Disk" if DISK_RE.search(window) or storage_hint == "disk" else "RetroInfer_Memory"
        else:
            method = attn
        prefill = PREFILL_RE.findall(window)
        disk = list(DISK_RE.finditer(window))
        lengths = INPUT_RE.findall(window)
        tail = text[decode.end():]
        next_decode = DECODE_RE.search(tail)
        region = tail[:next_decode.start()] if next_decode else tail[:2000]
        sizes = BYTES_RE.findall(region)
        e2e = E2E_RE.search(region)
        records.append({
            "method": method,
            "context_len": ctx,
            "batch_size": bsz,
            "input_len": int(lengths[-1][0]) if lengths else None,
            "gen_len": int(lengths[-1][1]) if lengths else None,
            "prefill_s": float(prefill[-1]) if prefill else None,
            "decode_s": float(decode.group(1)),
            "ms_per_step": float(decode.group(2)),
            "throughput": float(decode.group(3)),
            "e2e_s": float(e2e.group(1)) if e2e else None,
            "disk_stride": int(disk[-1].group(1)) if disk else None,
            "stage_vectors": int(disk[-1].group(2)) if disk else None,
            "disk_bytes": int(sizes[-1]) if sizes else None,
            "source": path,
        })
        cursor = decode.end()
    return records


def load_records(disk_logs, memory_logs, batch_size, max_context):
    rows = []
    for path in iter_logs(disk_logs):
        rows.extend(parse_log(path, "disk"))
    for path in iter_logs(memory_logs):
        rows.extend(parse_log(path, "memory"))
    kept = []
    for row in rows:
        if row["batch_size"] != batch_size:
            continue
        if max_context is not None and row["context_len"] > max_context:
            continue
        if row["method"] not in METHOD_ORDER:
            continue
        kept.append(row)
    return kept


def contexts_of(rows):
    return sorted({row["context_len"] for row in rows})


def methods_of(rows):
    found = [name for name in METHOD_ORDER if any(row["method"] == name for row in rows)]
    return found


def pick(rows, method, ctx):
    matched = [row for row in rows if row["method"] == method and row["context_len"] == ctx]
    if not matched:
        return None
    fresh = [row for row in matched if "disk_kv_logs" in row["source"].replace("\\", "/")]
    return (fresh or matched)[-1]


def dedupe(rows):
    chosen = []
    seen = set()
    for row in rows:
        key = (row["method"], row["context_len"], row["batch_size"])
        if key in seen:
            continue
        seen.add(key)
        chosen.append(pick(rows, row["method"], row["context_len"]))
    return chosen


def write_csv(rows, path):
    fields = [
        "method", "context_len", "batch_size", "input_len", "gen_len",
        "prefill_s", "decode_s", "ms_per_step", "throughput", "e2e_s",
        "disk_stride", "stage_vectors", "disk_bytes", "source",
    ]
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fields})
    print(f"saved {path}")


def style_ax(ax, ylabel):
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_metric(rows, value_key, ylabel, title, path):
    methods = methods_of(rows)
    contexts = contexts_of(rows)
    if not methods or not contexts:
        return None
    fig, ax = plt.subplots(figsize=(max(6.2, 1.5 * len(contexts) + 2.4), 4.4))
    width = 0.8 / max(len(methods), 1)
    x = list(range(len(contexts)))
    for i, method in enumerate(methods):
        heights = []
        for ctx in contexts:
            row = pick(rows, method, ctx)
            heights.append(row[value_key] if row and row[value_key] is not None else float("nan"))
        offset = (i - (len(methods) - 1) / 2) * width
        bars = ax.bar(
            [v + offset for v in x],
            heights,
            width=width * 0.9,
            label=METHOD_LABEL[method],
            color=METHOD_COLOR[method],
        )
        ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{ctx // 1000}K" for ctx in contexts])
    ax.set_xlabel("Nominal context length")
    style_ax(ax, ylabel)
    ax.set_title(title)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {path}")
    return path


def plot_disk_footprint(rows, path):
    disk_rows = [row for row in rows if row["method"] == "RetroInfer_Disk" and row["disk_bytes"]]
    if not disk_rows:
        return None
    contexts = sorted({row["context_len"] for row in disk_rows})
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    heights = []
    for ctx in contexts:
        row = pick(disk_rows, "RetroInfer_Disk", ctx)
        heights.append(row["disk_bytes"] / (1024 ** 3))
    bars = ax.bar([f"{ctx // 1000}K" for ctx in contexts], heights, color=METHOD_COLOR["RetroInfer_Disk"], width=0.55)
    ax.bar_label(bars, fmt="%.2f GB", padding=2, fontsize=9)
    ax.set_xlabel("Nominal context length")
    style_ax(ax, "KV files (GB)")
    ax.set_title("RetroInfer disk KV size (batch 1, deleted after the run)")
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {path}")
    return path


def main():
    parser = argparse.ArgumentParser(description="Plot the small disk-KV throughput test")
    parser.add_argument("--disk-logs", nargs="+", default=["throughput_eval/disk_kv_logs"])
    parser.add_argument("--memory-logs", nargs="*", default=["throughput_eval/different_lengths_logs"])
    parser.add_argument("--output", default="compare_plots/disk_kv")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-context", type=int, default=60000,
                        help="Drop longer runs so the figure stays on the small-data test")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    rows = load_records(args.disk_logs, args.memory_logs, args.batch_size, args.max_context)
    if not rows:
        raise SystemExit("no throughput records matched the filters")
    rows = dedupe(rows)
    rows.sort(key=lambda row: (row["context_len"], METHOD_ORDER.index(row["method"])))
    write_csv(rows, os.path.join(args.output, "disk_kv_metrics.csv"))
    plot_metric(rows, "throughput", "tokens/s", "Decode throughput, batch 1", os.path.join(args.output, "throughput.png"))
    plot_metric(rows, "prefill_s", "seconds", "Prefill latency, batch 1", os.path.join(args.output, "prefill_latency.png"))
    plot_metric(rows, "ms_per_step", "ms/step", "Decode latency, batch 1", os.path.join(args.output, "decode_latency.png"))
    plot_metric(rows, "e2e_s", "seconds", "Prefill + decode, batch 1", os.path.join(args.output, "e2e_latency.png"))
    plot_disk_footprint(rows, os.path.join(args.output, "disk_footprint.png"))


if __name__ == "__main__":
    main()
