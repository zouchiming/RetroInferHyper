"""Turn RetroInfer vs Full Attention text results into comparison figures.

Reads:
  - throughput logs from throughput_eval/test.py (or run_*.sh redirects)
  - accuracy tables from benchmark/ruler eval (summary*.csv or evaluate.py stdout)

Writes PNG files under the output directory. One figure per metric that has data.
"""

import argparse
import csv
import os
import re
import statistics
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
NAMESPACE_RE = re.compile(
    r"attn_type='(?P<attn>[^']+)'.*?context_len=(?P<ctx>\d+).*?batch_size=(?P<bsz>\d+)"
    r"|batch_size=(?P<bsz2>\d+).*?context_len=(?P<ctx2>\d+).*?attn_type='(?P<attn2>[^']+)'",
    re.S,
)
PREFILL_RE = re.compile(r"Prefilling latency:\s*([0-9.]+)\s*s")
DECODE_RE = re.compile(
    r"Decoding latency:\s*([0-9.]+)\s*s\s*\(([0-9.]+)\s*ms/step\),\s*Throughput:\s*([0-9.]+)\s*tokens/s"
)
E2E_RE = re.compile(r"End2End Latency:\s*([0-9.]+)\s*s")
FILENAME_RE = re.compile(
    r"(full_attn|retroinfer|full|retro)[_-]?(\d+)k[_-]?bsz(\d+)",
    re.I,
)

METHOD_ORDER = ["Full_Flash_Attn", "RetroInfer"]
METHOD_LABEL = {
    "Full_Flash_Attn": "Full Attention",
    "RetroInfer": "RetroInfer",
}
METHOD_COLOR = {
    "Full_Flash_Attn": "#4C78A8",
    "RetroInfer": "#F58518",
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


def context_from_k(k_text):
    k = int(k_text)
    if k == 1024:
        return 1024000
    return k * 1000


def attn_from_filename(path):
    match = FILENAME_RE.search(os.path.basename(path))
    if not match:
        return None
    attn, k_text, bsz = match.group(1), match.group(2), int(match.group(3))
    return canonical_attn(attn), context_from_k(k_text), bsz


def iter_text_files(paths):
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


def read_text(path):
    with open(path, "r", errors="replace") as f:
        return strip_ansi(f.read())


def parse_throughput_file(path):
    text = read_text(path)
    filename_meta = attn_from_filename(path)
    records = []
    cursor = 0
    for decode in DECODE_RE.finditer(text):
        window = text[cursor:decode.start()]
        namespaces = list(NAMESPACE_RE.finditer(window))
        if namespaces:
            ns = namespaces[-1]
            attn = canonical_attn(ns.group("attn") or ns.group("attn2"))
            ctx = int(ns.group("ctx") or ns.group("ctx2"))
            bsz = int(ns.group("bsz") or ns.group("bsz2"))
        elif filename_meta:
            attn, ctx, bsz = filename_meta
        else:
            cursor = decode.end()
            continue
        prefill = PREFILL_RE.findall(window)
        e2e = E2E_RE.search(text[decode.end():decode.end() + 400])
        records.append({
            "attn": attn,
            "context_len": ctx,
            "batch_size": bsz,
            "prefill_s": float(prefill[-1]) if prefill else None,
            "decode_s": float(decode.group(1)),
            "ms_per_step": float(decode.group(2)),
            "throughput": float(decode.group(3)),
            "e2e_s": float(e2e.group(1)) if e2e else None,
            "source": path,
        })
        cursor = decode.end()
    return records


def average_throughput(records):
    grouped = defaultdict(list)
    for rec in records:
        grouped[(rec["attn"], rec["context_len"], rec["batch_size"])].append(rec)
    rows = []
    for (attn, ctx, bsz), items in sorted(grouped.items(), key=lambda kv: (kv[0][1], kv[0][2], kv[0][0])):
        def mean(key):
            vals = [item[key] for item in items if item[key] is not None]
            return statistics.fmean(vals) if vals else None

        def stdev(key):
            vals = [item[key] for item in items if item[key] is not None]
            return statistics.stdev(vals) if len(vals) > 1 else 0.0

        rows.append({
            "attn": attn,
            "context_len": ctx,
            "batch_size": bsz,
            "n": len(items),
            "prefill_s": mean("prefill_s"),
            "decode_s": mean("decode_s"),
            "ms_per_step": mean("ms_per_step"),
            "throughput": mean("throughput"),
            "throughput_std": stdev("throughput"),
            "e2e_s": mean("e2e_s"),
        })
    return rows


def parse_summary_csv(path):
    attn = None
    context_len = None
    for part in os.path.abspath(path).split(os.sep):
        canon = canonical_attn(part)
        if canon in METHOD_LABEL:
            attn = canon
        if part.isdigit() and int(part) >= 1024:
            context_len = int(part)
    tasks, scores = [], []
    with open(path, newline="") as f:
        for row in csv.reader(f):
            if not row:
                continue
            label = row[0].strip()
            if label == "Tasks":
                tasks = [cell.strip() for cell in row[1:] if cell.strip()]
            elif label == "Score":
                scores = []
                for cell in row[1:]:
                    cell = cell.strip()
                    if not cell:
                        continue
                    scores.append(float(cell))
    if attn is None or not tasks or len(tasks) != len(scores):
        return []
    return [
        {"attn": attn, "task": task, "context_len": context_len, "score": score, "source": path}
        for task, score in zip(tasks, scores)
    ]


def iter_summary_csvs(paths):
    for raw in paths:
        if not raw or not os.path.exists(raw):
            continue
        if os.path.isfile(raw) and raw.endswith(".csv") and os.path.basename(raw).startswith("summary"):
            yield raw
            continue
        if os.path.isdir(raw):
            for dirpath, _, filenames in os.walk(raw):
                for name in sorted(filenames):
                    if name.startswith("summary") and name.endswith(".csv"):
                        yield os.path.join(dirpath, name)


def parse_accuracy(paths):
    rows = []
    seen = set()
    for path in iter_summary_csvs(paths):
        for row in parse_summary_csv(path):
            key = (row["attn"], row["task"], row["context_len"], row["score"])
            if key in seen:
                continue
            seen.add(key)
            rows.append(row)
    return rows


def methods_present(rows, key="attn"):
    found = []
    for name in METHOD_ORDER:
        if any(row[key] == name for row in rows):
            found.append(name)
    for row in rows:
        if row[key] not in found:
            found.append(row[key])
    return found


def style_ax(ax, ylabel):
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def save_fig(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"saved {path}")


def plot_accuracy(rows, output_dir):
    if not rows:
        return None
    tasks = []
    for row in rows:
        if row["task"] not in tasks:
            tasks.append(row["task"])
    methods = methods_present(rows)
    contexts = sorted({row["context_len"] for row in rows if row["context_len"]})
    title = "RULER accuracy"
    if len(contexts) == 1:
        title += f" ({contexts[0]} tokens)"

    fig, ax = plt.subplots(figsize=(max(6, 1.6 * len(tasks) + 2), 4.2))
    width = 0.8 / max(len(methods), 1)
    x = list(range(len(tasks)))
    for i, method in enumerate(methods):
        heights = []
        for task in tasks:
            matched = [row["score"] for row in rows if row["attn"] == method and row["task"] == task]
            heights.append(matched[-1] if matched else float("nan"))
        offset = (i - (len(methods) - 1) / 2) * width
        bars = ax.bar(
            [v + offset for v in x],
            heights,
            width=width * 0.92,
            label=METHOD_LABEL.get(method, method),
            color=METHOD_COLOR.get(method, f"C{i}"),
        )
        ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(tasks, rotation=20, ha="right")
    ax.set_ylim(0, 110)
    style_ax(ax, "Score")
    ax.set_title(title)
    ax.legend(frameon=False)
    path = os.path.join(output_dir, "accuracy.png")
    save_fig(fig, path)
    return path


def plot_grouped_bars(rows, output_dir, value_key, ylabel, filename, title, std_key=None):
    if not rows:
        return None
    methods = methods_present(rows)
    contexts = sorted({row["context_len"] for row in rows})
    batches = sorted({row["batch_size"] for row in rows})
    # One panel per context length. X axis is batch size when several batches exist,
    # otherwise a single pair of bars.
    n = len(contexts)
    fig, axes = plt.subplots(1, n, figsize=(max(5.2, 1.3 * len(batches) + 3) * n, 4.2), squeeze=False)
    width = 0.8 / max(len(methods), 1)
    for ax, ctx in zip(axes[0], contexts):
        x = list(range(len(batches)))
        for i, method in enumerate(methods):
            heights, errors = [], []
            for bsz in batches:
                matched = [row for row in rows if row["attn"] == method and row["context_len"] == ctx and row["batch_size"] == bsz]
                if matched and matched[-1][value_key] is not None:
                    heights.append(matched[-1][value_key])
                    errors.append(matched[-1].get(std_key) or 0.0 if std_key else 0.0)
                else:
                    heights.append(float("nan"))
                    errors.append(0.0)
            offset = (i - (len(methods) - 1) / 2) * width
            ax.bar(
                [v + offset for v in x],
                heights,
                width=width * 0.92,
                yerr=errors if any(errors) else None,
                capsize=3,
                label=METHOD_LABEL.get(method, method),
                color=METHOD_COLOR.get(method, f"C{i}"),
            )
        ax.set_xticks(x)
        ax.set_xticklabels([f"bsz {b}" for b in batches])
        ax.set_title(f"{title}\ncontext {ctx}")
        style_ax(ax, ylabel)
    axes[0][0].legend(frameon=False)
    path = os.path.join(output_dir, filename)
    save_fig(fig, path)
    return path


def write_tables(throughput_rows, accuracy_rows, output_dir):
    if throughput_rows:
        path = os.path.join(output_dir, "throughput.csv")
        fields = ["attn", "context_len", "batch_size", "n", "prefill_s", "decode_s", "ms_per_step", "throughput", "throughput_std", "e2e_s"]
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(throughput_rows)
        print(f"saved {path}")
    if accuracy_rows:
        path = os.path.join(output_dir, "accuracy.csv")
        fields = ["attn", "task", "context_len", "score", "source"]
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(accuracy_rows)
        print(f"saved {path}")


def default_paths():
    root = os.path.abspath(os.path.dirname(__file__))
    return {
        "throughput": [os.path.join(root, "throughput_eval", "different_lengths_logs")],
        "accuracy": [
            os.path.join(root, "benchmark", "ruler", "ruler_eval_result"),
            "/root/data/RetrievalAttention/benchmark/ruler/ruler_eval_result",
        ],
    }


def main():
    defaults = default_paths()
    parser = argparse.ArgumentParser(description="Plot RetroInfer vs Full Attention from test.py logs and RULER summary csv files")
    parser.add_argument("--throughput-logs", nargs="*", default=defaults["throughput"], help="test.py log files or directories")
    parser.add_argument("--accuracy", nargs="*", default=defaults["accuracy"], help="RULER summary csv files or ruler_eval_result directories")
    parser.add_argument("--output-dir", default="compare_plots", help="Directory for png and csv summaries")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    throughput_records = []
    for path in iter_text_files(args.throughput_logs):
        throughput_records.extend(parse_throughput_file(path))
    throughput_rows = average_throughput(throughput_records)
    accuracy_rows = parse_accuracy(args.accuracy)

    if not throughput_rows and not accuracy_rows:
        raise SystemExit(
            "No results found. Pass test.py logs via --throughput-logs and RULER summary csv files via --accuracy."
        )

    write_tables(throughput_rows, accuracy_rows, args.output_dir)
    plot_accuracy(accuracy_rows, args.output_dir)
    plot_grouped_bars(
        throughput_rows, args.output_dir, "throughput", "tokens/s",
        "throughput.png", "Decode throughput", std_key="throughput_std",
    )
    plot_grouped_bars(
        throughput_rows, args.output_dir, "prefill_s", "seconds",
        "prefill_latency.png", "Prefill latency",
    )
    plot_grouped_bars(
        throughput_rows, args.output_dir, "ms_per_step", "ms/step",
        "decode_latency.png", "Decode latency",
    )
    if not accuracy_rows:
        print("No RULER summary csv found, skipped accuracy.png")
    if not throughput_rows:
        print("No test.py throughput logs found, skipped throughput figures")


if __name__ == "__main__":
    main()
