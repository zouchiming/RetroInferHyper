"""Build a near-capacity Llama-3-8B context from the existing 1M NIAH sample.

Usage: python make_long_niah.py SSD_WORK_DIR REPO MODEL_DIR [MAX_TOKENS]
"""

from bisect import bisect_left
import json
from pathlib import Path
import shutil
import sys

from transformers import AutoTokenizer


root, repo, model = map(Path, sys.argv[1:4])
free = shutil.disk_usage(root).free
# 32 layers, eight KV heads, and 512 bytes per token per layer/head.
# Each of the two int32 layout maps adds another 1 KiB per token.
kv_bytes_per_token = 32 * 8 * 512
maps_bytes_per_token = 2 * 32 * 8 * 4
safe_tokens = (free - 2 * 2**30) // (kv_bytes_per_token + maps_bytes_per_token)
target = min(int(sys.argv[4]) if len(sys.argv) == 5 else 1_024_000, safe_tokens)
target = target // 1000 * 1000
if target < 120_000:
    raise SystemExit(f"Insufficient SSD capacity for the long-context test ({target:,} tokens)")

fixtures = repo / "throughput_eval/test_data"
destination = fixtures / f"NIAH_{target}.json"
if destination.exists():
    raise SystemExit(f"Use the existing fixture: {destination}")
source = json.loads((fixtures / "NIAH_1024000.json").read_text(encoding="utf-8"))[0]
text = source["input"]
intro, separator, remainder = text.partition("\n\n")
body, question_sep, question = remainder.rpartition("\n\nQuestion:")
start = body.index(str(source["answer"]))
tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
offsets = tokenizer(body, add_special_tokens=False, return_offsets_mapping=True,
                    verbose=False)["offset_mapping"]
needle = bisect_left(offsets, (start, 0))
begin = max(0, min(needle - target // 2, len(offsets) - target))
end = min(len(offsets), begin + target - 128)
for _ in range(8):
    context = intro + separator + body[offsets[begin][0]:offsets[end - 1][1]] + question_sep + question
    tokens = len(tokenizer(context, verbose=False)["input_ids"])
    if target - 8 <= tokens <= target:
        break
    end = end + target - tokens - 3
    if not begin < end <= len(offsets):
        raise SystemExit("The source dataset cannot provide the requested token length")
else:
    raise SystemExit("Unable to fit the sample to the SSD token budget")
if str(source["answer"]) not in context:
    raise SystemExit("The shortened sample lost its needle")

fixture = dict(source, input=context, context_length=target,
               depth_percent=100 * (needle - begin) / (end - begin))
with destination.open("x", encoding="utf-8") as file:
    json.dump([fixture], file)
(root / "context.status").write_text(f"{target}\n")
print(f"SSD available {free / 2**30:.2f} GiB, target {target:,}, actual {tokens:,} tokens, "
      f"dense KV budget {tokens * kv_bytes_per_token / 2**30:.2f} GiB", flush=True)
