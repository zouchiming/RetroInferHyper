"""Score the NIAH fixture and four depth variants for each context length."""

import argparse
import json
import re
from pathlib import Path

import torch

from test import PROJECT_ROOT, LOCAL_LLAMA3_1048K, set_seed
from model_hub import load_model, load_tokenizer
from config import generate_config

CONTEXTS = (30000, 60000)
DEPTHS = (10, 30, 70, 90)
GEN_LEN = 16


def cases(context):
    test_file = Path(PROJECT_ROOT) / "throughput_eval" / "test_data" / f"NIAH_{context}.json"
    fixture = json.loads(test_file.read_text())[0]
    prompt = fixture["input"]
    expected = str(fixture["answer"])
    yield "fixture", fixture["depth_percent"], prompt, expected

    # Relocate the complete needle near a line break and replace its value.
    needle_line = re.search(rf"^The special magic [^\n]+: {re.escape(expected)}\n", prompt, re.M)
    if needle_line is None or prompt.count(expected) != 1:
        raise ValueError("Expected a single needle in the fixture")
    tag = "<|begin_of_text|>\n"
    if prompt[needle_line.start()-len(tag):needle_line.start()] != tag:
        raise ValueError("Expected the fixture's needle marker")
    needle = tag + needle_line.group()
    without = prompt[:needle_line.start()-len(tag)] + prompt[needle_line.end():]
    question_start = without.rindex("\nQuestion:")
    haystack_start = without.index("The Old Testament")
    for depth in DEPTHS:
        target = haystack_start + (question_start - haystack_start) * depth // 100
        boundary = without.index("\n", target, question_start) + 1
        answer = str(3000000 + context * 23 + depth * 719)
        if answer in without:
            raise ValueError("Generated needle must be unique")
        modified = without[:boundary] + needle.replace(expected, answer) + without[boundary:]
        yield f"depth_{depth}", depth, modified, answer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", default=LOCAL_LLAMA3_1048K)
    args = parser.parse_args()
    tokenizer = load_tokenizer(args.model)
    model = load_model(args.model, max(CONTEXTS) + 1024, torch.bfloat16, "cuda:0")
    with args.output.open("w", encoding="utf-8") as output:
        for context in CONTEXTS:
            for name, depth, prompt, expected in cases(context):
                set_seed(2025)
                inputs = tokenizer([prompt], return_tensors="pt", padding=True)
                length = inputs.input_ids.shape[1]
                cfg = generate_config(args.model, length, "RetroInfer")
                result = model.generate(
                    attention_type="RetroInfer",
                    inputs_ids=inputs.input_ids.to(model.layers[0].device),
                    attention_masks=inputs.attention_mask,
                    max_new_length=GEN_LEN,
                    attn_config=cfg,
                    do_sample=False,
                    ignore_eos=True,
                    prefill_bsz=1,
                    prefill_method="full",
                )
                completion = tokenizer.batch_decode(result, skip_special_tokens=True)[0]
                found = re.search(r"(?<!\d)\d+(?!\d)", completion)
                predicted = found.group() if found else None
                record = {
                    "target_context": context, "actual_tokens": length, "batch_size": 1,
                    "case": name, "depth_percent": depth, "generated_tokens": len(result[0]),
                    "expected": expected, "predicted": predicted, "correct": predicted == expected,
                    "completion": completion,
                }
                print(json.dumps(record, ensure_ascii=False), flush=True)
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
                output.flush()


if __name__ == "__main__":
    main()
