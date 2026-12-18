from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median
import sys


root = Path(sys.argv[1])
runs = [json.loads(line) for line in (root / "trials.jsonl").read_text().splitlines()]
rows = []
for r in runs:
    assert not r["training"] and r["host_cache"]["peak_bytes"] <= r["raw_kv_bytes"] // 20
    h = r["host_cache"]
    m = r["metrics"]
    mib = 2**20
    steps = r.get("decode_steps", 32)
    packing = r.get("packing", "dense") if r["mode"].startswith("direct_coaccess") else "original"
    row = dict(context=r["context"], input_tokens=r["input_len"], decode_steps=steps,
               layout=r["mode"], disk_layout=r.get("disk_layout", "hyperpage"), packing=packing, repetition=r["repetition"],
               direct_io=r["direct"], score_gap=r["score_gap"], token_keep_percent=r.get("token_keep_percent"),
               correct=r["correct"], expected=r["expected"],
               output=r["output"], output_hash=r["output_hash"],
               prefill_s=r["prefill_s"], decode_s=r["decode_s"], end_to_end_s=r["end_to_end_s"],
               decode_ms_per_step=1000 * r["decode_s"] / steps, decode_tokens_per_s=steps / r["decode_s"],
               cache_init_s=r["cache_init_s"], flush_s=r["flush_s"], evict_s=r["evict_s"],
               drain_s=r.get("drain_s", 0.0),
               prefill_ready_s=r.get("prefill_ready_s", r["prefill_s"]+r["flush_s"]),
               prefill_write_buffer_wait_s=r.get("prefill_write_buffer_wait_s", 0.0),
               async_write_submit_s=r.get("async_write_submit_s", 0.0),
               async_write_getevents_s=r.get("async_write_getevents_s", 0.0),
               prefill_io_submit_s=r.get("prefill_io_submit_s", 0.0),
               prefill_io_getevents_s=r.get("prefill_io_getevents_s", 0.0),
               aio_read_s=m["wall_decode_aio_read"], aio_write_s=m["wall_prefill_aio_write"],
               io_submit_s=r["decode_io_submit_s"], io_getevents_s=r["decode_io_getevents_s"],
               prepare_read_s=m["wall_decode_prepare_read"], unpack_s=m["wall_decode_unpack_pages"],
               page_table_and_pq_s=m["wall_decode_page_table"], pq_query_s=m.get("wall_decode_pq_query", 0),
               prefill_layout_s=m.get("wall_prefill_layout_prepare", 0),
               prefill_pq_train_s=m.get("wall_prefill_pq_train", 0), prefill_pq_encode_s=m.get("wall_prefill_pq_encode", 0),
               disk_read_mib=r["decode_ssd_read_bytes"] / mib, disk_write_mib=r["prefill_ssd_write_bytes"] / mib,
               disk_read_mib_per_step=r["decode_ssd_read_bytes"] / (mib * steps),
               allocated_kv_mib=r.get("allocated_kv_bytes", 0) / mib,
               aio_requested_mib=h["miss_bytes"] / mib, gpu_received_kv_mib=r["h2d_kv_bytes"] / mib,
               prepared_pages=r["prepared_pages"], pages_read=r["submitted_pages"],
               aio_requests=h["miss_ops"], host_cache_hits=h["hit_ops"],
               host_cache_peak_mib=h["peak_bytes"]/mib, tokens_scored=r["candidate_tokens"], tokens_retained=r["selected_tokens"],
               file_pages_start=r["initial_resident_bytes"] // 4096, file_pages_end=r["end_resident_bytes"] // 4096)
    rows.append(row)

groups = defaultdict(list)
for r in rows:
    groups[r["context"], r["layout"]].append(r)
summary = []
for (context, mode), members in groups.items():
    threshold = groups.get((context, "direct_threshold"), [])
    if not threshold:
        threshold = groups.get((context, "direct_coaccess_overlap"), groups.get((context, "direct_coaccess"), []))
    if not threshold:
        threshold = groups.get((context, "buffered_split"), [])
    reference = {r["repetition"]: r["output_hash"] for r in threshold}
    s = dict(context=context, input_tokens=members[0]["input_tokens"], decode_steps=members[0]["decode_steps"],
             layout=mode, disk_layout=members[0]["disk_layout"], packing=members[0]["packing"],
             score_gap=members[0]["score_gap"], token_keep_percent=members[0]["token_keep_percent"],
             direct_io=members[0]["direct_io"], trials=len(members),
             correct=sum(r["correct"] for r in members),
             match_threshold=sum(r["output_hash"] == reference.get(r["repetition"]) for r in members))
    for field in tuple(rows[0])[tuple(rows[0]).index("prefill_s"):]:
        values = [r[field] for r in members if r[field] is not None]
        s[field] = round(median(values), 6) if values else None
    summary.append(s)

for basename, records in (("retroinfer_token_direct_trials", rows), ("retroinfer_token_direct_summary", summary)):
    with (root / f"{basename}.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
for row in summary:
    print(*(row[m] for m in ("context", "layout", "trials", "correct", "match_threshold",
                             "prefill_s", "decode_s", "decode_ms_per_step", "decode_tokens_per_s",
                             "end_to_end_s", "aio_read_s", "io_submit_s",
                             "io_getevents_s", "disk_read_mib", "gpu_received_kv_mib", "pages_read",
                             "tokens_scored", "tokens_retained")))
