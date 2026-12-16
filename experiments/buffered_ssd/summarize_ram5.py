from collections import defaultdict
from pathlib import Path
from statistics import median
import argparse
import csv
import json

LAYOUTS = ("split", "paired", "hyperpage", "pq50")
TOTAL_LABELS = dict(
    cache_init_s="初始化 KV 缓存", prefill_s="Prefill", decode_s="Decode",
    initial_flush_s="刷盘", initial_evict_s="首次驱逐与检查", end_to_end_s="端到端",
    inference_only_s="Prefill 加 Decode", other_e2e_s="其他开销", first_step_s="首个 Decode 步",
)
WALL_LABELS = dict(
    cuda_sync="CUDA 同步", aio_write="AIO 写入", clustering="聚类", prepare_cache="缓存准备",
    layout_prepare="布局准备", pq_train="PQ 码本训练", pq_encode="PQ 编码与复制", index_materialization="索引生成",
    kv_offload_schedule="KV 卸载调度", mlp="MLP 提交", qkv="QKV", out_projection="输出投影提交",
    kv_management="KV 管理", attention="Attention 提交", forward_dispatch="Forward 调度",
    organize_submit="WaveBuffer 任务提交", organize_wait="WaveBuffer 等待", offload_wait="卸载等待",
    sampling="采样", phase_control="阶段控制", aio_read="读取总阶段（含 RAM 缓存）",
    output_mlp="输出投影与 MLP", centroid="簇中心搜索", page_table="页表和 GPU 缓存查询",
    attention_dispatch="Attention 调度", estimate="估计区计算", gather_attention="KV 汇集与 Attention",
    steady_zone_update="常驻区 KV 更新", prepare_read="请求准备和去重", unpack_pages="解包与索引回填",
    cache_admission="写入 GPU 块缓存", pq_query="PQ 查询准备",
)
HOST_LABELS = dict(host_probe_s="RAM 查询和命中复制", host_disk_s="磁盘 AIO 及描述符组装",
                   host_fill_s="RAM 填充与 LRU 淘汰", host_kernel_evict_s="请求驱逐 Linux 文件页缓存")
BASE = ("cache_init_s","prefill_s","initial_flush_s","initial_evict_s","decode_s","inference_only_s","end_to_end_s","first_step_s")
COUNTS = (*BASE,"physical_read_gib","aio_miss_mib","aio_read_requests","host_budget_mib","host_peak_mib",
          "host_hit_percent","host_hit_ops","host_hit_mib","host_eviction_mib","host_disk_s",
          "host_kernel_evict_s","host_probe_s","host_fill_s","initial_resident_mib","sampled_residual_mib",
          "native_pq_mib","pq_cache_metadata_mib")
SUB_METRICS = ("profile_decode_io_submit_s", "profile_decode_io_getevents_s",
               "profile_prefill_io_submit_s", "profile_prefill_io_getevents_s")
GPU_METRICS = {f"profile_prefill_{name}" for name in ("attention","mlp","qkv","out_projection")} | {
               "profile_decode_qkv","profile_decode_output_mlp"}
EXTRA_STAGES = ("wall_prefill_layout_prepare","wall_prefill_pq_train","wall_prefill_pq_encode","wall_decode_pq_query")


def load_row(raw, wall_keys):
    m, h = raw["metrics"], raw["host_cache"]
    assert m["profile_disk_backend"]=="linux_aio" and m["profile_disk_implementation"]=="cpp"
    assert m["profile_pq_keep_percent"] == (50 if raw["layout"]=="pq50" else 100)
    assert h["peak_bytes"] <= h["capacity_bytes"] and m["profile_decode_proc_read_bytes"] > 0
    assert h["capacity_bytes"] == raw["logical_kv_payload_bytes"] * raw["ram_percent"] // 100
    assert h["miss_ops"] == int(m["profile_disk_read_ops"]) and h["miss_bytes"] == int(m["profile_io_read_bytes"])
    assert raw["policy"] == f"ram{raw['ram_percent']}" and raw["decode_steps"]==32
    row = {key:raw[key] for key in ("context","actual_tokens","layout","policy","repetition","pid","correct","output_hash","output","expected",*BASE)}
    row["other_e2e_s"] = row["end_to_end_s"] - sum(row[key] for key in
                        ("prefill_s","decode_s","initial_flush_s","initial_evict_s","cache_init_s"))
    row.update(
        physical_read_gib=m["profile_decode_proc_read_bytes"]/2**30, aio_miss_mib=h["miss_bytes"]/2**20,
        aio_read_requests=int(m["profile_disk_read_ops"]), host_budget_mib=h["capacity_bytes"]/2**20,
        host_peak_mib=h["peak_bytes"]/2**20, host_hit_ops=h["hit_ops"], host_hit_mib=h["hit_bytes"]/2**20,
        host_hit_percent=h["hit_bytes"]*100/(h["hit_bytes"]+h["miss_bytes"]),
        host_eviction_mib=h["eviction_bytes"]/2**20, initial_resident_mib=raw["resident_start_bytes"]/2**20,
        sampled_residual_mib=raw["sampled_step_peak_bytes"]/2**20,
        native_pq_mib=m.get("profile_pq_resident_bytes",0)/2**20,
        pq_cache_metadata_mib=m.get("profile_pq_page_cache_metadata_bytes",0)/2**20,
    )
    row.update({key:h[key.removeprefix("host_")] for key in HOST_LABELS})
    row.update({key:m.get(key,0) for key in (*wall_keys,*SUB_METRICS,*sorted(GPU_METRICS))})
    return row


def write(path, rows):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def phase_list(wall_keys):
    whole = [(k,"总览",v) for k,v in TOTAL_LABELS.items()]
    host = [(k,"读取阶段内",v) for k,v in HOST_LABELS.items()]
    wall = []
    for key in wall_keys:
        _, period, label = key.split("_",2)
        wall.append((key,period.title()+" 主机墙钟",WALL_LABELS.get(label,label)))
    sub = [(k,"AIO 子项",k.removeprefix("profile_")) for k in SUB_METRICS]
    gpu = [(k,"GPU 事件",k.removeprefix("profile_")) for k in sorted(GPU_METRICS)]
    return whole + wall + host + sub + gpu


def main():
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--partial",action="store_true")
    args=p.parse_args()
    path=args.root/"trials.jsonl"
    raw=[json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    wall_keys=sorted({key for obj in raw for key in obj["metrics"] if key.startswith("wall_")} | set(EXTRA_STAGES))
    rows=[load_row(r,wall_keys) for r in raw]
    groups=defaultdict(list)
    for row in rows:
        groups[row["context"],row["layout"],row["policy"]].append(row)
    if not args.partial:
        assert len(rows)==24 and len(groups)==16 and len({row["pid"] for row in rows})==1
        assert all(len(items)==(2 if policy=="ram5" else 1) for (*_,policy),items in groups.items())
    print(len(rows), "trials", flush=True)
    summaries, phases=[], []
    for context in (30000,60000):
        reference={r["output_hash"] for r in groups.get((context,"hyperpage","ram0"),[])}
        for layout in LAYOUTS:
            for policy in ("ram0","ram5"):
                items=groups.get((context,layout,policy),[])
                if not items:
                    continue
                label=dict(input_tokens=items[0]["actual_tokens"],layout=layout,policy=policy,trials=len(items),
                           correct=sum(r["correct"] for r in items),
                           same_tokens_as_control=sum(r["output_hash"] in reference for r in items))
                s=dict(label)
                for field in COUNTS:
                    s[field]=round(median(r[field] for r in items),6)
                for field in ("decode_s","end_to_end_s","physical_read_gib"):
                    s[field+"_min"]=round(min(r[field] for r in items),6)
                    s[field+"_max"]=round(max(r[field] for r in items),6)
                summaries.append(s)
                for metric, kind, explanation in phase_list(wall_keys):
                    values=[r[metric] for r in items]
                    phases.append(dict(**label,section=kind,phase=explanation,metric=metric,
                                       median_ms=round(median(values)*1000,3),
                                       min_ms=round(min(values)*1000,3),max_ms=round(max(values)*1000,3)))
                print(context,layout,policy,len(items),s["correct"],s["same_tokens_as_control"],
                      " ".join(f"{s[k]:.3f}" for k in COUNTS),flush=True)
    if not args.partial:
        write(args.root/"retroinfer_ram5_summary.csv",summaries)
        write(args.root/"retroinfer_ram5_phases.csv",phases)
        write(args.root/"retroinfer_ram5_trials.csv",rows)


if __name__=="__main__":
    main()
