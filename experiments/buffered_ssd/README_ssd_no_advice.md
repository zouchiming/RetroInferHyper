# RetroInfer 三种 SSD 布局对照

GitHub 检出后的安装和运行命令见[仓库 README](../../README.md)。下面保留原始服务器实验的目录和复现记录。

服务器实验目录为 `/root/autodl-tmp/retroinfer_ssd_no_advice_20261210`。`repo/` 从上一次 HyperPage 实验的代码复制，在该副本中接入 K/V 合读，并统一使用 Linux buffered AIO。

## 三种布局

| 原始标识 | 底层格式 |
|---|---|
| `split` | 逻辑块最多 8 个 KV。K 和 V 分文件保存，各发一次读取。读偏移和长度不要求 4 KiB 对齐。 |
| `paired_compact` | 逻辑块最多 8 个 KV。同一块的 K 平面和 V 平面连续存放并用一次请求读取。簇尾按有效长度紧凑存放，读偏移和长度不要求 4 KiB 对齐。 |
| `hyperpage` | 同一层和 KV head 中，根据历史日志决定哪些簇尾共用 4 KiB SSD 页。共页读取在单批内去重。簇检索仍用 8 个 KV 的逻辑块。 |

实验副本中删除读写路径的 `posix_fadvise` 调用，且未打开 `O_DIRECT`。测试器会拒绝 Python `posix_fadvise` 调用，并检查每个 KV 描述符的直接 I/O 标志。Linux 页缓存维持正常行为，未改系统服务或内核缓存设置。每次测试新建 KV 文件，prefill 写入后紧接 decode，所以 decode 可以命中页缓存。

## 计时

- 设备为 A800 80 GB PCIe，模型为 Llama-3-8B-Instruct-Gradient-1048k（BF16）。batch=1，GPU KV 缓存比例 5%，检索比例 1.8%。两条固定 NIAH prompt 分别为 29,956 和 59,957 个 token。
- 每个上下文每种布局独立测 3 次，轮换布局和上下文顺序。每次贪心生成 33 个 token。首个 token 计入 prefill，后 32 次计入 decode。HyperPage 使用前一次实验中为对应固定 prompt 生成的计划。
- `wall_` 系列是互斥的主机墙钟阶段。`profile_*_io_submit_s` 和 `profile_*_io_getevents_s` 是该阶段内的 AIO 子项。`profile_` 中 GPU event 时间或带同步的区间可能和主机计时重叠。
- `profile_io_read_bytes` 表示 AIO 请求的字节数。`profile_decode_proc_read_bytes` 是 `/proc/self/io` 中 decode 期间计入进程的底层读取字节数。应用读请求可以命中页缓存。写入字节计数按 Linux 进程 I/O 口径统计。
- `end_to_end_s` 为 prefill 与 decode 之和，`call_s` 还包括 `generate()` 的缓存创建和关闭等。离线布局拟合不计入两者。

## 复跑

该服务器实验目录已完成接入。`run_ssd_no_advice.sh` 会先验证 K/V 解包逐位正确，再跑矩阵。试验输出应放到新目录。

```bash
cd /root/autodl-tmp/retroinfer_ssd_no_advice_20261210
export RI_SSD_RESULTS="$PWD/results-rerun"
bash run_ssd_no_advice.sh > results-rerun.log 2>&1
source /root/data/env.sh
python visualize_ssd_no_advice.py --data "$RI_SSD_RESULTS" --out "$RI_SSD_RESULTS" --tables-only
```

将此脚本和 JSONL 拷到装有中文字体、NumPy 和 Matplotlib 的机器，去掉 `--tables-only` 即可生成图。若从上一次实验的代码重新准备副本，复制该 `repo/` 再运行 `python install_no_advice_matrix.py repo`。`retroinfer_no_advice.patch` 记录接入差异，`compact_kv_pages.py` 是新增模块。`RI_HP_PLAN_DIR` 可指向局部 `plans/` 或其他保存 `plan_30000.json` 和 `plan_60000.json` 的目录。

## C++ buffered I/O

Rebuild the WaveBuffer extension to use the C++ buffered AIO path for split, paired compact, and HyperPage. WaveBuffer emits the final paired or HyperPage representation as it organizes each cluster. The layer workers reuse one write buffer. Full HyperPage chunks occupy their own 4 KiB physical pages and are written in the original construction pass. Only partial chunks participate in the shared page plan. Trace capture keeps the Python path to preserve the training trace format.

Run the following commands from the repository root. The first checks bitwise correctness for paired compact, all three HyperPage modes, shared-page reads, and appends. The second requires the C++ path and checks the KV file flags for O_DIRECT.

    PYTHONPATH="$PWD" python experiments/buffered_ssd/test_native_buffered_kv.py
    RI_SSD_REQUIRE_CPP=1 bash experiments/buffered_ssd/run_ssd_no_advice.sh

The layout_prepare wall stage covers metadata preparation. wave_disk_construct_span_s measures the elapsed span of construction workers and overlaps with other host stages. The io_submit and io_getevents counters describe subintervals of the AIO stages.

## Decode lookup comparison

Pass --compare-lookups to run both C++ lookup paths in the same model process.
The comparison interleaves the variants per layout and context, records three
repetitions by default, and checks all KV file descriptors for O_DIRECT. Each
test starts with new KV files.

The baseline retains per-batch hash-table deduplication, sorts the complete AIO
records, and dispatches page-table lookup to the WaveBuffer pool. Timing is
split between address translation and deduplication so their costs can be
measured individually. The optimized path uses a temporary page-to-request
index and sorts the page offsets before assembling AIO requests. Both variants
deduplicate the same physical pages and submit in file offset order.
Both paths use the same WaveBuffer worker scheduling and LRU cache update path.

The read-map timer includes scanning and validating the logical misses. The
baseline deduplication timer includes building its requests. The optimized
variant measures request assembly separately. The worker span runs from first
worker start to last worker finish and overlaps the enqueue and wait timers.
Pass --lookup-only to repeat a single variant with the same counters.
