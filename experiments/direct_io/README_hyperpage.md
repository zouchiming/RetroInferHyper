# RetroInfer 的日志驱动 SSD KV 布局

GitHub 检出后的安装和运行命令见[仓库 README](../../README.md)。下面保留原始服务器实验的目录和复现记录。

服务器目录为 `/root/autodl-tmp/retroinfer_hyperpage_20261210`。`repo/` 是从服务器已有 SSD 分支 `/root/RetrievalAttention` 隔离出来的实验副本。该分支的 Git 基点为 `03f912c6e917c380d9d90c5ec85bb0f161ba53ef`，已有未提交的 SSD 扩展。实验使用的是带这些扩展的工作目录副本。

## 实现

- 4 KiB SSD 页容纳 8 对 128 维 BF16/FP16 K/V。每簇完整的 8 向量块仍各占一页。同一层、同一个 KV head 的簇尾可以拼页。
- `padded` 每个簇尾独占一页。`sequential` 在固定槽位容量下按逻辑顺序拼页。`learned` 从顺序布局出发，用训练日志中的共同访问优化簇尾放置，只交换等长簇尾，因此两种拼页方法占用相同的页面容量。
- 一个层内取数批次对应一个访问集合。布局算法用训练轨迹计算每次交换对所需页数的精确影响。只接受减少训练读页数的交换。
- 三种 SSD 布局使用同一个 Linux native AIO 和 `O_DIRECT` 搬运路径，一个批次内共用的页只发一次读取。以原有逻辑次序解包至 pinned CPU staging。复用原有 GPU 块缓存和簇检索。从未见过的新簇写入追加区，使用不依赖日志的打包方式。
- 布局文件按层和 KV head 保存，并在应用时校验簇大小序列。实验用同一个 prompt 在两次样本生成中学布局，再在不同生成设置下测试。跨请求持久化共享前缀与运行中重写页没有在本原型中实现。

## 文件

- `hyperpage_kv.py` 是布局优化器及 SSD 后端。
- `integrate_hyperpage.py` 将后端接入现有 SSD 分支。`retroinfer_cache.patch` 是生成的接入差异，可直接检查改动。
- `benchmark_retroinfer.py` 是模型运行和计时入口。`run_hyperpage_experiment.sh` 配好服务器依赖并调用各阶段。
- `test_hyperpage_kv.py` 在直读文件上检查页复用、K/V 精确还原和追加。
- `verify_hyperpage_results.py` 检查模式覆盖、直接 I/O 字节数和布局实际加载情况，并列出生成 token 一致性与逻辑请求数。
- `replay_fixed_kv.py` 对每个上下文额外捕获一条 KV 请求流，在三种页布局上计算完全相同逻辑请求的读页数。它先和捕获时实际提交的读页数对账。此项回放只用于比较页数。
- `visualize_hyperpage.py` 使用 Python、NumPy 和 Matplotlib 生成 PNG 和包含逐项差异的 CSV。`results/` 内有每次测量的 JSONL、布局拟合统计及核对结果。

## 在服务器上复跑

已接入的服务器目录可直接运行。若另建副本，先将带现有 SSD 支持的分支复制到同目录 `repo/`，再执行 `python integrate_hyperpage.py repo`。原版 RetroInfer 使用服务器上已经准备好的 `official_overlap_20261205/upstream`、`python` 扩展和 `deps`。可用 `RI_UPSTREAM_DIR` 指定相同结构的其他目录。

```bash
cd /root/autodl-tmp/retroinfer_hyperpage_20261210
export RI_RESULTS_DIR="$PWD/results-rerun"
bash run_hyperpage_experiment.sh test
bash run_hyperpage_experiment.sh upstream
bash run_hyperpage_experiment.sh fork_ram
bash run_hyperpage_experiment.sh train
bash run_hyperpage_experiment.sh fit
bash run_hyperpage_experiment.sh matrix
bash run_hyperpage_experiment.sh fixed
bash -lc 'source /root/data/env.sh && python verify_hyperpage_results.py "$RI_RESULTS_DIR"'
bash -lc 'source /root/data/env.sh && python visualize_hyperpage.py --data "$RI_RESULTS_DIR" --out "$RI_RESULTS_DIR" --language en'
```

已拟合的计划可用于匹配的上下文。模型启动前设置 `RETROINFER_KV_DISK_LAYOUT=hyperpage`、`RI_HP_MODE=learned`、`RI_HP_PLAN=/absolute/path/to/plan_30000.json` 和 `RETROINFER_DISK_DIR`。同尺寸的直接 I/O 必须由支持 `O_DIRECT` 的文件系统提供。实验使用该服务器的 XFS/NVMe RAID5 数据盘。

## 测量口径

- NVIDIA A800 80 GB PCIe，Llama-3-8B-Instruct-Gradient-1048k，BF16，batch=1，每层按配置检索约 1.8% 的簇，GPU KV 块缓存比例 5%。两个 NIAH 固定 prompt 分别有 29,956 和 59,957 个输入 token。每次生成 33 个 token，第一个归入 prefill，后续 32 个计入 decode。固定长度测试继续生成到 33 个 token。
- 每种方案每个上下文有 3 次匹配试验，分别是一次贪心和两次固定随机种子的生成。个别采样试验生成 token 分歧，部分测试续写也和拟合时的续写重合。对布局本身的读页收益，使用 `fixed_replay.json` 的固定请求流。原版 RAM 测试采用独立运行的官方副本，其 CUDA 内核与服务器已有 SSD 分支不同。同分支 RAM 对照用于补充分辨 SSD 下沉与内核版本的影响。
- `end_to_end_s` 为同步测量的 prefill 与 decode 之和。`call_s` 还包括 KV 初始化、计划读取和清理等调用内开销。模型载入及训练日志生成和布局拟合不计入这两个指标。
- `wall_prefill_pack_pages`、`wall_prefill_aio_write`、`wall_decode_prepare_read`、`wall_decode_aio_read` 和 `wall_decode_unpack_pages` 是同一个 SSD 分支上测得的主机墙钟时间。AIO 计时包括提交和等待，GPU event 时间与主机墙钟细项可能重叠。CSV 将配对差异写作「方案减去对照」，负值表示节省。
- 读页数是应用实际提交的 4 KiB 直接 I/O 请求数。GPU cache 命中的 KV 已从 SSD 访问中排除。

方法参考：[HyperPage §VI](https://arxiv.org/html/2611.16149v1#S6) · [RetroInfer §4](https://www.vldb.org/pvldb/vol19/p1016-lu.pdf#page=5)
