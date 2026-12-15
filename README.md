# RetroInferHyper

RetroInfer 的 SSD KV 缓存实现，以 Microsoft RetroInfer 提交 `03f912c6e917c380d9d90c5ec85bb0f161ba53ef` 为基点，包含服务器实验中修改过的 Python、C++ 和 CUDA 源码。

| 实现 | 代码和运行入口 |
| --- | --- |
| K/V 分读 | `split` 把 K、V 存入独立文件，按逻辑块发出两次读取。 |
| K/V 合读 | `paired_compact` 紧凑存储同一逻辑块的 K 和 V，每块发出一次读取。 |
| HyperPage 缓冲 I/O | `hyperpage` 根据访问轨迹将同层、同一 KV head 的簇尾布置到共享的 4 KiB 页，去除同批次中的重复页读取。上述三种布局由 [缓冲 I/O 实验](experiments/buffered_ssd/run_ssd_no_advice.sh)运行，使用 Linux native AIO。 |
| HyperPage 直接 I/O | [直接 I/O 实验](experiments/direct_io/run_hyperpage_experiment.sh)通过 `O_DIRECT` 比较 `padded`、`sequential` 和 `learned`。入口会在临时目录应用原版直接 I/O 实现。 |

## 安装

运行推理与 SSD 实验需要 x86-64 Linux、NVIDIA GPU、CUDA 12.4 工具链和可写的 SSD 挂载点。直接 I/O 还需要该挂载点支持 `O_DIRECT`。服务器上的验证环境使用 Python 3.12、PyTorch 2.5.1+cu124 和 A800 80 GB。

从仓库根目录运行以下命令。将 `CUDA_HOME` 指向实际的 CUDA 12.4 安装路径。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
export CUDA_HOME=/usr/local/cuda-12.4
export PATH="$CUDA_HOME/bin:$PATH"

python -m pip install 'pip==25.0' setuptools wheel
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install numpy==1.26.4 transformers==4.49.0 termcolor \
    packaging ninja==1.11.1.4 pybind11==2.12.0
python -m pip install flash-attn==2.7.3 --no-build-isolation
python -m pip install 'flashinfer-python==0.2.4' -i https://flashinfer.ai/whl/cu124/torch2.5/
python -m pip install --no-build-isolation \
    'git+https://github.com/Starmys/flash-attention.git@56d96228ada74d6df806b0083bf018d0d57f57e9'

git clone https://github.com/NVIDIA/cutlass.git library/cutlass
git -C library/cutlass checkout 5c179edeb3e2abd0dd1da18bd1aa88ee98e4f8ee
python -m pip install --no-build-isolation ./library/retroinfer
```

默认模型为 `gradientai/Llama-3-8B-Instruct-Gradient-1048k`。已有模型时，可用 `RI_MODEL` 指向保留该模型目录名的本地目录。模型权重通过 Hugging Face 获取。其他上游评测的依赖和用法见 [上游 README](UPSTREAM_README.md)。

## 运行

将 `RETROINFER_DISK_DIR` 指向实际 SSD 上的可写目录。下面两个测试检查物理页复用、K/V 逐位一致性以及追加写入。

```bash
export RETROINFER_DISK_DIR=/mnt/ssd/retroinfer-kv
bash experiments/buffered_ssd/run_ssd_no_advice.sh --test-only
bash experiments/direct_io/run_hyperpage_experiment.sh test
```

用一个约 30K token 的固定输入完成三种 SSD 布局的推理。省略参数时，脚本运行 30K、60K 两个输入长度，每种布局三轮，每轮生成 33 个 token。预拟合的布局计划保存在 `experiments/plans/`，对应仓库中的 NIAH 输入和默认模型。

```bash
export RI_SSD_RESULTS="$PWD/experiments/buffered_ssd/results/short-run"
bash experiments/buffered_ssd/run_ssd_no_advice.sh --contexts 30000 --repeats 1 --tokens 3
```

直接 I/O 对照可复用随仓库提供的布局计划。

```bash
export RI_RESULTS_DIR="$PWD/experiments/direct_io/results/short-run"
mkdir -p "$RI_RESULTS_DIR"
cp -n experiments/plans/plan_*.json "$RI_RESULTS_DIR/"
bash experiments/direct_io/run_hyperpage_experiment.sh matrix --contexts 30000 --repeats 1 --tokens 3
```

要重新拟合布局，使用一个新输出目录，依次运行直接 I/O 入口的 `train`、`fit` 和 `matrix` 阶段。缓冲 I/O 会使用 Linux 页缓存。评估物理读盘时，查看直接 I/O 实验，或结合缓冲实验输出中的 `/proc/self/io` 指标。

[直接 I/O 方法和计时口径](experiments/direct_io/README_hyperpage.md) · [缓冲 I/O 方法和计时口径](experiments/buffered_ssd/README_ssd_no_advice.md)
