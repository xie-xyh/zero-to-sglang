# zero-to-sglang

基于 `mini-sglang`（~5,000 行 Python 的轻量 SGLang 实现）与配套实验脚本，在 **Google Colab（Tesla T4）+ Google Drive** 上搭建的可持久化 LLM 推理引擎学习流水线。

---

## 目录结构

```text
zero-to-sglang/
├── mini-sglang/                     # Mini-SGLang 核心源码（Radix Cache / Chunked Prefill / Overlap Scheduling / CUDA Graph / FlashInfer）
├── multi_turn_ttft.py               # 原始多轮对话 TTFT 实验脚本
└── colab/                           # Colab + Google Drive 学习流水线
    ├── zero_to_sglang_lab.ipynb     # 一键式 Colab 交互学习 Notebook（网页端直接使用）
    ├── setup_env.sh                 # 一键环境安装（本地 SSD uv Python 3.12 虚拟环境 + editable mini-sglang + 恢复 JIT 缓存）
    ├── cache_sync.sh                # CUDA JIT 缓存同步（Drive <-> Colab 本地盘，~25 MB，跳过 9 分钟冷编译）
    ├── download_model.py            # 模型预下载与 T4 显存选型工具（支持 HuggingFace / ModelScope）
    ├── run_server.py                # Mini-SGLang 服务管理器（自动 T4 float16、进程组安全启停、崩溃检测、JIT 预热）
    ├── run_ttft_compare.py          # 自动化实验：Radix Cache ON vs OFF 多轮 TTFT 对比并出图存 Drive
    └── local_colab.sh               # 本地 Mac 终端 `colab` CLI 快捷助手
```

---

## 核心架构设计（为什么这样分层）

| 数据类别 | 存放位置 | 原因 |
| --- | --- | --- |
| **项目源码、笔记、实验结果 (`experiments/`)** | **Google Drive** (`/content/drive/MyDrive/zero-to-sglang`) | VM 销毁后永久保留；`mini-sglang` 采用 `-e` 可编辑安装，直接改 Drive 代码立即生效。 |
| **CUDA JIT 编译缓存 (`.colab_cache/`)** | **Google Drive 压缩包 → 启动解压到本地** | T4 上首次编译 FlashInfer + TVM-FFI 需约 **9 分钟**，但压缩包仅 **~9 MB**（解压后 ~25 MB）；缓存后每次开机仅需 **~25 秒** 启服。 |
| **Python 3.12 虚拟环境 (`/content/.venv`)** | **Colab 本地 SSD** | 避免几万个小文件走 Drive FUSE 拖慢导入速度；`uv` 每次重建仅需约 1 分 45 秒。 |
| **HuggingFace 模型权重 (`/content/.cache/huggingface`)** | **Colab 本地 SSD** | Colab 拉取模型极快（100–170 MB/s，0.6B 模型 ~10 秒，4-bit 8B 模型 ~35 秒），且不占免费 Drive 的 15 GB 空间。 |

---

## 快速开始

### 方式一：在 Colab 网页端学习（推荐）

1. 在 Colab 中打开 [colab/zero_to_sglang_lab.ipynb](./colab/zero_to_sglang_lab.ipynb)（可直接通过 GitHub 导入，或把仓库克隆到 Google Drive 后右键「用 Google Colaboratory 打开」）。
2. 在 Colab 顶部菜单确认已切换为 **GPU 运行时（T4）**：`代码执行程序 -> 更改运行时类型 -> T4 GPU`。
3. 按顺序点击运行 Notebook 中的 6 个步骤：
   - **Step 1**：挂载 Google Drive，并将仓库克隆/同步到 `/content/drive/MyDrive/zero-to-sglang`；
   - **Step 2**：配置 Python 3.12 隔离环境并自动恢复 Drive 中的 JIT 缓存；
   - **Step 3**：预下载模型到本地 SSD（默认 `Qwen/Qwen3-0.6B`）；
   - **Step 4**：启动 Mini-SGLang 服务 + 预热并保存 JIT 缓存到 Drive + 对话测试；
   - **Step 5**：一键运行 **Radix Cache ON vs OFF** 多轮 TTFT 对比实验（CSV 与对比图自动存入 Drive）；
   - **Step 6**：运行内核/调度单测、离线 `LLM` Python API、以及 Git 提交同步。

### 方式二：在本机 Mac 终端通过 `colab` CLI 远程操控

```bash
# 1. 分配 Colab T4 GPU 会话
./colab/local_colab.sh start

# 2. 挂载你的 Google Drive（会在浏览器弹出一次 OAuth 授权）
./colab/local_colab.sh mount

# 3. 把项目同步到 Google Drive + 安装 Python 3.12 环境 + 恢复 JIT 缓存
./colab/local_colab.sh setup

# 4. 预下载模型（默认 Qwen/Qwen3-0.6B）
./colab/local_colab.sh download Qwen/Qwen3-0.6B

# 5. 启动服务并预热 JIT（首次会编译并自动将 ~25 MB 缓存存回 Drive）
./colab/local_colab.sh serve Qwen/Qwen3-0.6B

# 6. 一键跑 Radix Cache ON vs OFF TTFT 对比实验（结果自动保存到 Drive）
./colab/local_colab.sh ttft Qwen/Qwen3-0.6B 6

# 7. 跑 mini-sglang 单元测试
./colab/local_colab.sh test

# 可选：在浏览器中打开当前 CLI 会话对应的 Colab 页面
./colab/local_colab.sh open

# 8. 学习结束务必释放 GPU！
./colab/local_colab.sh stop
```

---

## Colab T4 (15 GB VRAM) 选型与避坑说明

- **必须用 `--dtype float16`**：Tesla T4（`sm_75`）不支持原生 `bfloat16`，而 Qwen3 默认配置为 `bfloat16`。`colab/run_server.py` 会自动检测显卡架构并在 T4 上强制加上 `--dtype float16`。
- **推荐学习模型（FP16 稠密模型，Mini-SGLang 原生支持）**：
  - `Qwen/Qwen3-0.6B`（~1.2 GB 显存，KV Cache 余量 ~11.8 GB）—— 读源码、调单测、做实验首选；
  - `Qwen/Qwen2.5-1.5B-Instruct`（~3.1 GB 显存） / `Qwen/Qwen3-1.7B`（~3.4 GB 显存）—— 进阶实验；
  - `Qwen/Qwen3-4B`（~8.0 GB 显存，建议 `--memory-ratio 0.85 --cuda-graph-max-bs 4`）。
  - *注：`mini-sglang` 当前源码暂未内置 4-bit 量化加载器（如 AWQ/bitsandbytes），把量化支持接入 `mini-sglang/python/minisgl/layers/linear.py` 本身也是一道很好的进阶学习题。*
- **安全停服**：`minisgl` 会通过 `multiprocessing` 拉起 `TP0-scheduler` 子进程，直接 `kill` 主进程容易残留占用 `port+1`（如 `1920`）和显存。请统一用 `python colab/run_server.py stop` 停服。

---

## 建议的 Mini-SGLang 学习路线

1. **跑通闭环**：用 `colab/run_ttft_compare.py` 直观观察 `radix` 与 `naive` 缓存模式下的 TTFT 曲线差异。
2. **阅读架构与调度**：结合 [mini-sglang/docs/structures.md](./mini-sglang/docs/structures.md) 阅读 `scheduler/scheduler.py`、`kvcache/radix_cache.py`、`engine/engine.py`。
3. **动手改源码验证**（Drive 里的修改通过 `-e` 实时生效）：
   - 练习 1：给 `minisgl/server/api_server.py` 的 `stream_chat_completions` 补上 `usage`（`prompt_tokens` / `completion_tokens`），让原始 `multi_turn_ttft.py --plot` 直接兼容 Mini-SGLang；
   - 练习 2：对比 `MINISGL_DISABLE_OVERLAP_SCHEDULING=1` 关闭重叠调度前后的吞吐变化；
   - 练习 3：阅读并修改 `minisgl/kernel/csrc/jit/store.cu` / `index.cu`，用 `pytest tests/kernel/` 验证 CUDA JIT 算子。
