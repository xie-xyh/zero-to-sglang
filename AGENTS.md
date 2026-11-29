# Zero-to-SGLang 开发指南

本仓库用来学习 Mini-SGLang 的推理机制，并维护可在 Google Colab 上复现的部署和实验流程。修改应易读、易验证，便于沿源码理解一个请求从进入服务到返回 token 的过程。

## Git 工作流程

1. **开发前先拉取最新代码。** 运行 `git status -sb` 和 `git branch -vv`，确认任务目标分支及其远端跟踪分支。已有跟踪分支时运行 `git pull --ff-only`。如需创建新分支，先同步任务指定的基分支。保留用户已有改动，遇到未提交改动或分支分叉时先处理同步，避免覆盖本地工作或强制推送。
2. **开发完必须用中文提交。** 运行相关验证，使用 `git diff` 和 `git diff --check` 审查改动，只暂存本次任务的文件。提交标题用中文写清具体改动，例如 `git commit -m "完善 Colab 部署与缓存验证说明"`。
3. **提交后必须推送远端。** 有跟踪分支时运行 `git push`。首次推送新分支时运行 `git push -u origin <分支名>`。推送后用 `git status -sb` 和 `git log -1 --oneline` 确认分支状态和提交。交付时报告提交哈希、远端分支和验证结果。同步或推送失败时说明原因和当前状态。

## 源码入口与学习路线

- 先读[仓库 README](README.md)、[系统结构](mini-sglang/docs/structures.md)和[功能说明](mini-sglang/docs/features.md)。Mini-SGLang 源码在 `mini-sglang/python/minisgl/`，Colab 环境和学习实验在 `colab/`。
- 先用 `Qwen/Qwen3-0.6B` 跑通 `/v1/chat/completions`，再沿 `server/` → `tokenizer/` → `scheduler/` → `engine/` 跟踪请求，观察生成的 token 如何解码并流式返回。
- 从 `scheduler/prefill.py`、`scheduler/decode.py` 和 `kvcache/` 理解 prefill、decode 和 KV cache。用 [`colab/run_ttft_compare.py`](colab/run_ttft_compare.py) 对比 `radix` 与 `naive` 两种缓存策略，观察共享前缀对首 token 延迟（TTFT）的影响。
- 接着读 `scheduler/scheduler.py`、`engine/graph.py` 和 `attention/`，学习 Chunked Prefill、Overlap Scheduling、CUDA Graph 和注意力后端。有多卡环境时，再验证张量并行。
- 每次实验先明确要验证的机制，尽量一次只改一个变量。记录提交哈希、GPU、模型、dtype、关键参数、预热方式和结果。对比 TTFT 时保持请求条件一致，并记录实际输入 token 数。

## Colab 使用与环境部署

- 网页端打开 [Colab Notebook](colab/zero_to_sglang_lab.ipynb)，选择 T4 GPU，然后按顺序挂载 Drive、同步代码、安装环境、下载模型、启动服务及运行实验。已配置 `colab` CLI 时，也可从本机使用 [`colab/local_colab.sh`](colab/local_colab.sh)。
- Drive 上的默认仓库为 `/content/drive/MyDrive/zero-to-sglang`，Notebook 通常将 `/content/zero-to-sglang` 链接到该目录。已有仓库时，[`colab/setup_env.sh`](colab/setup_env.sh) 会复用 checkout。Notebook 的 `AUTO_GIT_PULL` 默认为 `False`，所以在 Colab 上开发或验证前，先确认目标分支并同步相应提交。
- 在 Colab 中运行 `bash colab/setup_env.sh`（从仓库根目录），然后在 Bash 中执行 `source /content/.zero_to_sglang.env`。部署脚本通过 `uv` 在本地 SSD 的 `/content/.venv` 创建 Python 3.12 环境，并以 editable 模式安装 `mini-sglang/`。模型缓存默认放在 `/content/.cache/huggingface`，Drive 保留源码和实验结果。Linux CUDA 主机可参照 [Mini-SGLang 部署说明](mini-sglang/README.md)，从本仓库的 `mini-sglang/` 安装。
- T4 使用 `float16`。用 [`colab/download_model.py`](colab/download_model.py) 下载模型，通过 [`colab/run_server.py`](colab/run_server.py) 启停服务。首次可用 `--warmup --save-cache` 预热并将 JIT 缓存存入 Drive 的 `.colab_cache/`。后续部署会通过 [`colab/cache_sync.sh`](colab/cache_sync.sh) 按 GPU 架构恢复可用缓存。
- 服务管理脚本默认会清理 GPU 进程，TTFT 脚本也会调用它。默认流程用于独占的 Colab 会话。在共享 GPU 上直接管理服务时，先确认 GPU 和端口归属，并为 `start`、`stop` 加上 `--no-clean-gpu`。实验结束后停止自己的服务，通过 CLI 创建的 Colab 会话可用 `bash colab/local_colab.sh stop` 释放。
- 修改部署流程时，以 `colab/` 脚本为准，同步检查 Notebook 和根目录 README 的相关步骤。模型权重、凭据、虚拟环境、JIT 缓存、运行日志和临时实验产物留在运行环境或 Drive。

## 开发与验证

- 优先复用现有入口和测试，保持改动范围与任务一致。改动调度、缓存或内核时，先理解对应的数据流，再用最小请求或相关测试验证。
- Shell 脚本改动可先用 `bash -n` 检查，Notebook 改动应检查单元顺序和调用路径。部署或服务改动用一个小模型跑通启动、请求和停止。
- Mini-SGLang 推理与 CUDA 单测在 Linux NVIDIA GPU 环境中运行。示例为在 Colab 激活环境后，从 `mini-sglang/` 运行缓存分配与 CUDA 内核测试。

  ```bash
  python -m pytest -o addopts= tests/core/test_cache_allocate.py \
    tests/kernel/test_store.py tests/kernel/test_index.py -v
  ```

- 没有 GPU 时，完成能运行的静态检查，并在交付中列出尚未运行的 GPU 验证。记录实际观察到的实验结果，将机制推测标明为待验证。
