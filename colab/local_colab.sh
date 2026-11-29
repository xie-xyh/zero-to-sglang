#!/usr/bin/env bash
# Local Mac helper wrapping the `colab` CLI for the zero-to-sglang learning workflow.
#
# Typical flow:
#   ./colab/local_colab.sh start              # 1. Provision T4 GPU session
#   ./colab/local_colab.sh mount              # 2. Mount Google Drive (interactive OAuth once)
#   ./colab/local_colab.sh setup              # 3. Clone/sync repo on Drive + uv Python 3.12 env + restore JIT cache
#   ./colab/local_colab.sh download Qwen/Qwen3-0.6B
#   ./colab/local_colab.sh serve Qwen/Qwen3-0.6B
#   ./colab/local_colab.sh ttft Qwen/Qwen3-0.6B
#   ./colab/local_colab.sh test               # Run mini-sglang unit tests
#   ./colab/local_colab.sh open               # Open attached Colab web UI in browser
#   ./colab/local_colab.sh stop               # Release GPU when done!
set -euo pipefail

SESSION="${COLAB_SESSION:-sglang-lab}"
GPU="${COLAB_GPU:-T4}"
CMD="${1:-help}"
shift || true

case "${CMD}" in
  start)
    echo "[local_colab] Creating Colab session '${SESSION}' (GPU=${GPU})..."
    colab new -s "${SESSION}" --gpu "${GPU}"
    ;;

  mount)
    echo "[local_colab] Mounting Google Drive at /content/drive on '${SESSION}' (interactive)..."
    colab drivemount -s "${SESSION}" /content/drive
    ;;

  setup)
    echo "[local_colab] Bootstrapping environment on '${SESSION}'..."
    colab exec -s "${SESSION}" --timeout 600 << 'PYEOF'
import os, subprocess, sys
drive_repo = "/content/drive/MyDrive/zero-to-sglang"
if os.path.isdir("/content/drive/MyDrive") and not os.path.isdir(os.path.join(drive_repo, ".git")):
    subprocess.run(["git", "clone", "https://github.com/xie-xyh/zero-to-sglang.git", drive_repo], check=True)
repo = drive_repo if os.path.isdir(os.path.join(drive_repo, ".git")) else "/content/zero-to-sglang"
if not os.path.isdir(os.path.join(repo, ".git")):
    subprocess.run(["git", "clone", "https://github.com/xie-xyh/zero-to-sglang.git", repo], check=True)
script = os.path.join(repo, "colab", "setup_env.sh")
subprocess.run(["bash", script], check=True)
PYEOF
    ;;

  download)
    MODEL="${1:-Qwen/Qwen3-0.6B}"
    SOURCE="${2:-huggingface}"
    colab exec -s "${SESSION}" --timeout 600 --env "MODEL=${MODEL}" --env "SOURCE=${SOURCE}" << 'PYEOF'
import os, subprocess
subprocess.run(
    ["/content/.venv/bin/python", "/content/zero-to-sglang/colab/download_model.py",
     "--model", os.environ["MODEL"], "--source", os.environ["SOURCE"]],
    check=True,
)
PYEOF
    ;;

  serve)
    MODEL="${1:-Qwen/Qwen3-0.6B}"
    PORT="${2:-1919}"
    colab exec -s "${SESSION}" --timeout 600 --env "MODEL=${MODEL}" --env "PORT=${PORT}" << 'PYEOF'
import os, subprocess
subprocess.run(
    ["/content/.venv/bin/python", "/content/zero-to-sglang/colab/run_server.py",
     "start", "--model", os.environ["MODEL"], "--port", os.environ["PORT"],
     "--warmup", "--save-cache"],
    check=True,
)
PYEOF
    ;;

  serve-stop)
    colab exec -s "${SESSION}" --timeout 60 << 'PYEOF'
import subprocess
subprocess.run(["/content/.venv/bin/python", "/content/zero-to-sglang/colab/run_server.py", "stop"], check=True)
PYEOF
    ;;

  ttft)
    MODEL="${1:-Qwen/Qwen3-0.6B}"
    TURNS="${2:-6}"
    colab exec -s "${SESSION}" --timeout 900 --env "MODEL=${MODEL}" --env "TURNS=${TURNS}" << 'PYEOF'
import os, subprocess
subprocess.run(
    ["/content/.venv/bin/python", "/content/zero-to-sglang/colab/run_ttft_compare.py",
     "--model", os.environ["MODEL"], "--turns", os.environ["TURNS"]],
    check=True,
)
PYEOF
    ;;

  test)
    colab exec -s "${SESSION}" --timeout 300 << 'PYEOF'
import subprocess
subprocess.run(
    ["/content/.venv/bin/python", "-m", "pytest", "-o", "addopts=",
     "tests/core/test_cache_allocate.py", "tests/kernel/test_store.py", "tests/kernel/test_index.py", "-v"],
    cwd="/content/zero-to-sglang/mini-sglang",
    check=True,
)
PYEOF
    ;;

  save-cache)
    colab exec -s "${SESSION}" --timeout 120 << 'PYEOF'
import subprocess
subprocess.run(["bash", "/content/zero-to-sglang/colab/cache_sync.sh", "save"], check=True)
PYEOF
    ;;

  open)
    colab url -s "${SESSION}" --open
    ;;

  status)
    colab status -s "${SESSION}" || true
    colab sessions || true
    ;;

  stop)
    colab stop -s "${SESSION}"
    ;;

  *)
    cat << 'USAGE'
Usage: ./colab/local_colab.sh <command> [args...]

Commands:
  start                    Create a Colab GPU session (default: sglang-lab, T4)
  mount                    Mount Google Drive at /content/drive (interactive OAuth)
  setup                    Clone/sync repo to Drive, install Python 3.12 uv venv, restore JIT cache
  download [MODEL] [SRC]   Pre-download model to Colab local SSD (default: Qwen/Qwen3-0.6B huggingface)
  serve [MODEL] [PORT]     Start mini-sglang server + warmup JIT + save cache to Drive
  serve-stop               Stop mini-sglang server and release GPU VRAM
  ttft [MODEL] [TURNS]     Run Radix vs Naive multi-turn TTFT comparison and save plot to Drive
  test                     Run mini-sglang core + CUDA kernel unit tests
  save-cache               Save compiled FlashInfer/TVM-FFI JIT cache (~25 MB) to Google Drive
  open                     Open this Colab session in your browser
  status                   Show session status and active Colab assignments
  stop                     Terminate the Colab VM and stop burning compute units
USAGE
    ;;
esac
