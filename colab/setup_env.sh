#!/usr/bin/env bash
# Idempotent Colab environment setup for zero-to-sglang.
#
# Architecture:
#   - Source code & experiment outputs live on Google Drive (persistent):
#       /content/drive/MyDrive/zero-to-sglang  (falls back to /content/zero-to-sglang if Drive not mounted)
#   - Python 3.12 virtualenv & HuggingFace model cache live on Colab local SSD (fast I/O):
#       /content/.venv  and  /content/.cache/huggingface
#   - Editable install (`uv pip install -e <PROJECT_DIR>/mini-sglang`) so edits on Drive take effect immediately.
#   - Compiled CUDA JIT caches (~25 MB) are restored from Drive if available.
set -euo pipefail

REPO_URL="${REPO_URL:-https://github.com/xie-xyh/zero-to-sglang.git}"
DRIVE_MOUNT="${DRIVE_MOUNT:-/content/drive/MyDrive}"
VENV_DIR="${VENV_DIR:-/content/.venv}"
HF_HOME_DIR="${HF_HOME:-/content/.cache/huggingface}"

if [[ -n "${PROJECT_DIR:-}" ]]; then
  TARGET_DIR="${PROJECT_DIR}"
elif [[ -d "${DRIVE_MOUNT}" ]]; then
  TARGET_DIR="${DRIVE_MOUNT}/zero-to-sglang"
else
  TARGET_DIR="/content/zero-to-sglang"
fi

echo "============================================================"
echo "[setup] Target project dir : ${TARGET_DIR}"
echo "[setup] Virtualenv (local) : ${VENV_DIR}"
echo "[setup] HF cache   (local) : ${HF_HOME_DIR}"
echo "============================================================"

# 1. Inspect GPU / CUDA
if command -v nvidia-smi >/dev/null 2>&1; then
  echo "[setup] GPU: $(nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv,noheader)"
else
  echo "[setup] WARNING: nvidia-smi not found (CPU runtime). mini-sglang inference requires a CUDA GPU."
fi

# 2. Clone repo into Target Dir (Google Drive if mounted) if not present yet
if [[ ! -d "${TARGET_DIR}/.git" ]]; then
  echo "[setup] Cloning ${REPO_URL} -> ${TARGET_DIR} ..."
  mkdir -p "$(dirname "${TARGET_DIR}")"
  git clone "${REPO_URL}" "${TARGET_DIR}"
else
  echo "[setup] Existing git repo found at ${TARGET_DIR} (branch: $(git -C "${TARGET_DIR}" branch --show-current || echo detached))."
fi

# Create convenience symlink /content/zero-to-sglang -> Drive repo so scripts can use a stable path
if [[ "${TARGET_DIR}" != "/content/zero-to-sglang" ]]; then
  if [[ -L "/content/zero-to-sglang" || ! -e "/content/zero-to-sglang" ]]; then
    ln -sfn "${TARGET_DIR}" /content/zero-to-sglang
    echo "[setup] Symlinked /content/zero-to-sglang -> ${TARGET_DIR}"
  fi
fi

# 3. Ensure uv is installed
if ! command -v uv >/dev/null 2>&1; then
  echo "[setup] Installing uv ..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="${HOME}/.local/bin:${PATH}"
fi
echo "[setup] uv version: $(uv --version)"

# 4. Create Python 3.12 venv on local SSD (Colab default is 3.13; mini-sglang pins torch<2.10)
if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
  echo "[setup] Creating Python 3.12 virtualenv at ${VENV_DIR} ..."
  uv venv "${VENV_DIR}" --python 3.12
else
  echo "[setup] Reusing existing virtualenv at ${VENV_DIR} ($("${VENV_DIR}/bin/python" --version))."
fi

# 5. Install mini-sglang (editable) + learning/benchmark extras
echo "[setup] Installing mini-sglang (editable) and experiment dependencies ..."
uv pip install --python "${VENV_DIR}/bin/python" \
  -e "${TARGET_DIR}/mini-sglang" \
  pytest requests matplotlib

# 6. Restore compiled FlashInfer / TVM-FFI JIT cache from Drive (if present)
mkdir -p "${HF_HOME_DIR}"
if [[ -x "${TARGET_DIR}/colab/cache_sync.sh" ]]; then
  DRIVE_PROJECT_DIR="${TARGET_DIR}" bash "${TARGET_DIR}/colab/cache_sync.sh" restore
elif [[ -f "${TARGET_DIR}/colab/cache_sync.sh" ]]; then
  DRIVE_PROJECT_DIR="${TARGET_DIR}" bash "${TARGET_DIR}/colab/cache_sync.sh" restore
fi

# 7. Write a small env helper file for easy sourcing in shells / notebooks
cat > /content/.zero_to_sglang.env << ENVEOF
export PROJECT_DIR="${TARGET_DIR}"
export DRIVE_PROJECT_DIR="${TARGET_DIR}"
export VENV_DIR="${VENV_DIR}"
export HF_HOME="${HF_HOME_DIR}"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export PATH="${VENV_DIR}/bin:\${PATH}"
ENVEOF

# 8. Quick import check
echo "[setup] Verifying imports ..."
"${VENV_DIR}/bin/python" - << 'PYEOF'
import torch, flashinfer, transformers, tvm_ffi, minisgl
cap = torch.cuda.get_device_capability() if torch.cuda.is_available() else None
print(f"  torch={torch.__version__} (cuda={torch.version.cuda}), gpu_cap={cap}")
print(f"  flashinfer={flashinfer.__version__}, transformers={transformers.__version__}")
print(f"  minisgl={minisgl.__file__}")
PYEOF

echo "============================================================"
echo "[setup] Done! Activate in bash via: source /content/.zero_to_sglang.env"
echo "============================================================"
