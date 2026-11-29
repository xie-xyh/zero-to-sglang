#!/usr/bin/env bash
# Sync compiled CUDA JIT caches (FlashInfer / TVM-FFI / Triton) between
# Colab local SSD (~/.cache) and Google Drive (.colab_cache/).
#
# Why: Cold-compiling FlashInfer + TVM-FFI kernels on a 2-vCPU Colab T4 takes ~9 minutes,
#      while the compiled cache tarball is only ~25 MB. Restoring it cuts startup to ~25s.
set -euo pipefail

ACTION="${1:-status}"
DRIVE_ROOT="${DRIVE_PROJECT_DIR:-/content/drive/MyDrive/zero-to-sglang}"
CACHE_DIR="${DRIVE_ROOT}/.colab_cache"

detect_sm() {
  if command -v nvidia-smi >/dev/null 2>&1; then
    local cap
    cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d ' .')
    if [[ -n "${cap}" ]]; then
      echo "sm${cap}"
      return
    fi
  fi
  echo "cpu"
}

SM_TAG="${JIT_CACHE_TAG:-$(detect_sm)}"
ARCHIVE="${CACHE_DIR}/jit_cache_${SM_TAG}.tar.gz"
CACHE_PATHS=(".cache/flashinfer" ".cache/tvm-ffi" ".triton")

case "${ACTION}" in
  restore)
    if [[ ! -d "${DRIVE_ROOT}" ]]; then
      echo "[cache_sync] Drive project dir not found (${DRIVE_ROOT}); skipping restore."
      exit 0
    fi
    if [[ ! -f "${ARCHIVE}" ]]; then
      echo "[cache_sync] No cached JIT archive at ${ARCHIVE} yet (first run on ${SM_TAG})."
      exit 0
    fi
    echo "[cache_sync] Restoring JIT cache (${SM_TAG}) from ${ARCHIVE} -> ${HOME} ..."
    tar -xzf "${ARCHIVE}" -C "${HOME}"
    echo "[cache_sync] Restored successfully:"
    for p in "${CACHE_PATHS[@]}"; do
      [[ -e "${HOME}/${p}" ]] && du -sh "${HOME}/${p}" | sed 's/^/  /'
    done
    ;;

  save)
    if [[ ! -d "${DRIVE_ROOT}" ]]; then
      echo "[cache_sync] ERROR: Drive project dir not found (${DRIVE_ROOT}). Mount Drive first." >&2
      exit 1
    fi
    mkdir -p "${CACHE_DIR}"
    existing=()
    for p in "${CACHE_PATHS[@]}"; do
      [[ -d "${HOME}/${p}" ]] && existing+=("${p}")
    done
    if [[ ${#existing[@]} -eq 0 ]]; then
      echo "[cache_sync] No local JIT caches found under ${HOME}; nothing to save."
      exit 0
    fi
    tmp_archive="/tmp/jit_cache_${SM_TAG}.tar.gz"
    echo "[cache_sync] Archiving ${existing[*]} ..."
    tar -czf "${tmp_archive}" -C "${HOME}" "${existing[@]}"
    cp -f "${tmp_archive}" "${ARCHIVE}"
    rm -f "${tmp_archive}"
    echo "[cache_sync] Saved to ${ARCHIVE} ($(du -sh "${ARCHIVE}" | cut -f1))."
    ;;

  status)
    echo "[cache_sync] GPU arch tag: ${SM_TAG}"
    echo "[cache_sync] Local caches (${HOME}):"
    for p in "${CACHE_PATHS[@]}"; do
      if [[ -d "${HOME}/${p}" ]]; then
        du -sh "${HOME}/${p}" | sed 's/^/  /'
      else
        echo "  (empty) ${HOME}/${p}"
      fi
    done
    echo "[cache_sync] Drive archive: ${ARCHIVE}"
    if [[ -f "${ARCHIVE}" ]]; then
      ls -lh "${ARCHIVE}" | sed 's/^/  /'
    else
      echo "  (not saved yet)"
    fi
    ;;

  *)
    echo "Usage: $0 {restore|save|status}" >&2
    exit 2
    ;;
esac
