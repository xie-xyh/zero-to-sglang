#!/usr/bin/env python3
"""Download and inspect HuggingFace / ModelScope models for Colab learning.

Stores models on Colab local SSD (/content/.cache/huggingface by default) so downloads
are fast (100-170 MB/s) and do not eat Google Drive's 15 GB quota.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("HF_HOME", "/content/.cache/huggingface")

RECOMMENDED_MODELS = [
    ("Qwen/Qwen3-0.6B", "~1.5 GB", "FP16 ~1.2 GB 显存，KV 余量 ~11.8 GB，T4 首选入门/读源码/跑测试"),
    ("Qwen/Qwen2.5-1.5B-Instruct", "~3.1 GB", "FP16 ~3.1 GB 显存，KV 余量 ~10 GB，轻量对话与基准测试"),
    ("Qwen/Qwen3-1.7B", "~3.5 GB", "FP16 ~3.4 GB 显存，KV 余量 ~9.5 GB，进阶学习与长上下文实验"),
    ("Qwen/Qwen3-4B", "~8.0 GB", "FP16 ~8.0 GB 显存，KV 余量 ~5 GB，建议 --memory-ratio 0.85 --cuda-graph-max-bs 4"),
]


def dir_size_bytes(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for root, dirs, filenames in os.walk(path):
        dirs[:] = [d for d in dirs if d != ".cache"]
        for fn in filenames:
            fp = Path(root) / fn
            try:
                if fp.is_file():
                    total += fp.stat().st_size
            except OSError:
                pass
    return total


def print_catalog() -> None:
    print("推荐用于 Colab Tesla T4 (15 GB VRAM, FP16) + mini-sglang 的模型：")
    print("-" * 92)
    for repo, size, note in RECOMMENDED_MODELS:
        print(f"  {repo:<30} | {size:<8} | {note}")
    print("-" * 92)
    print("提示：mini-sglang 当前支持 Qwen3 / Qwen2.5 / Llama-3 的 FP16/BF16 稠密模型；")
    print("      T4 (sm_75) 不支持原生 BF16，启动时请使用 --dtype float16（run_server.py 会自动设置）。")


def main() -> None:
    ap = argparse.ArgumentParser(description="Pre-download a model for mini-sglang on Colab")
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B", help="HuggingFace or ModelScope repo ID")
    ap.add_argument(
        "--source",
        choices=["huggingface", "modelscope"],
        default="huggingface",
        help="Download source (default: huggingface)",
    )
    ap.add_argument(
        "--cache-dir",
        default=os.environ.get("HF_HOME", "/content/.cache/huggingface"),
        help="Local SSD cache directory (default: /content/.cache/huggingface)",
    )
    ap.add_argument(
        "--local-dir",
        default=None,
        help="Optional explicit directory to materialize model files (e.g. Drive path if you really want to persist it)",
    )
    ap.add_argument("--list", action="store_true", help="List recommended T4 models and exit")
    args = ap.parse_args()

    if args.list:
        print_catalog()
        return

    cache_path = Path(args.cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    disk_target = Path(args.local_dir) if args.local_dir else cache_path
    disk_target.mkdir(parents=True, exist_ok=True)
    _, _, free = shutil.disk_usage(disk_target)
    print(f"[download_model] Target disk free: {free / 1e9:.1f} GB ({disk_target})")

    token = os.environ.get("HF_TOKEN") or False
    t0 = time.perf_counter()

    if args.source == "huggingface":
        from huggingface_hub import HfApi, snapshot_download

        api = HfApi(token=token)
        try:
            info = api.model_info(args.model, files_metadata=True)
            total_sz = sum((s.size or 0) for s in info.siblings)
            print(
                f"[download_model] Repo: {args.model} | gated={info.gated} | "
                f"files={len(info.siblings)} | size={total_sz / 1e9:.2f} GB"
            )
            if info.gated and not token:
                print(
                    "[download_model] ERROR: This repo is gated. Set HF_TOKEN env var first.",
                    file=sys.stderr,
                )
                sys.exit(1)
        except Exception as e:
            print(f"[download_model] Warning: metadata lookup failed ({e}), attempting download anyway...")

        kwargs = {"repo_id": args.model, "token": token}
        if args.local_dir:
            kwargs["local_dir"] = args.local_dir
        else:
            kwargs["cache_dir"] = str(cache_path / "hub")

        out_dir = snapshot_download(**kwargs)
    else:
        from modelscope import snapshot_download as ms_snapshot_download

        kwargs = {"model_id": args.model}
        if args.local_dir:
            kwargs["local_dir"] = args.local_dir
        else:
            kwargs["cache_dir"] = str(cache_path / "modelscope")
        out_dir = ms_snapshot_download(**kwargs)

    elapsed = time.perf_counter() - t0
    sz_bytes = dir_size_bytes(Path(out_dir))
    speed = (sz_bytes / 1e6) / max(elapsed, 1e-6)
    print(f"[download_model] Ready at: {out_dir}")
    print(f"[download_model] Elapsed : {elapsed:.2f}s | On-disk: {sz_bytes / 1e9:.2f} GB (~{speed:.1f} MB/s)")


if __name__ == "__main__":
    main()
