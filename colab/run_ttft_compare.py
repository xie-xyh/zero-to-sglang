#!/usr/bin/env python3
"""Automated Radix Cache ON vs OFF multi-turn TTFT comparison experiment on Mini-SGLang.

Builds directly on the repository's `multi_turn_ttft.py` idea while:
  1. Automatically launching Mini-SGLang with `--cache-type radix` and `--cache-type naive`.
  2. Computing exact prompt/completion token counts via the model's tokenizer (since
     Mini-SGLang's streaming API currently omits `usage` fields).
  3. Saving CSVs + comparison plot directly into `<project_dir>/experiments/<timestamp>/`
     (persisted on Google Drive when mounted).
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import requests

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("HF_HOME", "/content/.cache/huggingface")

QUESTIONS = [
    "继续我们的话题，用一句话总结一下到目前为止我们聊了什么。",
    "好的，接着上面说的，再补充一个相关的例子。",
    "明白了，那么换个角度，再简要说明一下。",
    "很好，请用更通俗的话复述一遍你的上一个回答。",
]
FILLER_SENTENCE = "大语言模型通过预训练学习海量文本中的统计规律，并在推理阶段逐 token 生成输出。"


def stream_turn(url: str, model: str, messages: list[dict], max_tokens: int, temperature: float):
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
    }
    t0 = time.perf_counter()
    ttft_ms = None
    chunks = []
    with requests.post(url, json=payload, stream=True, timeout=300) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data:"):
                continue
            data = line[len("data:"):].strip()
            if data == "[DONE]":
                break
            obj = json.loads(data)
            choices = obj.get("choices") or []
            if not choices:
                continue
            content = (choices[0].get("delta") or {}).get("content")
            if content:
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                chunks.append(content)
    total_ms = (time.perf_counter() - t0) * 1000.0
    return ttft_ms, total_ms, "".join(chunks)


def run_suite(url: str, model: str, tokenizer, turns: int, pad: int, max_tokens: int, temperature: float):
    messages = [{"role": "system", "content": "你是一个乐于助人的助手，回答请简洁。"}]
    rows = []
    print(f"{'轮次':>4} {'消息数':>6} {'prompt_tok':>10} {'comp_tok':>9} {'TTFT(ms)':>10} {'总耗时(ms)':>10}")
    print("-" * 58)
    for turn in range(1, turns + 1):
        q = QUESTIONS[(turn - 1) % len(QUESTIONS)]
        if pad > 0:
            q += " " + FILLER_SENTENCE * pad
        messages.append({"role": "user", "content": q})

        prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompt_tokens = len(tokenizer.encode(prompt_text))

        ttft_ms, total_ms, reply = stream_turn(url, model, messages, max_tokens, temperature)
        comp_tokens = len(tokenizer.encode(reply, add_special_tokens=False))
        messages.append({"role": "assistant", "content": reply})

        row = {
            "turn": turn,
            "n_messages": len(messages),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": comp_tokens,
            "ttft_ms": round(ttft_ms, 2) if ttft_ms is not None else "",
            "total_ms": round(total_ms, 2),
        }
        rows.append(row)
        print(
            f"{row['turn']:>4} {row['n_messages']:>6} {row['prompt_tokens']:>10} "
            f"{row['completion_tokens']:>9} {str(row['ttft_ms']):>10} {row['total_ms']:>10}"
        )
    return rows


def save_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="Compare Radix Cache vs Naive Cache TTFT on Mini-SGLang")
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--turns", type=int, default=6)
    ap.add_argument("--pad", type=int, default=80)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--port", type=int, default=1919)
    ap.add_argument("--project-dir", default=os.environ.get("PROJECT_DIR", "/content/zero-to-sglang"))
    ap.add_argument("--out-dir", default=None, help="Output directory (defaults to <project_dir>/experiments/<ts>)")
    args = ap.parse_args()

    project_dir = Path(args.project_dir)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir) if args.out_dir else (project_dir / "experiments" / f"ttft_{ts}")
    out_dir.mkdir(parents=True, exist_ok=True)

    from transformers import AutoTokenizer

    print(f"[ttft] Loading tokenizer for {args.model} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model, token=os.environ.get("HF_TOKEN") or False)

    server_script = project_dir / "colab" / "run_server.py"
    url = f"http://127.0.0.1:{args.port}/v1/chat/completions"
    all_results: dict[str, list[dict]] = {}

    for cache_type in ["radix", "naive"]:
        print(f"\n==================== Mode: --cache-type {cache_type} ====================")
        subprocess.run(
            [
                sys.executable,
                str(server_script),
                "start",
                "--model",
                args.model,
                "--port",
                str(args.port),
                "--cache-type",
                cache_type,
                "--project-dir",
                str(project_dir),
                "--log",
                str(out_dir / f"minisgl_{cache_type}.log"),
                "--warmup",
                "--save-cache",
            ],
            check=True,
        )
        try:
            rows = run_suite(url, args.model, tokenizer, args.turns, args.pad, args.max_tokens, args.temperature)
            all_results[cache_type] = rows
            save_csv(out_dir / f"ttft_{cache_type}.csv", rows)
        finally:
            subprocess.run([sys.executable, str(server_script), "stop"], check=False)

    # Plot comparison
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.figure(figsize=(8, 4.8))
        for cache_type, label, marker in [
            ("radix", "Radix Cache (ON)", "o-"),
            ("naive", "Naive Cache (OFF)", "s--"),
        ]:
            rows = all_results[cache_type]
            xs = [r["prompt_tokens"] for r in rows]
            ys = [r["ttft_ms"] for r in rows]
            plt.plot(xs, ys, marker, label=label, linewidth=2)
        plt.xlabel("Prompt Tokens (Cumulative Context Length)")
        plt.ylabel("TTFT (ms)")
        plt.title(f"Mini-SGLang Multi-Turn TTFT: Radix vs Naive ({args.model})")
        plt.legend()
        plt.grid(True, alpha=0.35)
        plt.tight_layout()
        png_path = out_dir / "ttft_radix_vs_naive.png"
        plt.savefig(png_path, dpi=150)
        print(f"\n[ttft] Saved comparison plot -> {png_path}")
    except Exception as e:
        print(f"[ttft] Plot skipped ({e})")

    print(f"[ttft] All experiment artifacts saved in: {out_dir}")


if __name__ == "__main__":
    main()
