#!/usr/bin/env python3
"""
多轮对话 TTFT 实验：随着 messages 数组变长，观察 prefill 阶段对 TTFT 的影响。

原理：
  每轮对话把 (user, assistant) 追加进 messages，prompt 越来越长，
  prefill 计算量随之增大。用流式请求测量：
    TTFT = 从发出请求到收到第一个内容 token 的时间 ≈ prefill 耗时（+调度开销）

注意：SGLang 默认开启 RadixAttention 前缀缓存，多轮对话共享前缀，
  会抵消一部分 prefill 增长。想看到纯 prefill 随长度的增长，
  启动服务时加 --disable-radix-cache（或 --disable-prefix-cache）。
"""

import argparse
import csv
import json
import time

import requests

DEFAULT_URL = "http://localhost:30000/v1/chat/completions"
DEFAULT_MODEL = "Qwen/Qwen3-0.6B"

# 每轮的用户问题；--pad 会在问题后面追加一段填充文本，加速上下文增长
QUESTIONS = [
    "继续我们的话题，用一句话总结一下到目前为止我们聊了什么。",
    "好的，接着上面说的，再补充一个相关的例子。",
    "明白了，那么换个角度，再简要说明一下。",
    "很好，请用更通俗的话复述一遍你的上一个回答。",
]

FILLER_SENTENCE = "大语言模型通过预训练学习海量文本中的统计规律，并在推理阶段逐 token 生成输出。"


def chat_stream(url, model, messages, max_tokens):
    """流式请求，返回 (ttft_ms, total_ms, reply_text, usage_dict)"""
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.7,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    t_start = time.perf_counter()
    ttft = None
    chunks = []
    usage = {}

    with requests.post(url, json=payload, stream=True, timeout=300) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data:"):
                continue
            data = line[len("data:"):].strip()
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if obj.get("error"):
                raise RuntimeError(f"服务端返回错误: {obj['error'].get('message')}")
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            content = delta.get("content")
            if content:
                if ttft is None:
                    ttft = (time.perf_counter() - t_start) * 1000
                chunks.append(content)

    total = (time.perf_counter() - t_start) * 1000
    return ttft, total, "".join(chunks), usage


def main():
    ap = argparse.ArgumentParser(description="多轮对话 messages 增长对 TTFT 的影响实验")
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--turns", type=int, default=10, help="对话轮数")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--pad", type=int, default=200,
                    help="每轮用户消息追加的填充句子条数，加速上下文增长；0 表示自然增长")
    ap.add_argument("--system", default="你是一个乐于助人的助手，回答请简洁。",
                    help="system prompt；传空字符串表示不使用")
    ap.add_argument("--out", default="ttft_results.csv", help="CSV 输出路径")
    ap.add_argument("--plot", action="store_true", help="实验结束后画图（需要 matplotlib）")
    args = ap.parse_args()

    messages = []
    if args.system:
        messages.append({"role": "system", "content": args.system})

    results = []
    print(f"{'轮次':>4} {'消息数':>6} {'prompt_tokens':>13} {'completion':>10} "
          f"{'TTFT(ms)':>10} {'总耗时(ms)':>10}")
    print("-" * 62)

    for turn in range(1, args.turns + 1):
        question = QUESTIONS[(turn - 1) % len(QUESTIONS)]
        if args.pad > 0:
            question += " " + FILLER_SENTENCE * args.pad
        messages.append({"role": "user", "content": question})

        ttft, total, reply, usage = chat_stream(
            args.url, args.model, messages, args.max_tokens)

        messages.append({"role": "assistant", "content": reply})

        row = {
            "turn": turn,
            "n_messages": len(messages),
            "prompt_tokens": usage.get("prompt_tokens", ""),
            "completion_tokens": usage.get("completion_tokens", ""),
            "ttft_ms": round(ttft, 1) if ttft is not None else "",
            "total_ms": round(total, 1),
        }
        results.append(row)
        print(f"{row['turn']:>4} {row['n_messages']:>6} "
              f"{str(row['prompt_tokens']):>13} {str(row['completion_tokens']):>10} "
              f"{str(row['ttft_ms']):>10} {str(row['total_ms']):>10}")

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(f"\n结果已保存到 {args.out}")

    if args.plot:
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print("未安装 matplotlib，跳过画图。可执行: pip install matplotlib")
            return
        xs = [r["prompt_tokens"] for r in results]
        ys = [r["ttft_ms"] for r in results]
        plt.figure()
        plt.plot(xs, ys, "o-")
        plt.xlabel("prompt tokens (context length)")
        plt.ylabel("TTFT (ms)")
        plt.title("TTFT vs prompt length (prefill cost)")
        plt.grid(True)
        out_png = args.out.rsplit(".", 1)[0] + ".png"
        plt.savefig(out_png, dpi=150)
        print(f"图已保存到 {out_png}")


if __name__ == "__main__":
    main()
