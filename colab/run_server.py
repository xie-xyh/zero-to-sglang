#!/usr/bin/env python3
"""Reliable Mini-SGLang server lifecycle manager for Google Colab.

Solves all observed Colab T4 pain points automatically:
  1. Detects GPU compute capability and selects --dtype float16 on T4 (sm_75).
  2. Launches minisgl in an isolated process group (start_new_session=True) and kills
     the entire group + residual GPU PIDs on stop (preventing EADDRINUSE on port+1
     and leaked VRAM from spawned TP0-scheduler workers).
  3. Monitors server logs for Tracebacks while booting so failures surface immediately.
  4. Optional --warmup triggers both prefill (temp=0) and sampling (temp=0.7) JIT modules
     and saves the compiled ~25 MB JIT cache back to Google Drive.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import requests

PID_FILE = Path("/tmp/minisgl_server.json")
DEFAULT_LOG = Path("/tmp/minisgl_server.log")


def detect_gpu_dtype() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            text=True,
            timeout=10,
        ).strip()
        cap = tuple(int(x) for x in out.splitlines()[0].strip().split("."))
        return "float16" if cap < (8, 0) else "auto"
    except Exception:
        return "float16"


def _kill_matching_minisgl_processes() -> None:
    """Safely terminate residual `python -m minisgl` processes without ever killing self or parent."""
    protected = {os.getpid(), os.getppid()}
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid in protected:
            continue
        try:
            raw = (entry / "cmdline").read_bytes()
            parts = [p.decode("utf-8", errors="ignore") for p in raw.split(b"\x00") if p]
            if not parts:
                continue
            # Match `-m minisgl` or minisgl spawned worker processes, never run_server.py / run_ttft_compare.py
            is_minisgl_cli = False
            for i in range(len(parts) - 1):
                if parts[i] == "-m" and parts[i + 1] == "minisgl":
                    is_minisgl_cli = True
                    break
            if is_minisgl_cli:
                os.kill(pid, signal.SIGKILL)
        except (OSError, PermissionError):
            pass


def kill_gpu_and_saved_server(clean_all_gpu: bool = False) -> None:
    my_pgid = os.getpgrp()
    if PID_FILE.exists():
        try:
            meta = json.loads(PID_FILE.read_text())
            pgid = meta.get("pgid")
            if pgid and pgid != my_pgid:
                try:
                    os.killpg(pgid, signal.SIGTERM)
                    time.sleep(2)
                    os.killpg(pgid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        except Exception:
            pass
        PID_FILE.unlink(missing_ok=True)

    if clean_all_gpu:
        protected = {os.getpid(), os.getppid()}
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                text=True,
                timeout=10,
            ).strip()
            for line in out.splitlines():
                pid = line.strip()
                if pid.isdigit() and int(pid) not in protected:
                    try:
                        os.kill(int(pid), signal.SIGKILL)
                    except ProcessLookupError:
                        pass
        except Exception:
            pass
        _kill_matching_minisgl_processes()
        time.sleep(1.5)


def wait_until_ready(
    proc: subprocess.Popen,
    url: str,
    log_path: Path,
    timeout_s: int,
) -> bool:
    t0 = time.perf_counter()
    last_hint = ""
    while time.perf_counter() - t0 < timeout_s:
        if proc.poll() is not None:
            print(f"[server] Exited early with code {proc.returncode}!", file=sys.stderr)
            return False
        try:
            txt = log_path.read_text(errors="replace")
            if "Traceback (most recent call last):" in txt:
                print("[server] Detected Traceback in server log!", file=sys.stderr)
                return False
            non_empty = [l.strip() for l in txt.splitlines() if l.strip()]
            hint = non_empty[-1][:120] if non_empty else ""
        except Exception:
            hint = ""

        try:
            r = requests.get(f"{url}/v1/models", timeout=2)
            if r.status_code == 200:
                print(f"[server] READY in {time.perf_counter() - t0:.1f}s -> {url}")
                return True
        except Exception:
            pass

        if hint != last_hint or int(time.perf_counter() - t0) % 15 < 5:
            print(f"  [{time.perf_counter() - t0:5.0f}s] {hint}", flush=True)
            last_hint = hint
        time.sleep(5)

    print(f"[server] Timed out after {timeout_s}s waiting for {url}", file=sys.stderr)
    return False


def warmup_server(url: str, model: str) -> None:
    """Compile lazy FlashInfer prefill (temp=0) and sampling (temp=0.7) JIT modules."""
    for label, temp in [("prefill (temp=0.0)", 0.0), ("sampling (temp=0.7)", 0.7)]:
        print(f"[server] Warmup {label} (first run on T4 may compile JIT for 2-3 min)...", flush=True)
        t0 = time.perf_counter()
        r = requests.post(
            f"{url}/v1/chat/completions",
            json={
                "model": model,
                "messages": [{"role": "user", "content": "Hi"}],
                "max_tokens": 8,
                "temperature": temp,
            },
            timeout=420,
        )
        r.raise_for_status()
        print(f"[server] Warmup {label} done in {time.perf_counter() - t0:.2f}s", flush=True)


def cmd_start(args: argparse.Namespace) -> int:
    kill_gpu_and_saved_server(clean_all_gpu=args.clean_gpu)

    project_dir = Path(args.project_dir)
    minisgl_dir = project_dir / "mini-sglang"
    py = args.python or ("/content/.venv/bin/python" if Path("/content/.venv/bin/python").exists() else sys.executable)

    dtype = detect_gpu_dtype() if args.dtype == "auto" else args.dtype
    cmd = [
        py,
        "-m",
        "minisgl",
        "--model",
        args.model,
        "--dtype",
        dtype,
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--cache-type",
        args.cache_type,
        "--cuda-graph-max-bs",
        str(args.cuda_graph_max_bs),
        "--memory-ratio",
        str(args.memory_ratio),
    ]
    if args.extra:
        cmd.extend(args.extra)

    env = os.environ.copy()
    env.setdefault("HF_HOME", "/content/.cache/huggingface")
    env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    env["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_f = open(log_path, "w")

    print(f"[server] Launching: {' '.join(cmd)}")
    print(f"[server] Log file : {log_path}")
    proc = subprocess.Popen(
        cmd,
        cwd=str(minisgl_dir),
        env=env,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    pgid = os.getpgid(proc.pid)
    url = f"http://127.0.0.1:{args.port}"
    PID_FILE.write_text(
        json.dumps(
            {
                "pid": proc.pid,
                "pgid": pgid,
                "port": args.port,
                "url": url,
                "model": args.model,
                "dtype": dtype,
                "cache_type": args.cache_type,
                "log": str(log_path),
            },
            indent=2,
        )
    )

    if not wait_until_ready(proc, url, log_path, args.timeout):
        print("\n=== Last 40 lines of server log ===", file=sys.stderr)
        if log_path.exists():
            print("".join(log_path.read_text(errors="replace").splitlines(True)[-40:]), file=sys.stderr)
        kill_gpu_and_saved_server(clean_all_gpu=True)
        return 1

    if args.warmup:
        warmup_server(url, args.model)
        if args.save_cache:
            sync_script = project_dir / "colab" / "cache_sync.sh"
            if sync_script.exists():
                subprocess.run(
                    ["bash", str(sync_script), "save"],
                    env={**env, "DRIVE_PROJECT_DIR": str(project_dir)},
                    check=False,
                )

    return 0


def cmd_stop(args: argparse.Namespace) -> int:
    kill_gpu_and_saved_server(clean_all_gpu=args.clean_gpu)
    print("[server] Stopped.")
    return 0


def cmd_status(_: argparse.Namespace) -> int:
    if not PID_FILE.exists():
        print("[server] Not running (no PID file).")
        return 1
    meta = json.loads(PID_FILE.read_text())
    print(json.dumps(meta, indent=2))
    try:
        r = requests.get(f"{meta['url']}/v1/models", timeout=3)
        print(f"[server] Health: HTTP {r.status_code} {r.text}")
        return 0 if r.status_code == 200 else 1
    except Exception as e:
        print(f"[server] Unreachable: {e}")
        return 1


def main() -> None:
    ap = argparse.ArgumentParser(description="Mini-SGLang server manager for Colab")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("start", help="Start minisgl server in background")
    sp.add_argument("--model", default="Qwen/Qwen3-0.6B")
    sp.add_argument("--dtype", default="auto", choices=["auto", "float16", "bfloat16", "float32"])
    sp.add_argument("--host", default="127.0.0.1")
    sp.add_argument("--port", type=int, default=1919)
    sp.add_argument("--cache-type", default="radix", choices=["radix", "naive"])
    sp.add_argument("--cuda-graph-max-bs", type=int, default=4)
    sp.add_argument("--memory-ratio", type=float, default=0.85)
    sp.add_argument("--project-dir", default=os.environ.get("PROJECT_DIR", "/content/zero-to-sglang"))
    sp.add_argument("--python", default=None)
    sp.add_argument("--log", default=str(DEFAULT_LOG))
    sp.add_argument("--timeout", type=int, default=480)
    sp.add_argument("--clean-gpu", action="store_true", default=True, help="Kill residual GPU processes before launch")
    sp.add_argument("--no-clean-gpu", action="store_false", dest="clean_gpu")
    sp.add_argument("--warmup", action="store_true", help="Run warmup requests to pre-compile prefill/sampling JIT")
    sp.add_argument("--save-cache", action="store_true", help="Save JIT cache to Google Drive after warmup")
    sp.add_argument("--extra", nargs=argparse.REMAINDER, help="Extra flags passed to minisgl")

    st = sub.add_parser("stop", help="Stop minisgl server and free GPU memory")
    st.add_argument("--clean-gpu", action="store_true", default=True)
    st.add_argument("--no-clean-gpu", action="store_false", dest="clean_gpu")

    sub.add_parser("status", help="Check running server status")

    args = ap.parse_args()
    if args.cmd == "start":
        sys.exit(cmd_start(args))
    elif args.cmd == "stop":
        sys.exit(cmd_stop(args))
    else:
        sys.exit(cmd_status(args))


if __name__ == "__main__":
    main()
