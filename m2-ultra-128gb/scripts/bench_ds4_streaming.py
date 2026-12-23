#!/usr/bin/env python3
"""Reproducible DwarfStar (ds4) Metal / SSD-streaming benchmark runner.

Usage:
    python3 bench_ds4_streaming.py --ds4-dir ./ds4 --gguf ./model.gguf --ssd-streaming --out results.json
"""

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time

ESSAY_PROMPT = (
    "Explain in thorough technical detail how Mixture-of-Experts routing, load balancing, "
    "and KV-cache compression interact in modern large language models. Write ~400 words."
)

QUALITY_PROMPT = (
    "Write a self-contained Python 3 script implementing a thread-safe LRU cache with TTL expiration "
    "(class TTLLRUCache(capacity: int, default_ttl: float)) supporting get, put, and stats() -> dict "
    "with 'hits' and 'misses', followed by assertions testing eviction, TTL expiry, and thread safety. "
    "Output ONLY raw Python code inside a ```python block."
)


def parse_iostat_mb_s(text: str) -> list[float]:
    vals = []
    for ln in text.splitlines():
        parts = ln.split()
        if len(parts) >= 3:
            try:
                vals.append(float(parts[2]))
            except ValueError:
                pass
    return vals[1:] if len(vals) > 1 else vals


def main():
    ap = argparse.ArgumentParser(description="Benchmark a GGUF model with DwarfStar (ds4).")
    ap.add_argument("--ds4-dir", default=os.getenv("DS4_DIR", "."), help="Directory containing ds4 and ds4-bench binaries")
    ap.add_argument("--gguf", required=True, help="Path to target GGUF file")
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--ssd-streaming", action="store_true")
    ap.add_argument("--mtp", action="store_true")
    ap.add_argument("--disk", default="disk0", help="Disk name for iostat monitoring on macOS")
    ap.add_argument("--skip-bench-sweep", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    ds4_bin = os.path.join(args.ds4_dir, "ds4")
    bench_bin = os.path.join(args.ds4_dir, "ds4-bench")
    mode_flags = (["--ssd-streaming"] if args.ssd_streaming else []) + (["--mtp"] if args.mtp else [])

    results = {"gguf": os.path.basename(args.gguf), "ctx": args.ctx, "ssd_streaming": args.ssd_streaming, "mtp": args.mtp}

    with tempfile.TemporaryDirectory() as tmp:
        essay_file = os.path.join(tmp, "essay.txt")
        with open(essay_file, "w", encoding="utf-8") as f:
            f.write(ESSAY_PROMPT)

        io_proc = subprocess.Popen(["iostat", "-d", "-w", "2", args.disk], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        t0 = time.perf_counter()
        p1 = subprocess.run(
            [ds4_bin, "-m", args.gguf, *mode_flags, "--ctx", str(args.ctx), "--think-level", "0", "--temp", "0", "-n", "512", "--prompt-file", essay_file],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=300,
        )
        wall1 = time.perf_counter() - t0
        io_proc.terminate()
        io_out, _ = io_proc.communicate(timeout=5)
        active_mb = [x for x in parse_iostat_mb_s(io_out) if x > 50.0]

        results["essay_512"] = {
            "exit": p1.returncode,
            "wall_s": round(wall1, 2),
            "iostat_avg_mb_s": round(statistics.mean(active_mb), 1) if active_mb else 0.0,
            "iostat_peak_mb_s": round(max(active_mb), 1) if active_mb else 0.0,
        }
        print(f"[essay-512] exit={p1.returncode} wall={wall1:.1f}s iostat_avg={results['essay_512']['iostat_avg_mb_s']} MB/s peak={results['essay_512']['iostat_peak_mb_s']} MB/s")

        if not args.skip_bench_sweep:
            corpus_file = os.path.join(tmp, "corpus.txt")
            with open(corpus_file, "w", encoding="utf-8") as f:
                for i in range(600):
                    f.write(
                        f"Paragraph {i:04d}: Distributed systems use consistent hashing, quorum replication, "
                        f"write-ahead logs, and bounded memory pools to keep tail latency predictable under load.\n"
                    )
            p2 = subprocess.run(
                [
                    bench_bin, "-m", args.gguf, *(["--ssd-streaming"] if args.ssd_streaming else []),
                    "--prompt-file", corpus_file, "--ctx-start", "2048", "--ctx-max", "4096", "--step-mul", "2", "--gen-tokens", "128",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=360,
            )
            results["ds4_bench"] = {"exit": p2.returncode, "output": p2.stdout}
            print(p2.stdout)

        qual_file = os.path.join(tmp, "quality.txt")
        with open(qual_file, "w", encoding="utf-8") as f:
            f.write(QUALITY_PROMPT)
        t3 = time.perf_counter()
        p3 = subprocess.run(
            [ds4_bin, "-m", args.gguf, *mode_flags, "--ctx", str(args.ctx), "--think-level", "0", "--temp", "0", "-n", "1024", "--prompt-file", qual_file],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=300,
        )
        wall3 = time.perf_counter() - t3
        blocks = re.findall(r"```python\s*(.*?)```", p3.stdout, flags=re.S)
        code = blocks[-1].strip() if blocks else p3.stdout.strip()
        py_file = os.path.join(tmp, "check.py")
        with open(py_file, "w", encoding="utf-8") as f:
            f.write(code)
        r_py = subprocess.run([sys.executable, py_file], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=30)
        results["quality_check"] = {
            "wall_s": round(wall3, 2),
            "code_lines": len(code.splitlines()),
            "python_exit": r_py.returncode,
            "output": r_py.stdout[:300],
        }
        print(f"[quality-check] wall={wall3:.1f}s lines={len(code.splitlines())} exit={r_py.returncode}")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"Saved results to {args.out}")


if __name__ == "__main__":
    main()
