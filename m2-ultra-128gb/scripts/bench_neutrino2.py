#!/usr/bin/env python3
"""Reproducible Fermion Neutrino-2 local benchmark runner (with & without speculative decoding).

Usage:
    python3 bench_neutrino2.py --fermion-bin fermion --port 8001 --out results.json
"""

import argparse
import json
import os
import statistics
import subprocess
import tempfile
import time
import urllib.request

from bench_omlx_chat import CODE_EDIT_PROMPT, CODE_GEN_PROMPT

MATH_PROMPT = (
    "Find the number of ordered pairs of positive integers (a, b) such that "
    "1/a + 1/b = 1/12. Show your final answer clearly as an integer."
)


def start_server(fermion_bin: str, port: int, extra_args: list[str], log_path: str):
    lf = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(
        [fermion_bin, "serve", "neutrino-2", "--port", str(port), *extra_args],
        stdout=lf,
        stderr=subprocess.STDOUT,
    )
    t0 = time.time()
    while time.time() - t0 < 120:
        if proc.poll() is not None:
            lf.close()
            raise RuntimeError(f"fermion serve exited early ({proc.returncode})")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2) as r:
                if r.status == 200:
                    return proc, lf
        except Exception:
            time.sleep(0.5)
    proc.kill()
    lf.close()
    raise TimeoutError("fermion serve startup timed out")


def stop_server(proc, lf):
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
    lf.close()


def call_n2(port: int, prompt: str, max_tokens: int = 400, effort: str = "none") -> dict:
    payload = {
        "model": "neutrino-2",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "reasoning_effort": effort,
        "stream": False,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as r:
        data = json.loads(r.read().decode())
    wall = time.perf_counter() - t0
    st = data.get("fermion_stats", {})
    msg = data["choices"][0]["message"]
    return {
        "prompt_tokens": data["usage"]["prompt_tokens"],
        "completion_tokens": data["usage"]["completion_tokens"],
        "prefill_s": st.get("prefill_s"),
        "decode_tok_s": st.get("decode_tok_s"),
        "spec_active": st.get("spec_active"),
        "spec_tau": st.get("spec_tau"),
        "cache_source": st.get("cache_source"),
        "wall": wall,
        "reasoning_len": len(msg.get("reasoning_content") or ""),
    }


def run_suite(fermion_bin: str, port: int, extra_args: list[str], include_math: bool) -> dict:
    with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False) as tf:
        log_path = tf.name
    proc, lf = start_server(fermion_bin, port, extra_args, log_path)
    try:
        call_n2(port, "Count from 1 to 10.", max_tokens=32, effort="none")
        codegen = [call_n2(port, CODE_GEN_PROMPT, 400, "none") for _ in range(3)]
        edit = [call_n2(port, CODE_EDIT_PROMPT, 450, "none") for _ in range(3)]
        res = {
            "codegen_median_tps": statistics.median(x["decode_tok_s"] for x in codegen),
            "edit_median_tps": statistics.median(x["decode_tok_s"] for x in edit),
            "codegen": codegen,
            "edit": edit,
        }
        if include_math:
            res["math"] = call_n2(port, MATH_PROMPT, 2048, "medium")
        return res
    finally:
        stop_server(proc, lf)
        if os.path.exists(log_path):
            os.unlink(log_path)


def main():
    ap = argparse.ArgumentParser(description="Benchmark Fermion Neutrino-2 locally.")
    ap.add_argument("--fermion-bin", default=os.getenv("FERMION_BIN", "fermion"))
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    out = {
        "with_spec": run_suite(args.fermion_bin, args.port, [], include_math=True),
        "no_spec": run_suite(args.fermion_bin, args.port, ["--no-spec"], include_math=False),
    }
    print(json.dumps({
        "with_spec_codegen_median": out["with_spec"]["codegen_median_tps"],
        "with_spec_edit_median": out["with_spec"]["edit_median_tps"],
        "no_spec_codegen_median": out["no_spec"]["codegen_median_tps"],
        "no_spec_edit_median": out["no_spec"]["edit_median_tps"],
    }, indent=2))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print(f"Saved results to {args.out}")


if __name__ == "__main__":
    main()
