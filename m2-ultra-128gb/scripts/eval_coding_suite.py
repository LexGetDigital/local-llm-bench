#!/usr/bin/env python3
"""Reproducible local coding accuracy & throughput evaluation suite (HumanEval + LiveCodeBench).

Uses oMLX's bundled HumanEval (164 tasks) and LiveCodeBench (deterministic sample) datasets and
sandboxed Python test graders against any OpenAI-compatible / oMLX endpoint.

Usage:
    OMLX_API_KEY=... /opt/homebrew/opt/omlx/libexec/bin/python eval_coding_suite.py \
        --model Qwen4-35B-A3B-oQ8e-mtp --concurrency 4 --humaneval-n 164 --lcb-n 40 --out results.json
"""

import argparse
import asyncio
import concurrent.futures
import json
import os
import statistics
import time
import urllib.request
from collections import defaultdict

from omlx.eval.humaneval import HumanEvalBenchmark
from omlx.eval.livecodebench import LiveCodeBenchBenchmark


def make_headers(api_key: str) -> dict:
    h = {"Content-Type": "application/json", "X-oMLX-Cache": "off"}
    if api_key:
        h["Authorization"] = f"Bearer {api_key}"
    return h


def call_chat(
    base_url: str,
    headers: dict,
    model: str,
    messages: list,
    max_tokens: int,
    extra: dict | None = None,
    temperature: float = 0.0,
    top_p: float = 1.0,
) -> dict:
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "stream": False,
    }
    if extra:
        payload.update(extra)
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers=headers,
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as resp:
        data = json.loads(resp.read().decode())
    wall = time.perf_counter() - t0
    ch = data["choices"][0]
    u = data.get("usage") or {}
    msg = ch.get("message") or {}
    return {
        "content": msg.get("content") or "",
        "reasoning": msg.get("reasoning_content") or "",
        "finish_reason": ch.get("finish_reason"),
        "prompt_tokens": u.get("prompt_tokens", 0),
        "completion_tokens": u.get("completion_tokens", 0),
        "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0),
        "gen_tps": u.get("generation_tokens_per_second") or 0.0,
        "ttft": u.get("time_to_first_token") or 0.0,
        "wall": wall,
    }


def eval_benchmark(
    bench,
    items: list[dict],
    base_url: str,
    headers: dict,
    model: str,
    max_tokens: int,
    concurrency: int,
    extra: dict | None,
    temperature: float = 0.0,
    top_p: float = 1.0,
):
    t_start = time.perf_counter()
    per_item = []

    def run_one(idx_item):
        idx, item = idx_item
        msgs = bench.format_prompt(item)
        try:
            res = call_chat(base_url, headers, model, msgs, max_tokens, extra, temperature=temperature, top_p=top_p)
            predicted = bench.extract_answer(res["content"], item)
            passed = bool(bench.check_answer(predicted, item))
            err = ""
        except Exception as exc:
            res = {
                "finish_reason": "error",
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "reasoning_tokens": 0,
                "gen_tps": 0.0,
                "ttft": 0.0,
                "wall": 0.0,
            }
            passed = False
            err = str(exc)[:200]
        return {
            "id": item.get("id", str(idx)),
            "difficulty": item.get("difficulty") or "",
            "passed": passed,
            "finish_reason": res["finish_reason"],
            "completion_tokens": res["completion_tokens"],
            "reasoning_tokens": res["reasoning_tokens"],
            "gen_tps": round(res["gen_tps"], 2),
            "wall": round(res["wall"], 2),
            "error": err,
        }

    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        for r in ex.map(run_one, enumerate(items)):
            per_item.append(r)
            done += 1
            if done % 20 == 0 or done == len(items):
                ok_so_far = sum(1 for x in per_item if x["passed"])
                print(
                    f"  [{bench.name}] {done}/{len(items)} done | pass={ok_so_far}/{done} ({100*ok_so_far/done:.1f}%) "
                    f"elapsed={time.perf_counter()-t_start:.1f}s",
                    flush=True,
                )

    wall = time.perf_counter() - t_start
    total = len(per_item)
    passed = sum(1 for x in per_item if x["passed"])
    truncated = sum(1 for x in per_item if x["finish_reason"] == "length")
    errors = sum(1 for x in per_item if x["finish_reason"] == "error")
    total_out = sum(x["completion_tokens"] for x in per_item)
    total_reas = sum(x["reasoning_tokens"] for x in per_item)

    by_diff = defaultdict(lambda: {"passed": 0, "total": 0})
    for x in per_item:
        if x["difficulty"]:
            by_diff[x["difficulty"]]["total"] += 1
            if x["passed"]:
                by_diff[x["difficulty"]]["passed"] += 1
    diff_summary = {
        k: {
            "passed": v["passed"],
            "total": v["total"],
            "accuracy_pct": round(100.0 * v["passed"] / v["total"], 1) if v["total"] else 0.0,
        }
        for k, v in sorted(by_diff.items())
    }

    return {
        "benchmark": bench.name,
        "total": total,
        "passed": passed,
        "accuracy_pct": round(100.0 * passed / total, 2) if total else 0.0,
        "truncated_count": truncated,
        "error_count": errors,
        "wall_s": round(wall, 1),
        "total_completion_tokens": total_out,
        "total_reasoning_tokens": total_reas,
        "mean_tokens_per_task": round(total_out / total, 1) if total else 0.0,
        "agg_throughput_tps": round(total_out / wall, 2) if wall else 0.0,
        "median_req_tps": round(statistics.median(x["gen_tps"] for x in per_item if x["gen_tps"] > 0), 2) if any(x["gen_tps"] > 0 for x in per_item) else 0.0,
        "by_difficulty": diff_summary,
        "tasks": per_item,
    }


async def load_items(he_n: int, lcb_n: int):
    he = HumanEvalBenchmark()
    lcb = LiveCodeBenchBenchmark()
    he_items = await he.load_dataset(0 if he_n >= 164 else he_n) if he_n > 0 else []
    lcb_items = await lcb.load_dataset(lcb_n) if lcb_n > 0 else []
    return he, he_items, lcb, lcb_items


def main():
    ap = argparse.ArgumentParser(description="Run HumanEval + LiveCodeBench coding eval against an oMLX/OpenAI endpoint.")
    ap.add_argument("--base-url", default=os.getenv("OMLX_BASE_URL", "http://127.0.0.1:8000"))
    ap.add_argument("--api-key", default=os.getenv("OMLX_API_KEY", ""))
    ap.add_argument("--model", required=True)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--humaneval-n", type=int, default=164)
    ap.add_argument("--humaneval-max-tokens", type=int, default=2048)
    ap.add_argument("--humaneval-effort", default="", help="Optional reasoning_effort for HumanEval")
    ap.add_argument("--lcb-n", type=int, default=40)
    ap.add_argument("--lcb-max-tokens", type=int, default=12288)
    ap.add_argument("--lcb-effort", default="", help="Optional reasoning_effort for LiveCodeBench")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    headers = make_headers(args.api_key)
    he, he_items, lcb, lcb_items = asyncio.run(load_items(args.humaneval_n, args.lcb_n))

    out = {
        "model": args.model,
        "concurrency": args.concurrency,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "benchmarks": {},
    }

    # Warmup
    call_chat(args.base_url, headers, args.model, [{"role": "user", "content": "Say ok."}], 16, None, temperature=args.temperature, top_p=args.top_p)

    if he_items:
        extra = {"chat_template_kwargs": {"reasoning_effort": args.humaneval_effort}} if args.humaneval_effort else None
        print(f"=== {args.model}: HumanEval ({len(he_items)} tasks, cc={args.concurrency}, max_tok={args.humaneval_max_tokens}, temp={args.temperature}, top_p={args.top_p}, effort={args.humaneval_effort or 'default'}) ===", flush=True)
        out["benchmarks"]["humaneval"] = eval_benchmark(
            he, he_items, args.base_url, headers, args.model, args.humaneval_max_tokens, args.concurrency, extra,
            temperature=args.temperature, top_p=args.top_p,
        )

    if lcb_items:
        extra = {"chat_template_kwargs": {"reasoning_effort": args.lcb_effort}} if args.lcb_effort else None
        print(f"=== {args.model}: LiveCodeBench ({len(lcb_items)} tasks, cc={args.concurrency}, max_tok={args.lcb_max_tokens}, temp={args.temperature}, top_p={args.top_p}, effort={args.lcb_effort or 'default'}) ===", flush=True)
        out["benchmarks"]["livecodebench"] = eval_benchmark(
            lcb, lcb_items, args.base_url, headers, args.model, args.lcb_max_tokens, args.concurrency, extra,
            temperature=args.temperature, top_p=args.top_p,
        )

    summary = {
        k: {sk: sv for sk, sv in v.items() if sk != "tasks"}
        for k, v in out["benchmarks"].items()
    }
    print(f"\n=== SUMMARY: {args.model} ===")
    print(json.dumps(summary, indent=2), flush=True)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
            f.write("\n")
        print(f"Saved: {args.out}", flush=True)


if __name__ == "__main__":
    main()
