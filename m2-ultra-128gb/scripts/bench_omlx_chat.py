#!/usr/bin/env python3
"""Reproducible OpenAI-compatible / oMLX chat decode & concurrency benchmark.

Usage:
    OMLX_API_KEY=... python3 bench_omlx_chat.py --model Qwen4-35B-A3B-oQ8e-mtp --out results.json
"""

import argparse
import concurrent.futures
import hashlib
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request

CODE_GEN_PROMPT = (
    "Write a complete, well-commented Python implementation of a thread-safe LRU cache "
    "with TTL expiration, size-based eviction, hit/miss statistics, and a small set of unit tests. "
    "Output only the Python code."
)

RENAME_SOURCE = '''
class OrderProcessor:
    """Handles validation, pricing, and fulfillment for incoming customer orders."""

    def __init__(self, inventory_service, payment_gateway, tax_calculator, logger):
        self.inventory_service = inventory_service
        self.payment_gateway = payment_gateway
        self.tax_calculator = tax_calculator
        self.logger = logger
        self.processed_count = 0
        self.failed_count = 0

    def validate_order(self, order):
        if not order or not order.get("items"):
            raise ValueError("OrderProcessor received an empty order")
        for item in order["items"]:
            if item["quantity"] <= 0:
                raise ValueError(f"OrderProcessor invalid quantity for {item['sku']}")
            if not self.inventory_service.is_available(item["sku"], item["quantity"]):
                raise RuntimeError(f"OrderProcessor out of stock: {item['sku']}")
        return True

    def calculate_total(self, order):
        subtotal = sum(item["price"] * item["quantity"] for item in order["items"])
        tax = self.tax_calculator.compute(subtotal, order.get("region", "US"))
        discount = order.get("discount", 0.0)
        return round(max(0.0, subtotal + tax - discount), 2)

    def process(self, order):
        self.logger.info(f"OrderProcessor starting order {order.get('id')}")
        try:
            self.validate_order(order)
            total = self.calculate_total(order)
            receipt = self.payment_gateway.charge(order["customer_id"], total)
            for item in order["items"]:
                self.inventory_service.reserve(item["sku"], item["quantity"])
            self.processed_count += 1
            return {"status": "ok", "total": total, "receipt": receipt}
        except Exception as exc:
            self.failed_count += 1
            self.logger.error(f"OrderProcessor failed order {order.get('id')}: {exc}")
            raise
'''

CODE_EDIT_PROMPT = (
    "Rename the class `OrderProcessor` to `CheckoutCoordinator` everywhere in the following code "
    "(including docstrings, log messages, and error strings), keeping everything else identical. "
    "Output only the updated Python code.\n\n```python\n" + RENAME_SOURCE + "\n```"
)

CONCURRENT_PROMPTS = [
    "Write a Python implementation of Dijkstra's shortest path algorithm using heapq with docstrings and an example.",
    "Write a Python implementation of a trie (prefix tree) supporting insert, search, starts_with, and delete with docstrings.",
    "Write a Python implementation of an async rate limiter using the token bucket algorithm with docstrings and an example.",
    "Write a Python implementation of a B-tree node and search/insert methods with docstrings and comments.",
]

QUALITY_PROMPT = (
    "Write a self-contained Python 3 script implementing a thread-safe LRU cache with TTL expiration "
    "(class TTLLRUCache(capacity: int, default_ttl: float)) supporting get, put, and stats() -> dict "
    "with 'hits' and 'misses', followed by assertions testing eviction, TTL expiry, and thread safety. "
    "Output ONLY raw Python code inside a ```python block."
)


def make_headers(api_key: str, bypass_cache: bool) -> dict:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if bypass_cache:
        headers["X-oMLX-Cache"] = "off"
    return headers


def chat(base_url: str, headers: dict, model: str, prompt: str, max_tokens: int, extra: dict | None = None) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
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
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read().decode())
    wall = time.perf_counter() - t0
    u = data["usage"]
    text = data["choices"][0]["message"].get("content") or ""
    return {
        "prompt_tokens": u["prompt_tokens"],
        "completion_tokens": u["completion_tokens"],
        "ttft": u.get("time_to_first_token"),
        "gen_duration": u.get("generation_duration"),
        "gen_tps": u.get("generation_tokens_per_second"),
        "prompt_tps": u.get("prompt_tokens_per_second"),
        "wall": wall,
        "digest": hashlib.sha256(text.encode()).hexdigest()[:12],
        "content": text,
    }


def extract_python(text: str) -> str:
    if "```python" in text:
        return text.split("```python", 1)[1].split("```", 1)[0].strip()
    if "```" in text:
        return text.split("```", 1)[1].split("```", 1)[0].strip()
    return text.strip()


def main():
    ap = argparse.ArgumentParser(description="Benchmark an OpenAI-compatible / oMLX chat model.")
    ap.add_argument("--base-url", default=os.getenv("OMLX_BASE_URL", "http://127.0.0.1:8000"))
    ap.add_argument("--api-key", default=os.getenv("OMLX_API_KEY", ""))
    ap.add_argument("--model", required=True)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--batches", type=int, default=2)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--disable-thinking", action="store_true")
    ap.add_argument("--quality-check", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    headers = make_headers(args.api_key, bypass_cache=True)
    extra = {"chat_template_kwargs": {"enable_thinking": False}} if args.disable_thinking else None

    # Warmup
    chat(args.base_url, headers, args.model, "Count from 1 to 10.", 32, extra)

    single_runs = []
    for i in range(args.rounds):
        r = chat(args.base_url, headers, args.model, CODE_GEN_PROMPT, 400, extra)
        single_runs.append({k: v for k, v in r.items() if k != "content"})
        print(f"[single-codegen #{i+1}] tok={r['completion_tokens']} gen_tps={r['gen_tps']:.2f} ttft={r['ttft']:.3f}s")

    edit_runs = []
    for i in range(args.rounds):
        r = chat(args.base_url, headers, args.model, CODE_EDIT_PROMPT, 450, extra)
        edit_runs.append({k: v for k, v in r.items() if k != "content"})
        print(f"[single-code-edit #{i+1}] tok={r['completion_tokens']} gen_tps={r['gen_tps']:.2f} ttft={r['ttft']:.3f}s")

    batch_results = []
    for b in range(args.batches):
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            futs = [
                ex.submit(chat, args.base_url, headers, args.model, CONCURRENT_PROMPTS[i % len(CONCURRENT_PROMPTS)], 300, extra)
                for i in range(args.concurrency)
            ]
            res = [f.result() for f in futs]
        wall = time.perf_counter() - t0
        total_out = sum(r["completion_tokens"] for r in res)
        max_gen = max((r["gen_duration"] or 0.0) for r in res)
        entry = {
            "total_out": total_out,
            "wall": wall,
            "agg_tps_wall": total_out / wall if wall else 0.0,
            "agg_tps_gen": total_out / max_gen if max_gen else 0.0,
            "mean_per_req_tps": statistics.mean(r["gen_tps"] for r in res),
        }
        batch_results.append(entry)
        print(
            f"[{args.concurrency}x-concurrent #{b+1}] tok={total_out} wall={wall:.2f}s "
            f"agg_gen={entry['agg_tps_gen']:.2f} agg_wall={entry['agg_tps_wall']:.2f}"
        )

    summary = {
        "model": args.model,
        "single_codegen_median_tps": statistics.median(r["gen_tps"] for r in single_runs),
        "single_code_edit_median_tps": statistics.median(r["gen_tps"] for r in edit_runs),
        "concurrent_mean_agg_gen": statistics.mean(b["agg_tps_gen"] for b in batch_results),
        "concurrent_mean_agg_wall": statistics.mean(b["agg_tps_wall"] for b in batch_results),
        "single_runs": single_runs,
        "edit_runs": edit_runs,
        "batch_results": batch_results,
    }

    if args.quality_check:
        q = chat(args.base_url, headers, args.model, QUALITY_PROMPT, 2048, extra)
        code = extract_python(q["content"])
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
            tf.write(code)
            tf_path = tf.name
        proc = subprocess.run([sys.executable, tf_path], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=30)
        os.unlink(tf_path)
        summary["quality_check"] = {
            "completion_tokens": q["completion_tokens"],
            "gen_tps": q["gen_tps"],
            "python_exit": proc.returncode,
            "output": proc.stdout[:300],
        }
        print(f"[quality-check] tok={q['completion_tokens']} gen_tps={q['gen_tps']:.2f} exit={proc.returncode}")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"Saved results to {args.out}")


if __name__ == "__main__":
    main()
