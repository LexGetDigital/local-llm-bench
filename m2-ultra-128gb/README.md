# Apple M2 Ultra 128 GB Benchmarks

Benchmark results, model evaluations, and engine experiments on an **Apple M2 Ultra Mac Studio (60-core GPU, 128 GB Unified Memory, ~800 GB/s memory bandwidth, 8 TB NVMe SSD)**.

## Hardware & Runtime Profile

| Parameter | Configuration |
|---|---|
| **Chip** | Apple M2 Ultra (24-core CPU, 60-core GPU) |
| **Memory** | 128 GB Unified Memory (~800 GB/s bandwidth) |
| **GPU Wired Limit** | 112 GiB (`iogpu.wired_limit_mb=114688`) |
| **Storage** | 8 TB Apple NVMe SSD (measured up to `4.54 GB/s` sustained streaming reads) |
| **OS** | macOS 27.2 |
| **Primary Engine** | `oMLX 0.8.9` (`--with-custom-kernel`, RAM-only KV cache: `hot_cache_only: true`, `16GB`) |
| **Secondary Engines** | DwarfStar `ds4` (`3ac9b79`, Metal + `--ssd-streaming`), `fermion-research 0.3.7` (Metal 4) |

## Coding Accuracy Leaderboard (2026-12-24, `oMLX 0.8.9`, 4× Concurrency)

Evaluated all five local coding finalists across **194 sandboxed Python coding tasks** (`HumanEval` full 164 tasks + `LiveCodeBench` deterministic 30-task subset: 11 Easy, 12 Medium, 7 Hard; greedy `temperature=0`, `X-oMLX-Cache: off`) using [`scripts/eval_coding_suite.py`](scripts/eval_coding_suite.py):

| Model | Loaded RAM | HumanEval (164) | LiveCodeBench (30) | LCB (E / M / H) | LCB Avg Tok/Task | 4× Eval Agg `tok/s` (HE / LCB) | Truncated (HE / LCB) |
|---|---:|---:|---:|---|---:|---:|---:|
| **`Muse-Glimmer-1.5-30B-oQ8e`** (8-bit + DFlash2) | `35.7 GB` | **`96.95%`** (`159/164`) | `93.33%` (`28/30`) | 11/11 · 12/12 · 5/7 | **`1,089`** | `59.6` / `69.0` | `0` / `0` |
| **`Muse-Glimmer-1.5-30B-oQ6e`** (6-bit + DFlash2) | `29.6 GB` | `96.34%` (`158/164`) | **`96.67%`** (`29/30`) | 11/11 · 12/12 · **6/7** | `1,243` | `63.5` / `71.2` | `0` / `0` |
| **`Muse-Glimmer-1.5-30B` (4-bit QAD-INT4 + DFlash2)** | **`17.4 GB`** | `95.73%` (`157/164`) | **`96.67%`** (`29/30`) | 11/11 · 12/12 · **6/7** | `1,143` | `75.0` / `82.6` | `1` / `0` |
| **`Qwen4-35B-A3B-oQ8e-mtp`** (8-bit MoE + MTP) | `62.1 GB` | `95.73%` (`157/164`) | `90.00%` (`27/30`) | 11/11 · 11/12 · 5/7 | `2,036` | **`209.4` / `164.6`** | `2` / `2` |
| **`NemoChonk-Nano-95B-A7B` (`oQ4e-mtp`)** | `58.9 GB` | `90.24%` (`148/164`) | `83.33%` (`25/30`) | 10/11 · 11/12 · 4/7 | `3,990` | `139.1` / `130.5` | `11` / `4` |

- **No MLX quant degradation on Muse Glimmer 1.5:** All three builds (`4-bit QAD-INT4`, `6-bit oQ6e`, `8-bit oQ8e`) scored `95.7–97.0%` on HumanEval and `93.3–96.7%` on LiveCodeBench with ~`1.1–1.2K` tokens/task (3.5× more token-efficient than NemoChonk Nano).
- **Eviction-free dual residency verified (`Qwen4-35B` + `Muse-Glimmer-1.5-30B-oQ6e`):** Unlike 8-bit Glimmer (`96.5 GiB` est → evicts idle model under `balanced` guard), 6-bit Glimmer (`29.7 GiB` est / `29.6 GB` actual) + Qwen4 (`60.7 GiB` est / `62.0 GB` actual) stays under the `balanced` soft target with **0 evictions across alternating turns**, **0 MB swap**, and `24%` system free RAM.

## Headline Throughput Findings (2026-12-23 – 2026-12-24)

| Model | Engine & Speculation | Resident RAM | Single Codegen | Single Code Edit | 4× Concurrent Agg | Coding Sanity (`python3`) | Notes |
|---|---|---:|---:|---:|---:|---|---|
| **`Qwen4-35B-A3B-oQ8e-mtp`** | `oMLX 0.8.9` · Native MTP | `58.0 GiB` | **`147.3` tok/s** | **`219.4` tok/s** | **`221.0` tok/s** | `95.7%` HE / `90.0%` LCB | Daily driver; `+20.6%` 4× batch gain vs `0.8.7`; Native MTP beats DFlash2 on 8-bit `oQ8e` |
| `Qwen4-35B-A3B-oQ8e-mtp` | `oMLX 0.8.9` · DFlash2 4-bit | `57.8 GiB` | `135.8` tok/s | **`241.6` tok/s** | `195.3` tok/s | Lossless parity | Beats Native MTP on copy-heavy edits (`+10.1%`, peak `253.9`), trails on codegen & 4× |
| **`Muse-Glimmer-1.5-30B-oQ8e`** | `oMLX 0.8.9` · 4-bit DFlash2 | `33.2 GiB` | `47.7` tok/s (`84.4` long code) | `56.5` (JSON) | `69.0` (LCB 4×) | **`97.0%` HE** / `93.3%` LCB | #6 overall on OpenEvals (`75.0` Index); highest HumanEval score on node |
| **`Muse-Glimmer-1.5-30B-oQ6e`** | `oMLX 0.8.9` · 4-bit DFlash2 | `27.5 GiB` | `44.0` tok/s | `57.4` (JSON) | `71.2` (LCB 4×) | `96.3%` HE / **`96.7%` LCB** | **Co-resides eviction-free w/ Qwen4** (`91.5 GB` combined, `0 MB` swap) |
| **`Muse-Glimmer-1.5-30B` (4-bit)** | `oMLX 0.8.9` · 4-bit DFlash2 | `17.4 GiB` | `74.6` tok/s (`62.5` `bench.py`) | `72.3` (JSON) | `82.6` (LCB 4×) | `95.7%` HE / **`96.7%` LCB** | `+18.5%` to `+35.7%` faster on `0.8.9` (`#6913`) vs `0.8.7`; fastest Glimmer quant |
| **`NemoChonk-Nano-95B-A7B` (`oQ4e-mtp`)** | `oMLX 0.8.9` · Lightning MTP | `54.8 GiB` | **`75.2` tok/s** | **`106.4` tok/s** | **`151.1` tok/s** | **Pass (`exit 0`)** | Beats `ds4` MXFP4 GGUF by `+25–69%`; 2× shared Lightning MTP hits `118.3` tok/s |
| `NemoChonk-Nano-95B-A7B` (`MXFP4`) | `ds4 3ac9b79` · `--mtp` (`d1`) | `52.6 GiB` | `60.4` tok/s | `63.0` tok/s | — | — | `725` tok/s 2K prefill; superseded by `oMLX 0.8.9` |
| **`DeepSeek-V4.1-Flash-1214` (Q2)** | `ds4 3ac9b79` · `--ssd-streaming` | `97.9 GiB` (341 GiB GGUF) | **`17.4–18.6` tok/s** steady | `14.6` (512-tok essay) | — | **Pass (`exit 0`)** | #2/#3 local model on OpenEvals (`82.7` Index); `110–183` tok/s prefill; peak `4.54 GB/s` NVMe |
| **`Neutrino-2` (26.4B looped)** | `fermion-research 0.3.7` · draft head | **`5.5 GiB`** | `70.5` tok/s (`38.2` raw) | `80.4` tok/s | — | Math pass (`59.7`) | Metal 4 runtime not yet M2-optimized (lags M5 Air); watching HF for MLX port |

## Key Operational Takeaways

1. **RAM-only KV cache (`hot_cache_only: true`) for SSD longevity:** Default oMLX SSD KV caching can accumulate tens of GBs quickly and generate heavy SSD write amplification during coding-agent loops. On 128 GB unified memory, switching to RAM-only KV cache avoids SSD wear while delivering `99.2%` warm prefix-cache hits (`TTFT 2.12s → 0.17s` on ~3.1K-token shared prefixes). **Important:** in `oMLX 0.8.9`, you must set all three keys together — `"hot_cache_only": true`, `"gdn_ssd_split_enabled": false`, and a nonzero `"hot_cache_max_size"` (e.g. `"16GB"`) — otherwise validation fails or KV blocks are silently dropped.
2. **Co-residency ceiling under `balanced` guard:** `Qwen4-35B-A3B-oQ8e-mtp` (`60.7 GiB` est) + `Muse-Glimmer-1.5-30B-oQ8e` (`35.8 GiB` est) = `96.5 GiB`, which sits just above the ~`92–95 GiB` balanced admission soft target and triggers eviction/reload thrashing on alternating turns. By contrast, both **6-bit** `Muse-Glimmer-1.5-30B-oQ6e` (`~90.4 GiB` est / `91.5 GB` actual combined, `0` evictions, `0 MB` swap) and **4-bit** `Muse-Glimmer-1.5-30B` (`~78 GiB` combined) co-reside smoothly alongside Qwen4 without eviction thrashing.
3. **Speculative decoding depends on target quantization:** On 8-bit `Qwen4-35B-A3B-oQ8e-mtp`, depth-3 Native MTP outperforms 8-token DFlash2 on general codegen (`+8.5%`) and 4× batches (`+13.2%`) because verifying 8 tokens against 62 GB weights is bandwidth-heavy. On 30B dense `Muse-Glimmer-1.5-30B` (which lacks native MTP), DFlash2 on `oMLX 0.8.9` is transformative — pushing 4-bit up to `62.5–78.8` tok/s and 8-bit up to `84.4` tok/s on long Python generation.

## Documents in This Profile

- [`MODEL_EVAL.md`](MODEL_EVAL.md) — Model evaluation matrix, memory-fit budgets, and OpenEvals Local LLM Leaderboard cross-check.
- [`EXPERIMENTS.md`](EXPERIMENTS.md) — Detailed experiment plans, runbooks, and measured results (`EXP-001` through `EXP-004`).
- [`CHANGELOG.md`](CHANGELOG.md) — Chronological lab milestone log.
- [`scripts/`](scripts/) — Parameterized, reproducible benchmark scripts.
- [`results/`](results/) — Raw measured `.json` and `.jsonl` outputs.
