# Apple M2 Ultra 128 GB Benchmarks

Benchmark results, model evaluations, and engine experiments on an **Apple M2 Ultra Mac Studio (60-core GPU, 128 GB Unified Memory, ~800 GB/s memory bandwidth, 8 TB NVMe SSD)**.

![Apple M2 Ultra 128 GB — Local LLM Coding Frontier & 128 GB Memory-Wall Benchmarks](charts/m2-ultra-frontier-overview.png)

*High-DPI standalone panels (generated directly from `results/*.json` via [`scripts/plot_frontier.py`](scripts/plot_frontier.py)): [Coding Frontier](charts/m2-ultra-coding-frontier.png) · [128 GB Memory Wall](charts/m2-ultra-memory-wall.png)*

## Hardware & Runtime Profile

| Parameter | Configuration |
|---|---|
| **Chip** | Apple M2 Ultra (24-core CPU, 60-core GPU) |
| **Memory** | 128 GB Unified Memory (~800 GB/s bandwidth) |
| **GPU Wired Limit** | 112 GiB (`iogpu.wired_limit_mb=114688`) |
| **Storage** | 8 TB Apple NVMe SSD (measured up to `6.69 GB/s` peak streaming reads) |
| **OS** | macOS 27.2 |
| **Primary Engine** | `oMLX 0.8.9` (`--with-custom-kernel`, RAM-only KV cache: `hot_cache_only: true`, `16GB`, native Engram & MoE Expert SSD offload) |
| **Secondary Engines** | DwarfStar `ds4` (`3ac9b79`, Metal + `--ssd-streaming`), `GPUStack Genie v0.9.0` (Rust/Metal), `fermion-research 0.3.7` (Metal 4) |

## Coding Accuracy Leaderboard (2026-12-24 – 2026-12-26, `oMLX 0.8.9`, 4× Concurrency)

Evaluated six local coding candidates across **194 sandboxed Python coding tasks** (`HumanEval` full 164 tasks + `LiveCodeBench` deterministic 30-task subset: 11 Easy, 12 Medium, 7 Hard; greedy `temperature=0`, `X-oMLX-Cache: off`) using [`scripts/eval_coding_suite.py`](scripts/eval_coding_suite.py):

| Model | Loaded RAM | HumanEval (164) | LiveCodeBench (30) | LCB (E / M / H) | LCB Avg Tok/Task | 4× Eval Agg `tok/s` (HE / LCB) | Truncated (HE / LCB) |
|---|---:|---:|---:|---|---:|---:|---:|
| **`Muse-Glimmer-1.5-30B-oQ8e`** (8-bit + DFlash2) | `35.7 GB` | **`96.95%`** (`159/164`) | `93.33%` (`28/30`) | 11/11 · 12/12 · 5/7 | **`1,089`** | `59.6` / `69.0` | `0` / `0` |
| **`Muse-Glimmer-1.5-30B-oQ6e`** (6-bit + DFlash2) | `29.6 GB` | `96.34%` (`158/164`) | **`96.67%`** (`29/30`) | 11/11 · 12/12 · **6/7** | `1,243` | `63.5` / `71.2` | `0` / `0` |
| **`Muse-Glimmer-1.5-30B` (4-bit QAD-INT4 + DFlash2)** | **`17.4 GB`** | `95.73%` (`157/164`) | **`96.67%`** (`29/30`) | 11/11 · 12/12 · **6/7** | `1,143` | `75.0` / `82.6` | `1` / `0` |
| **`Qwen4-35B-A3B-oQ8e-mtp`** (8-bit MoE + MTP) | `62.1 GB` | `95.73%` (`157/164`) | `90.00%` (`27/30`) | 11/11 · 11/12 · 5/7 | `2,036` | **`209.4` / `164.6`** | `2` / `2` |
| **`NemoChonk-Nano-95B-A7B` (`oQ4e-mtp`)** | `58.9 GB` | `90.24%` (`148/164`) | `83.33%` (`25/30`) | 10/11 · 11/12 · 4/7 | `3,990` | `139.1` / `130.5` | `11` / `4` |
| **`Nemotron-Labs-Cascade-3-30B-A3B` (`oQ8e`)** | `31.4 GiB` | `71.95%` (`118/164`)* | `50.00%` (`15/30`)* | 9/11 · 5/12 · 1/7 | `9,719` | `201.9` / **`184.7`** | `44` / `14` |

*\*`Nemotron-Labs-Cascade-3-30B-A3B-oQ8e` suffered severe greedy `temperature=0` reasoning-loop truncations (`44` HE, `14` LCB; `98.3%` reasoning tokens on LCB). On non-truncated tasks it passed **`118/120` (`98.3%`)** on HumanEval and **`15/16` (`93.8%`)** on LiveCodeBench.*

- **No MLX quant degradation on Muse Glimmer 1.5:** All three builds (`4-bit QAD-INT4`, `6-bit oQ6e`, `8-bit oQ8e`) scored `95.7–97.0%` on HumanEval and `93.3–96.7%` on LiveCodeBench with ~`1.1–1.2K` tokens/task (3.5× more token-efficient than NemoChonk Nano).
- **Eviction-free dual residency verified (`Qwen4-35B` + `Muse-Glimmer-1.5-30B-oQ6e`):** Unlike 8-bit Glimmer (`96.5 GiB` est → evicts idle model under `balanced` guard), 6-bit Glimmer (`29.7 GiB` est / `29.6 GB` actual) + Qwen4 (`60.7 GiB` est / `62.0 GB` actual) stays under the `balanced` soft target with **0 evictions across alternating turns**, **0 MB swap**, and `24%` system free RAM.

## Headline Throughput Findings (2026-12-23 – 2026-12-26)

| Model | Engine & Speculation / Offload | Resident RAM | Single Codegen | Single Code Edit | 4× Concurrent Agg | Coding Sanity (`python3`) | Notes |
|---|---|---:|---:|---:|---:|---|---|
| **`Qwen4-35B-A3B-oQ8e-mtp`** | `oMLX 0.8.9` · Native MTP | `58.0 GiB` | **`147.3` tok/s** | **`219.4` tok/s** | **`221.0` tok/s** | `95.7%` HE / `90.0%` LCB | Daily driver; `+20.6%` 4× batch gain vs `0.8.7`; Native MTP beats DFlash2 on 8-bit `oQ8e` |
| `Qwen4-35B-A3B-oQ8e-mtp` | `oMLX 0.8.9` · DFlash2 4-bit | `57.8 GiB` | `135.8` tok/s | **`241.6` tok/s** | `195.3` tok/s | Lossless parity | Beats Native MTP on copy-heavy edits (`+10.1%`, peak `253.9`), trails on codegen & 4× |
| **`Nemotron-Labs-Cascade-3-30B-A3B`** (`oQ8e`) | `oMLX 0.8.9` · Raw (`nemotron_h`) | `31.4 GiB` | `99.1` tok/s | `96.3` tok/s | `206.4` tok/s | **Pass (`exit 0`)** | Fast raw 3B-active Mamba-Transformer hybrid; greedy `temp=0` loops on full eval (`98.3%` HE when non-truncated) |
| **`Qwen3.8-Flash-Next` (`oQ4e-mtp`)** | `oMLX 0.8.9` · MTP + PLE SSD offload | `70.9 GB` | `96.5` tok/s | `112.5` tok/s | `117.9` tok/s | **Pass (`exit 0`)** | `qwen4_exp` (`105.3 GB` est → `70.9 GB` RAM); `100.2` tok/s on `TTLLRUCache` |
| **`Muse-Glimmer-1.5-30B-oQ8e`** | `oMLX 0.8.9` · 4-bit DFlash2 | `33.2 GiB` | `47.7` tok/s (`84.4` long code) | `56.5` (JSON) | `69.0` (LCB 4×) | **`97.0%` HE** / `93.3%` LCB | Top HumanEval score on node; swap tier |
| **`Muse-Glimmer-1.5-30B-oQ6e`** | `oMLX 0.8.9` · 4-bit DFlash2 | `27.5 GiB` | `44.0` tok/s | `57.4` (JSON) | `71.2` (LCB 4×) | `96.3%` HE / **`96.7%` LCB** | **Co-resides eviction-free w/ Qwen4** (`91.5 GB` combined, `0 MB` swap) |
| **`Muse-Glimmer-1.5-30B` (4-bit)** | `oMLX 0.8.9` · 4-bit DFlash2 | `17.4 GiB` | `74.6` tok/s (`62.5` `bench.py`) | `72.3` (JSON) | `82.6` (LCB 4×) | `95.7%` HE / **`96.7%` LCB** | `+18.5%` to `+35.7%` faster on `0.8.9` (`#6913`) vs `0.8.7`; fastest Glimmer quant |
| **`NemoChonk-Nano-95B-A7B` (`oQ4e-mtp`)** | `oMLX 0.8.9` · Lightning MTP | `54.8 GiB` | **`75.2` tok/s** | **`106.4` tok/s** | **`151.1` tok/s** | **Pass (`exit 0`)** | Beats Genie (`+7–12%`) and `ds4` (`+25–69%`); 2× shared MTP hits `118.3` tok/s |
| `NemoChonk-Nano-95B-A7B` (`oQ4e-mtp`) | `Genie v0.9.0` · Native MTP (`--no-expert-streaming`) | `53.1 GiB` | `67.2` tok/s | `98.7` tok/s | `134.7` tok/s | — | Zero-conversion MLX load; beats `ds4` decisively, trails `oMLX 0.8.9` by `~7–12%` |
| `NemoChonk-Nano-95B-A7B` (`MXFP4`) | `ds4 3ac9b79` · `--mtp` (`d1`) | `52.6 GiB` | `60.4` tok/s | `63.0` tok/s | — | — | `725` tok/s 2K prefill; superseded by `oMLX 0.8.9` & `Genie v0.9.0` |
| **`Hy4.1-flash` (`MLX-4bit`, 220B MoE)** | `oMLX 0.8.9` · Engram SSD offload (raw) | `86.1 GB` (`122.7 GiB` disk) | `24.8` tok/s | `24.6` tok/s | `52.3` tok/s | **Pass (`exit 0`)** | OpenEvals #4 family (`71.8` Index); `~42.7 GB` Engram on NVMe; DFly2.1 awaits `oMLX PR #7000` |
| **`DeepSeek-V4.1-Flash-1214` (Q2)** | `ds4 3ac9b79` · `--ssd-streaming` | `97.9 GiB` (`341 GiB` GGUF) | **`17.4–18.6` tok/s** steady | `14.6` (512-tok essay) | — | **Pass (`exit 0`)** | OpenEvals #1 family (`81.4` Index); `110–183` tok/s prefill; peak `4.54 GB/s` NVMe |
| **`DeepSeek-V4.1-Flash-1214` (`oQ2.5h-ngram-mtp`)** | `oMLX 0.8.9` · Expert (`33%`) + Engram SSD offload + MTP | **`80.2 GB`** (`393 GiB` disk) | `13.5` tok/s (`16.8` long code) | `14.1` tok/s | `12.2` tok/s | **Pass (`exit 0`)** | Higher 2.5-bit Trellis + n-gram precision, OpenAI API, `~18 GB` less RAM than `ds4` |
| **`NemoChonk-Flash-422B` (`Q2_K` GGUF)** | `ds4 3ac9b79` · `--ssd-streaming` | `97.7 GiB` (`147 GiB` GGUF) | **`14.4–15.3` tok/s** | — | — | `15.3` tok/s | `151.7` tok/s 2.4K prefill; peak **`6.69 GB/s`** NVMe reads (`10,454` dynamic expert slots) |
| `NemoChonk-Flash-422B` (`oQ4e-mtp`) | `oMLX 0.8.9` · Expert SSD offload (`22%`, no MTP) | `64.6 GB` (`226 GiB` disk) | `6.5` tok/s | `6.0` tok/s | `10.1` tok/s | Truncated @ 1K | Higher 4-bit precision + native 4× batching; `ds4` `Q2_K` is ~2.3× faster single-stream |
| **`Neutrino-2` (26.4B looped)** | `fermion-research 0.3.7` · draft head | **`5.5 GiB`** | `70.5` tok/s (`38.2` raw) | `80.4` tok/s | — | Math pass (`59.7`) | Metal 4 runtime not yet M2-optimized (lags M5 Air); watching HF for MLX port |

## Key Operational Takeaways

1. **RAM-only KV cache (`hot_cache_only: true`) for SSD longevity:** Default oMLX SSD KV caching can accumulate tens of GBs quickly and generate heavy SSD write amplification during coding-agent loops. On 128 GB unified memory, switching to RAM-only KV cache avoids SSD wear while delivering `99.2%` warm prefix-cache hits (`TTFT 2.12s → 0.17s` on ~3.1K-token shared prefixes). **Important:** in `oMLX 0.8.9`, you must set all three keys together — `"hot_cache_only": true`, `"gdn_ssd_split_enabled": false`, and a nonzero `"hot_cache_max_size"` (e.g. `"16GB"`) — otherwise validation fails or KV blocks are silently dropped.
2. **Co-residency ceiling under `balanced` guard:** `Qwen4-35B-A3B-oQ8e-mtp` (`60.7 GiB` est) + `Muse-Glimmer-1.5-30B-oQ8e` (`35.8 GiB` est) = `96.5 GiB`, which sits just above the ~`92–95 GiB` balanced admission soft target and triggers eviction/reload thrashing on alternating turns. By contrast, both **6-bit** `Muse-Glimmer-1.5-30B-oQ6e` (`~90.4 GiB` est / `91.5 GB` actual combined, `0` evictions, `0 MB` swap) and **4-bit** `Muse-Glimmer-1.5-30B` (`~78 GiB` combined) co-reside smoothly alongside Qwen4 without eviction thrashing.
3. **Speculative decoding depends on target quantization:** On 8-bit `Qwen4-35B-A3B-oQ8e-mtp`, depth-3 Native MTP outperforms 8-token DFlash2 on general codegen (`+8.5%`) and 4× batches (`+13.2%`) because verifying 8 tokens against 62 GB weights is bandwidth-heavy. On 30B dense `Muse-Glimmer-1.5-30B` (which lacks native MTP), DFlash2 on `oMLX 0.8.9` is transformative — pushing 4-bit up to `62.5–78.8` tok/s and 8-bit up to `84.4` tok/s on long Python generation.

## Documents in This Profile

- [`MODEL_EVAL.md`](MODEL_EVAL.md) — Model evaluation matrix, memory-fit budgets, OpenEvals Local LLM Leaderboard cross-check, and [**Graveyard / Skipped & Broken Checkpoints**](MODEL_EVAL.md#graveyard--skipped--broken-checkpoints).
- [`EXPERIMENTS.md`](EXPERIMENTS.md) — Detailed experiment plans, runbooks, and measured results (`EXP-001` through `EXP-006`).
- [`CHANGELOG.md`](CHANGELOG.md) — Chronological lab milestone log.
- [`charts/`](charts/) — Publication-grade PNGs (`m2-ultra-frontier-overview.png`, `m2-ultra-coding-frontier.png`, `m2-ultra-memory-wall.png`).
- [`scripts/`](scripts/) — Parameterized, reproducible benchmark and charting scripts (`plot_frontier.py`, `eval_coding_suite.py`, `bench_omlx_chat.py`, `bench_ds4_streaming.py`).
- [`results/`](results/) — Raw measured `.json` and `.jsonl` outputs.
