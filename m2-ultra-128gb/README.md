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

## Headline Findings (2026-12-23)

| Model | Engine & Speculation | Resident RAM | Single Codegen | Single Code Edit | 4× Concurrent Agg | Coding Sanity (`python3`) | Notes |
|---|---|---:|---:|---:|---:|---|---|
| **`Qwen4-35B-A3B-oQ8e-mtp`** | `oMLX 0.8.9` · Native MTP | `58.0 GiB` | **`147.3` tok/s** | **`219.4` tok/s** | **`221.0` tok/s** | — | Daily driver; `+20.6%` 4× batch gain vs `0.8.7`; Native MTP beats DFlash2 on 8-bit `oQ8e` |
| `Qwen4-35B-A3B-oQ8e-mtp` | `oMLX 0.8.9` · DFlash2 4-bit | `57.8 GiB` | `135.8` tok/s | **`241.6` tok/s** | `195.3` tok/s | Lossless parity | Beats Native MTP on copy-heavy edits (`+10.1%`, peak `253.9`), trails on codegen & 4× |
| **`Muse-Glimmer-1.5-30B-oQ8e`** | `oMLX 0.8.9` · 4-bit DFlash2 | `33.2 GiB` | `47.7` tok/s (`84.4` long code) | `56.5` (JSON) | — | **Pass (`exit 0`)** | #4 overall (#1 non-DeepSeek) on OpenEvals (`77.1` Index); `93.3%` accept on 1.1K-tok code |
| **`Muse-Glimmer-1.5-30B` (4-bit)** | `oMLX 0.8.9` · 4-bit DFlash2 | `17.4 GiB` | `74.6` tok/s (`62.5` `bench.py`) | `72.3` (JSON) | — | Lossless parity | `+18.5%` to `+35.7%` faster on `0.8.9` (`#6913`) vs `0.8.7`; co-resides cleanly w/ Qwen4 |
| **`NemoChonk-Nano-95B-A7B` (`oQ4e-mtp`)** | `oMLX 0.8.9` · Lightning MTP | `54.8 GiB` | **`75.2` tok/s** | **`106.4` tok/s** | **`151.1` tok/s** | **Pass (`exit 0`)** | Beats `ds4` MXFP4 GGUF by `+25–69%`; 2× shared Lightning MTP hits `118.3` tok/s |
| `NemoChonk-Nano-95B-A7B` (`MXFP4`) | `ds4 3ac9b79` · `--mtp` (`d1`) | `52.6 GiB` | `60.4` tok/s | `63.0` tok/s | — | — | `725` tok/s 2K prefill; superseded by `oMLX 0.8.9` |
| **`DeepSeek-V4.1-Flash-1214` (Q2)** | `ds4 3ac9b79` · `--ssd-streaming` | `97.9 GiB` (341 GiB GGUF) | **`17.4–18.6` tok/s** steady | `14.6` (512-tok essay) | — | **Pass (`exit 0`)** | #2/#3 local model on OpenEvals (`82.7` Index); `110–183` tok/s prefill; peak `4.54 GB/s` NVMe |
| **`Neutrino-2` (26.4B looped)** | `fermion-research 0.3.7` · draft head | **`5.5 GiB`** | `70.5` tok/s (`38.2` raw) | `80.4` tok/s | — | Math pass (`59.7`) | Metal 4 runtime not yet M2-optimized (lags M5 Air); watching HF for MLX port |

## Key Operational Takeaways

1. **RAM-only KV cache (`hot_cache_only: true`) for SSD longevity:** Default oMLX SSD KV caching can accumulate tens of GBs quickly and generate heavy SSD write amplification during coding-agent loops. On 128 GB unified memory, switching to RAM-only KV cache avoids SSD wear while delivering `99.2%` warm prefix-cache hits (`TTFT 2.12s → 0.17s` on ~3.1K-token shared prefixes). **Important:** in `oMLX 0.8.9`, you must set all three keys together — `"hot_cache_only": true`, `"gdn_ssd_split_enabled": false`, and a nonzero `"hot_cache_max_size"` (e.g. `"16GB"`) — otherwise validation fails or KV blocks are silently dropped.
2. **Co-residency ceiling under `balanced` guard:** `Qwen4-35B-A3B-oQ8e-mtp` (`60.7 GiB` est) + `Muse-Glimmer-1.5-30B-oQ8e` (`35.8 GiB` est) = `96.5 GiB`, which sits just above the ~`92–95 GiB` balanced admission soft target and triggers eviction/reload thrashing on alternating turns. By contrast, `Qwen4-35B-A3B` + **4-bit** `Muse-Glimmer-1.5-30B` (`~78 GiB` combined) co-reside smoothly without evictions.
3. **Speculative decoding depends on target quantization:** On 8-bit `Qwen4-35B-A3B-oQ8e-mtp`, depth-3 Native MTP outperforms 8-token DFlash2 on general codegen (`+8.5%`) and 4× batches (`+13.2%`) because verifying 8 tokens against 62 GB weights is bandwidth-heavy. On 30B dense `Muse-Glimmer-1.5-30B` (which lacks native MTP), DFlash2 on `oMLX 0.8.9` is transformative — pushing 4-bit up to `62.5–78.8` tok/s and 8-bit up to `84.4` tok/s on long Python generation.

## Documents in This Profile

- [`MODEL_EVAL.md`](MODEL_EVAL.md) — Model evaluation matrix, memory-fit budgets, and OpenEvals Local LLM Leaderboard cross-check.
- [`EXPERIMENTS.md`](EXPERIMENTS.md) — Detailed experiment plans, runbooks, and measured results (`EXP-001` through `EXP-004`).
- [`CHANGELOG.md`](CHANGELOG.md) — Chronological lab milestone log.
- [`scripts/`](scripts/) — Parameterized, reproducible benchmark scripts.
- [`results/`](results/) — Raw measured `.json` and `.jsonl` outputs.
