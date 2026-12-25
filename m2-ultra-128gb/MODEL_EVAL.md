# Model Evaluation Matrix — Apple M2 Ultra 128 GB

Tracking local model candidates, memory budgets, measured speeds, and leaderboard positioning on a **128 GB Apple M2 Ultra Mac Studio** (`oMLX 0.8.9`, `ds4`, `fermion-research`).

## Memory Budget Reference

- **Wired GPU memory limit:** `112 GiB` (`sysctl iogpu.wired_limit_mb=114688`)
- **oMLX `balanced` memory guard ceiling:** `~95–105 GiB` dynamic ceiling (admission soft target `~92–95 GiB`)
- **RAM-only KV cache reservation:** `16 GB` (`hot_cache_only: true`, `gdn_ssd_split_enabled: false`)
- **Placement tiers:**
  - **Parallel tier (`≤30 GiB`):** Co-resides cleanly alongside a ~60 GiB flagship (`Qwen4-35B-A3B-oQ8e-mtp`) with zero eviction thrashing.
  - **Swap tier (`31–85 GiB`):** Runs solo with generous KV headroom (`~25–65 GiB`), or requires unloading the resident flagship.
  - **NVMe streaming tier (`>100 GiB`):** Runs solo via DwarfStar `ds4 --ssd-streaming` with oMLX stopped (utilizes `~98 GiB` RAM dynamic expert cache + NVMe streaming).

## Candidate Discovery Rules

1. Prefer the highest-precision MLX quantization that fits cleanly inside the target memory tier with `≥8 GiB` KV headroom.
2. Verify repository file trees and exact shard sizes directly via the Hugging Face API (`/api/models/<repo>/tree/main`) before benchmarking.
3. Periodically review the [OpenEvals Local LLM Leaderboard](https://huggingface.co/spaces/OpenEvals/local-llm-leaderboard) (DeepSWE-113, Terminal-Bench 2.1, Terminal-Bench 4.1, PLE) for new high-signal test targets.

---

## Core LLMs (oMLX-Native MLX Track)

| ID | Model | Hugging Face Repo | Disk Size | Tier | Measured Decode (M2 Ultra) | Status |
|---|---|---|---:|---|---|---|
| `M1` | **Qwen4-35B-A3B `oQ8e` + MTP** | `mlx-community/Qwen4-35B-A3B-oQ8e-mtp` | `60.7 GiB` | Resident flagship | `147.3` codegen · `219.4` edit · `221.0` (4×) tok/s (`oMLX 0.8.9`) | Active daily driver · `95.7%` HE / `90.0%` LCB |
| `M2` | **Muse-Glimmer-1.5-30B `oQ8e` + DFlash2** | `merge-pt/Muse-Glimmer-1.5-30B-oQ8e` + `kaisers/Muse-Glimmer-1.5-30B-DFlash2-MLX-4bit` | `31.1 GiB` + `1.6 GiB` | Swap tier (`96.5 GiB` est w/ Qwen4) | `47.7` code · `56.5` JSON · `37.3` prose · **`84.4` long code** | Tested · **`97.0%` HE** / `93.3%` LCB |
| `M2b` | **Muse-Glimmer-1.5-30B `oQ6e` + DFlash2** | `seudonym/Muse-Glimmer-1.5-30B-oQ6e-MLX-6bit` + 4-bit DFlash2 | `25.3 GiB` + `1.6 GiB` | **Parallel tier** (`90.4 GiB` est w/ Qwen4, **0 evictions**) | `44.0` code · `57.4` JSON · `40.1` prose · `71.2` (LCB 4×) | Tested · `96.3%` HE / **`96.7%` LCB** |
| `M3` | **Muse-Glimmer-1.5-30B 4-bit + DFlash2** | `Shiftedx/Muse-Glimmer-1.5-30B-QAD-INT4-Vision-MLX` + 4-bit DFlash2 | `15.4 GiB` + `1.6 GiB` | Parallel tier (`19.0 GB` peak) | `62.5 / 69.6 / 73.9` (`bench.py`) · `74.6 / 72.3 / 78.8` (HTTP) | Tested · `95.7%` HE / **`96.7%` LCB** |
| `M4` | **Mistral 5 NemoChonk Nano 95B-A7B `oQ4e` + MTP** | `mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp` | `54.4 GiB` | Swap tier (`54.8 GiB` loaded) | `69.0` raw · `75.2` codegen · `106.4` edit · `118.3` (2×) · `151.1` (4×) tok/s | Tested · `90.2%` HE / `83.3%` LCB (verbose thinking) |
| `M5` | **Swift-Qwen4-35B-A3B (`oQ8e` / `oQ4e` + MTP)** | `mlx-community/Swift-Qwen4-35B-A3B-oQ8e-mtp` / `scottlowry/Swift-Qwen4-35B-A3B-oQ4e-mtp` | `57.8 GiB` / `32.8 GB` | Swap / Parallel | `113` (`oQ8e`) / `117` (`oQ4e`) tok/s (pre-`0.8.9` speed pass) | Speed tested · Token-efficiency eval pending |
| `M6` | **Qwen3.8-Flash-Next iQ 4.7bpw** | `ddalcu/Qwen3.8-Flash-Next-MLX-Serve-iQ-MLX-4.7bpw` | `70.1 GB` | Swap tier | Pending | On disk · Untested |
| `M7` | **GLM-5.3-Flash (REAP-pruned + MTP)** | `Sauhard74/GLM-5.3-Flash-sauhard-MLX` | `71.8 GiB` | Swap tier | Pending | On disk · Untested |
| `M8` | **Qwen3.5-122B-A10B 6-bit** | `mlx-community/Qwen3.5-122B-A10B-6bit` | `93.2 GiB` | Solo only (tight) | Pending | On disk · Untested |
| `M9` | **Inkling-2-Mini `oQ4e`** | `mlx-community/Inkling-2-Mini-oQ4e-mtp` | `15.7 GiB` | Parallel tier | Pending (note: config-only MTP; no MTP head tensors) | On disk · Untested |
| `M10` | **Qwen3.8-27B `oQ8` + MTP** | `mlx-community/Qwen3.8-27B-oQ8-mtp` | `26.2 GiB` | Parallel tier | Pending | On disk · Untested |
| `M11` | **Qwen3.6-35B-A3B 8-bit MTPLX / `oQ4e` Vision** | `samuelfaj/Qwen3.6-35B-A3B-8bit-MTPLX-Optimized-Speed` | `36.7 GB` | Swap / Parallel | Pending | On disk · Untested |
| `M12` | **Gemma 4 (26B-A4B / 31B `oQ4e` + MTP)** | `Jundot/gemma-4-26B-A4B-it-oQ4e-mtp` / `Jundot/gemma-4-31B-it-oQ4e-mtp` | `15.9 GiB` / `19.1 GB` | Parallel tier | Pending | On disk · Untested |
| `M13` | **ThinkingCap-Qwen4-35B-A3B** | `bottlecapai/ThinkingCap-Qwen4-35B-A3B-MLX-8bit` | `~57.5 GiB` | Swap tier | Not yet pulled | Watch candidate (low priority) |

### Decision, Speech, and Embedding Sidecars (oMLX Parallel Tier)

| Category | Model | Hugging Face Repo | Size | Measured / Notes |
|---|---|---|---:|---|
| Decision (System One) | `d3` (`oQ8e`) | `Jundot/d3-oQ8e` | `26.4 GiB` | `~2.4s` warm 3-question forward pass (`0` output tokens); verified co-resident w/ Qwen4 |
| Decision (System One) | `clef` (`oQ8e`) | `Jundot/clef-oQ8e` | `27.7 GiB` | Comparison target for `d3` |
| Embeddings | Qwen3-Embedding (`0.6B-8bit`, `4B-4bit`, `8B-4bit`) | `mlx-community/Qwen3-Embedding-*` | `0.6–4.0 GB` | Fits simultaneously alongside flagship + decision model |
| Embeddings | `embeddinggemma-2-8bit` / `bge-m3-fp16` | `mlx-community/*` | `1.1 GB` each | Multilingual / RAG baselines |
| Speech (STT / TTS) | `Qwen3-ASR-1.7B-8bit`, `whisper-large-v3-turbo`, `Qwen3-TTS-1.7B-bf16` | `mlx-community/*` | `1.5–4.2 GB` | Local multimodal audio pipeline |

---

## Secondary-Engine Track (`ds4` DwarfStar & `fermion-research`)

| ID | Model | Repo / Artifact | Engine | Footprint | Measured Decode (M2 Ultra) | Verdict |
|---|---|---|---|---:|---|---|
| `S1` | **DeepSeek-V4.1-Flash-1214 (Q2)** | `antirez/deepseek-v4.1-flash-gguf` (`341 GiB`) | `ds4 3ac9b79` (`--ssd-streaming`) | `97.9 GiB` RAM + SSD | `18.6` (2K) / `17.4` (4K) steady · `110–183` prefill · `15.5` coding pass (`exit 0`) | **Strongest local quality on node**; solo offline sessions |
| `S2` | **DeepSeek-V4.1-Flash-1017 (Q2)** | `antirez/deepseek-v4.1-flash-gguf` (`341 GiB`) | `ds4 68112aa` (`--ssd-streaming`) | `97.9 GiB` RAM + SSD | `9.2 → 15.3` steady · `73–82` prefill | Superseded by `1214` (`S1`) |
| `S3` | **Mistral 5 NemoChonk Nano (MXFP4)** | `antirez/mistral-5-nano-gguf` (`54.5 GiB`) | `ds4 3ac9b79` (resident) | `52.6 GiB` RAM | `52.8` raw · `59.5–63.0` w/ `--mtp` · `725` 2K prefill | Superseded by `oMLX 0.8.9` (`M4`, `+25–69%` faster) |
| `S4` | **Mistral 5 NemoChonk Flash (422B Q2)** | `antirez/mistral-5-flash-gguf` (`147.4 GiB`) | `ds4 3ac9b79` (`--ssd-streaming`) | Streaming | Pending (`EXP-002` Part 3) | On disk · Bench pending |
| `S5` | **Fermion Neutrino-2 (26.4B looped)** | `FermionResearch/Neutrino-2` (`4.84 GB`) + Draft (`131 MB`) | `fermion-research 0.3.7` | **`5.5 GiB` RAM** | `38.2` raw · `70.5` codegen · `80.4` edit · `59.7` math | Promising footprint/quality; Metal 4 kernels not yet M2-optimized — **watch HF for MLX port** |

---

## OpenEvals Local LLM Leaderboard Cross-Check (2026-12-23)

Snapshot pulled from `OpenEvals/local-llm-leaderboard` (`index.json` 64 rows, `tb41.json` 67 rows, `ple.json` 48 rows; Intelligence Index = 50% DeepSWE-113 + 50% Terminal-Bench 2.1):

| Model (closest evaluated quant) | Index Rank | Index | DeepSWE | TB 2.1 | TB 4.1 | PLE | Status on M2 Ultra 128 GB |
|---|---:|---:|---:|---:|---:|---:|---|
| **DeepSeek-V4.1-Flash** (`UD-Q2_K_XL` / `UD-IQ2_XXS`) | **#2 / #3** | **82.7 / 79.4** | 82.3 / 77.0 | 83.0 / 81.8 | **38.0 / 36.0** | — (FP8: 36.1) | Tested (`S1`, `17.4–18.6` tok/s via `ds4`) |
| **Muse-Glimmer-1.5-30B `Q8_0`** | **#4** | **77.1** | **73.5** | **80.7** | **28.0** | — | Tested (`M2`, up to `84.4` tok/s on code via `oMLX`) |
| **Muse-Glimmer-1.5-30B 4-bit** (`NVFP4` / `UD-Q4_K_XL`) | **#6 / #8** | **70.2 / 69.2** | 65.5 / 64.6 | 75.0 / 73.9 | **32.0 / 28.0** | — | Tested (`M3`, `62.5–78.8` tok/s via `oMLX`) |
| **NemoChonk-Nano-95B-A7B** (`UD-Q4_K_XL` / `UD-Q8_K_XL`) | **#12 / #13** | **66.0 / 65.8** | 59.3 / 53.1 | 72.7 / 78.4 | **20.8** (max) | — | Tested (`M4`, `75.2–151.1` tok/s via `oMLX`) |
| **Qwen3.8-Flash-Next** (`UD-Q4_K_XL` / `UD-Q2_K_XL`) | **#14 / #15** | **65.5 / 65.0** | 54.9 / 58.4 | 76.1 / 71.6 | — | 21.7 / 23.2 | On disk (`M6`), bench pending |
| **Qwen4-35B-A3B** (`NVFP4` / `FP8 xhigh` / `Q8_0`) | **#16 / #18 / #21** | **62.5 / 61.5 / 60.9** | 52.2 / 54.9 / 59.3 | 72.7 / 68.2 / 62.5 | 10.0 / 8.0 | **25.2 / 24.3 / 23.3** | Daily driver (`M1`, `147.3–221.0` tok/s via `oMLX`) |
| **Qwen4-ThinkingCap** (`FP8 xhigh` / `Q4_K_M`) | #20 / #36 | 60.9 / 57.8 | 51.3 / 49.6 | 70.5 / 65.9 | 12.2 / 6.1 | 24.6 / 25.2 | Watch candidate (`M13`) |
| **Qwen4-Swift** (`FP8 xhigh`) | #28 | 59.3 | 50.4 | 68.2 | — | 22.2 | On disk (`M5`) |
| **Inkling-2-Mini** (`UD-Q4_K_XL`) | #50 | 45.6 | 38.9 | 52.3 | — | — | On disk (`M9`) |
