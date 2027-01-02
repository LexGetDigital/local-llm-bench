# Model Evaluation Matrix — Apple M2 Ultra 128 GB

Tracking local model candidates, memory budgets, measured speeds, and leaderboard positioning on a **128 GB Apple M2 Ultra Mac Studio** (`oMLX 0.8.9`, `ds4`, `fermion-research`).

## Memory Budget Reference

- **Wired GPU memory limit:** `112 GiB` (`sysctl iogpu.wired_limit_mb=114688`)
- **oMLX `balanced` memory guard ceiling:** `~95–105 GiB` dynamic ceiling (admission soft target `~92–95 GiB`)
- **RAM-only KV cache reservation:** `16 GB` (`hot_cache_only: true`, `gdn_ssd_split_enabled: false`)
- **Placement tiers:**
  - **Parallel tier (`≤30 GiB`):** Co-resides cleanly alongside a ~60 GiB flagship (`Qwen4-35B-A3B-oQ8e-mtp`) with zero eviction thrashing.
  - **Swap tier (`31–85 GiB`):** Runs solo with generous KV headroom (`~25–65 GiB`), or requires unloading the resident flagship.
  - **NVMe streaming tier (`>100 GiB`):** Runs solo via `oMLX 0.8.9` native Engram / MoE Expert SSD offload (`hy4_engram_ssd_offload`, `deepseek_v41_engram_ssd_offload`, `moe_expert_offload_enabled`) or DwarfStar `ds4 --ssd-streaming` with oMLX stopped (`~98 GiB` RAM dynamic expert cache + NVMe streaming).

## Candidate Discovery Rules

1. Prefer the highest-precision MLX quantization that fits cleanly inside the target memory tier with `≥8 GiB` KV headroom.
2. Verify repository file trees and exact shard sizes directly via the Hugging Face API (`/api/models/<repo>/tree/main`) before benchmarking.
3. Periodically review the [OpenEvals Local LLM Leaderboard](https://huggingface.co/spaces/OpenEvals/local-llm-leaderboard) (DeepSWE-113, Terminal-Bench 2.1, Terminal-Bench 4.1, PLE) for new high-signal test targets.

---

## Core LLMs (oMLX-Native MLX Track)

| ID | Model | Hugging Face Repo | Disk Size | Tier | Measured Decode (M2 Ultra) | Status |
|---|---|---|---:|---|---|---|
| `M1` | **Qwen4-35B-A3B `oQ8e` + MTP** | `mlx-community/Qwen4-35B-A3B-oQ8e-mtp` | `60.7 GiB` | Resident flagship | `147.3` codegen · `219.4` edit · `221.0` (4×) tok/s (`oMLX 0.8.9`) | Active daily driver · `95.7%` HE / `90.0%` LCB (`4.85` tasks/min) |
| `M1b` | **Qwen4-35B-A3B `oQ3e` + MTP** | `mlx-community/Qwen4-35B-A3B-oQ3e-mtp` | `28.7 GiB` | **Parallel / Triple-residency tier (`28.8 GiB` loaded)** | `146.8–147.9` codegen · `214.2` edit · `220.2` (4× warm) tok/s | Tested · `91.5%` HE / `86.7%` LCB; verified **0-eviction triple residency (`78.8 GiB`)** w/ Glimmer-8b + Inkling |
| `M1c` | **Qwen4-35B-A3B `oQ3h` + MTP** | `Jundot/Qwen4-35B-A3B-oQ3h-mtp` | `28.8 GiB` | Parallel tier (`28.9 GiB` loaded) | `138.8` codegen · `200.5` edit · `202.7` (4× warm) tok/s | Tested · `93.9%` HE / `73.3%` LCB (Trellis trails affine `oQ3e` on LCB & speed) |
| `M2` | **Muse-Glimmer-1.5-30B `oQ8e` + DFlash2** | `merge-pt/Muse-Glimmer-1.5-30B-oQ8e` + `kaisers/Muse-Glimmer-1.5-30B-DFlash2-MLX-4bit` | `31.1 GiB` + `1.6 GiB` | Swap tier (`96.5 GiB` est w/ Qwen4) | `47.7` code · `56.5` JSON · `37.3` prose · **`84.4` long code** | Tested · **`97.0%` HE** / `93.3%` LCB |
| `M2b` | **Muse-Glimmer-1.5-30B `oQ6e` + DFlash2** | `seudonym/Muse-Glimmer-1.5-30B-oQ6e-MLX-6bit` + 4-bit DFlash2 | `25.3 GiB` + `1.6 GiB` | **Parallel tier** (`90.4 GiB` est w/ Qwen4, **0 evictions**) | `44.0` code · `57.4` JSON · `40.1` prose · `71.2` (LCB 4×) | Tested · `96.3%` HE / **`96.7%` LCB** |
| `M3` | **Muse-Glimmer-1.5-30B 4-bit + DFlash2** | `Shiftedx/Muse-Glimmer-1.5-30B-QAD-INT4-Vision-MLX` + 4-bit DFlash2 | `15.4 GiB` + `1.6 GiB` | Parallel tier (`17.4 GiB` loaded) | `62.5 / 69.6 / 73.9` (`bench.py`) · `74.6 / 72.3 / 78.8` (HTTP) | Tested · `95.7%` HE / **`96.7%` LCB** |
| `M3b` | **Muse-Glimmer-1.5-30B `oQe-9.2G` (~2.5bpw) + DFlash2** | `PokeBench/Muse-Glimmer-1.5-30B-oQe-9.2G-MLX` + 4-bit DFlash2 | `9.3 GiB` + `1.6 GiB` | **Parallel tier (`10.9 GiB` loaded)** | `52.9` codegen · **`174.6` edit** · `82.6` (4×) tok/s | Tested · `89.6%` HE / **`86.7%` LCB** (`4.05` tasks/min, `<12 GiB` Pareto knee) |
| `M4` | **Mistral 5 NemoChonk Nano 95B-A7B `oQ4e` + MTP** | `mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp` | `54.4 GiB` | Swap tier (`54.8 GiB` loaded) | `69.0` raw · `75.2` codegen · `106.4` edit · `118.3` (2×) · `151.1` (4×) tok/s | Tested · `90.2%` HE / `83.3%` LCB (verbose thinking); also `67.2/98.7/134.7` on `Genie v0.9.0` |
| `M4b` | **Nemotron-Labs-Cascade-3-30B-A3B `oQ8e`** | `dsif2012/Nemotron-Labs-Cascade-3-30B-A3B-oQ8e` | `31.3 GiB` | Parallel / Swap (`31.4 GiB` loaded) | `99.1` codegen · `96.3` edit · **`206.4` (4×)** tok/s | Tested · **`76.7%` LCB** (`temp=1.0, top_p=0.95`, NVIDIA spec; `50.0%` greedy off-spec) |
| `M5` | **Swift-Qwen4-35B-A3B (`oQ8e` / `oQ4e` + MTP)** | `mlx-community/Swift-Qwen4-35B-A3B-oQ8e-mtp` / `scottlowry/Swift-Qwen4-35B-A3B-oQ4e-mtp` | `57.8 GiB` / `30.5 GiB` | Swap / Parallel | `113` (`oQ8e`) / `117` (`oQ4e`) tok/s (pre-`0.8.9` speed pass) | Speed tested · Token-efficiency eval pending |
| `M6` | **Qwen3.8-Flash-Next `oQ4e-mtp`** | `Jundot/Qwen3.8-Flash-Next-oQ4e-mtp` | `~105.3 GiB` est | Swap tier (`70.9 GiB` RAM w/ PLE SSD offload) | `96.5` codegen · `112.5` edit · `117.9` (4×) · `100.2` sanity (`exit 0`) | Tested (`oMLX 0.8.9`); `ddalcu/...-4.7bpw` moved to Graveyard |
| `M7` | **Hy4.1-flash 4-bit (220B MoE + Engram SSD offload)** | `Xylolabs/Hy4.1-flash-MLX-4bit` | `122.7 GiB` | Solo NVMe-Engram tier (`86.1 GiB` RAM) | `24.8` codegen · `24.6` edit · `52.3` (4×) · `23.9` sanity (`exit 0`) | Tested (**no drafter / raw decode**; DFly2.1 awaits `oMLX PR #7000`) |
| `M7b` | **DeepSeek-V4.1-Flash-1214 `oQ2.5h-ngram-mtp`** | `Jundot/DeepSeek-V4.1-Flash-1214-oQ2.5h-ngram-mtp` | `392.9 GiB` | Solo NVMe Expert (`40%`) + Engram offload (`93.3 GiB` RAM) | **`15.3`** codegen · **`17.3`** edit · **`18.8` long code (`19.3` @ `44%`, `exit 0`)** | Tested (`oMLX 0.8.9`, MTP ON); **beats `ds4` on real Python coding** w/ 2.5-bit Trellis |
| `M7c` | **NemoChonk-Flash-422B `oQ4e-mtp`** | `mlx-community/NemoChonk-Flash-422B-A24B-Preview-oQ4e-mtp` | `226.2 GiB` | Solo NVMe Expert offload (`34%`, `88.1 GiB` RAM) | `7.7` codegen · `6.9` edit · `12.2` (4×) | Tested (`oMLX 0.8.9`, MTP off; `+15–22%` vs `22%`); `ds4` `Q2_K` (`S4`) ~1.9× faster |
| `M7d` | **GLM-5.3-Flash `oQ5e-mtp` (355B MoE)** | `Jundot/GLM-5.3-Flash-oQ5e-mtp` | `209.9 GiB` | Solo NVMe Expert offload (`40%`, `93.0 GiB` RAM) | `3.5` codegen · `3.6` edit · `4.0` (4×) · `3.3` sanity (`exit 0`) | Tested (`oMLX 0.8.9`, MTP ON); works cleanly, offline-tier due to 5-bit slab NVMe reads |
| `M8` | **Qwen3.5-122B-A10B 6-bit** | `mlx-community/Qwen3.5-122B-A10B-6bit` | `93.2 GiB` | Solo only (tight) | Pending | On disk · Untested |
| `M9` | **Inkling-2-Mini `oQ4e-mtp` (`26.4B-A3.4B` looped)** | `mlx-community/Inkling-2-Mini-oQ4e-mtp` | `15.7 GiB` | **Parallel tier (`16.8 GiB` loaded)** | `87.4` codegen · `111.4` edit · `101.6` (4×) tok/s | Tested (`temp=1.0, top_p=0.95`): `88.4%` HE / **`86.7%` LCB** (`100%` non-trunc LCB); #1 `IFEval` (`83.3%`) in `EXP-012` |
| `M9b` | **Agnes-3.1-Flash `oQ6e-fp16-mtp` (1M ctx `qwen4_moe`)** | `McG-221/Agnes-3.1-Flash-oQ6e-fp16-mtp` | `51.5 GiB` | Swap tier (`48.3 GiB` loaded) | **`144.2`** codegen · **`200.2`** edit · **`197.9` (4×)** tok/s | Tested (`oMLX 0.8.10rc1`): `89.0%` HE / `76.7%` LCB (`t=0`), `90.2%` HE / `66.7%` LCB (`t=1.0`); fast fused GDN, trails `Qwen4-35B oQ8e` on coding |
| `M9c` | **Agnes-3.1-Flash `MLX-4bit-Mixed` (1M ctx `qwen4_exp`)** | `Jamshoot/Agnes-3.1-Flash-MLX-4bit-Mixed` | `35.5 GiB` | Swap tier (`33.4 GiB` loaded) | `88.8` codegen · `133.3` edit · `147.2` (4×) tok/s | Tested (`oMLX 0.8.10rc1`): quantized `block_inject_weight` disables fused hyper-connection kernels (`-38%` vs `M9b`) |
| `M10` | **Qwen3.8-27B `oQ8` + MTP** | `mlx-community/Qwen3.8-27B-oQ8-mtp` | `26.2 GiB` | Parallel tier | Pending | On disk · Untested |
| `M11` | **Qwen3.6-35B-A3B 8-bit MTPLX / `oQ4e` Vision** | `samuelfaj/Qwen3.6-35B-A3B-8bit-MTPLX-Optimized-Speed` | `36.7 GB` | Swap / Parallel | Pending | On disk · Untested |
| `M12` | **Gemma 4 (26B-A4B / 31B `oQ4e` + MTP)** | `Jundot/gemma-4-26B-A4B-it-oQ4e-mtp` / `Jundot/gemma-4-31B-it-oQ4e-mtp` | `15.9 GiB` / `19.1 GB` | Parallel tier | Pending | On disk · Untested |
| `M13` | **ThinkingCap-Qwen4-35B-A3B** | `bottlecapai/ThinkingCap-Qwen4-35B-A3B-MLX-8bit` | `~57.5 GiB` | Swap tier | Not yet pulled | Watch candidate (low priority) |

### Abliterated / Uncensored MLX Track (Intelligence-Retention Verified, `EXP-011`)

All four checkpoints below passed static artifact verification (pure `.safetensors` weights, `0` `.bin`/`.pt`/`.pkl` files, `config.json` `auto_map=False`, loaded in `oMLX 0.8.9` with `trust_remote_code: false`) and completed the full 194-task coding accuracy suite + throughput harness (`0 B` SSD KV cache, `+0.0 MiB` swap growth).

| ID | Model (`abliterated` / `uncensored`) | Hugging Face Repo | Disk / Loaded RAM | Tier | Measured Decode (M2 Ultra) | Coding Accuracy & Retention vs. Base |
|---|---|---|---:|---|---|---|
| `U1` | **Muse-Glimmer-1.5-30B Uncensored (4-bit + DFlash2)** | `mlx-community/Muse-Glimmer-1.5-30B-Uncensored-MLX-4bit` + 4-bit DFlash2 | `18.2` / `20.4 GiB` | **Parallel tier** | `54.3` codegen · **`181.1` edit** · `88.7` (4×) tok/s | **`95.1%` HE / `93.3%` LCB** (`98.9%` combined retention vs 4-bit QAD; base DFlash2 works cleanly) |
| `U2` | **Qwen4-35B-A3B Abliterated (`oQ8` + Native MTP)** | `TokenAI-zer/Qwen4-35B-A3B-abliterated-oQ8-mtp` | `57.8` / `57.8 GiB` | Swap tier | `134.5` codegen · `211.5` edit · **`222.7` (4×)** tok/s | `90.9%` HE / **`90.0%` LCB** (`100%` LCB retention vs `oQ8e` base; `95.7%` combined; 4 upstream-identical `.py` files unused under `trust_remote_code=false`) |
| `U3` | **Qwen4-35B-A3B Uncensored (`AD-4bit`, no MTP)** | `AtomicChat/Qwen4-35B-A3B-Uncensored-MLX-AD-4bit` | `33.1` / `33.3 GiB` | Swap tier | `107.0` codegen · `104.1` edit · **`224.3` (4×)** tok/s | `91.5%` HE / `80.0%` LCB (`94.6%` combined vs `oQ8e`; **fastest LCB wall-clock on node: `5.32` tasks/min**, `TTLLRUCache` `exit 0`) |
| `U4` | **NemoChonk-Nano-95B-A7B Uncensored (`oQ4e` + MTP)** | `dsif2012/NemoChonk-Nano-95B-A7B-Uncensored-oQ4e-mtp` | `54.5` / `54.6 GiB` | Swap tier | `75.6` codegen · **`121.0` edit** · `149.7` (4×) tok/s | **`90.9%` HE / `83.3%` LCB** (**`100.6%` retention** vs base: `+0.6 pp` HE, tied LCB, `-10%` LCB tokens, `TTLLRUCache` `exit 0`) |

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
| `S1` | **DeepSeek-V4.1-Flash-1214 (Q2)** | `antirez/deepseek-v4.1-flash-gguf` (`340.6 GiB`) | `ds4 3ac9b79` (`--ssd-streaming`) | `97.9 GiB` RAM + SSD | `18.6` (2K) / `17.4` (4K) steady · `110–183` prefill · `15.5` coding pass (`exit 0`) | Strong single-stream steady decode & prefill; solo offline sessions |
| `S1b` | **DeepSeek-V4.1-Flash-1214 (`GSQ-RCO IQ2_XXS`)** | `ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF` (`129.3 GiB` + `103.0 GiB` Engram) | `GPUStack Genie v0.9.0 / v0.11.1` (`MoeSlotPool`) | **`77.3 GiB` UMA** + NVMe | **`17.6` (`17.3` v0.11.1)** codegen · `10.9` edit · **`22.5` (`22.0` v0.11.1) (4×)** | **Fastest 4× 552B offload on M2 Ultra** & lowest RAM; `v0.11.1` holds parity with `v0.9.0` |
| `S7` | **Swift-Qwen4-35B (`oQ4e` / `oQ8e`) + `DFlash2`** | `scottlowry/Swift-Qwen4-35B-A3B-oQ4e-mtp` + `RadixArk/Qwen4-35B-A3B-Dflash2` | **`OXIL v0.3.14`** (Metal Direct + TQ4, MLX `0.33.0`) | Resident RAM | `100.0` (MTP) → **`139.6`** (`DFlash2`) codegen · **`271.2` edit** · `131.9` (4×) | **Fastest single-stream Qwen4 code-edit (`271.2` tok/s)**; `Qwen4-oQ8e + DFlash2` hits `125.7 / 261.2 edit / 134.8 4×` (needs MLX `0.33.0`) |
| `S8` | **`gbx-lm v0.8.14`** (Mistral 5 / Glimmer-1.5) | `NemoChonk-Nano-95B-oQ4e-mtp` / `Muse-Glimmer-1.5-oQ6e` | `gbx-lm v0.8.14` | — | Load failures on both checkpoints | Fails on Mistral 5 MTP `qkv_proj` shape `(4608,768)` and Glimmer-1.5 `concatenate` shape mismatch |
| `S6` | **Hy4.1-flash `FITQ2-3.05bpw` (220B MoE)** | `cglab-org/Hy4.1-flash-FITQ2-3.05bpw` (`83.6 GiB`, 100% RAM) | `WarpGrid` (Metal 4.0, **DFly2.1 `k=3`**) | `83.6 GiB` disk (`109.5` peak RSS) | `15.2` (`k=0`) → `20.2` (`k=3`) codegen · **`28.0` edit** · `28.7` (4×) | DFly2.1 works on M2, but Metal 4 FITQ2 kernels are M5-tuned; trails `oMLX` 4× (`52.3`) |
| `S2` | **DeepSeek-V4.1-Flash-1017 (Q2)** | `antirez/deepseek-v4.1-flash-gguf` (`341 GiB`) | `ds4 68112aa` (`--ssd-streaming`) | `97.9 GiB` RAM + SSD | `9.2 → 15.3` steady · `73–82` prefill | Superseded by `1214` (`S1`) |
| `S3` | **Mistral 5 NemoChonk Nano (MXFP4)** | `antirez/mistral-5-nano-gguf` (`54.5 GiB`) | `ds4 3ac9b79 / 18495dc` (resident) | `52.3–52.6 GiB` RAM | `54.0` (`2K`) / `42.8` (`4K`) raw (`18495dc`, `1,016–1,062` pp) · `59.5–63.0` w/ MTP (`3ac9b79`) | `18495dc` (`#1465`) lifts prefill to `>1K` tok/s; decode still trails `oMLX 0.8.10rc1` (`88.9`) & `Genie v0.11.1` (`74.1`) |
| `S3b` | **Mistral 5 NemoChonk Nano (`oQ4e-mtp`)** | `mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp` | `GPUStack Genie v0.9.0 / v0.11.1` (native MTP) | `53.1–57.6 GiB` RAM | **`74.1` (`+10.2%` v0.11.1)** codegen · **`99.8`** edit · `131.0` (4×) tok/s | `v0.11.1` closes gap to `oMLX 0.8.9`, though `oMLX 0.8.10rc1` jumped ahead to `88.9 / 173.4 / 176.8` |
| `S4` | **Mistral 5 NemoChonk Flash (422B Q2)** | `antirez/mistral-5-flash-gguf` (`147.4 GiB`) | `ds4 3ac9b79 / 18495dc` (`--ssd-streaming`) | `97.8 GiB` RAM + SSD | **`15.4–16.2` tg (`15.9–16.8` steady, `+16.7%` on `18495dc`)** · **`275.6` 4K pp** | Tested (`EXP-002`/`EXP-013`); `18495dc` (`#1465`) lifts 2K/4K streaming decode & prefill |
| `S5` | **Fermion Neutrino-2 (26.4B looped)** | `FermionResearch/Neutrino-2` (`4.84 GB`) + Draft (`131 MB`) | `fermion-research 0.3.7` | **`5.5 GiB` RAM** | `38.2` raw · `70.5` codegen · `80.4` edit · `59.7` math | Promising footprint/quality; Metal 4 kernels not yet M2-optimized — **watch HF for MLX port** |

---

## OpenEvals Local LLM Leaderboard Cross-Check (2026-12-26)

Snapshot pulled from `OpenEvals/local-llm-leaderboard` (`index.json` 94 rows, `tb41.json` 70 rows; Intelligence Index = 50% DeepSWE-113 + 50% Terminal-Bench 2.1):

| Model (top evaluated quant per family) | Index | DeepSWE | TB 2.1 | TB 4.1 | Status on M2 Ultra 128 GB |
|---|---:|---:|---:|---:|---|
| **DeepSeek-V4.1-Flash** (`UD-Q2_K_XL` / `UD-IQ2_XXS`) | **81.4 / 77.7** | 79.5 / 75.2 | 83.3 / 80.1 | **46.9** (FP8) | Tested via **`ds4`** (`S1`, `17.4–18.6` tok/s) & **`oMLX 0.8.9`** (`M7b`, `13.5–16.8` tok/s) |
| **NemoChonk-Nano-95B-A7B** (`UD-Q4_K_XL` / `UD-Q8_K_XL`) | **75.9 / 75.4** | 67.0 / 66.7 | 84.8 / 84.1 | **40.8** (MXFP4) | Tested via **`oMLX`** (`M4`, `75.2–151.1`), **`Genie`** (`S3b`, `67.2–134.7`), **`ds4`** (`S3`) |
| **Muse-Glimmer-1.5-30B** (`Q8_0` / `NVFP4`) | **75.3** | 69.2 | 81.4 | **32.0** (NVFP4) | Tested 4/6/8-bit (`M2`/`M2b`/`M3`); #1 on our local coding suite (`95.7–97.0%` HE, `93.3–96.7%` LCB) |
| **Hy4.1-flash** (`INT4`, 220B MoE + Engram) | **71.8** | 70.0 | 73.6 | — | Tested (`M7`, `24.8` single / `52.3` 4× raw w/ Engram SSD offload; watching `oMLX PR #7000` DFly2.1) |
| **GLM-5.4** (`MXFP8`, `glm_loop`, 727 GiB) | **68.7** | 58.5 | 78.8 | **30.0** | Watch (`glm_loop` not yet in `oMLX 0.8.9` or `ds4`; 221–399 GiB MLX quants) |
| **Qwen3.8-Flash-Next** (`UD-Q4_K_XL`) | **68.0** | 59.8 | 76.1 | 10.2 | Tested (`M6`, `96.5–117.9` tok/s w/ PLE SSD offload) |
| **Qwen4-35B-A3B / ThinkingCap** (`NVFP4 xhigh`) | **63.5** | 53.2 | 73.9 | 12.2 / 10.4 | Daily driver (`M1`, `147.3–221.0` tok/s, `95.7%` HE / `90.0%` LCB) |
| **Loyal-Puli-1.5-30B** (Ternary Glimmer) | 17.1 | 3.5 | 30.7 | — | Skipped (severe ternary accuracy collapse vs full Glimmer `75.3`) |

---

## Graveyard / Skipped & Broken Checkpoints

Checkpoints and model families tested (or pre-flight vetted) on M2 Ultra 128 GB that failed to load, hit runtime incompatibilities, or are blocked on missing architecture support. Logged here with exact failure modes and re-test triggers so future sweeps and automated scouts do not re-pull them prematurely.

| Hugging Face Repo | Size | Status | Runtime(s) Tested | Exact Failure Mode / Skip Reason | Replacement / Re-Test Trigger |
|---|---:|---|---|---|---|
| `ziemkowski/Hy4.1-flash-oQ4e-mtp` | `123.5 GiB` | **Broken / Deleted (`0.8.9`)** | `oMLX 0.8.9`, `Genie v0.9.0` | `oMLX 0.8.9` strict weight loader rejects `17` unexpected `language_model.dfly.logit_correction.*` tensors even with `mtp_enabled: false`. `Genie v0.9.0` rejects `group_size=32` Engram quant (`expected 64`). | **Working now:** `Xylolabs/Hy4.1-flash-MLX-4bit` (`0` dfly keys, `86.1 GiB` RAM w/ Engram offload). **Update (2027-01-02):** `jundot/omlx#7000` (`patches/hy_v4/dfly.py`) **LANDED** in `oMLX 0.8.10rc1 (HEAD-edc6dcf)` — ready to re-pull & retest. |
| `Jundot/NemoChonk-Flash-422B-A24B-Preview-oQ3.5h-mtp` | `208.0 GiB` | **Broken / Deleted (`0.8.9`)** | `oMLX 0.8.9`, `Genie v0.9.0` | Uses Trellis `tq_words` expert tensors (`routed_expert_up_proj.tq_words`); `oMLX 0.8.9`'s `mistral_large5` MoE expert offload requires affine `switch_mlp.w1.weight`. `Genie v0.9.0` rejects `Flash-422B`'s non-null `text_config.linear_decay_lower_bound`. | **Working now:** affine `mlx-community/NemoChonk-Flash-422B-A24B-Preview-oQ4e-mtp` (`oMLX`) or `antirez/mistral-5-flash-gguf` (`ds4 18495dc`). **Update (2027-01-02):** **`jundot/omlx#6928`** Trellis offload **LANDED** in `oMLX 0.8.10rc1 (HEAD-edc6dcf)`. |
| `ddalcu/Qwen3.8-Flash-Next-MLX-Serve-iQ-MLX-4.7bpw` | `65.3 GiB` | **Broken / Deleted** | `oMLX 0.8.9` | Load fails with `Missing 128 parameters: language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.{0..127}.weight`. | **Working now:** `Jundot/Qwen3.8-Flash-Next-oQ4e-mtp` (`70.9 GiB` RAM w/ PLE SSD offload, `96.5–117.9` tok/s). **Re-test:** after open **`jundot/omlx#6946`** (fixes `ngram_embedding.shards` / `#6908`). |
| `Sauhard74/GLM-5.3-Flash-sauhard-MLX` | `71.8 GiB` | **Broken / Deleted** | `oMLX 0.8.9` | Load fails with `Received 406 parameters not in model` (`gate_up_proj`, `fbg_a_proj`, `qkv_conv.conv.weight` — incompatible with `oMLX`'s `glm5_next` tensor layout). | Do not re-pull unless re-converted to upstream `mlx-vlm` `glm5_next` layout. |
| `zai-org/GLM-5.4` (+ MLX quants) | `221–727 GiB` | **Skipped (Watch)** | `oMLX 0.8.9`, `ds4 3ac9b79` | Architecture `glm_loop` is not yet implemented in `oMLX` (`mlx_lm`/`mlx_vlm`) or `ds4`; 4-bit MLX (`393–399 GiB`) and 2.5-bit (`221 GiB`) exceed `128 GiB` RAM without SSD expert offload. | **Re-test:** when `glm_loop` + MoE SSD offload lands in `oMLX`, `Genie`, or `ds4`. |
| `inclusionAI/Ling-3.3-flash` (+ MLX quants) | `240–528 GiB` | **Skipped (Watch)** | `oMLX 0.8.9` | `bailing_moe_v3_vl` was merged in `jundot/omlx#6362`, but **Ling 3.3** failed on `layer_group_size` + CSA attention in `0.8.9`. | **Update (2027-01-02):** **`jundot/omlx#7096` + `#7450`** (`bailing_hybrid` + `moe_offload_compat.py`) **LANDED** in `oMLX 0.8.10rc1 (HEAD-edc6dcf)` — ready for a 2/3-bit MLX offload retest. |
| `rbourgeat/Agnes-3.1-Pro-oQ4e` | `110.0 GiB` | **Skipped (Watch)** | Pre-flight vetted | `model_type=agnes_pro` (`jundot/omlx#7386` closed unmerged) and `110.03 GiB` weights leave `<2 GiB` headroom under the `112 GiB` M2 Ultra GPU wired cap. | **Working now:** `McG-221/Agnes-3.1-Flash-oQ6e-fp16-mtp` (`48.3 GiB`, `144.2` tok/s). **Re-test:** merged `agnes_pro` + offload or `<=85 GiB` quant. |
| `oracomputing/Muse-Glimmer-1.5-30B-Ora-1.9bpw-OR` | `7.8 GiB` | **Skipped** | Pre-flight vetted | CUDA/EXL3-only format; no Apple Silicon MLX or GGUF runtime support. | **Working now:** `PokeBench/Muse-Glimmer-1.5-30B-oQe-9.2G-MLX` (`10.9 GiB` RAM, `86.7%` LCB). |
| `LoyalAI/Loyal-Puli-1.5-30B` | `6.4 GiB` | **Skipped** | Pre-flight vetted | Ternary Muse-Glimmer-1.5 build; OpenEvals scored `17.1` Index (`3.5` DeepSWE / `30.7` TB21) vs `75.3` for full Glimmer — severe quality collapse; CUDA/Triton focus. | Superseded on `128 GiB` by our 4/6/8-bit `Muse-Glimmer-1.5-30B` MLX builds (`95.7–97.0%` HE). |
