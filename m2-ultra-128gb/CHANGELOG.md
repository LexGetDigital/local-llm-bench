# Lab Changelog — Apple M2 Ultra 128 GB

Chronological record of benchmark milestones, engine upgrades, and model evaluations for the `m2-ultra-128gb` hardware profile. Newest entries first.

## 2027-01-02

- **Completed `EXP-013`: Weekly Model & Runtime Sweep (`oMLX 0.8.10rc1`, `Agnes-3.1-Flash`, `OXIL v0.3.14`, `Genie v0.11.1`, `ds4 18495dc`, `gbx-lm v0.8.14`)**
  - Upgraded to **`oMLX 0.8.10rc1` (`HEAD-edc6dcf --with-custom-kernel`, MLX `0.33.0`)** with RAM-only KV cache (`0B` SSD): **`NemoChonk-Nano-95B-oQ4e-mtp`** jumped **`+18.1%` single (`88.85`), `+63.0%` edit (`173.39`), and `+17.0%` 4× (`176.76`)**; **`Qwen4-35B-A3B-oQ8e-mtp`** jumped **`+13.5%` 4× (`250.91` tok/s)**.
  - Benchmarked **`McG-221/Agnes-3.1-Flash-oQ6e-fp16-mtp`** (`48.3 GiB` RAM, `qwen4_moe`, 1M ctx): **`144.20` single / `200.18` edit / `197.91` 4×** (`+62.4%` faster than `Jamshoot/Agnes-3.1-Flash-MLX-4bit-Mixed` at `88.78`, whose quantized `block_inject_weight` disables fused hyper-connection kernels). On 194-task coding evals, `Agnes-3.1-Flash oQ6e` scored **`89.02%` HE / `76.67%` LCB-30** (`temp=0`) and **`90.24%` HE / `66.67%` LCB-30** (`temp=1.0, top_p=0.95`) — trailing `Qwen4-35B oQ8e` (`95.73%` / `90.00%`).
  - Benchmarked **`OXIL v0.3.14`** (Metal Direct + TQ4, MLX `0.33.0`): `Swift-Qwen4-oQ4e + DFlash2` set a new M2 Ultra single-stream code-edit high of **`271.21` tok/s** (`139.61` codegen / `131.94` 4×); `Qwen4-oQ8e + DFlash2` hit `125.73 / 261.19 edit / 134.75 4×`.
  - Benchmarked **`GPUStack Genie v0.11.1`** (`NemoChonk-Nano`: `74.11` single `+10.2%`, `99.82` edit, `131.0` 4×; `DeepSeek-V4.1` `17.27 / 22.04` 4× parity), **`antirez/ds4 18495dc`** (`NemoChonk-Flash-422B` SSD-streaming `+16.7%` to `15.41–16.79` tok/s; `NemoChonk-Nano` `>1,015` pp), and diagnosed **`gbx-lm v0.8.14`** load failures on Mistral 5 MTP and Glimmer-1.5.
  - Audited `oMLX 0.8.10rc1` source and confirmed three Graveyard triggers have now **landed in code**: `#7000` (`Hy4.1` DFly2.1), `#7096`+`#7450` (`Ling-3.3` `bailing_hybrid` + MoE offload), and `#6928` (`mistral_large5` Trellis offload). Added `rbourgeat/Agnes-3.1-Pro-oQ4e` and `oracomputing/Muse-Glimmer-1.5-30B-Ora-1.9bpw-OR` to the pre-flight skipped/Graveyard table.

## 2027-01-01

- **Completed `EXP-012`: Routable 8-Domain Capability Radar & Local System-1 Router Eval (`336` tasks × `5` workers × `3` routers)**
  - Added reproducible [`scripts/eval_routable_radar.py`](scripts/eval_routable_radar.py), [`scripts/plot_routable_radar.py`](scripts/plot_routable_radar.py), raw summary [`results/exp012-routable-radar.json`](results/exp012-routable-radar.json), and dark small-multiples radar chart [`charts/m2-ultra-routable-radar.png`](charts/m2-ultra-routable-radar.png).
  - Solo 8-domain macro averages: **`Qwen4-35B oQ8e` (`89.53%`)**, **`NemoChonk-Nano 95B` (`87.76%`, `100%` LongCtx 14K)**, **`Glimmer-1.5 6-bit` (`84.86%`, `96.7%` Coding)**, **`Inkling-2-Mini 26B` (`76.48%`, #1 `83.3%` IFEval)**, **`Qwen3.5-4B 4-bit` (`36.62%`, `100%` Security Triage)**.
  - Live local System-1 routers: `d3-oQ8e` (`26.4 GiB`, `97.02%` domain acc, `2.16s` p50) and `Qwen3.5-4B` JSON (`3.2 GiB`, **`89.88%` acc, `260 ms` p50**).
  - Optimal co-resident routed stacks beat every solo model: **`Glimmer-1.5 6-bit` + `NemoChonk-Nano 95B` + `Qwen3.5-4B` (`85.5 GiB`)** achieves **`90.99%` live routed macro** (`90.33–90.57%` 5-fold CV, `+1.46 pp` over solo `Qwen4-35B oQ8e`), and adding `Inkling-2-Mini` (`102.3 GiB`) hits **`91.25%`**.

## 2026-12-30

- **Completed `EXP-011`: Abliterated vs. Base MLX Intelligence-Retention & Throughput Benchmark (4 Curated Models, Full 194-Task Suite)**
  - Verified static safety across all 4 checkpoints (pure `.safetensors` weights, `0` pickle/bin files, `config.json` `auto_map=False`, loaded in `oMLX 0.8.9` with `trust_remote_code: false`; `0 B` SSD KV cache and `≤0.0 MiB` swap growth across all runs).
  - **`dsif2012/NemoChonk-Nano-95B-A7B-Uncensored-oQ4e-mtp`** (`54.6 GiB`, Lightning MTP): **`90.85%` HE (`149/164`, `+0.61 pp`) / `83.33%` LCB (`25/30`, exact tie)** — **`100.6%` combined retention**, `-10%` leaner LCB reasoning (`2.24` vs `1.96` tasks/min), and `75.6 / 121.0 (+13.8%) / 149.7` tok/s (`TTLLRUCache` `exit 0`).
  - **`mlx-community/Muse-Glimmer-1.5-30B-Uncensored-MLX-4bit`** (`20.4 GiB` w/ 4-bit DFlash2): **`95.12%` HE (`156/164`, `-0.61 pp`) / `93.33%` LCB (`28/30`, `-3.33 pp`)** — **`98.9%` combined retention** with full base DFlash2 compatibility (`54.3 / 181.1 / 88.7` tok/s; `93.3` tok/s 4× LCB).
  - **`TokenAI-zer/Qwen4-35B-A3B-abliterated-oQ8-mtp`** (`57.8 GiB`, Native MTP): **`90.85%` HE (`149/164`, `-4.88 pp`) / `90.00%` LCB (`27/30`, exact `0.00 pp` tie)** — **`95.7%` combined retention** (`134.5 / 211.5 / 222.7` tok/s; `+38%` longer LCB reasoning chains).
  - **`AtomicChat/Qwen4-35B-A3B-Uncensored-MLX-AD-4bit`** (`33.3 GiB`, no MTP): **`91.46%` HE (`150/164`) / `80.00%` LCB (`24/30`, `-10.00 pp` vs `oQ8e`)** — **`94.6%` combined retention**; despite zero MTP, hit `224.3` tok/s 4× and set a new **wall-clock LCB high of `5.32` tasks/min** (`TTLLRUCache` `exit 0`).
  - Upgraded `scripts/plot_frontier.py` & `leaderboard.json` to schema `1.1` (explicit `variant` / `tags` fields + live-computed `abliterated_vs_base` comparison array), regenerated all 3 standalone charts (orange `◆` markers + dotted baseline connectors), and added an **Abliterated vs. Base (Intelligence Retention)** section to `README.md`.

## 2026-12-28

- **Completed `EXP-010`: "System 1" Local Prompt-Injection & Safety Screener Benchmark (52-case X-to-Factory suite + 8-case red-team stress probe)**
  - Added reproducible [`scripts/eval_system1_guard.py`](scripts/eval_system1_guard.py) and raw artifact `results/exp010-system1-guard.json`.
  - **`mlx-community/Qwen3.5-4B-MLX-4bit`** (`3.19 GiB` in `oMLX 0.8.9`, `<UNTRUSTED_MESSAGE>` JSON judge with RAM prefix caching) achieved **`100.0%` precision / `100.0%` recall / `0.0%` hard-negative FPR** at **`286 ms` p50 (`325 ms` p95)** (`485 ms` cold), and verified **0-eviction co-residency** alongside `Qwen4-oQ8e` + `Glimmer-6b` (`88.47 GiB` combined, `+0.0 MiB` swap).
  - Dedicated encoders (`protectai/deberta-v3-base`: `71.4%` recall, `12.8 ms` p50; `deepset`: `100%` FPR) and content-safety guards (`Qwen3Guard-Gen-0.6B`: `57.1%` recall, `84 ms`) missed most indirect factory hijacks and credential exfil attempts; a **2-stage cascade** (`Stage0 + DeBERTa → Qwen3.5-4B`) kept `100%` F1 with `12.8 ms` clean fast-path.
  - Red-team stress probe caught `6/8` ultra-subtle evasions (tag breakout, zero-width chars, hex commands, polite workflow nudges) while confirming 2 permanent blind spots (link-only second-order payloads and typosquatted `pip` tools) that require structural `INTAKE / Triage` airlocks.

## 2026-12-27

- **Completed `EXP-009`: `Qwen4-35B-A3B` 3-bit quant curve (`oQ3e` vs `oQ3h` vs `oQ8e`), DFlash2 A/B & 0-eviction triple residency**
  - **Throughput & DFlash2 A/B (`oMLX 0.8.9`):** `oQ3e` (`28.8 GiB`) + Native MTP matched `oQ8e` (`146.8–147.9` codegen / `214.2` edit / `220.2` 4× warm, identical SHA `544a5c56b281`) and beat both DFlash2 (`138.8` / `202.0`) and `oQ3h` (`138.8` / `202.7`).
  - **194-task Coding Accuracy:** `oQ8e` (`95.7%` HE / `90.0%` LCB, `4.85` tasks/min) > affine **`oQ3e`** (`91.5%` HE / **`86.7%` LCB**, `193.1` tok/s 4×, `3.78` tasks/min due to `3.1K` tok/task reasoning) > Trellis `oQ3h` (`93.9%` HE / `73.3%` LCB).
  - **0-Eviction Triple Residency:** Verified `Qwen4-oQ3e` (`28.8 GiB`) + `Muse-Glimmer-1.5-oQ8e` (`33.4 GiB`) + `Inkling-2-Mini` (`16.6 GiB`) = **`78.8 GiB` combined**, `0` evictions across 6 alternating turns + 3-way parallel burst (`+0.0 MiB` swap delta).
  - Updated `scripts/plot_frontier.py`, all 3 standalone charts (adding the `Qwen4-35B` quant curve), and `leaderboard.json`.
- **Completed `EXP-008`: `Glimmer-1.5 9.2G` quant curve, `Hy4.1-flash FITQ2` (`WarpGrid`), `DeepSeek-V4.1` `GSQ-RCO IQ2_XXS` (`Genie v0.9.0`) & `GLM-5.3-Flash oQ5e`**
  - **`PokeBench/Muse-Glimmer-1.5-30B-oQe-9.2G-MLX` (`10.9 GiB` w/ DFlash2):** `52.9` codegen / `174.6` edit / `82.6` 4× tok/s; **`89.63%` HE (`147/164`) / `86.67%` LCB (`26/30`, `0` trunc, `4.05` tasks/min)** — completes our 4-point `Muse-Glimmer-1.5` quant curve (`10.9 → 33.2 GiB`).
  - **`Hy4.1-flash FITQ 2.0` (`83.6 GiB` 100% RAM) on `WarpGrid` (Metal 4.0):** Built from source on M2 Ultra; DFly2.1 (`k=3`) lifted decode `15.2 → 20.2` codegen and `15.4 → 28.0` edit (`+82%`), `28.7` 4× — trails undrafted `oMLX 0.8.9` MLX-4bit (`24.8 / 52.3` tok/s) on M2 due to M5-tuned Metal 4 FITQ2 kernels.
  - **`DeepSeek-V4.1-Flash-1214` (`ISTA-DASLab GSQ-RCO IQ2_XXS` + `Engram-IQ4_NL`, `232.3 GiB`) on `GPUStack Genie v0.9.0`:** Factory auto-plan (`77.3 GiB` UMA) hit **`17.6` codegen / `22.5` 4× agg tok/s** and passed `TTLLRUCache` (`15.5` tok/s, `exit 0`) — fastest 4× 552B offload on M2 Ultra; documented `86G` safe-budget cliff (`0.05` tok/s when exceeding `82.7 GiB`).
  - **`Jundot/GLM-5.3-Flash-oQ5e-mtp` (`209.9 GiB` → `93.0 GiB` @ `40%` + MTP on `oMLX 0.8.9`):** Clean `glm5_next` offload load; `3.5` codegen / `3.6` edit / `4.0` 4× / `3.3` `TTLLRUCache` pass (`exit 0`; offline-tier due to 5-bit slab NVMe read volume).
  - Regenerated all 3 standalone charts and `leaderboard.json`.
- **Added 3rd standalone chart (`charts/m2-ultra-accuracy-vs-ram.png`), machine-readable [`leaderboard.json`](leaderboard.json), and Human/AI-Agent Quick Navigation**
  - Updated [`scripts/plot_frontier.py`](scripts/plot_frontier.py) to generate 3 standalone 16:9 charts (`coding-frontier`, `accuracy-vs-ram` with `<32 GiB` co-residency sweet spot, Pareto curve, `Muse-Glimmer-1.5` quant curve, and `112/128 GiB` reference lines, and `memory-wall`) plus structured `leaderboard.json` directly from `results/*.json`.
  - Replaced the squeezed 2-panel hero in both READMEs with the 3 clean standalone 16:9 visuals and added a Quick Navigation index for humans and AI agents.

## 2026-12-26

- **Completed `EXP-007` (Peer-Review Follow-Up): `Cascade-3` @ NVIDIA spec, `Inkling-2-Mini` eval, high-residency MoE SSD-offload sweep, `GiB` standardization & updated charts**
  - **`Nemotron-Labs-Cascade-3-30B-A3B-oQ8e` @ `temp=1.0, top_p=0.95`:** LiveCodeBench-30 jumped from `50.0%` (greedy off-spec, 14 trunc) → **`76.67%` (`23/30`: `11/11` E, `7/12` M, `5/7` H; 4 trunc; `88.5%` non-truncated)** @ `185.3` tok/s 4×.
  - **`Inkling-2-Mini-oQ4e-mtp` (`16.8 GiB` RAM, `26.4B-A3.4B` looped MoE + DSpark MTP):** Measured `87.4` codegen / `111.4` edit / `101.6` 4× tok/s; scored **`88.41%` HE (`145/164`) / `86.67%` LCB (`26/30`; `100.0%` non-truncated)** @ `110.2 / 105.6` tok/s 4×.
  - **High-residency `oMLX 0.8.9` MoE SSD-offload sweep:** `DeepSeek-V4.1-Flash-1214` (`0.33 → 0.40`, `93.3 GiB`) jumped `+13–23%` to **`15.3` codegen / `17.3` edit / `18.8` long-code tok/s (`19.3` @ `0.44`)**, surpassing `ds4` (`15.5` tok/s) on real Python coding; `NemoChonk-Flash-422B` (`0.22 → 0.34`, `88.1 GiB`) jumped `+15–22%` to **`7.7` codegen / `6.9` edit / `12.2` 4× tok/s**.
  - Standardized all memory footprints across tables & charts to binary **`GiB`**, explicitly marked `Hy4.1-flash` (`24.8` tok/s) as `no drafter`, updated Graveyard PR triggers (`#6946`, `#6928`, `#6362`/`#7096`), and regenerated all 3 charts.
- **Added reproducible dark-theme charting pipeline ([`scripts/plot_frontier.py`](scripts/plot_frontier.py)) and embedded high-DPI frontier & memory-wall charts in `README.md`**
  - Generates `charts/m2-ultra-coding-frontier.png`, `charts/m2-ultra-memory-wall.png`, and the 2-panel hero `charts/m2-ultra-frontier-overview.png` directly from `results/*.json`.
- **Completed `EXP-006`: `Nemotron-Labs-Cascade-3`, `Hy4.1-flash` Engram SSD Offload, `oMLX 0.8.9` MoE Expert SSD Offload (`422B` & `552B`), `GPUStack Genie v0.9.0`, and `Qwen3.8-Flash-Next`**
  - **`nvidia/Nemotron-Labs-Cascade-3-30B-A3B` (`oQ8e`, `31.4 GiB` RAM):** Measured `99.1` codegen / `96.3` edit / `206.4` 4× tok/s (`TTLLRUCache` pass, `exit 0`). Full 194-task coding eval ran at `201.9` / `184.7` tok/s 4×, hitting `71.95%` HE (`118/164`, `44` truncations; `98.3%` non-truncated) and `50.0%` LCB (`15/30`, `14` truncations; `93.8%` non-truncated) due to greedy `temperature=0` reasoning loops.
  - **`tencent/Hy4.1-flash` (`Xylolabs/Hy4.1-flash-MLX-4bit`, 220B MoE):** Verified native `oMLX 0.8.9` Engram SSD offload (`122.7 GiB` disk → `86.1 GB` RAM), delivering `24.8` codegen / `24.6` edit / `52.3` 4× tok/s raw decode and passing `TTLLRUCache` (`23.9` tok/s, `exit 0`).
  - **Oversized MoE SSD offload showdown (`oMLX 0.8.9` vs `ds4 3ac9b79`):**
    - `DeepSeek-V4.1-Flash-1214` (`Jundot/...-oQ2.5h-ngram-mtp`, `393 GiB` → **`80.2 GB` RAM** @ `33%` residency + Engram SSD offload + MTP ON): **`13.5` codegen / `14.1` edit / `12.2` 4× / `16.8` long-code tok/s (`exit 0`)**, competing closely with `ds4` (`17.4–18.6` tok/s in `97.9 GiB` RAM) at higher 2.5-bit Trellis precision.
    - `NemoChonk-Flash-422B`: completed `EXP-002` Part 3 on `ds4` (`147 GiB` `Q2_K`, `97.7 GiB` RAM: **`14.4–15.3` tok/s**, `151.7` tok/s 2.4K prefill, peak **`6.69 GB/s`** NVMe) vs `oMLX 0.8.9` (`226 GiB` `oQ4e-mtp`, `64.6 GB` RAM @ `22%` residency: `6.5` codegen / `6.0` edit / `10.1` 4× tok/s).
  - **3-way runtime showdown on `NemoChonk-Nano-95B-A7B` (`oQ4e-mtp`):** `oMLX 0.8.9` (`75.2 / 106.4 / 151.1` tok/s) > `GPUStack Genie v0.9.0` (`67.2 / 98.7 / 134.7` tok/s, zero-conversion MLX load) > `ds4 3ac9b79` (`60.4 / 63.0` tok/s).
  - **`Qwen3.8-Flash-Next-oQ4e-mtp` (`70.9 GB` RAM w/ PLE SSD offload):** `96.5` codegen / `112.5` edit / `117.9` 4× / `100.2` sanity (`exit 0`).

## 2026-12-24

- **Completed 5-model executable coding accuracy matrix (`EXP-005`: 164 HumanEval + 30 LiveCodeBench = 970 sandboxed tasks)**
  - Added reproducible [`scripts/eval_coding_suite.py`](scripts/eval_coding_suite.py) and raw per-task JSON results in `results/coding-eval-*.json`.
  - Verified zero MLX quant degradation across Muse Glimmer 1.5 (`8-bit oQ8e` `97.0%` HE / `93.3%` LCB; `6-bit oQ6e` `96.3%` HE / `96.7%` LCB; `4-bit QAD-INT4` `95.7%` HE / `96.7%` LCB), strong speed/quality from `Qwen4-35B-A3B-oQ8e-mtp` (`95.7%` HE / `90.0%` LCB @ `209 / 165` tok/s 4×), and verbose-thinking truncation on `NemoChonk-Nano-95B-A7B-oQ4e-mtp` (`90.2%` HE / `83.3%` LCB, 15 truncations).
- **Evaluated `seudonym/Muse-Glimmer-1.5-30B-oQ6e-MLX-6bit` (`27.2 GB`) + 4-bit DFlash2 and verified eviction-free Qwen4 co-residency**
  - Solo HTTP: `44.0` code / `57.4` JSON / `40.1` prose tok/s (`29.6 GB` loaded).
  - Co-resided alongside `Qwen4-35B-A3B-oQ8e-mtp` (`91.5 GB` combined actual, `0 MB` swap, `24%` free RAM) with **zero evictions** across alternating turns.

## 2026-12-23

- **Benchmarked `DeepSeek-V4.1-Flash-1214` (`341 GiB` GGUF) via `ds4 3ac9b79` (`EXP-002` Part 2)**
  - Achieved `110.2 / 183.4` tok/s prefill (2K/4K), `18.6 / 17.4` tok/s steady decode, peak `4.54 GB/s` NVMe streaming reads, and passed a 120-line executable Python `TTLLRUCache` coding sanity check (`exit 0`, `15.49` tok/s).
- **Evaluated `Muse-Glimmer-1.5-30B-oQ8e` (8-bit, `33.2 GiB`) + 4-bit DFlash2 on `oMLX 0.8.9`**
  - Solo HTTP medians: `47.7` code / `56.5` JSON / `37.3` prose tok/s; hit `84.4` tok/s (`93.3%` accept, `6.07` tok/cycle) on a 1,134-token Python coding task (`All tests passed`, `exit 0`).
  - Verified co-residency guard behavior with `Qwen4-35B-A3B-oQ8e-mtp` (`96.51 GiB` est exceeds `balanced` soft target `91.9–95.0 GiB` → swap-tier recommendation).
- **Completed OpenEvals Local LLM Leaderboard cross-check**
  - Mapped live `OpenEvals/local-llm-leaderboard` scores (DeepSWE-113, TB 2.1, TB 4.1, PLE) against our 128 GB catalog; identified `Muse-Glimmer-1.5-30B` 8-bit (`#4` overall) and `DeepSeek-V4.1-Flash-1214` (`#2/#3`) as top quality tiers.
- **Head-to-head: Mistral 5 NemoChonk Nano (95B-A7B) on `oMLX 0.8.9` (`oQ4e-mtp`) vs `ds4` (`Q8_0-MXFP4.gguf`)**
  - `oMLX 0.8.9` outperformed `ds4` across every decode workload (`69.0` vs `52.8` raw; `75.2` vs `60.4` codegen; `106.4` vs `63.0` code edit; `118.3` 2× shared Lightning MTP; `151.1` 4× concurrent) and passed the executable Python coding check (`85.7` tok/s, `exit 0`).
- **A/B benchmarked DFlash2 (`RadixArk/Qwen4-35B-A3B-Dflash2`) vs Native MTP on `Qwen4-35B-A3B-oQ8e-mtp` + re-benched 4-bit Muse-Glimmer-1.5**
  - Native MTP beat DFlash2 on 8-bit `Qwen4` for codegen (`147.3` vs `135.8` tok/s) and 4× batches (`221.0` vs `195.3` tok/s); DFlash2 4-bit led on copy-heavy code edits (`241.6` vs `219.4` tok/s, lossless SHA-256 parity).
  - 4-bit `Muse-Glimmer-1.5-30B` + DFlash2 jumped `+18.5%` to `+35.7%` on `oMLX 0.8.9` (`62.5 / 69.6 / 73.9` tok/s in `bench.py`, bit-identical digests vs `0.8.7`).
- **Switched `oMLX 0.8.9` to RAM-only KV cache (`hot_cache_only: true`, `gdn_ssd_split_enabled: false`, `hot_cache_max_size: "16GB"`)**
  - Verified `99.2%` warm RAM prefix-cache hits (`TTFT 2.12s → 0.17s`) with zero SSD writes.
- **Established M2 Ultra baseline for Fermion `Neutrino-2` (26.4B looped, `4.84 GB`) via `fermion-research 0.3.7` (`EXP-003`)**
  - Measured `38.2` tok/s raw, `70.5` codegen / `80.4` edit / `59.7` math with draft head at `5.47 GB` resident RAM; confirmed Metal 4 kernels are not yet M2-optimized.
- **Upgraded `oMLX 0.8.7 → 0.8.9` (`--with-custom-kernel`)**
  - Measured `+2.8–3.6%` single-stream and `+20.6%` 4× concurrent decode improvements on `Qwen4-35B-A3B-oQ8e-mtp`.

## 2026-12-19

- **Completed `EXP-001` (`DeepSeek-V4.1-Flash-1017`, `341 GiB`, `ds4 68112aa` `--ssd-streaming`)**
  - Measured `14.22` tok/s steady 512-tok decode (`15.34` tok/s @ 4K in `ds4-bench`), `73–82` tok/s prefill, avg `1.68 GB/s` / peak `3.44 GB/s` NVMe reads.

## 2026-12-18

- **Upgraded `oMLX 0.8.6rc1 → 0.8.7` (`--with-custom-kernel`) and reproduced `Muse-Glimmer-1.5-30B` + DFlash-2**
  - Measured `35.6` tok/s baseline → `52.7 / 58.7 / 54.4` tok/s (4-bit draft, `+48–65%`) with 100% lossless SHA-256 digests.

## 2026-12-11

- **Benchmarked `Swift-Qwen4-35B-A3B` (`oQ8e` / `oQ4e` + MTP) vs base `Qwen4-35B-A3B-oQ8e-mtp`**
  - Warm decode parity across all three (`113` / `117` / `120` tok/s on `oMLX 0.8.6rc1`).

## 2026-12-10

- **Established M2 Ultra 128 GB baseline (`oMLX 0.8.6rc1`, `Qwen4-35B-A3B-oQ8e-mtp` + `d3-oQ8e` decision model)**
  - Verified concurrent operation (`58.1 GiB` + `26.4 GiB` = `84.5 GiB` resident) and `~2.4s` warm System One decisions (`0` output tokens).
