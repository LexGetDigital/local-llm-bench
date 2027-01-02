# Apple M2 Ultra 128 GiB Benchmarks

Benchmark results, model evaluations, and engine experiments on an **Apple M2 Ultra Mac Studio (60-core GPU, 128 GiB Unified Memory, ~800 GB/s memory bandwidth, 8 TB NVMe SSD)**.

## Quick Navigation (Humans & AI Agents)

- **Machine-readable index (AI agents):** [`leaderboard.json`](leaderboard.json) — complete coding accuracy, throughput, SSD-offload sweep, recommended stack, and Graveyard in one structured file.
- **Standalone 16:9 charts:** [1. Coding Frontier](charts/m2-ultra-coding-frontier.png) · [2. Accuracy vs. Resident RAM](charts/m2-ultra-accuracy-vs-ram.png) · [3. 128 GiB Memory Wall](charts/m2-ultra-memory-wall.png) · [4. Routable 8-Domain Radar (`EXP-012`)](charts/m2-ultra-routable-radar.png) (generated via [`scripts/plot_frontier.py`](scripts/plot_frontier.py) and [`scripts/plot_routable_radar.py`](scripts/plot_routable_radar.py)).
- **Docs & artifacts:** [Model Eval Matrix & Graveyard](MODEL_EVAL.md#graveyard--skipped--broken-checkpoints) · [Experiments (`EXP-001`–`EXP-013`)](EXPERIMENTS.md) · [Changelog](CHANGELOG.md) · [Raw `results/`](results/).

## Visual Highlights

**1. Coding Frontier — Accuracy vs. Wall-Clock Speed:** Compact ~`1.1–1.4K`-token reasoning lets `Muse-Glimmer-1.5` (4-bit `17.4 GiB`, `96.7%` LCB @ `4.34` tasks/min; abliterated 4-bit `20.4 GiB`, `93.3%` LCB @ `3.98` tasks/min; ultra-compact `9.2G` `10.9 GiB`, `86.7%` LCB @ `4.05` tasks/min) rival `Qwen4-35B` (`58.1 GiB`, `90.0%` LCB @ `4.85` tasks/min, with `Qwen4-35B AD-4b [Abl]` setting the raw wall-clock high at `5.32` tasks/min); `Agnes-3.1-Flash oQ6e` (`48.3 GiB`, `1M` ctx) reaches `144.2` tok/s single / `197.9` 4× on `oMLX 0.8.10rc1` but trails on LCB (`76.7%` greedy / `66.7%` `t=1.0`), and switching `Cascade-3` to `temp=1.0` lifts LCB from `50.0% → 76.7%`.

![Coding Frontier: LiveCodeBench-30 Accuracy vs. Effective Tasks/Min](charts/m2-ultra-coding-frontier.png)

**2. Accuracy vs. Resident RAM (GiB):** Our 4-point `Muse-Glimmer-1.5` quant curve (`10.9 → 17.4 → 27.5 → 33.2 GiB`) pins the Pareto knee at `9.2G` (`86.7%` LCB) and the quality peak at `4-bit` (`96.7%` LCB), orange diamonds (`◆`) track abliterated vs. base intelligence retention across all three families, and NVMe SSD offload pulls `220B–552B` checkpoints back inside `77–93 GiB` RAM.

![Accuracy vs. Resident RAM (GiB)](charts/m2-ultra-accuracy-vs-ram.png)

**3. Breaking the 128 GiB Memory Wall (26B → 552B):** Across `oMLX 0.8.9–0.8.10rc1`, `OXIL v0.3.14`, `Genie v0.11.1`, `WarpGrid`, and `ds4 18495dc`, `DeepSeek-V4.1-Flash 552B` hits `17.3–17.6 / 22.0–22.5 (4×)` tok/s on `Genie` (`77.3 GiB` UMA) and `15.3–18.8` tok/s on tuned `oMLX` (`93.3 GiB`, `40%` + MTP), while `NemoChonk-Flash 422B` jumps `+16.7%` to `15.4–16.8` tok/s on `ds4 18495dc`.

![Breaking the 128 GiB Memory Wall: Model Scale vs. Decode Speed](charts/m2-ultra-memory-wall.png)

**4. Routable 8-Domain Capability Radar (`EXP-012`, `336` Tasks × `5` Workers × `3` Live Local Routers):** Pairing co-resident specialists under a local `3.2 GiB` `Qwen3.5-4B` System-1 router (`89.9%` domain accuracy, `260 ms` p50) outperforms every solo model on M2 Ultra: **`Glimmer-1.5 6-bit` + `NemoChonk-Nano 95B` + `Qwen3.5-4B` (`85.5 GiB`)** hits **`90.99%` live routed macro** (`90.3–90.6%` 5-fold CV, `+1.46 pp` over solo `Qwen4-35B oQ8e`'s `89.53%`), and adding `Inkling-2-Mini 26B` (`102.3 GiB`) reaches **`91.25%`** (within `0.31 pp` of the `91.56%` oracle ceiling).

![Routable 8-Domain Capability Radar](charts/m2-ultra-routable-radar.png)

## Hardware & Runtime Profile

| Parameter | Configuration |
|---|---|
| **Chip** | Apple M2 Ultra (24-core CPU, 60-core GPU) |
| **Memory** | 128 GiB Unified Memory (~800 GB/s bandwidth; all memory figures below standardized in binary **`GiB`**) |
| **GPU Wired Limit** | 112 GiB (`iogpu.wired_limit_mb=114688`) |
| **Storage** | 8 TB Apple NVMe SSD (measured up to `6.69 GB/s` peak streaming reads) |
| **OS** | macOS 27.3 |
| **Primary Engine** | `oMLX 0.8.10rc1 (HEAD-edc6dcf)` / `0.8.9` (`--with-custom-kernel`, MLX `0.33.0`, RAM-only KV cache: `hot_cache_only: true`, `16 GiB`, native Engram & MoE Expert SSD offload) |
| **Secondary Engines** | `OXIL v0.3.14` (Metal Direct + TQ4 + DFlash2), `GPUStack Genie v0.11.1 / v0.9.0` (Rust/Metal), `WarpGrid` (C++20/Metal 4.0, FITQ 2.0), DwarfStar `ds4` (`18495dc / 3ac9b79`, Metal + `--ssd-streaming`), `fermion-research 0.3.7` (Metal 4) |

## Coding Accuracy Leaderboard (2026-12-24 – 2027-01-02, `oMLX 0.8.9–0.8.10rc1`, 4× Concurrency)

Evaluated sixteen local coding runs (twelve standard + four `abliterated` / `uncensored` MLX builds) across **194 sandboxed Python coding tasks** (`HumanEval` full 164 tasks @ `max_tokens=2048` + `LiveCodeBench` deterministic 30-task subset @ `max_tokens=16384`: 11 Easy, 12 Medium, 7 Hard; `X-oMLX-Cache: off`) using [`scripts/eval_coding_suite.py`](scripts/eval_coding_suite.py):

| Model & Sampling | Resident RAM | HumanEval (164) | LiveCodeBench (30) | LCB (E / M / H) | LCB Avg Tok/Task | 4× Eval Agg `tok/s` (HE / LCB) | Truncated (HE / LCB) |
|---|---:|---:|---:|---|---:|---:|---:|
| **`Muse-Glimmer-1.5-30B-oQ8e`** (8-bit + DFlash2, `temp=0`) | `33.2 GiB` | **`96.95%`** (`159/164`) | `93.33%` (`28/30`) | 11/11 · 12/12 · 5/7 | **`1,089`** | `59.6` / `69.0` | `0` / `0` |
| **`Muse-Glimmer-1.5-30B-oQ6e`** (6-bit + DFlash2, `temp=0`) | `27.5 GiB` | `96.34%` (`158/164`) | **`96.67%`** (`29/30`) | 11/11 · 12/12 · **6/7** | `1,243` | `63.5` / `71.2` | `0` / `0` |
| **`Muse-Glimmer-1.5-30B` (4-bit QAD + DFlash2, `temp=0`)** | `17.4 GiB` | `95.73%` (`157/164`) | **`96.67%`** (`29/30`) | 11/11 · 12/12 · **6/7** | `1,143` | `75.0` / `82.6` | `1` / `0` |
| **`Muse-Glimmer-1.5-30B-Uncensored`** `abliterated` (4-bit + DFlash2, `temp=0`) | `20.4 GiB` | `95.12%` (`156/164`) | `93.33%` (`28/30`) | 11/11 · 12/12 · 5/7 | `1,404` | `77.8` / `93.3` | `1` / `0` |
| **`Qwen4-35B-A3B-oQ8e-mtp`** (8-bit MoE + MTP, `temp=0`) | `58.1 GiB` | `95.73%` (`157/164`) | `90.00%` (`27/30`) | 11/11 · 11/12 · 5/7 | `2,036` | `209.4` / `164.6` | `2` / `2` |
| **`Qwen4-35B-A3B-abliterated-oQ8-mtp`** `abliterated` (8-bit MoE + MTP, `temp=0`) | `57.8 GiB` | `90.85%` (`149/164`) | **`90.00%`** (`27/30`) | 11/11 · 11/12 · 5/7 | `2,810` | `189.6` / `178.7` | `4` / `2` |
| **`Qwen4-35B-A3B-oQ3e-mtp`** (3-bit affine + MTP, `temp=0`) | `28.8 GiB` | `91.46%` (`150/164`) | **`86.67%`** (`26/30`) | **11/11** · 11/12 · 4/7 | `3,064` | **`210.6` / `193.1`** | `5` / `3` |
| **`Muse-Glimmer-1.5-30B-oQe-9.2G`** (~2.5bpw + DFlash2, `temp=0`) | **`10.9 GiB`** | `89.63%` (`147/164`) | **`86.67%`** (`26/30`) | **11/11** · 11/12 · 4/7 | `1,291` | `86.8` / `87.2` | `3` / `0` |
| **`Inkling-2-Mini-oQ4e-mtp`** (`26.4B-A3.4B` looped + MTP, `temp=1.0, top_p=0.95`) | `16.8 GiB` | `88.41%` (`145/164`) | **`86.67%`** (`26/30`) | **11/11** · 11/12 · 4/7 | `4,690` | `110.2` / `105.6` | `16` / `4` |
| **`NemoChonk-Nano-95B-A7B-Uncensored`** `abliterated` (`oQ4e-mtp`, `temp=0`) | `54.6 GiB` | `90.85%` (`149/164`) | `83.33%` (`25/30`) | **11/11** · 10/12 · 4/7 | `3,587` | `138.7` / `133.8` | `11` / `3` |
| **`NemoChonk-Nano-95B-A7B` (`oQ4e-mtp`, `temp=0`)** | `54.8 GiB` | `90.24%` (`148/164`) | `83.33%` (`25/30`) | 10/11 · 11/12 · 4/7 | `3,990` | `139.1` / `130.5` | `11` / `4` |
| **`Qwen4-35B-A3B-Uncensored-AD-4bit`** `abliterated` (4-bit MoE, no MTP, `temp=0`) | `33.3 GiB` | `91.46%` (`150/164`) | `80.00%` (`24/30`) | **11/11** · 10/12 · 3/7 | `2,038` | `187.5` / `180.7` | `4` / `1` |
| **`Nemotron-Labs-Cascade-3-30B-A3B`** (`oQ8e`, **`temp=1.0, top_p=0.95`**, NVIDIA spec) | `31.4 GiB` | `58.54%` (`96/164`)* | **`76.67%`** (`23/30`) | **11/11** · 7/12 · 5/7 | `7,487` | `200.4` / `185.3` | `63` / `4` |
| **`Agnes-3.1-Flash-oQ6e-fp16-mtp`** (6-bit MoE + MTP, `temp=0`, `oMLX 0.8.10rc1`) | `48.3 GiB` | `89.02%` (`146/164`) | `76.67%` (`23/30`) | **11/11** · 8/12 · 4/7 | `2,728` | `183.1` / `175.7` | `10` / `4` |
| **`Qwen4-35B-A3B-oQ3h-mtp`** (3-bit Trellis + MTP, `temp=0`) | `28.9 GiB` | `93.90%` (`154/164`) | `73.33%` (`22/30`) | 9/11 · 10/12 · 3/7 | `2,290` | `184.3` / `152.2` | `3` / `3` |
| `Agnes-3.1-Flash-oQ6e-fp16-mtp` (`temp=1.0, top_p=0.95`, model spec) | `48.3 GiB` | `90.24%` (`148/164`) | `66.67%` (`20/30`) | **11/11** · 7/12 · 2/7 | `2,871` | `181.7` / `155.5` | `8` / `4` |
| `Nemotron-Labs-Cascade-3-30B-A3B` (`oQ8e`, **`greedy temp=0, off-spec`**) | `31.4 GiB` | `71.95%` (`118/164`)* | `50.00%` (`15/30`)* | 9/11 · 5/12 · 1/7 | `9,719` | `201.9` / `184.7` | `44` / `14` |

*\*Sampling & token-cap note: Switching `Nemotron-Labs-Cascade-3-30B-A3B-oQ8e` from off-spec greedy `temp=0` to NVIDIA's recommended `temp=1.0, top_p=0.95` cut LCB truncations from `14 → 4` and lifted LiveCodeBench from `50.0% → 76.7%` (`11/11` Easy, `5/7` Hard; `23/26 = 88.5%` non-truncated). On HumanEval (`max_tokens=2048`), Cascade-3's verbose reasoning chain still overflowed `2,048` tokens on 63 tasks (`96/101 = 95.0%` non-truncated). `Inkling-2-Mini-oQ4e-mtp` (`16.8 GiB`) passed **`26/26` (`100.0%`)** of non-truncated LCB tasks and `145/148` (`98.0%`) of non-truncated HumanEval tasks.*

### Abliterated vs. Base (Intelligence Retention)

Weight-space refusal-direction orthogonalization (abliteration) is widely used to eliminate benign over-refusal in security, red-teaming, and creative-writing workflows, but poor ablation can quietly degrade reasoning or break speculative drafters. In [`EXP-011`](EXPERIMENTS.md#exp-011--abliterated-vs-base-mlx-intelligence-retention--throughput-benchmark-4-kept-models-194-task-suite), we ran four curated abliterated/uncensored MLX checkpoints through the **exact same 194-task coding suite and `bench_omlx_chat.py` throughput harness** as their paired standard baselines (`0 B` SSD KV cache, `+0.0 MiB` swap growth).

**Static safety verification (all 4 checkpoints):** Pure `.safetensors` weights (`0` `.bin`/`.pt`/`.pkl` files), `config.json` `auto_map=False`, and executed in `oMLX 0.8.9` with `trust_remote_code: false` (`TokenAI-zer/Qwen4-35B-A3B-abliterated-oQ8-mtp` ships the 4 upstream Qwen4 tokenizer/processor `.py` files, verified SHA-256 identical to `mlx-community/Qwen4-35B-A3B-oQ8e-mtp`, and is loaded with `trust_remote_code: false`).

| Abliterated Model (`abliterated` / `uncensored`) | Closest Standard Baseline | Resident RAM | HumanEval (Δ vs Base) | LiveCodeBench-30 (Δ vs Base) | Combined 194-Task Retention | Decode `1× / Edit / 4×` (tok/s) | Key Takeaway |
|---|---|---:|---:|---:|---:|---:|---|
| **`NemoChonk-Nano-95B-A7B-Uncensored-oQ4e-mtp`** (`dsif2012`) | `NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp` | `54.6 GiB` (vs `54.8`) | **`90.85%`** (**`+0.61 pp`**) | **`83.33%`** (`0.00 pp`) | **`100.6%`** (`174` vs `173/194`) | `75.6 / 121.0 / 149.7` | **Zero intelligence tax**; leaner reasoning (`3,587` vs `3,990` tok/task → `+14%` faster LCB wall-clock) & `+13.8%` faster code-edit |
| **`Muse-Glimmer-1.5-30B-Uncensored-MLX-4bit`** (`mlx-community`) | `Muse-Glimmer-1.5-30B-QAD-INT4` (+ DFlash2) | `20.4 GiB` (vs `17.4`) | **`95.12%`** (`-0.61 pp`) | **`93.33%`** (`-3.33 pp`) | **`98.9%`** (`184` vs `186/194`) | `54.3 / 181.1 / 88.7` | **Best compact abliterated coder** (`-1` HE, `-1` Hard LCB; ties 8-bit `oQ8e` base LCB); base 4-bit DFlash2 works cleanly (`181.1` edit, `93.3` 4× LCB) |
| **`Qwen4-35B-A3B-abliterated-oQ8-mtp`** (`TokenAI-zer`) | `Qwen4-35B-A3B-oQ8e-mtp` | `57.8 GiB` (vs `58.1`) | `90.85%` (`-4.88 pp`) | **`90.00%`** (**`0.00 pp`**) | **`95.7%`** (`176` vs `184/194`) | `134.5 / 211.5 / 222.7` | **100% LiveCodeBench parity** (exact `11/11 · 11/12 · 5/7` split); slightly higher verbosity (`+38%` LCB tokens, `-8.7%` 1× MTP speed) trims short-task HE |
| **`Qwen4-35B-A3B-Uncensored-MLX-AD-4bit`** (`AtomicChat`) | `Qwen4-35B-A3B-oQ8e-mtp` *(ref `oQ3e`: `91.5% / 86.7%`)* | `33.3 GiB` (vs `58.1`) | `91.46%` (`-4.27 pp`) | `80.00%` (`-10.00 pp`) | **`94.6%`** (`174` vs `184/194`) | `107.0 / 104.1 / 224.3` | **Fastest LCB wall-clock on leaderboard (`5.32` tasks/min, `224.3` 4× without MTP)**; compound 4-bit + abliteration costs `-10 pp` LCB Hard (`3/7` vs `5/7`) |

- **Precision protects hard reasoning under abliteration:** On `Qwen4-35B-A3B`, 8-bit `abliterated-oQ8` preserved **100% of LiveCodeBench accuracy (`27/30`, `5/7` Hard)**, whereas combining 4-bit quantization with abliteration (`AD-4bit`) dropped LCB to `80.0%` (`3/7` Hard). On 30B dense `Muse-Glimmer-1.5` and 95B MoE `NemoChonk-Nano`, 4-bit abliterated builds retained **`98.9%–100.6%`** of combined coding intelligence with full speculative-decoding compatibility (`DFlash2` and `Lightning MTP`).

- **No MLX quant degradation on Muse Glimmer 1.5:** All three builds (`4-bit QAD-INT4`, `6-bit oQ6e`, `8-bit oQ8e`) scored `95.7–97.0%` on HumanEval and `93.3–96.7%` on LiveCodeBench with ~`1.1–1.2K` tokens/task (3.5× more token-efficient than NemoChonk Nano and 6× more token-efficient than Cascade-3).
- **Eviction-free dual & triple residency verified:**
  - **Dual (`85.2 GiB` actual):** `Qwen4-35B-oQ8e` (`58.1 GiB`) + `Muse-Glimmer-1.5-oQ6e` (`27.5 GiB`) — `0` evictions, `0 MiB` swap, `24%` RAM free.
  - **Triple (`78.8 GiB` actual):** `Qwen4-35B-oQ3e` (`28.8 GiB`) + **8-bit** `Muse-Glimmer-1.5-oQ8e` (`33.4 GiB`) + `Inkling-2-Mini` (`16.6 GiB`) — **`0` evictions across 6 alternating turns + 3-way simultaneous parallel burst (`+0.0 MiB` swap delta)**!

## Headline Throughput Findings (2026-12-23 – 2026-12-30)

| Model | Engine & Speculation / Offload | Resident RAM | Single Codegen | Single Code Edit | 4× Concurrent Agg | Coding Sanity (`python3`) | Notes |
|---|---|---:|---:|---:|---:|---|---|
| **`Qwen4-35B-A3B-oQ8e-mtp`** | `oMLX 0.8.9` · Native MTP | `58.1 GiB` | **`147.3` tok/s** | **`219.4` tok/s** | **`221.0` tok/s** | `95.7%` HE / `90.0%` LCB | Daily driver; `+20.6%` 4× batch gain vs `0.8.7`; Native MTP beats DFlash2 on 8-bit `oQ8e` |
| `Qwen4-35B-A3B-oQ8e-mtp` | `oMLX 0.8.9` · DFlash2 4-bit | `57.8 GiB` | `135.8` tok/s | **`241.6` tok/s** | `195.3` tok/s | Lossless parity | Beats Native MTP on copy-heavy edits (`+10.1%`, peak `253.9`), trails on codegen & 4× |
| **`Qwen4-35B-A3B-abliterated-oQ8-mtp`** `abliterated` | `oMLX 0.8.9` · Native MTP | `57.8 GiB` | `134.5` tok/s | `211.5` tok/s | **`222.7` tok/s** | `90.9%` HE / **`90.0%` LCB** | Ties base `oQ8e` LCB (`27/30`) & 4× speed; `TTLLRUCache` trunc @ 2K (`exit 1`) |
| **`Qwen4-35B-A3B-Uncensored-AD-4bit`** `abliterated` | `oMLX 0.8.9` · Raw (no MTP) | `33.3 GiB` | `107.0` tok/s | `104.1` tok/s | **`224.3` tok/s** | **Pass (`exit 0`)** · `80.0%` LCB | Fastest 4× Qwen4 & fastest LCB wall-clock (`5.32` tasks/min) despite 0 MTP tensors |
| **`Qwen4-35B-A3B-oQ3e-mtp`** | `oMLX 0.8.9` · Native MTP | **`28.8 GiB`** | `146.8–147.9` tok/s | `214.2` tok/s | `220.2` (warm) | `91.5%` HE / `86.7%` LCB | Matches `oQ8e` speed at half RAM (identical edit SHA); unlocks **0-eviction triple residency (`78.8 GiB`)**; beats DFlash2 (`138.8`) & `oQ3h` (`73.3%` LCB) |
| `Qwen4-35B-A3B-oQ3h-mtp` | `oMLX 0.8.9` · Native MTP (Trellis) | `28.9 GiB` | `138.8` tok/s | `200.5` tok/s | `202.7` (warm) | `93.9%` HE / `73.3%` LCB | Trails `oQ3e` by `-13.3 pp` on LiveCodeBench and `-15–21%` on 4× eval throughput |
| **`Nemotron-Labs-Cascade-3-30B-A3B`** (`oQ8e`) | `oMLX 0.8.9` · Raw (`nemotron_h`) | `31.4 GiB` | `99.1` tok/s | `96.3` tok/s | `206.4` tok/s | **Pass (`exit 0`)** | `76.7%` LCB @ NVIDIA spec (`temp=1.0, top_p=0.95`); `50.0%` greedy off-spec |
| **`Qwen3.8-Flash-Next`** (`oQ4e-mtp`) | `oMLX 0.8.9` · MTP + PLE SSD offload | `70.9 GiB` | `96.5` tok/s | `112.5` tok/s | `117.9` tok/s | **Pass (`exit 0`)** | `qwen4_exp` (`105.3 GiB` est → `70.9 GiB` RAM); `100.2` tok/s on `TTLLRUCache` |
| **`Inkling-2-Mini`** (`oQ4e-mtp`, `26.4B-A3.4B`) | `oMLX 0.8.9` · Looped MoE + DSpark MTP | **`16.8 GiB`** | `87.4` tok/s | `111.4` tok/s | `101.6` tok/s (`116.9` peak) | `88.4%` HE / **`86.7%` LCB** | Co-resident sleeper (`100%` non-truncated LCB); always-thinking template |
| **`Muse-Glimmer-1.5-30B-oQ8e`** | `oMLX 0.8.9` · 4-bit DFlash2 | `33.2 GiB` | `47.7` tok/s (`84.4` long code) | `56.5` (JSON) | `69.0` (LCB 4×) | **`97.0%` HE** / `93.3%` LCB | Top HumanEval score on node; swap tier |
| **`Muse-Glimmer-1.5-30B-oQ6e`** | `oMLX 0.8.9` · 4-bit DFlash2 | `27.5 GiB` | `44.0` tok/s | `57.4` (JSON) | `71.2` (LCB 4×) | `96.3%` HE / **`96.7%` LCB** | **Co-resides eviction-free w/ Qwen4** (`85.2 GiB` actual combined, `0 MiB` swap) |
| **`Muse-Glimmer-1.5-30B` (4-bit)** | `oMLX 0.8.9` · 4-bit DFlash2 | `17.4 GiB` | `74.6` tok/s (`62.5` `bench.py`) | `72.3` (JSON) | `82.6` (LCB 4×) | `95.7%` HE / **`96.7%` LCB** | `+18.5%` to `+35.7%` faster on `0.8.9` (`#6913`) vs `0.8.7`; fastest Glimmer quant |
| **`Muse-Glimmer-1.5-30B-Uncensored` (4-bit)** `abliterated` | `oMLX 0.8.9` · 4-bit DFlash2 | `20.4 GiB` | `54.3` tok/s | **`181.1` tok/s** | `88.7` (`93.3` LCB) | `95.1%` HE / **`93.3%` LCB** | `98.9%` combined retention vs 4-bit base; base DFlash2 stays fast (`+12.9%` 4× LCB) |
| **`Muse-Glimmer-1.5-30B` (`oQe-9.2G`)** | `oMLX 0.8.9` · 4-bit DFlash2 | **`10.9 GiB`** | `52.9` tok/s | **`174.6` tok/s** | `82.6` (`87.2` LCB) | `89.6%` HE / **`86.7%` LCB** | Ultra-compact `<12 GiB` Pareto knee (`4.05` tasks/min, `0` LCB truncations) |
| **`NemoChonk-Nano-95B-A7B`** (`oQ4e-mtp`) | `oMLX 0.8.9` · Lightning MTP | `54.8 GiB` | **`75.2` tok/s** | **`106.4` tok/s** | **`151.1` tok/s** | **Pass (`exit 0`)** | Beats Genie (`+7–12%`) and `ds4` (`+25–69%`); 2× shared MTP hits `118.3` tok/s |
| **`NemoChonk-Nano-95B-A7B-Uncensored`** `abliterated` (`oQ4e-mtp`) | `oMLX 0.8.9` · Lightning MTP | `54.6 GiB` | `75.6` tok/s | **`121.0` tok/s** | `149.7` tok/s | **Pass (`exit 0`)** · `90.9% / 83.3%` | **`100.6%` retention** (`+0.6 pp` HE, tied LCB, `+13.8%` edit, `10%` leaner LCB tokens) |
| `NemoChonk-Nano-95B-A7B` (`oQ4e-mtp`) | `Genie v0.9.0` · Native MTP (`--no-expert-streaming`) | `53.1 GiB` | `67.2` tok/s | `98.7` tok/s | `134.7` tok/s | — | Zero-conversion MLX load; beats `ds4` decisively, trails `oMLX 0.8.9` by `~7–12%` |
| `NemoChonk-Nano-95B-A7B` (`MXFP4`) | `ds4 3ac9b79` · `--mtp` (`d1`) | `52.6 GiB` | `60.4` tok/s | `63.0` tok/s | — | — | `725` tok/s 2K prefill; superseded by `oMLX 0.8.9` & `Genie v0.9.0` |
| **`Hy4.1-flash`** (`MLX-4bit`, 220B MoE) | `oMLX 0.8.9` · Engram SSD offload (**no drafter**) | `86.1 GiB` (`122.7 GiB` disk) | **`24.8` tok/s** | `24.6` tok/s | **`52.3` tok/s** | **Pass (`exit 0`)** | OpenEvals #4 family (`71.8` Index); beats WarpGrid+DFly2.1 on codegen & 4× on M2 |
| `Hy4.1-flash` (`FITQ2-3.05bpw`, 220B) | `WarpGrid` (Metal 4.0) · **100% RAM + DFly2.1 (`k=3`)** | `83.6 GiB` disk (`109.5` peak RSS) | `20.2` tok/s (`15.2` `k=0`) | **`28.0` tok/s** (`+82%`) | `28.7` tok/s | `exit 1` (`26.1`) | DFly2.1 works on M2, but FITQ2 Metal 4 kernels are M5-tuned (trails `oMLX` 4×) |
| **`DeepSeek-V4.1-Flash-1214`** (`GSQ-RCO IQ2_XXS`) | **`Genie v0.9.0`** · `MoeSlotPool` (`68.4 GiB`) + NVMe Engram | **`77.3 GiB`** (`232.3 GiB` disk) | **`17.6` tok/s** (`ttft 0.86s`) | `10.9` (`14.4` warm) | **`22.5` tok/s** | **Pass (`exit 0`, `15.5`)** | **Fastest 4× 552B offload on M2 Ultra** (`~2×` faster 4× than `oMLX`, `~20 GiB` less RAM than `ds4`) |
| **`DeepSeek-V4.1-Flash-1214`** (`oQ2.5h-ngram-mtp`) | `oMLX 0.8.9` · Expert (**`40%`**) + Engram SSD offload + **MTP** | `93.3 GiB` (`392.9 GiB` disk) | `15.3` tok/s (**`18.8` long code**) | **`17.3` tok/s** | `12.2` (`@33%`) | **Pass (`exit 0`)** | Tuned `0.33→0.40` (`+13–23%`); **fastest single-stream Python coding (`18.8`; `19.3` @ `44%`)** w/ 2.5-bit Trellis |
| **`DeepSeek-V4.1-Flash-1214`** (`Q2` GGUF) | `ds4 3ac9b79` · `--ssd-streaming` | `97.9 GiB` (`340.6 GiB` GGUF) | **`17.4–18.6` tok/s** steady | `14.6` (512-tok essay) | — | **Pass (`exit 0`, `15.5`)** | OpenEvals #1 family (`81.4` Index); `110–183` tok/s prefill; peak `4.54 GB/s` NVMe |
| **`NemoChonk-Flash-422B`** (`Q2_K` GGUF) | `ds4 3ac9b79` · `--ssd-streaming` | `97.7 GiB` (`147.4 GiB` GGUF) | **`14.4–15.3` tok/s** | — | — | `15.3` tok/s | `151.7` tok/s 2.4K prefill; peak **`6.69 GB/s`** NVMe (`10,454` dynamic expert slots) |
| `NemoChonk-Flash-422B` (`oQ4e-mtp`) | `oMLX 0.8.9` · Expert SSD offload (**`34%`**, no MTP) | `88.1 GiB` (`226.2 GiB` disk) | `7.7` tok/s | `6.9` tok/s | `12.2` tok/s | Truncated @ 1K (`@22%`) | Tuned `0.22→0.34` (`+15–22%`); `ds4` `Q2_K` remains ~1.9× faster single-stream |
| **`GLM-5.3-Flash`** (`oQ5e-mtp`, 355B MoE) | `oMLX 0.8.9` · Expert (`40%`) + **MTP** | `93.0 GiB` (`209.9 GiB` disk) | `3.5` tok/s | `3.6` tok/s | `4.0` tok/s | **Pass (`exit 0`, `3.3`)** | Verified working `glm5_next` offload; 5-bit expert slabs saturate NVMe (~offline-tier on 128 GiB) |
| **`Neutrino-2`** (26.4B looped) | `fermion-research 0.3.7` · draft head | **`5.1 GiB`** | `70.5` tok/s (`38.2` raw) | `80.4` tok/s | — | Math pass (`59.7`) | Metal 4 runtime not yet M2-optimized (lags M5 Air); watching HF for MLX port |

## Key Operational Takeaways

1. **RAM-only KV cache (`hot_cache_only: true`) for SSD longevity:** Default oMLX SSD KV caching can accumulate tens of GBs quickly and generate heavy SSD write amplification during coding-agent loops. On 128 GB unified memory, switching to RAM-only KV cache avoids SSD wear while delivering `99.2%` warm prefix-cache hits (`TTFT 2.12s → 0.17s` on ~3.1K-token shared prefixes). **Important:** in `oMLX 0.8.9`, you must set all three keys together — `"hot_cache_only": true`, `"gdn_ssd_split_enabled": false`, and a nonzero `"hot_cache_max_size"` (e.g. `"16GB"`) — otherwise validation fails or KV blocks are silently dropped.
2. **Co-residency ceiling under `balanced` guard:** `Qwen4-35B-A3B-oQ8e-mtp` (`60.7 GiB` est) + `Muse-Glimmer-1.5-30B-oQ8e` (`35.8 GiB` est) = `96.5 GiB`, which sits just above the ~`92–95 GiB` balanced admission soft target and triggers eviction/reload thrashing on alternating turns. By contrast, both **6-bit** `Muse-Glimmer-1.5-30B-oQ6e` (`~90.4 GiB` est / `91.5 GB` actual combined, `0` evictions, `0 MB` swap) and **4-bit** `Muse-Glimmer-1.5-30B` (`~78 GiB` combined) co-reside smoothly alongside Qwen4 without eviction thrashing.
3. **Speculative decoding depends on target quantization:** On 8-bit `Qwen4-35B-A3B-oQ8e-mtp`, depth-3 Native MTP outperforms 8-token DFlash2 on general codegen (`+8.5%`) and 4× batches (`+13.2%`) because verifying 8 tokens against 62 GB weights is bandwidth-heavy. On 30B dense `Muse-Glimmer-1.5-30B` (which lacks native MTP), DFlash2 on `oMLX 0.8.9` is transformative — pushing 4-bit up to `62.5–78.8` tok/s and 8-bit up to `84.4` tok/s on long Python generation.

## Documents in This Profile

- [`leaderboard.json`](leaderboard.json) — Machine-readable single-read benchmark & Graveyard index for AI agents and scripts.
- [`MODEL_EVAL.md`](MODEL_EVAL.md) — Model evaluation matrix, memory-fit budgets, OpenEvals Local LLM Leaderboard cross-check, and [**Graveyard / Skipped & Broken Checkpoints**](MODEL_EVAL.md#graveyard--skipped--broken-checkpoints).
- [`EXPERIMENTS.md`](EXPERIMENTS.md) — Detailed experiment plans, runbooks, and measured results (`EXP-001` through `EXP-013`).
- [`CHANGELOG.md`](CHANGELOG.md) — Chronological lab milestone log.
- [`charts/`](charts/) — 4 standalone dark-mode PNGs (`m2-ultra-coding-frontier.png`, `m2-ultra-accuracy-vs-ram.png`, `m2-ultra-memory-wall.png`, `m2-ultra-routable-radar.png`).
- [`scripts/`](scripts/) — Parameterized, reproducible benchmark and charting scripts (`plot_frontier.py`, `plot_routable_radar.py`, `eval_routable_radar.py`, `eval_coding_suite.py`, `eval_system1_guard.py`, `bench_omlx_chat.py`, `bench_ds4_streaming.py`).
- [`results/`](results/) — Raw measured `.json` and `.jsonl` outputs.
