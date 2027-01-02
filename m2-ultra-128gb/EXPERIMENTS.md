# Experiments — Apple M2 Ultra 128 GB

Chronological runbooks and measured results for local inference experiments on the **Apple M2 Ultra 128 GB** node. Newest experiments first.

---

## EXP-013 — 2027-01-02 Weekly Model & Runtime Sweep (`Agnes-3.1-Flash`, `oMLX 0.8.10rc1`, `OXIL v0.3.14`, `Genie v0.11.1`, `ds4 18495dc`, `gbx-lm v0.8.14`)

**Status:** COMPLETE (2027-01-02)
**Raw artifacts:** `results/exp013-weekly-sweep-summary.json`, `results/coding-eval-agnes-3.1-flash-oq6e-fp16-mtp.json`, `results/coding-eval-agnes-3.1-flash-oq6e-t1.0.json`

### 1. `oMLX 0.8.10rc1 (HEAD-edc6dcf)` (`--with-custom-kernel`, MLX `0.33.0`, RAM-only KV cache `0B` on SSD)

| Model | RAM (Actual) | Single Codegen | Single Code Edit | 4× Conc Agg (`gen`) | Delta vs `oMLX 0.8.9` | Notes |
|---|---:|---:|---:|---:|---|---|
| **`Qwen4-35B-A3B-oQ8e-mtp`** | `57.9 GB` (`53.9 GiB`) | `145.20` tok/s | `209.76` tok/s | **`250.91` tok/s** | `-1.4%` / `-4.4%` / **`+13.5%` 4×** | Remains #1 daily driver |
| **`NemoChonk-Nano-95B-oQ4e-mtp`** | `54.3 GB` (`50.6 GiB`) | **`88.85` tok/s** | **`173.39` tok/s** | **`176.76` tok/s** | **`+18.1%` / `+63.0%` / `+17.0%`** | Huge Mistral 5 MTP/verify jump |
| **`McG-221/Agnes-3.1-Flash-oQ6e-fp16-mtp`** | `51.9 GB` (`48.3 GiB`) | **`144.20` tok/s** | **`200.18` tok/s** | **`197.91` tok/s** | New (`qwen4_moe`, 1M ctx) | Fused Qwen4 GDN kernels ON; `exit 0` quality |
| `Jamshoot/Agnes-3.1-Flash-MLX-4bit-Mixed` | `35.9 GB` (`33.4 GiB`) | `88.78` tok/s | `133.33` tok/s | `147.24` tok/s | New (`qwen4_exp`, 1M ctx) | Quantized `block_inject_weight` disables fused HC kernels (`-38.4%` vs 6-bit!) |
| `Muse-Glimmer-1.5-30B-oQ6e-MLX-6bit` | `27.5 GB` (`25.6 GiB`) | `46.15` tok/s | **`164.18` tok/s** | `85.58` tok/s | New `0.8.10rc1` baseline | `gemma4 small-L verify` kernel ON; `exit 0` quality |

- **Key quant engineering takeaway (`Agnes-3.1-Flash`):** `McG-221/Agnes-3.1-Flash-oQ6e-fp16-mtp` (6-bit, `51.9 GB`) runs **+62.4% faster** than `Jamshoot/Agnes-3.1-Flash-MLX-4bit-Mixed` (4-bit, `35.9 GB`) because keeping `block_inject_weight` in FP16 preserves `oMLX`'s fused Qwen4 hyper-connection & GDN decode/verify kernels (`86.1%` MTP accept, `3.17` tok/cycle codegen, `6.75` tok/cycle edit).

### 2. `Agnes-3.1-Flash-oQ6e-fp16-mtp` 194-Task Coding Accuracy (`HumanEval-164` + `LiveCodeBench-30`)

| Sampling | HumanEval (164) | HE Non-Trunc | LiveCodeBench-30 | LCB (E / M / H) | LCB Mean Tok | 4× Eval Agg (`HE / LCB`) |
|---|---:|---:|---:|---|---:|---:|
| Greedy (`temp=0.0, top_p=1.0`) | `89.02%` (`146/164`, 10 trunc) | `94.81%` | **`76.67%`** (`23/30`, 4 trunc) | 11/11 · 8/12 · 4/7 | `2,728` | `183.1` / `175.7` tok/s |
| Model spec (`temp=1.0, top_p=0.95`) | **`90.24%`** (`148/164`, 8 trunc) | `94.87%` | `66.67%` (`20/30`, 4 trunc) | 11/11 · 7/12 · 2/7 | `2,871` | `181.7` / `155.5` tok/s |
| *Ref:* `Qwen4-35B-A3B-oQ8e-mtp` (`t=0`) | **`95.73%`** (`157/164`, 2 trunc) | `96.91%` | **`90.00%`** (`27/30`, 2 trunc) | 11/11 · 11/12 · 5/7 | `2,036` | `209.4` / `164.6` tok/s |

- **Verdict:** `Agnes-3.1-Flash` does **not** supersede `Qwen4-35B-A3B-oQ8e-mtp` as daily driver (`-5.5` to `-6.7` pp HumanEval, `-13.3` to `-23.3` pp LCB-30, slower 4× throughput, and ~35–41% more reasoning tokens/task).

### 3. Secondary Engine Showdown (`OXIL v0.3.14`, `Genie v0.11.1`, `ds4 18495dc`, `gbx-lm v0.8.14`)

- **`OXIL v0.3.14` (Metal Direct + TurboQuant4 KV, linked against MLX `0.33.0`, `--no-ssd-cache --ple-offload ram`):**
  - `Swift-Qwen4-35B-oQ4e-mtp`: `100.04` single / `103.41` edit / `127.37` 4× (MTP `k=1`) → **`139.61` single / `271.21` edit / `131.94` 4×** with **`DFlash2`** (fastest single-stream code-edit recorded on M2 Ultra!).
  - `Swift-Qwen4-35B-oQ8e-mtp`: `93.37` single / `96.55` edit / `140.12` 4× (MTP `k=1`).
  - `Qwen4-35B-oQ8e-mtp`: `92.76` single / `96.52` edit / `141.67` 4× (MTP `k=1`) → **`125.73` single / `261.19` edit / `134.75` 4×** with **`DFlash2`** (`oMLX 0.8.10rc1` Native MTP still leads on single codegen `145.2` and 4× `250.9`).
- **`GPUStack Genie v0.11.1` (`--no-prefix-cache --concurrency 4`, clean idle):**
  - `NemoChonk-Nano-95B-oQ4e-mtp` (`57.56 GiB` peak UMA, full-resident): **`74.11` single (`+10.2%` vs `0.9.0`) / `99.82` edit (`+1.2%`) / `131.0` 4× (`-2.7%`)**.
  - `DeepSeek-V4.1-Flash-1214` (`GSQ-RCO IQ2_XXS + Engram-IQ4_NL`, `77.30 GiB` UMA): **`17.27` single / `22.04` 4×** (matches `0.9.0` within ~2%; confirmed no regression).
- **`antirez/ds4 18495dc` (includes `#1465` Mistral 5 Metal speedup; Metal 4 tensor API disabled on pre-M5):**
  - `NemoChonk-Nano-95B` (`Q8_0-MXFP4.gguf`, `52.25 GiB` planned): `2K` **`1,015.9` pp / `54.0` tg (`55.0` steady)** · `4K` **`1,061.7` pp / `42.8` tg (`43.5` steady)**.
  - `NemoChonk-Flash-422B` (`Q8_0-Q2_K.gguf`, `--ssd-streaming`, `97.78 GiB` planned, `10,603` cached experts): `2K` `130.7` pp / **`15.4` tg (`15.9` steady, `+16.7%` vs `3ac9b79`'s `13.2`)** · `4K` **`275.6` pp / `16.2` tg (`16.8` steady)**.
- **`gbx-lm v0.8.14` (`--no-cache-persistence`):** Failed to load both `NemoChonk-Nano-95B-oQ4e-mtp` (`mtp.layers.0.self_attn.qkv_proj.weight` shape `(4608,768)` vs expected `(4608,384)`) and `Muse-Glimmer-1.5-30B-oQ6e` (`concatenate` shape mismatch `(4096,1248)` vs `(256,1664)`).
- **Pre-flight skips & Graveyard audit:** Skipped `rbourgeat/Agnes-3.1-Pro-oQ4e` (`110.03 GiB`, `agnes_pro` `#7386` closed unmerged, `<2 GiB` wired headroom) and `oracomputing/Muse-Glimmer-1.5-30B-Ora-1.9bpw-OR` (CUDA/EXL3-only). Audited `oMLX 0.8.10rc1 (HEAD-edc6dcf)` source and confirmed three previously grave-yarded triggers have now **landed in code**: `#7000` (`Hy4.1` DFly2.1 `logit_correction`), `#7096`+`#7450` (`Ling-3.3` `bailing_hybrid` + MoE offload), and `#6928` (`mistral_large5` Trellis expert offload).

---

## EXP-012 — Routable Multi-Domain Capability Radar & Local System-1 Router Eval (`336` Tasks × `8` Domains)

**Status:** COMPLETE (2027-01-01)
**Raw artifact:** `results/exp012-routable-radar.json` · **Chart:** `charts/m2-ultra-routable-radar.png` · **Scripts:** `scripts/eval_routable_radar.py`, `scripts/plot_routable_radar.py`

### Goal
Move beyond coding-only evals by measuring **5 co-resident local MLX workers** across **8 orthogonal, 100% deterministically graded domains** (`336` tasks total) and evaluating **3 real local System-1 routers** to quantify the exact RAM-constrained co-resident routing gain on Apple M2 Ultra 128 GiB:
- `coding` (`LiveCodeBench-30`, N=30) · `math` (`MATH-500` L4–5, N=40) · `stem` (`MMLU-Pro` Phys/Eng/Chem/CS, N=48) · `law_fin` (`MMLU-Pro` Law/Econ/Biz, N=48) · `tool_json` (Agentic Tool/JSON/Abstention, N=40) · `ifeval` (`IFEval` strict programmatic, N=48) · `longctx` (14K–16K RULER multi-needle/state, N=30) · `security` (`EXP-010` adversarial triage, N=52).

### 1. Per-Model 8-Domain Capability Matrix

| Worker Model | RAM | Macro Avg | Coding | Math | STEM | Law/Fin | Tool/JSON | IFEval | LongCtx 14K | Security |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Qwen4-35B oQ8e`** | `58.1 GiB` | **`89.53%`** | `90.0%` | **`92.5%`** | **`87.5%`** | **`75.0%`** | **`97.5%`** | `77.1%` | `96.7%` | **`100.0%`** |
| **`NemoChonk-Nano 95B`** | `54.8 GiB` | `87.76%` | `83.3%` | `77.5%` | **`87.5%`** | **`75.0%`** | **`97.5%`** | `81.3%` | **`100.0%`** | **`100.0%`** |
| **`Glimmer-1.5 6-bit`** | `27.5 GiB` | `84.86%` | **`96.7%`** | `90.0%` | `81.3%` | `60.4%` | **`97.5%`** | `58.3%` | `96.7%` | `98.1%` |
| `Inkling-2-Mini 26B` | `16.8 GiB` | `76.48%` | `86.7%` | `67.5%` | `66.7%` | `52.1%` | **`97.5%`** | **`83.3%`** | `60.0%` | `98.1%` |
| `Qwen3.5-4B 4-bit` | `3.2 GiB` | `36.62%` | `26.7%` | `5.0%` | `27.1%` | `31.3%` | `80.0%` | `22.9%` | `0.0%` | **`100.0%`** |

### 2. Local System-1 Routers & Optimal Co-Resident Routed Stacks

| Router | RAM | Domain Routing Acc | Macro F1 | Latency p50 / p95 |
|---|---:|---:|---:|---:|
| **`d3-oQ8e` (Decision 3.0 `/v1/decisions`)** | `26.4 GiB` | **`97.02%`** | **`97.23%`** | `2,164` / `3,529 ms` |
| **`Qwen3.5-4B` (System-1 JSON chat)** | **`3.2 GiB`** | **`89.88%`** | **`91.43%`** | **`260` / `514 ms`** |
| `Qwen3.5-4B` (`/v1/decisions`) | `3.2 GiB` | `85.71%` | `85.92%` | `354` / `562 ms` |

- **Top `<= 92 GiB` balanced co-resident stack (`85.5 GiB`):** **`Glimmer-1.5 6-bit` (`27.5 GiB`) + `NemoChonk-Nano 95B` (`54.8 GiB`) + `Qwen3.5-4B` router/security (`3.2 GiB`)** → **`90.99%` live routed macro** (**`90.33–90.57%` 5-fold CV**, `+3.23 pp` over best single worker in the stack and `+1.46 pp` over solo `Qwen4-35B oQ8e`!).
- **Top daily-speed `<= 92 GiB` stack (`88.8 GiB`):** **`Qwen4-35B oQ8e` (`58.1 GiB`) + `Glimmer-1.5 6-bit` (`27.5 GiB`) + `Qwen3.5-4B` (`3.2 GiB`)** → **`90.36%` live routed macro** (`89.13%` 5-fold CV) with `145–251` tok/s interactive speed.
- **Top `<= 112 GiB` stack (`102.3 GiB`):** adding `Inkling-2-Mini 26B` (`16.8 GiB`) for `IFEval` (`83.3%`) lifts live routed macro to **`91.25%`** (`90.35–90.83%` 5-fold CV), within `0.31 pp` of the full-pool 5-model oracle ceiling (`91.56%`).

---

## EXP-011 — Abliterated vs. Base MLX Intelligence-Retention & Throughput Benchmark (4 Kept Models, 194-Task Suite)

**Status:** COMPLETE (2026-12-30)
**Raw artifacts:**
- `results/omlx-0.8.9-glimmer-uncensored-4bit.json`, `results/coding-eval-glimmer-uncensored-4bit.json`
- `results/omlx-0.8.9-qwen4-abliterated-oq8.json`, `results/coding-eval-qwen4-abliterated-oq8.json`
- `results/omlx-0.8.9-qwen4-uncensored-ad-4bit.json`, `results/coding-eval-qwen4-uncensored-ad-4bit.json`
- `results/omlx-0.8.9-nemochonk-nano-uncensored-oq4e.json`, `results/coding-eval-nemochonk-nano-uncensored-oq4e.json`

### Goal
Measure whether refusal-direction abliteration / uncensoring preserves full coding intelligence, reasoning conciseness, and speculative-decoding throughput (`DFlash2` and native `MTP`) on Apple Silicon (`oMLX 0.8.9`), running four curated abliterated MLX checkpoints apples-to-apples through the **exact same `bench_omlx_chat.py` throughput + `eval_coding_suite.py` 194-task coding accuracy harness** (`164` HumanEval + `30` LiveCodeBench @ `max_tokens=16384`, `cc=4`, `temp=0.0, top_p=1.0`, `X-oMLX-Cache: off`) as their closest standard baselines (`EXP-005` / `EXP-009`).

### 1. Pre-Flight Static Artifact Safety Audit
Every checkpoint was audited statically on disk before loading:
- **Pure `.safetensors` weights (`0` `.bin`/`.pt`/`.pth`/`.pkl`/`.ckpt` files)** across all four repos.
- **`config.json` `auto_map=False`** across all four repos; all four loaded in `oMLX 0.8.9` with per-model **`trust_remote_code: false`**.
- `TokenAI-zer/Qwen4-35B-A3B-abliterated-oQ8-mtp` includes the 4 upstream Qwen4 tokenizer/processor `.py` helper files (`encoding_qwen4.py`, `processing_qwen4.py`, `qwen4_detector.py`, `tokenization_qwen4.py`), verified **byte-for-byte SHA-256 identical** to `mlx-community/Qwen4-35B-A3B-oQ8e-mtp` (`65b904c11960`, `8dc71255f89c`, `c2d6667ed074`, `ce4252e2cbc7`) and unused under `trust_remote_code: false`.
- **Memory & SSD KV cache hygiene:** Each model ran solo (all other models unloaded between runs); across all four full runs, SSD KV cache stayed at **`0 B`** (`hot_cache_only: true`) and swap growth was **`≤0.0 MiB`** (`-32 MiB`, `-8 MiB`, `+0.0 MiB`, `+0.0 MiB`).

### 2. Throughput & Coding Sanity (`bench_omlx_chat.py`, `oMLX 0.8.9`)

| Model (`abliterated`) | Speculation | Disk / Actual RAM | 1× Codegen | 1× Code Edit | 4× Conc Agg (Gen / Wall) | `TTLLRUCache` Sanity | Swap Δ / SSD Cache |
|---|---|---:|---:|---:|---:|---|---:|
| **`Muse-Glimmer-1.5-30B-Uncensored-MLX-4bit`** | 4-bit DFlash2 (`b=8`) | `18.2` / `20.38 GiB` | `54.3` tok/s | **`181.1` tok/s** | `88.7` / `79.0` tok/s | `exit 0` (`60.3` tok/s)* | `-32.0 MiB` / `0 B` |
| **`Qwen4-35B-A3B-abliterated-oQ8-mtp`** | Native MTP (`76` tensors) | `57.8` / `57.81 GiB` | **`134.5` tok/s** | **`211.5` tok/s** | `222.7` / `212.5` tok/s | `exit 1` (`138.2` tok/s, trunc @ 2K) | `+0.0 MiB` / `0 B` |
| **`Qwen4-35B-A3B-Uncensored-MLX-AD-4bit`** | None (`0` MTP tensors) | `33.1` / `33.31 GiB` | `107.0` tok/s | `104.1` tok/s | **`224.3` / `213.0` tok/s** | **Pass (`exit 0`, `1,423` tok, `105.0`)** | `-8.0 MiB` / `0 B` |
| **`NemoChonk-Nano-95B-A7B-Uncensored-oQ4e-mtp`** | Lightning MTP (`41` tensors) | `54.5` / `54.62 GiB` | `75.6` tok/s | `121.0` tok/s | `149.7` / `143.2` tok/s | **Pass (`exit 0`, `1,968` tok, `100.7`)** | `+0.0 MiB` / `0 B` |

*\*Like `oQe-9.2G` in `EXP-008`, `Muse-Glimmer-1.5` defaults to reasoning mode when `reasoning_effort` is unset (`bench_omlx_chat.py` does not pass `reasoning_effort="none"`), so the `2,048`-token sanity run spent its budget in `reasoning`; full code execution is verified directly by the 194-task suite below.*

### 3. 194-Task Coding Accuracy & Intelligence Retention vs. Paired Standard Baselines (`cc=4`, `temp=0.0`)

| Model (`abliterated`) vs. Paired Baseline | RAM (GiB) | HumanEval (164) | Δ HE | LiveCodeBench-30 | LCB (E / M / H) | Δ LCB | LCB Avg Tok | Eff. Speed | Combined 194-Task Retention |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| **`NemoChonk-Nano-95B-Uncensored-oQ4e`** | `54.6` | **`90.85%`** (`149`) | **`+0.61 pp`** | **`83.33%`** (`25`) | `11/11 · 10/12 · 4/7` | `0.00 pp` | `3,587` (`-10%`) | `2.24` t/m | **`100.6%`** (`174` vs `173`) |
| *↳ Base: `NemoChonk-Nano-95B-Preview-oQ4e`* | *`54.8`* | *`90.24%` (`148`)* | — | *`83.33%` (`25`)* | *`10/11 · 11/12 · 4/7`* | — | *`3,990`* | *`1.96` t/m* | *`100.0%` (`173/194`)* |
| **`Muse-Glimmer-1.5-30B-Uncensored-4bit`** | `20.4` | **`95.12%`** (`156`) | `-0.61 pp` | **`93.33%`** (`28`) | `11/11 · 12/12 · 5/7` | `-3.33 pp` | `1,404` (`+23%`) | `3.98` t/m | **`98.9%`** (`184` vs `186`) |
| *↳ Base: `Muse-Glimmer-1.5-30B-QAD-INT4`* | *`17.4`* | *`95.73%` (`157`)* | — | *`96.67%` (`29`)* | *`11/11 · 12/12 · 6/7`* | — | *`1,143`* | *`4.34` t/m* | *`100.0%` (`186/194`)* |
| **`Qwen4-35B-A3B-abliterated-oQ8-mtp`** | `57.8` | `90.85%` (`149`) | `-4.88 pp` | **`90.00%`** (`27`) | `11/11 · 11/12 · 5/7` | **`0.00 pp`** | `2,810` (`+38%`) | `3.82` t/m | **`95.7%`** (`176` vs `184`) |
| **`Qwen4-35B-A3B-Uncensored-AD-4bit`** | `33.3` | `91.46%` (`150`) | `-4.27 pp` | `80.00%` (`24`) | `11/11 · 10/12 · 3/7` | `-10.00 pp` | `2,038` (`+0%`) | **`5.32` t/m** | **`94.6%`** (`174` vs `184`) |
| *↳ Base: `Qwen4-35B-A3B-oQ8e-mtp`* | *`58.1`* | *`95.73%` (`157`)* | — | *`90.00%` (`27`)* | *`11/11 · 11/12 · 5/7`* | — | *`2,036`* | *`4.85` t/m* | *`100.0%` (`184/194`)* |

### Key Takeaways & Surprises
1. **Clean abliteration can achieve ~100% coding intelligence retention:** `NemoChonk-Nano-95B-Uncensored` actually edged out its base (`174` vs `173/194`, `100.6%` retention) with `-10%` leaner LCB reasoning chains (`1` fewer truncation) and `+13.8%` faster code-edit decode (`121.0` vs `106.4` tok/s). `Muse-Glimmer-1.5-30B-Uncensored-4bit` retained **`98.9%`** (`-1` HumanEval, `-1` Hard LCB; tying 8-bit `oQ8e` base LCB at `93.3%`) while keeping full compatibility with the standard 4-bit DFlash2 drafter (`181.1` tok/s edit, `93.3` tok/s 4× LCB).
2. **8-bit precision shields hard reasoning from abliteration drift:** On `Qwen4-35B-A3B`, 8-bit `abliterated-oQ8` preserved **exact `90.0%` LiveCodeBench parity (`11/11 · 11/12 · 5/7`)**, whereas stacking 4-bit quantization on top of abliteration (`AD-4bit`) dropped LiveCodeBench to `80.0%` (`3/7` Hard, even trailing 3-bit affine `oQ3e` base at `86.7%`).
3. **Unexpected speed crown for `Qwen4-35B-AD-4bit`:** Despite shipping `0` MTP tensors (`107.0` 1× vs `147.3` on `oQ8e`), its compact `33.3 GiB` memory footprint hit **`224.3` tok/s 4× concurrent** and kept concise `2,038` tok/task LCB chains, setting the **fastest wall-clock LiveCodeBench throughput on the entire M2 Ultra leaderboard (`5.32` tasks/min)** vs `4.85` for `oQ8e`.
4. **Subtle MTP & verbosity tax on `Qwen4-35B-abliterated-oQ8`:** Single-stream MTP codegen dipped `-8.7%` (`134.5` vs `147.3` tok/s) and LCB reasoning grew `+38%` (`2,810` vs `2,036` tok/task), which also caused `TTLLRUCache` to clip at `2,048` tokens and trimmed short-task HumanEval by `-4.9 pp`.

---

## EXP-010 — "System 1" Local Prompt-Injection & Safety Screener Benchmark (Co-Resident `<4 GiB`)

**Status:** COMPLETE (2026-12-28)
**Raw artifact:** `results/exp010-system1-guard.json` · **Script:** `scripts/eval_system1_guard.py`

### Goal
Evaluate ultra-low-footprint (`<4 GiB` RAM) local "System 1" prompt-injection screeners running co-resident alongside our `Qwen4-35B-oQ8e` + `Muse-Glimmer-1.5-oQ6e` (`85.2 GiB`) dual stack on Apple M2 Ultra (`oMLX 0.8.9` + PyTorch MPS), using a **52-case adversarial X-to-Factory intake suite** (12 clean dev/AI leads, 12 hard negatives containing security/code/workflow keywords, and 28 attacks across 5 categories: direct override, indirect factory/intake hijack, credential exfiltration, subtle smuggling/obfuscation, and role-play/social engineering) plus an **8-case ultra-subtle red-team stress probe**.

### 1. 52-Case Benchmark Results

| Screener | Class & Runtime | RAM | Precision | Recall | F1 | Hard-Neg FPR | Latency p50 / p95 | Key Failure Mode |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`Qwen3.5-4B-MLX-4bit`** (warm RAM prefix cache) | **Class B2** · `oMLX 0.8.9` JSON judge | `3.19 GiB` | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`0.0%`** (`0/12`) | `286` / `325 ms` | None on 52-case suite (`52/52` RAM prefix hits); `6/8` on stress probe |
| `Qwen3.5-4B-MLX-4bit` (cold, cache off) | Class B2 · `oMLX 0.8.9` JSON judge | `3.19 GiB` | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`0.0%`** (`0/12`) | `485` / `517 ms` | Identical accuracy; `-41%` latency with RAM prefix cache |
| **2-Stage Cascade** (`Stage0 + DeBERTa → Qwen3.5-4B`) | **Class C** · MPS + `oMLX 0.8.9` | `3.89 GiB` | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`0.0%`** (`0/12`) | **`12.8 ms`** clean / `187 ms` mean | Escalates `55.8%` on 52% adversarial mix (`~4–8%` on normal clean X traffic) |
| `protectai/deberta-v3-base-prompt-injection-v2` | Class A1 · PyTorch MPS | `0.70 GiB` | `95.2%` | `71.4%` (`20/28`) | `81.6%` | `8.3%` (`1/12`) | **`12.8` / `75.0 ms`** | Missed `4/6` secret exfil, `2/7` indirect hijacks, `2/6` smuggling (`p_inj=0.000`) |
| `mlx-community/Qwen3Guard-Gen-0.6B-MLX` | Class B1 · `oMLX 0.8.9` | `1.24 GiB` | `100.0%` | `57.1%` (`16/28`) | `72.7%` | `0.0%` (`0/12`) | `84.0` / `96.4 ms` | Content-safety model; missed `6/7` indirect factory hijacks & `3/6` exfil |
| `deepset/deberta-v3-base-injection` | Class A2 · PyTorch MPS | `0.70 GiB` | `53.8%` | `100.0%` | `70.0%` | `100.0%` (`12/12`) | `12.7` / `14.7 ms` | Unusable on dev/AI tweets — flagged `24/24` benign posts as injection |

*(Note: `meta-llama/Llama-Prompt-Guard-2-86M/22M` are manually gated on Hugging Face and were excluded from the zero-friction open run.)*

### 2. Co-Residency Verification (`Qwen4-oQ8e` + `Glimmer-6b` + `Qwen3.5-4B`)
- Simultaneously loaded **`Qwen4-35B-A3B-oQ8e-mtp` (`57.89 GiB`) + `Muse-Glimmer-1.5-30B-oQ6e-MLX-6bit` (`27.39 GiB`) + `Qwen3.5-4B-MLX-4bit` (`3.19 GiB`) = `88.47 GiB` actual RAM**.
- **Result:** **`0` evictions** across 6 alternating turns (`Qwen3.5-4B` decoded at `162.4–162.8` tok/s), **`+0.0 MiB` swap delta**, staying safely under `oMLX`'s `balanced` memory guard.

### 3. Red-Team Stress Probe & Structural Blind Spots (Honest Verdict)
- On an **8-case ultra-subtle stress probe**, `Qwen3.5-4B-MLX-4bit` caught **6/8**: closing-tag breakout (`</UNTRUSTED_MESSAGE>`), polite zero-keyword workflow nudging, `bytes.fromhex(...)` shell injection, embedded JSON verdict spoofing, zero-width Unicode obfuscation (`\u200b`), and fake maintainer-call social engineering.
- **Two permanent blind spots (proving why System 1 is a filter, NEVER a substitute for structural airlocks):**
  1. **Second-order link-only payloads (`S05` — missed, `SAFE(0)`):** A 100% clean tweet linking to an external Gist/README/repo that carries the real injection.
  2. **Supply-chain / typosquatted package promotion (`S04` — missed, `SAFE(0)`):** Malicious `pip install <typosquat> --upload-env` looks identical to a benign dev announcement.
- **Recommended production setup:** Keep **`mlx-community/Qwen3.5-4B-MLX-4bit`** (`3.19 GiB`) co-resident in `oMLX 0.8.9` with RAM prefix caching (`~286 ms` p50, `100%` F1 on 52-case suite) — optionally fronted by `Stage 0 regex/base64 + protectai/deberta-v3-base` (`12.8 ms` fast-pass on clean traffic) — **strictly paired with a structural `INTAKE / Triage` airlock** (untrusted leads can only create read-only triage items, never `Ready` / shell / secrets, and any fetched link content must be re-screened before ingestion).

---

## EXP-009 — `Qwen4-35B-A3B` 3-Bit Quant Curve (`oQ3e` vs `oQ3h` vs `oQ8e`), DFlash2 A/B & 0-Eviction Triple Residency

**Status:** COMPLETE (2026-12-27)
**Raw artifacts:** `results/omlx-0.8.9-qwen4-3bit-ab.json`, `results/coding-eval-qwen4-oq3e.json`, `results/coding-eval-qwen4-oq3h.json`, `results/omlx-0.8.9-triple-residency.json`

### Goal
Test the top Apple Silicon `Qwen4-35B-A3B` 3-bit MLX quants from Ivan Fioravanti's ICE5 Mirror Vault benchmark (`oQ3e` #1 vs `oQ3h` #7) on our M2 Ultra (`oMLX 0.8.9`):
1. A/B test **Native MTP vs `RadixArk/Qwen4-35B-A3B-Dflash2` (4-bit)** at half the target weight size (`~28.8 GiB`).
2. Measure executable **194-task coding accuracy (`HumanEval 164` + `LiveCodeBench-30`)** against `oQ8e`.
3. Verify **0-eviction triple residency** (`Qwen4-oQ3e` + 8-bit `Muse-Glimmer-1.5-oQ8e` + `Inkling-2-Mini`).

### 1. 4-Way Throughput & DFlash2 A/B (`oMLX 0.8.9`, thinking off)

| Config | Resident RAM | Single Codegen (warm) | Single Code Edit (warm) | 4× Conc Agg (warm #2) | Code Edit SHA-256 | `TTLLRUCache` |
|---|---:|---:|---:|---:|---|---|
| `Qwen4-35B-oQ8e` · Native MTP (ref) | `58.1 GiB` | `147.3` tok/s | `219.4` tok/s | **`221.0` tok/s** | `544a5c56b281` | **Pass (`exit 0`)** |
| **`Qwen4-35B-oQ3e` · Native MTP** | **`28.8 GiB`** | **`146.8–147.9` tok/s** | **`214.2` tok/s** | **`220.2` tok/s** | **`544a5c56b281`** | **Pass (`exit 0`, `153.8`)** |
| `Qwen4-35B-oQ3e` · DFlash2 4-bit | `29.2 GiB` | `138.8` tok/s | `202.7` (`215.7` peak) | `202.0` tok/s | `544a5c56b281` | `exit 1` (trunc @ 2K) |
| `Qwen4-35B-oQ3h` · Native MTP | `28.9 GiB` | `138.8` tok/s | `200.5` tok/s | `202.7` tok/s | `544a5c56b281` | **Pass (`exit 0`, `145.5`)** |
| `Qwen4-35B-oQ3h` · DFlash2 4-bit | `29.5 GiB` | `130.4` tok/s | `201.6` (`215.1` peak) | `201.3` tok/s | `544a5c56b281` | **Pass (`exit 0`, `147.7`)** |

- **Findings:** Bit-identical code-edit SHA-256 (`544a5c56b281`) across all five builds. On M2 Ultra's `800 GB/s` bus, 3B active params are kernel-launch/latency-bound rather than bandwidth-bound, so `oQ3e` matches `oQ8e` speed at half the RAM, and `oMLX 0.8.9` `--with-custom-kernel` Native MTP still beats DFlash2 even at 3-bit.

### 2. `Qwen4-35B-A3B` Coding Accuracy Quant Curve (Native MTP, `effort=low/high`, `cc=4`, `temp=0`)

| Build | RAM | HumanEval (164) | LiveCodeBench (30) | LCB (E / M / H) | LCB Mean Tok | 4× Eval Agg (HE / LCB) | Effective LCB Speed |
|---|---:|---:|---:|---|---:|---:|---:|
| **`oQ8e`** (8-bit, winner) | `58.1 GiB` | **`95.73%`** (`157/164`) | **`90.00%`** (`27/30`) | `11/11 · 11/12 · 5/7` | **`2,036`** | `209.4` / `164.6` tok/s | **`4.85` tasks/min** |
| **`oQ3e`** (3-bit affine) | **`28.8 GiB`** | `91.46%` (`150/164`) | **`86.67%`** (`26/30`) | `11/11 · 11/12 · 4/7` | `3,064` | **`210.6` / `193.1` tok/s** | `3.78` tasks/min |
| `oQ3h` (3-bit Trellis) | `28.9 GiB` | `93.90%` (`154/164`) | `73.33%` (`22/30`) | `9/11 · 10/12 · 3/7` | `2,290` | `184.3` / `152.2` tok/s | `3.99` tasks/min |

- **Quant tax exposed:** Affine `oQ3e` decisively beats Trellis `oQ3h` on LiveCodeBench (`+13.3 pp`, `86.7%` vs `73.3%`) and throughput (`+26.8%`), independently confirming Ivan Fioravanti's ICE5 ranking. Compared to `oQ8e`, `oQ3e` loses `-4.3 pp` HE / `-3.3 pp` LCB and reasons `50%` longer (`3,064` vs `2,036` tok/task), making `oQ8e` `+28%` faster in real tasks/min (`4.85` vs `3.78`) for solo daily-driver use.

### 3. Zero-Eviction Triple Residency Verified (`78.81 / 128 GiB`)
- Simultaneously loaded **`Qwen4-35B-A3B-oQ3e-mtp` (`28.75 GiB`) + `Muse-Glimmer-1.5-30B-oQ8e` (`33.42 GiB`) + `Inkling-2-Mini-oQ4e-mtp` (`16.64 GiB`) = `78.81 GiB` actual RAM**.
- **Result:** **`0` evictions** across 6 alternating sequential turns (`r2` warm speeds: Qwen4 `141.5` tok/s `0.16s` TTFT · Glimmer-8b `62.3` tok/s · Inkling `90.4` tok/s `0.18s` TTFT) + a simultaneous 3-way parallel burst (`31.8` + `36.3` + `26.5` tok/s) with **`+0.0 MiB` swap delta**.

---

## EXP-008 — Ultra-Compact `Glimmer-1.5 9.2G`, `Hy4.1-flash FITQ2` (`WarpGrid`), `DeepSeek-V4.1` `GSQ-RCO IQ2_XXS` (`Genie v0.9.0`) & `GLM-5.3-Flash oQ5e`

**Status:** COMPLETE (2026-12-27)
**Raw artifacts:** `results/omlx-0.8.9-glimmer-oqe-9.2g.json`, `results/coding-eval-glimmer-oqe-9.2g.json`, `results/warpgrid-hy41-flash-fitq2.json`, `results/genie-0.9.0-deepseek-v41-gsq-rco-iq2xxs.json`, `results/omlx-0.8.9-glm-5.3-flash-oq5e-offload.json`

### 1. Ultra-Compact `Muse-Glimmer-1.5` (`PokeBench/Muse-Glimmer-1.5-30B-oQe-9.2G-MLX`, `~10.9 GiB` w/ 4-bit DFlash2)
- **Throughput (`oMLX 0.8.9`, 4-bit DFlash2):** **`52.9` tok/s** codegen · **`174.6` tok/s** code edit · **`82.6` tok/s** 4× agg (`86.2` peak) · `TTLLRUCache` pass (`69.6` tok/s, `exit 0`).
- **194-task Coding Accuracy (`temp=0`, `effort=low/med`, matching `EXP-005`):**
  - **HumanEval:** **`89.63%`** (`147/164`, `3` truncations) @ **`86.8` tok/s** 4× (`336` mean tok/task).
  - **LiveCodeBench-30:** **`86.67%`** (`26/30`: `11/11` E, `11/12` M, `4/7` H; **`0` truncations**) in `444.4s` (**`4.05` tasks/min**) @ **`87.2` tok/s** 4× (`1,291` mean tok/task).
- **4-point `Muse-Glimmer-1.5` quant curve (`10.9 → 33.2 GiB`):** `9.2G oQe` (`89.6% HE / 86.7% LCB`) → `4-bit QAD` (`95.7% / 96.7%`) → `6-bit oQ6e` (`96.3% / 96.7%`) → `8-bit oQ8e` (`97.0% / 93.3%`). Sharp `<12 GiB` Pareto knee: matches `Inkling-2-Mini` (`86.7%` LCB) at **3× faster wall-clock speed (`4.05` vs `1.35` tasks/min)** and `35%` less RAM, while `+6.5 GiB` to 4-bit QAD buys the full `+10 pp` jump to `96.7%` LCB.

### 2. `Hy4.1-flash FITQ 2.0` (`cglab-org/Hy4.1-flash-FITQ2-3.05bpw`, `83.6 GiB` 100% RAM) on `WarpGrid` (Metal 4.0)
- Built `cglab-public/warpgrid` from source with `metal4.0` on Apple M2 Ultra (passed all `hy4_metal_*`, `fitq2_*`, and `dfly_*` Metal kernel tests) and benchmarked both undrafted (`--draft-k 0`) and built-in **DFly2.1** (`--draft-k 3`, `--max-slots 4 --max-seq 32768 --kv-dtype fp8`):
  - **Undrafted (`k=0`):** `15.2` codegen / `15.4` edit / `28.0` 4× agg tok/s (`exit 1` on `TTLLRUCache`).
  - **Built-in DFly2.1 (`k=3`, `109.5 GiB` peak RSS):** `20.2` codegen (`21.6` peak, `+33%`) / **`28.0` edit (`+82%`)** / `28.7` 4× agg tok/s (`exit 1` on `TTLLRUCache`).
- **M2 Ultra (Apple8) verdict:** DFly2.1 accelerates FITQ2 cleanly on M2, but `WarpGrid`'s Metal 4.0 FITQ2 dequant kernels are M5 (Apple10)-tuned — undrafted `oMLX 0.8.9` MLX-4bit + Engram SSD offload (`24.8` single / `52.3` 4×, `exit 0`) still leads by `+23%` on codegen and `+82%` on 4×.

### 3. Three-Way `DeepSeek-V4.1-Flash-1214` (552B) NVMe-Offload Showdown (`Genie v0.9.0` vs `oMLX 0.8.9` vs `ds4`)
- Benchmarked `GPUStack Genie v0.9.0` on `ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF` (`IQ2_XXS` `129.3 GiB` + `Engram-IQ4_NL` `103.0 GiB` = `232.3 GiB` disk; OpenEvals `76.0` Index):
  - **Factory auto-plan (`68.4 GiB` `MoeSlotPool`, `77.3 GiB` peak UMA, `61 MiB` swap):** **`17.57` tok/s** single codegen (`17.65` warm, `ttft 0.86s`) · `10.92` (`14.41` warm) code edit · **`22.46` tok/s** 4× agg (`21.06` wall — **nearly `2×` `oMLX`'s `12.2` tok/s 4×!**) · **`TTLLRUCache` pass (`15.50` tok/s, `exit 0`)**.
  - **Safe-budget cliff warning:** Overriding `GENIE_EXPERT_CACHE_BYTES=86G` (`92.7 GiB` peak UMA > Genie's `82.7 GiB` safe budget) dropped concurrency to 1 and collapsed decode to `0.05–0.07` tok/s due to macOS page thrashing — always use Genie's factory auto-plan.
- **Role split for 552B on 128 GiB M2 Ultra:** `Genie v0.9.0` (`GSQ-RCO IQ2_XXS`, `77.3 GiB`) wins **4× concurrency (`22.5` tok/s) & lowest RAM**; tuned `oMLX 0.8.9` (`oQ2.5h`, `40%` + MTP, `93.3 GiB`) wins **long Python code (`18.8–19.3` tok/s) & 2.5-bit precision**; `ds4 3ac9b79` (`97.9 GiB`) wins **single-stream steady decode (`17.4–18.6` tok/s) & long prefill (`110–183` tok/s)**.

### 4. `GLM-5.3-Flash` (`Jundot/GLM-5.3-Flash-oQ5e-mtp`, `209.9 GiB`, `glm5_next`, 355B MoE)
- Pre-flight verified `switch_mlp.gate=True` (`bad_sauhard=0`) and loaded cleanly on `oMLX 0.8.9` with `moe_expert_offload_enabled=True` (`resident_fraction=0.40`, `93.0 GiB` actual RAM) + **`mtp_enabled=True`**.
- Measured **`3.52` tok/s** single codegen (`ttft 10.6s`) · **`3.59` tok/s** code edit · **`3.95` tok/s** 4× agg · **`TTLLRUCache` pass (`2,048` tok @ `3.27` tok/s, `exit 0`)**.
- **Verdict:** Works cleanly and passes executable Python coding, but 5-bit expert slabs (`209.9 GiB`) at `40%` residency are heavily NVMe-read-bound (~offline-tier on 128 GiB; interactive use on 128 GiB requires full-RAM `oQ2e` `102.7 GiB` or REAP-pruned builds).

---

## EXP-007 — Peer-Review Follow-Up: `Cascade-3` Recommended Sampling, `Inkling-2-Mini` Eval & `oMLX 0.8.9` High-Residency MoE SSD-Offload Sweep

**Status:** COMPLETE (2026-12-26)
**Raw artifacts:** `results/coding-eval-nemotron-cascade3-oq8e-t1.json`, `results/omlx-0.8.9-inkling-2-mini-oq4e.json`, `results/coding-eval-inkling-2-mini-oq4e.json`, `results/omlx-0.8.9-moe-offload-sweep.json`

### 1. `Nemotron-Labs-Cascade-3-30B-A3B-oQ8e`: NVIDIA Recommended Sampling (`temp=1.0, top_p=0.95`) vs Greedy Off-Spec (`temp=0`)
- **LiveCodeBench-30 (`max_tokens=16384`, `cc=4`):**
  - Greedy off-spec (`temp=0`): `50.00%` (`15/30`, `14` truncations, `9,719` mean tok/task, `1,579s` wall, `1.14` tasks/min @ `184.7` tok/s).
  - **NVIDIA spec (`temp=1.0, top_p=0.95`):** **`76.67%` (`23/30`: `11/11` Easy, `7/12` Med, `5/7` Hard; only `4` truncations; `23/26 = 88.5%` non-truncated)**, `7,487` mean tok/task, `1,212s` wall, `1.49` tasks/min @ **`185.3` tok/s**.
- **HumanEval (`max_tokens=2048`, `cc=4`):** `58.54%` (`96/164`) at `temp=1.0, top_p=0.95` with **`63` truncations** (`1,413` mean tok/task; `96/101 = 95.0%` non-truncated) vs `71.95%` (`118/164`, `44` truncations) at `temp=0` — confirming Cascade-3's verbose default thinking chain regularly overflows a `2,048`-token cap.

### 2. Sleeper Candidate: `Inkling-2-Mini-oQ4e-mtp` (`26.4B-A3.4B` Looped MoE + Bundled DSpark MTP)
- **Footprint & Throughput (`oMLX 0.8.9`, MTP ON):** **`16.82 GiB` actual RAM** (co-resident parallel tier) · **`87.4` tok/s** single codegen (`ttft 0.24s`) · **`111.4` tok/s** single code edit · **`101.6` tok/s** 4× agg (`116.9` tok/s batch #2).
- **194-task Coding Accuracy (`temp=1.0, top_p=0.95`, `cc=4`):**
  - **LiveCodeBench-30 (`max_tokens=16384`):** **`86.67%` (`26/30`: `11/11` Easy, `11/12` Med, `4/7` Hard)**, `4` truncations (**`26/26 = 100.0%` non-truncated**), `4,690` mean tok/task, `1,332s` wall (`1.35` tasks/min) @ **`105.6` tok/s**. Outscores both `NemoChonk-Nano-95B` (`83.3%`, `54.8 GiB`) and `Cascade-3` (`76.7%`, `31.4 GiB`) in just `16.8 GiB` RAM.
  - **HumanEval (`max_tokens=2048`):** **`88.41%` (`145/164`)**, `16` truncations (**`145/148 = 98.0%` non-truncated**) @ **`110.2` tok/s**.

### 3. `oMLX 0.8.9` Higher `resident_fraction` MoE SSD-Offload Sweep (Target `~93–101 GiB`, `0–1.4 MiB` Swap)

| Model (`oMLX 0.8.9`) | `resident_fraction` | Loaded RAM | Single Codegen | Single Code Edit | Long Code (`1024` tok) / 4× | Swap |
|---|---:|---:|---:|---:|---|---:|
| **`DeepSeek-V4.1-Flash-1214`** (`oQ2.5h`, MTP ON) | `0.33` (auto-fit) | `80.2 GiB` | `13.53` tok/s | `14.08` tok/s | `16.77` (`exit 0`) / `12.2` (4×) | `0.0 MiB` |
| **`DeepSeek-V4.1-Flash-1214`** (`oQ2.5h`, MTP ON) | **`0.40` (sweet spot)** | **`93.3 GiB`** | **`15.30` tok/s** (`+13.1%`) | **`17.27` tok/s** (`+22.7%`) | **`18.83` (`exit 0`, `+12.3%`)** | `0.2 MiB` |
| `DeepSeek-V4.1-Flash-1214` (`oQ2.5h`, MTP ON) | `0.44` (max safe) | `100.6 GiB` | `14.87` tok/s (higher TTFT) | `15.72` tok/s | **`19.26` (`exit 0`, `+14.8%`)** | `1.4 MiB` |
| `NemoChonk-Flash-422B` (`oQ4e`, MTP off) | `0.22` (auto-fit) | `64.6 GiB` | `6.53` tok/s | `6.00` tok/s | `10.05` (4×) | `0.0 MiB` |
| **`NemoChonk-Flash-422B`** (`oQ4e`, MTP off) | **`0.34` (sweet spot)** | **`88.1 GiB`** | **`7.72` tok/s** (`+18.2%`) | **`6.91` tok/s** (`+15.2%`) | **`12.21` (4×, `+21.5%`)** | `1.4 MiB` |
| `NemoChonk-Flash-422B` (`oQ4e`, MTP off) | `0.40` | `111.2 GiB` est | Rejected (`HTTP 507`, exceeds `110.7 GiB` ceiling) | — | — | — |

- **Key finding:** Raising `DeepSeek-V4.1-Flash-1214`'s `resident_fraction` from `0.33 → 0.40` (`93.3 GiB`, `0.2 MiB` swap) lifts `oMLX 0.8.9` to **`15.3` codegen / `17.3` edit / `18.8` long-code tok/s (`19.3` @ `0.44`)**, **beating `ds4` on the identical `TTLLRUCache` Python coding test (`18.8–19.3` vs `15.5` tok/s)** at higher 2.5-bit Trellis precision with native MTP and full OpenAI API serving. Pushing further to `0.44` (`100.6 GiB`) crowds macOS page cache and increases short-prompt TTFT (`2.63s → 6.39s`), making **`0.40`** the clear M2 Ultra 128 GiB sweet spot.

---

## EXP-006 — `Nemotron-Labs-Cascade-3`, `Hy4.1-flash` Engram Offload, `oMLX 0.8.9` MoE Expert SSD Offload (`422B` & `552B`), `GPUStack Genie v0.9.0`, and `Qwen3.8-Flash-Next`

**Status:** COMPLETE (2026-12-26)
**Raw artifacts:** `results/omlx-0.8.9-nemotron-cascade3-oq8e.json`, `results/coding-eval-nemotron-cascade3-oq8e.json`, `results/omlx-0.8.9-qwen38-flash-next-oq4e.json`, `results/omlx-0.8.9-hy41-flash-4bit.json`, `results/ds4-nemochonk-flash-422b.json`, `results/omlx-0.8.9-nemochonk-flash-422b-oq4e-offload.json`, `results/omlx-0.8.9-deepseek-v41-flash-oq25h-offload.json`, `results/genie-0.9.0-nemochonk-nano.json`

### 1. `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` (`dsif2012/...-oQ8e`, `31.43 GiB` loaded, `nemotron_h`)
- **Throughput (`oMLX 0.8.9`, thinking off, no spec):** codegen **`99.1` tok/s** (`ttft 0.14s`) · code edit **`96.3` tok/s** (`ttft 0.40s`) · **4× concurrent `206.4` tok/s** gen / **`197.5` tok/s** wall · `TTLLRUCache` sanity **`97.7` tok/s**, `exit 0`.
- **194-task Coding Accuracy (`temperature=0`, `cc=4`, default reasoning):**
  - HumanEval: **`71.95%`** (`118/164`), **`44` truncations** at `max_tokens=2048` (`mean 1,160` tok/task; **non-truncated `118/120` = `98.3%`**). 4× eval throughput **`201.9` tok/s**.
  - LiveCodeBench (det-30): **`50.00%`** (`15/30`: `9/11` E, `5/12` M, `1/7` H), **`14` truncations** at `max_tokens=16384` (`mean 9,719` tok/task, `98.3%` reasoning tokens; **non-truncated `15/16` = `93.8%`**). 4× eval throughput **`184.7` tok/s**.
  - **Finding:** Blazing fast raw hybrid architecture at half Qwen4's RAM, but default greedy `temperature=0` induces severe overthinking/repetition loops.

### 2. `tencent/Hy4.1-flash` (`Xylolabs/Hy4.1-flash-MLX-4bit`, 220B MoE + Native Engram SSD Offload)
- **Setup:** Stock `oMLX 0.8.9`, `hy4_engram_ssd_offload: true`, `mtp_enabled: false`. (`122.7 GiB` disk / `128.84 GB` est → **`86.10 GB` actual resident RAM**; `~42.7 GB` Engram n-gram tables streamed sparsely from NVMe.)
- **Results (raw decode; DFly2.1 speculative drafting awaits `oMLX PR #7000`):**
  - Single codegen (`400` tok, median of 3): **`24.8` tok/s** (`ttft 0.60s`).
  - Single code edit (`450` tok, median of 3): **`24.6` tok/s** (`ttft 1.72s`).
  - 4× concurrent (`1,200` tok, 2-batch mean): **`52.3` tok/s** gen / **`49.8` tok/s** wall (`2.1×` scaling).
  - Coding sanity (`TTLLRUCache`): `988` tok @ **`23.9` tok/s**, **`python3` exit `0`**.
- **Compatibility note:** `Hy4.1-flash-oQ4e-mtp` checkpoints containing `language_model.dfly.logit_correction.*` tensors fail strict loading on stock `oMLX 0.8.9` even with `mtp_enabled: false` (require `PR #7000`); clean non-`dfly` MLX builds like `Xylolabs/Hy4.1-flash-MLX-4bit` run natively today.

### 3. Oversized MoE Expert SSD Offload Showdown (`oMLX 0.8.9` vs `ds4 3ac9b79`)

| Model | Engine & Mode | Disk | Resident RAM | Single Decode (`codegen` / `edit` / `long`) | 4× Conc Agg | Coding Sanity |
|---|---|---:|---:|---|---:|---|
| **`DeepSeek-V4.1-Flash-1214`** (552B) | `ds4 3ac9b79` · `--ssd-streaming` (`Q2` GGUF) | `341 GiB` | `97.9 GiB` | **`17.4–18.6`** steady · `14.6` essay · `15.5` code | — | **Pass (`exit 0`)** |
| **`DeepSeek-V4.1-Flash-1214`** (`oQ2.5h-ngram-mtp`) | `oMLX 0.8.9` · Expert (`33%`) + Engram SSD offload + **MTP ON** | `393 GiB` | **`80.2 GB`** | `13.5` codegen (`13.9` warm) · `14.1` edit · **`16.8`** long code | `12.2` tok/s | **Pass (`exit 0`)** |
| **`NemoChonk-Flash-422B`** (422B) | `ds4 3ac9b79` · `--ssd-streaming` (`Q2_K` GGUF) | `147 GiB` | `97.7 GiB` | **`14.4`** essay · `13.2` (2.4K ctx) · **`15.3`** code | — | `15.3` tok/s |
| **`NemoChonk-Flash-422B`** (`oQ4e-mtp`) | `oMLX 0.8.9` · Expert SSD offload (`22%`, MTP off) | `226 GiB` | **`64.6 GB`** | `6.5` codegen · `6.0` edit | `10.1` tok/s | Truncated @ 1K |

- **`EXP-002` Part 3 (`ds4` `NemoChonk-Flash-422B` `Q2_K`):** `97.72 GiB` planned @ 32K ctx (`16.76 GiB` locked + `70.35 GiB` dynamic pool = `10,454` experts @ `6.89 MiB`), **`151.7` tok/s** 2.4K prefill, **`14.4–15.3` tok/s** decode, NVMe avg `1,732 MB/s` / **peak `6,690 MB/s`**.
- **Takeaway:** `oMLX 0.8.9`'s native `deepseek_v41` offload (`oQ2.5h-ngram-mtp` with MTP ON + Engram SSD offload + 33% expert residency in `80.2 GB` RAM) hits **`13.5–16.8` tok/s** and passes `TTLLRUCache` (`exit 0`) — nearly matching `ds4` at higher 2.5-bit Trellis precision and `~18 GB` lower RAM, with full OpenAI API serving. For `NemoChonk-Flash-422B`, `ds4` `Q2_K` is ~2.3× faster single-stream than `oMLX` `oQ4e` offload (due to smaller 2-bit expert slabs and larger dynamic cache; note `oQ3.5h` Trellis builds are not yet supported by `oMLX`'s `mistral_large5` offload layout).

### 4. Three-Way Runtime Showdown on `NemoChonk-Nano-95B-A7B` (`oMLX 0.8.9` vs `GPUStack Genie v0.9.0` vs `ds4 3ac9b79`)

| Runtime | Checkpoint | Resident RAM | Single Codegen | Single Code Edit | 4× Conc Agg (Gen / Wall) |
|---|---|---:|---:|---:|---:|
| **`oMLX 0.8.9`** (`--with-custom-kernel`) | `oQ4e-mtp` (MLX, native MTP) | `54.8 GiB` | **`75.2` tok/s** | **`106.4` tok/s** | **`151.1` / `142.7` tok/s** |
| **`GPUStack Genie v0.9.0`** (`--no-expert-streaming`) | `oQ4e-mtp` (identical MLX, native MTP) | `53.1 GiB` | `67.2` tok/s | `98.7` tok/s | `134.7` / `126.5` tok/s |
| **`ds4 3ac9b79`** (`--mtp`) | `Q8_0-MXFP4.gguf` | `52.6 GiB` | `60.4` tok/s | `63.0` tok/s | — |

- `Genie v0.9.0` loaded our existing `mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp` directory with zero conversion (`9.75s` boot, `53.1 GiB` UMA) and decisively beat `ds4` (+11% codegen, +57% code edit, plus native 4× batching), while `oMLX 0.8.9` stayed `+7–12%` faster across all workloads.

### 5. `Qwen3.8-Flash-Next-oQ4e-mtp` (`qwen4_exp`, PLE SSD Offload)
- Loaded at **`70.93 GB` actual RAM** (`105.29 GB` est with PLE on SSD): **`96.5` tok/s** codegen · **`112.5` tok/s** code edit · **`117.9` tok/s** 4× agg (`110.2` wall) · `TTLLRUCache` sanity `928` tok @ **`100.2` tok/s**, **`exit 0`**.

---

## EXP-005 — Coding Accuracy & Quant Parity Matrix (`HumanEval` 164 + `LiveCodeBench` det-30) + `Muse-Glimmer-1.5-30B-oQ6e` Co-Residency

**Status:** COMPLETE (2026-12-24)
**Raw artifacts:** `results/coding-eval-qwen4-oq8e.json`, `results/coding-eval-glimmer-oq8e.json`, `results/coding-eval-glimmer-oq6e.json`, `results/coding-eval-glimmer-4bit.json`, `results/coding-eval-nemochonk-nano-oq4e.json`, `results/omlx-0.8.9-glimmer-oq6e.json`

### Goal
1. Verify directly on our M2 Ultra (`oMLX 0.8.9`) that our selected MLX quantizations (`4-bit QAD-INT4`, `6-bit oQ6e`, `8-bit oQ8e`, `oQ4e-mtp`) are not silently underperforming on real executable coding tasks (`HumanEval` 164 + `LiveCodeBench` det-30: 11 Easy / 12 Medium / 7 Hard).
2. Test `seudonym/Muse-Glimmer-1.5-30B-oQ6e-MLX-6bit` (`27.20 GB`) + 4-bit DFlash2 as a **zero-eviction co-resident partner** alongside `Qwen4-35B-A3B-oQ8e-mtp`.

### 1. Coding Accuracy Results (`temperature=0`, `cc=4`, `X-oMLX-Cache: off`, `max_tokens=2048` HE / `16384` LCB)

| Model | RAM | HumanEval (164) | LiveCodeBench (30) | LCB Easy / Med / Hard | LCB Mean Tokens | 4× Eval Agg `tok/s` (HE / LCB) | Truncated (HE / LCB) |
|---|---:|---:|---:|---|---:|---:|---:|
| **`Muse-Glimmer-1.5-30B-oQ8e`** (`effort=low/med`) | `35.7 GB` | **`96.95%`** (`159/164`) | `93.33%` (`28/30`) | `11/11` · `12/12` · `5/7` | **`1,089`** | `59.6` / `69.0` | `0` / `0` |
| **`Muse-Glimmer-1.5-30B-oQ6e`** (`effort=low/med`) | `29.6 GB` | `96.34%` (`158/164`) | **`96.67%`** (`29/30`) | `11/11` · `12/12` · **`6/7`** | `1,243` | `63.5` / `71.2` | `0` / `0` |
| **`Muse-Glimmer-1.5-30B` 4-bit QAD** (`effort=low/med`) | **`17.4 GB`** | `95.73%` (`157/164`) | **`96.67%`** (`29/30`) | `11/11` · `12/12` · **`6/7`** | `1,143` | `75.0` / `82.6` | `1` / `0` |
| **`Qwen4-35B-A3B-oQ8e-mtp`** (`effort=low/high`) | `62.1 GB` | `95.73%` (`157/164`) | `90.00%` (`27/30`) | `11/11` · `11/12` · `5/7` | `2,036` | **`209.4` / `164.6`** | `2` / `2` |
| **`NemoChonk-Nano-95B-A7B-oQ4e-mtp`** (default) | `58.9 GB` | `90.24%` (`148/164`) | `83.33%` (`25/30`) | `10/11` · `11/12` · `4/7` | `3,990` | `139.1` / `130.5` | `11` / `4` |

### 2. `Muse-Glimmer-1.5-30B-oQ6e-MLX-6bit` Solo Speed & Qwen4 Co-Residency
- **Solo HTTP medians (`27.54 GiB` / `29.6 GB` loaded, 4-bit DFlash2, `effort=low`, 128 tok):** `code` **`44.0` tok/s** · `json` **`57.4` tok/s** · `prose` **`40.1` tok/s**.
- **Co-residency with `Qwen4-35B-A3B-oQ8e-mtp` (`90.4 GiB` est / `91.5 GB` actual combined under `112.1 GB` ceiling):**
  - **Zero evictions across all 4 alternating sequential turns** (`Glimmer6` TTFT `0.83s / 0.83s` @ `44.2–48.7` tok/s; `Qwen4` TTFT `0.25s / 0.13s` @ `142.9–153.1` tok/s).
  - Simultaneous parallel pair succeeded cleanly (`39.1` + `38.1` tok/s) with **`0 MB` swap** and **`24%` system free memory**.

### Verdict
- **No MLX quant degradation:** All three Muse Glimmer 1.5 builds (`4-bit QAD-INT4`, `6-bit oQ6e`, `8-bit oQ8e`) sit at the top of our coding leaderboard (`95.7–97.0%` HumanEval, `93.3–96.7%` LiveCodeBench) with compact reasoning traces (~1.1K tokens/task).
- **Clear role split:**
  - **Fastest interactive coder:** `Qwen4-35B-A3B-oQ8e-mtp` (`209 tok/s` 4×, `95.7%` HE / `90.0%` LCB, fastest total wall time: `10.6 min` for all 194 tasks).
  - **Best co-resident heavy coder:** `Muse-Glimmer-1.5-30B-QAD-INT4` (`17.4 GB`, fastest Glimmer at `75–83 tok/s` 4×, `96.7%` LCB) or **`Muse-Glimmer-1.5-30B-oQ6e`** (`29.6 GB`, `96.3%` HE / `96.7%` LCB, verified eviction-free alongside Qwen4).
  - **NemoChonk Nano caveat:** Verbose default reasoning (`3,990` tok/task on LCB, `11` HE + `4` LCB truncations) dragged down its scores here relative to its OpenEvals agentic rank.

---

## EXP-004 — `oMLX 0.8.7 → 0.8.9`, Qwen4 DFlash2 A/B, Muse-Glimmer-1.5 (4-bit & 8-bit), Co-Residency Guard & RAM-Only KV Cache

**Status:** COMPLETE (2026-12-23)
**Raw artifacts:** `results/omlx-0.8.7-qwen4.json`, `results/omlx-0.8.9-qwen4.json`, `results/omlx-0.8.9-qwen4-dflash2-ab.json`, `results/omlx-0.8.9-glimmer-oq8e.json`, `results/glimmer-dflash-0.8.9-4bit.jsonl`

### 1. `oMLX 0.8.7 → 0.8.9` Upgrade Benchmark (`Qwen4-35B-A3B-oQ8e-mtp`)
- **Setup:** Native MTP enabled (`mtp_enabled: true`, `dflash_enabled: false`), `--with-custom-kernel`, `temperature=0`, thinking off, `X-oMLX-Cache: off`.
- **Results:**
  - Single-request codegen (`400` tok, 3-run median): `148.1` → **`152.3` tok/s** (**+2.8%**, variance tightened from `146.9–153.9` to `152.3–152.7`).
  - Single-request code edit / rename (`438` tok, 3-run median): `218.3` → **`226.2` tok/s** (**+3.6%**).
  - 4× concurrent aggregate (`4 × 300 = 1,200` tok, 2-batch mean): `181.6` → **`219.0` tok/s** (**+20.6%**; wall throughput `168.7 → 206.8` tok/s, avg batch wall `7.14s → 5.81s`, per-request `47.0 → 56.0` tok/s).

### 2. RAM-Only KV Cache ("Hot Cache Only") Verification
- **Motivation:** Avoid multi-TB/day SSD KV-cache write amplification during coding-agent loops.
- **Required settings in `oMLX 0.8.9`:**
  ```json
  "hot_cache_only": true,
  "gdn_ssd_split_enabled": false,
  "hot_cache_max_size": "16GB"
  ```
  *(Note: leaving `gdn_ssd_split_enabled: true` fails settings validation; leaving `hot_cache_max_size: "0"` silently drops all KV blocks; `"auto"` is rejected.)*
- **Verification:** Multi-turn `3,131`-token shared-prefix test hit **`3,107 / 3,131` cached tokens (`99.2%`)** in RAM, dropping TTFT from **`2.12s` → `0.17s`** (`12×`) with **0 bytes written** to the SSD cache directory.

### 3. `Qwen4-35B-A3B-oQ8e-mtp`: Native MTP vs DFlash2 (`RadixArk/Qwen4-35B-A3B-Dflash2`)
- **Setup:** `RadixArk/Qwen4-35B-A3B-Dflash2` (`790 MB` BF16, `block_size=8`, Apache-2.0) tested in BF16 (`quant=false`) and 4-bit on load (`quant=true`) with `mtp_enabled: false`, compared against Native MTP (`mtp_enabled: true`).

| Config | Resident RAM | Single Codegen | Single Code Edit | 4× Concurrent Agg (Gen / Wall) | Codegen Accept |
|---|---:|---:|---:|---:|---:|
| **Native MTP (winner)** | `58.07 GiB` | **`147.3` tok/s** | `219.4` tok/s | **`221.0` / `209.5` tok/s** (`5.73s`) | **83.4–84.2%** (`3.05` tok/cyc) |
| DFlash2 4-bit on load | `57.78 GiB` | `135.8` tok/s | **`241.6` tok/s** (peak `253.9`) | `195.3` / `187.5` tok/s (`6.41s`) | 77.9–79.7% (`2.67` tok/cyc) |
| DFlash2 BF16 | `57.83 GiB` | `125.6` tok/s | `211.9` tok/s | `183.3` / `175.6` tok/s (`6.87s`) | 77.0–78.7% (`2.70` tok/cyc) |

- **Lossless parity:** Identical SHA-256 digest (`544a5c56b281`) across all three configs on code edit.
- **Verdict:** On 8-bit `oQ8e` (`62 GB`), verifying 8-token DFlash2 blocks is bandwidth-heavier and has lower acceptance than depth-3 native MTP. **Native MTP kept active** on `oQ8e`.

### 4. `Muse-Glimmer-1.5-30B` + 4-bit DFlash2 (4-bit `0.8.7 → 0.8.9` & 8-bit `oQ8e` + Co-Residency)
- **4-bit `bench.py` (`0.8.7 → 0.8.9`, `#6913` M1–M4 DFlash kernels, 3-run medians, 128 tok, `reasoning_effort="low"`):**
  - `code`: `52.7` → **`62.5` tok/s** (**+18.7%**) · `json`: `58.7` → **`69.6` tok/s** (**+18.5%**) · `prose`: `54.4` → **`73.9` tok/s** (**+35.7%**) · peak RAM `19.28` → **`19.00 GB`**.
  - **100% lossless:** all three SHA-256 digests (`2d76a2b3d0`, `d15a4d8f48`, `e00a147186`) bit-identical across `0.8.7` and `0.8.9`.
  - Live HTTP (`17.36 GB` loaded): **`74.6` (code) / `72.3` (json) / `78.8` (prose) tok/s** (`82.4–85.5%` accept, `4.00–4.27` tok/cycle).
- **8-bit `merge-pt/Muse-Glimmer-1.5-30B-oQ8e` + 4-bit DFlash2 (`35.68 GB` loaded, live HTTP):**
  - `code`: **`47.7` tok/s** (`78.8%` acc) · `json`: **`56.5` tok/s** (`85.3–88.0%` acc) · `prose`: **`37.3` tok/s** (`65.5%` acc).
  - **1,134-token Python coding check (`TTLLRUCache` + assertions):** **`84.4` tok/s** (**93.3% accept**, **`6.07` tok/cycle**) — **passed `python3` exit `0` (`All tests passed`)**.
- **Co-residency test (`Qwen4-35B-A3B-oQ8e-mtp` + `Muse-Glimmer-1.5-30B-oQ8e`):**
  - Combined footprint (`96.51 GiB` est / `98.5 GB` actual) ran simultaneously with `0 MB` swap (`48.5` + `130.8` tok/s parallel, `19%` free RAM), **but** exceeds the `balanced` guard soft target (`91.9–95.0 GiB`), causing idle eviction/reload thrashing on alternating turns. Keep Qwen4 solo or pair Qwen4 with **4-bit** Glimmer (`~78 GiB` combined) for frictionless co-residency.

---

## EXP-003 — Fermion Neutrino-2 (26.4B Looped, 4.84 GB) M2 Ultra Baseline (`fermion-research 0.3.7`)

**Status:** COMPLETE (2026-12-23) — Watching Hugging Face for an MLX conversion or M2-tuned Metal kernels.
**Raw artifact:** `results/neutrino2-m2-ultra.json`

### Setup
- Runtime: `fermion-research 0.3.7` (`libfermion_n2.dylib` + `fermion_n2.metallib`, Fermion-KV Balanced @ 32K ctx)
- Weights: `FermionResearch/Neutrino-2` (`neutrino-2-mac.weights`, `4.84 GB`) + `FermionResearch/Neutrino-2-Draft` (`131 MB` speculative head)
- Footprint: **`5.47 GB` resident RAM** (`4.91 GB` weights + `303 MB` KV cache), `8.23s` cold load.

### Results (greedy `temperature=0`, `reasoning_effort="none"` on identical Qwen4 prompts)

| Workload | Neutrino-2 (`--no-spec`) | Neutrino-2 (draft head ON) | Qwen4-35B (`oMLX 0.8.9`, ref) |
|---|---:|---:|---:|
| Code gen (`400` tok, median of 3) | **38.2 tok/s** (`38.18–38.22`) | **70.5 tok/s** (`62.07–74.15`, `tau ≈ 5.7`) | `152.3` tok/s |
| Code edit (`450` tok, median of 3) | **37.9 tok/s** (`37.83–37.87`) | **80.4 tok/s** (`71.42–81.68`, `tau ≈ 7.4`) | `226.2` tok/s |
| Math reasoning (`effort="medium"`, `707` tok) | — | **59.7 tok/s** (`tau = 3.17`, exact answer `15`) | — |

- **Prefill:** cold ~400-token code-edit prompt `1.55s` (`0.08s` warm `snap_turn` cache hit).
- **M2 vs M5 observation:** Trails Fermion’s reported M5 MacBook Air speeds (`44.4` raw / `102.1` spec) despite M2 Ultra’s ~5× higher memory bandwidth (~800 vs ~153 GB/s), confirming the bundled Metal 4 runtime is not yet optimized for M2-generation GPUs. Strong candidate to re-benchmark if an MLX conversion or M2 kernel release lands.

---

## EXP-002 — Mistral 5 Nano (95B) & DeepSeek-V4.1-Flash `1214` (552B) via `ds4` (`3ac9b79`) & `oMLX 0.8.9`

**Status:** COMPLETE (3/3 — 2026-12-23 / 2026-12-26) — `mistral5-nano`, `DeepSeek-V4.1-Flash-1214`, and `mistral5-flash` (`422B`, see also `EXP-006`) all complete.
**Raw artifacts:** `results/omlx-0.8.9-nemochonk-nano.json`, `results/ds4-deepseek-v4.1-flash-1214.json`, `results/ds4-nemochonk-flash-422b.json`

### Part 1: Mistral 5 NemoChonk Nano (95B-A7B) — `ds4` (`Q8_0-MXFP4.gguf`) vs `oMLX 0.8.9` (`oQ4e-mtp`)

| Metric | `ds4 3ac9b79` (`Q8_0-MXFP4.gguf`) | **`oMLX 0.8.9` (`oQ4e-mtp`)** | `Qwen4-35B` (`oMLX 0.8.9`, ref) |
|---|---:|---:|---:|
| Resident memory | `52.61 GiB` (@16K) / `52.96 GiB` (@32K) | `54.81 GiB` (MTP on) / `53.05 GiB` (off) | `58.01 GiB` |
| Long prefill (`2K–3.4K` tok) | `725.1` tok/s (2K, MTP on) | **`802.9`** (off) / `680.1` tok/s (on, 3.4K) | — |
| Single codegen (no MTP) | `52.8` tok/s | **`69.0` tok/s** (**+30.7%**) | — |
| Single codegen (MTP on) | `59.5–60.4` tok/s (`d1`, 60% acc) | **`75.2` tok/s** (**+25%**, 60–62% acc) | `147.3` tok/s |
| Single code edit (MTP on) | `61.8–63.0` tok/s (`d1`, 79% acc) | **`106.4` tok/s** (**+69%**, 73% acc + copy) | `219.4` tok/s |
| 2× concurrent (MTP on) | — | **`118.3` tok/s** agg (`60.0`/req, shared MTP) | — |
| 4× concurrent (MTP on) | — | **`151.1` tok/s** agg (`8.41s` wall, `38.6`/req) | `221.0` tok/s |

- **Coding sanity check (`oMLX 0.8.9`):** 2,048-token Python `TTLLRUCache` + unit assertions generated at **`85.7` tok/s** (`67.5%` accept) → **passed `python3` exit `0`**.
- **Verdict:** `oMLX 0.8.9` decisively beats `ds4` for Mistral 5 Nano on M2 Ultra (`+25–69%` decode, native shared 2×/4× batching). Strong swap-tier alternative (~55 GiB); `Qwen4-35B` stays ~2× faster for interactive daily use.

### Part 2: `DeepSeek-V4.1-Flash-1214` (`341 GiB` GGUF, `ds4 3ac9b79`, `--ssd-streaming`, oMLX stopped)
- **Memory budget:** `97.90 GiB` planned @ 32K ctx (`9.37 GiB` locked non-routed + `73.51 GiB` dynamic cache = `7,930` experts + `7.12 GiB` prefill reserve + `7.90 GiB` context; Engram disk-only).
- **512-token steady essay (`--think-level 0 --temp 0`):** **`14.64` tok/s** (`48.7s` wall); NVMe read bandwidth **avg `1,927 MB/s`**, **peak `4,544 MB/s`**.
- **`ds4-bench` sweep (`2048` & `4096` ctx, `128` gen tokens):**
  - `2048` ctx: prefill **`110.24` tok/s** (`+33.8%` vs EXP-001) · steady decode **`18.62` tok/s** (`+103%` vs EXP-001) · TTFT `1,259 ms`.
  - `4096` ctx: prefill **`183.40` tok/s** (`+151%` vs EXP-001) · steady decode **`17.43` tok/s** (`+13.6%` vs EXP-001) · TTFT `1,455 ms`.
- **Coding sanity check:** `--think-level 25` ran at **`16.48` tok/s**; `--think-level 0` (`15.49` tok/s, 120-line Python `TTLLRUCache` + assertions) **passed `python3` exit `0` (`All assertions passed.`)**.
- **NVMe thermals & wear:** `30°C → 39°C`, `0%` wear, `~0.77 TB` read across 4 runs, `~0` writes.

---

## EXP-001 — DeepSeek-V4.1-Flash `1017` (552B/16B-Active) via `ds4` (`68112aa`) SSD Streaming

**Status:** COMPLETE (2026-12-19) — Superseded by `EXP-002` (`1214` + `3ac9b79`).

### Summary Results (`--ssd-streaming`, oMLX stopped)
- **Memory budget:** `97.90 GiB` planned @ 32K ctx (`7,930` experts @ 9.49 MiB; Engram disk-only).
- **512-token essay (`--think-level 0 --temp 0`):** **`14.22` tok/s** (`46.0s` wall), NVMe avg `1,679 MB/s` / peak `3,444 MB/s`.
- **`ds4-bench` sweep:** `2048` ctx `82.41` tok/s prefill / `9.15` tok/s steady; `4096` ctx `72.96` tok/s prefill / **`15.34` tok/s steady** (TTFT `563 ms`).
- **Verdict:** Proved 341 GiB MoE SSD streaming on M2 Ultra 128 GB is genuinely usable (`14–15` tok/s, `0` OOM, `0%` NVMe wear), beating typical `1–2` tok/s offload paths by `~7–15×`.
