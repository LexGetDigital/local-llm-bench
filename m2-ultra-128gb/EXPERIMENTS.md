# Experiments — Apple M2 Ultra 128 GB

Chronological runbooks and measured results for local inference experiments on the **Apple M2 Ultra 128 GB** node. Newest experiments first.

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

**Status:** 2/3 COMPLETE (2026-12-23) — `mistral5-nano` and `DeepSeek-V4.1-Flash-1214` done; `mistral5-flash-balanced` (422B) pending.
**Raw artifacts:** `results/omlx-0.8.9-nemochonk-nano.json`, `results/ds4-deepseek-v4.1-flash-1214.json`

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
