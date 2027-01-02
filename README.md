# local-llm-bench

Reproducible local LLM inference benchmarks, model evaluations, and engine experiments by **LexGetDigital**.

We benchmark open-weight models and local inference engines on real consumer and workstation hardware — measuring decode throughput, prefill speed, concurrent batching, speculative decoding (`MTP` / `DFlash2`), memory residency, NVMe streaming behavior, and executable coding sanity checks.

## Quick Navigation (Humans & AI Agents)

- **Single-read machine-readable index (AI agents):** [`m2-ultra-128gb/leaderboard.json`](m2-ultra-128gb/leaderboard.json) — full structured coding accuracy, throughput, SSD-offload sweep, recommended stack, and Graveyard in one JSON file.
- **Standalone 16:9 dark-mode charts:** [1. Coding Frontier](m2-ultra-128gb/charts/m2-ultra-coding-frontier.png) · [2. Accuracy vs. Resident RAM (GiB)](m2-ultra-128gb/charts/m2-ultra-accuracy-vs-ram.png) · [3. Breaking the 128 GiB Memory Wall](m2-ultra-128gb/charts/m2-ultra-memory-wall.png) · [4. Routable 8-Domain Radar (`EXP-012`)](m2-ultra-128gb/charts/m2-ultra-routable-radar.png) (regenerated from `results/*.json` via [`plot_frontier.py`](m2-ultra-128gb/scripts/plot_frontier.py) and [`plot_routable_radar.py`](m2-ultra-128gb/scripts/plot_routable_radar.py)).
- **Deep dives:** [M2 Ultra 128 GiB README](m2-ultra-128gb/README.md) · [Abliterated vs. Base Retention](m2-ultra-128gb/README.md#abliterated-vs-base-intelligence-retention) · [Model Eval Matrix & Graveyard](m2-ultra-128gb/MODEL_EVAL.md#graveyard--skipped--broken-checkpoints) · [Experiment Runbooks (`EXP-001`–`EXP-013`)](m2-ultra-128gb/EXPERIMENTS.md) · [Raw JSON/JSONL Results](m2-ultra-128gb/results/).

## M2 Ultra 128 GiB Visual Highlights

**1. Coding Frontier — Accuracy vs. Wall-Clock Speed:** Compact reasoning lets `Muse-Glimmer-1.5` (4-bit `17.4 GiB`, `96.7%` LCB @ `4.34` tasks/min; abliterated 4-bit `20.4 GiB`, `93.3%` LCB @ `3.98` tasks/min) rival `Qwen4-35B oQ8e` (`58.1 GiB`, `90.0%` LCB @ `4.85` tasks/min, with `Qwen4-35B AD-4b [Abl]` setting the wall-clock high at `5.32` tasks/min); `Qwen4-35B oQ3e` (`28.8 GiB`) retains `86.7%` LCB and decisively beats `oQ3h` (`73.3%`) while unlocking **0-eviction triple residency (`78.8 / 128 GiB`)**.

![Coding Frontier: LiveCodeBench-30 Accuracy vs. Effective Tasks/Min](m2-ultra-128gb/charts/m2-ultra-coding-frontier.png)

**2. Accuracy vs. Resident RAM (GiB):** The `<32 GiB` co-residency sweet spot spans our 4-point `Muse-Glimmer-1.5` curve (`10.9–33.2 GiB`) and `Qwen4-35B` curve (`oQ3e 28.8 GiB → oQ8e 58.1 GiB`) alongside `Inkling-2-Mini 26B` (`16.8 GiB`), while orange diamonds (`◆`) plot 4 curated `abliterated` MLX checkpoints (`94.6%–100.6%` combined 194-task retention vs. base).

![Accuracy vs. Resident RAM (GiB)](m2-ultra-128gb/charts/m2-ultra-accuracy-vs-ram.png)

**3. Breaking the 128 GiB Memory Wall (26B → 552B):** Across `oMLX 0.8.9`, `GPUStack Genie v0.9.0`, `WarpGrid`, and `ds4`, NVMe SSD offload streams `220B–552B` checkpoints (`123–393 GiB` disk) in `77–98 GiB` RAM — with `Genie v0.9.0` leading 4× `DeepSeek-V4.1` (`22.5` tok/s @ `77.3 GiB`) and tuned `oMLX` (`40%` + MTP) leading long Python code (`18.8` tok/s @ `93.3 GiB`).

![Breaking the 128 GiB Memory Wall: Model Scale vs. Decode Speed](m2-ultra-128gb/charts/m2-ultra-memory-wall.png)

**4. Routable 8-Domain Capability Radar (`EXP-012`, `336` Tasks × `5` Workers × `3` Live Local Routers):** Co-resident routing under a `3.2 GiB` local `Qwen3.5-4B` System-1 router (`89.9%` domain accuracy, `260 ms` p50) beats every solo model — **`Glimmer-1.5 6-bit` + `NemoChonk-Nano 95B` + `Qwen3.5-4B` (`85.5 GiB`)** reaches **`90.99%` live routed macro** (`+1.46 pp` over solo `Qwen4-35B oQ8e` at `89.53%`), and adding `Inkling-2-Mini 26B` (`102.3 GiB`) hits **`91.25%`**.

![Routable 8-Domain Capability Radar](m2-ultra-128gb/charts/m2-ultra-routable-radar.png)

## Hardware Profiles

| Profile | Machine | Memory / Bandwidth | Primary Engines | Notes |
|---|---|---|---|---|
| [`m2-ultra-128gb/`](m2-ultra-128gb/README.md) | Mac Studio (Apple M2 Ultra, 60-core GPU) | 128 GB Unified Memory (~800 GB/s), 8 TB NVMe | `oMLX`, `OXIL`, `Genie`, `WarpGrid`, `ds4`, `fermion-research` | Active baseline node; wired GPU limit 112 GiB · [Graveyard / Skipped & Broken Checkpoints](m2-ultra-128gb/MODEL_EVAL.md#graveyard--skipped--broken-checkpoints) |

## Methodology

- **Deterministic decode:** Unless noted otherwise, throughput benchmarks use `temperature: 0.0` (greedy) with prefix caching bypassed (`X-oMLX-Cache: off` or cold prompts) so decode speeds reflect real compute/memory throughput rather than cache shortcuts.
- **Repeated runs:** Single-request benchmarks report 3-run medians; concurrent batch tests report 2-batch means across 2× or 4× simultaneous requests (`300` tokens/request).
- **Lossless speculation verification:** Speculative decoding (`MTP`, `DFlash2`) is verified against baseline runs using SHA-256 output digests and server-reported acceptance rates (`tok/cycle`).
- **Executable coding sanity checks:** Beyond synthetic `tok/s`, candidate models generate self-contained Python implementations (e.g., thread-safe TTL LRU cache + unit assertions) that are executed directly under `python3` to verify `exit 0`.
- **External leaderboard cross-checks:** Model selection is periodically cross-checked against the [OpenEvals Local LLM Leaderboard](https://huggingface.co/spaces/OpenEvals/local-llm-leaderboard) (DeepSWE-113, Terminal-Bench 2.1/4.1, PLE) and verified directly against Hugging Face model trees.

## Repository Layout

```text
local-llm-bench/
├── .github/workflows/ci.yml   # JSON/JSONL validation + gitleaks secret scanning
├── LICENSE                    # MIT License
├── README.md                  # Repository overview and hardware index
└── m2-ultra-128gb/            # Apple M2 Ultra 128 GB benchmark suite
    ├── README.md              # Hardware profile, 3 standalone charts & headline findings
    ├── leaderboard.json       # Machine-readable single-read index for AI agents & tooling
    ├── MODEL_EVAL.md          # Model evaluation matrix, OpenEvals cross-check & Graveyard
    ├── EXPERIMENTS.md         # Reproducible experiment runbooks & logs
    ├── CHANGELOG.md           # Lab milestone changelog
    ├── charts/                # 3 standalone 16:9 dark-mode PNGs (generated from results/)
    ├── scripts/               # Parameterized benchmark & charting scripts (no hardcoded paths/keys)
    └── results/               # Raw measured JSON & JSONL outputs
```

## License

MIT — see [LICENSE](LICENSE).
