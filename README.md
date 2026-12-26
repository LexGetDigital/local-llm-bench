# local-llm-bench

Reproducible local LLM inference benchmarks, model evaluations, and engine experiments by **LexGetDigital**.

We benchmark open-weight models and local inference engines on real consumer and workstation hardware — measuring decode throughput, prefill speed, concurrent batching, speculative decoding (`MTP` / `DFlash2`), memory residency, NVMe streaming behavior, and executable coding sanity checks.

![Apple M2 Ultra 128 GB — Local LLM Coding Frontier & 128 GB Memory-Wall Benchmarks](m2-ultra-128gb/charts/m2-ultra-frontier-overview.png)

*Individual high-DPI panels: [Coding Frontier (`m2-ultra-coding-frontier.png`)](m2-ultra-128gb/charts/m2-ultra-coding-frontier.png) · [128 GB Memory Wall (`m2-ultra-memory-wall.png`)](m2-ultra-128gb/charts/m2-ultra-memory-wall.png) · Regenerate via [`m2-ultra-128gb/scripts/plot_frontier.py`](m2-ultra-128gb/scripts/plot_frontier.py).*

## Hardware Profiles

| Profile | Machine | Memory / Bandwidth | Primary Engines | Notes |
|---|---|---|---|---|
| [`m2-ultra-128gb/`](m2-ultra-128gb/README.md) | Mac Studio (Apple M2 Ultra, 60-core GPU) | 128 GB Unified Memory (~800 GB/s), 8 TB NVMe | `oMLX`, `ds4` (DwarfStar), `Genie`, `fermion-research` | Active baseline node; wired GPU limit 112 GiB · [Graveyard / Skipped & Broken Checkpoints](m2-ultra-128gb/MODEL_EVAL.md#graveyard--skipped--broken-checkpoints) |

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
    ├── README.md              # Hardware profile & headline findings
    ├── MODEL_EVAL.md          # Model evaluation matrix, OpenEvals cross-check & Graveyard
    ├── EXPERIMENTS.md         # Reproducible experiment runbooks & logs
    ├── CHANGELOG.md           # Lab milestone changelog
    ├── charts/                # Publication-grade frontier & memory-wall PNGs (generated from results/)
    ├── scripts/               # Parameterized benchmark & charting scripts (no hardcoded paths/keys)
    └── results/               # Raw measured JSON & JSONL outputs
```

## License

MIT — see [LICENSE](LICENSE).
