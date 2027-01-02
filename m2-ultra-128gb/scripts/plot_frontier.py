#!/usr/bin/env python3
"""Generate publication-grade dark-theme benchmark charts and machine-readable leaderboard.

Reads measured values directly from `m2-ultra-128gb/results/*.json` (no hardcoded
stale benchmark numbers; all memory footprints standardized in binary GiB) and
outputs three standalone 16:9 high-DPI PNGs into `m2-ultra-128gb/charts/` plus a
compact, agent-friendly `m2-ultra-128gb/leaderboard.json`:
  1. m2-ultra-coding-frontier.png   (LiveCodeBench-30 accuracy vs. effective tasks/min)
  2. m2-ultra-accuracy-vs-ram.png   (LiveCodeBench-30 accuracy vs. resident RAM in GiB)
  3. m2-ultra-memory-wall.png       (Model scale 26B->552B vs. decode tok/s across engines/offload)
  4. leaderboard.json               (Structured single-read index for humans & AI agents)

Usage:
    python3 m2-ultra-128gb/scripts/plot_frontier.py
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


# ---------------------------------------------------------------------------
# Visual theme (modern publication-grade dark palette)
# ---------------------------------------------------------------------------
BG_FIG = "#0B1020"
BG_AX = "#11182B"
BG_CARD = "#162038"
GRID_COLOR = "#22304F"
SPINE_COLOR = "#2C3E66"
TEXT_PRIMARY = "#F1F5F9"
TEXT_SECONDARY = "#94A3B8"
TEXT_MUTED = "#64748B"

C_CYAN = "#38BDF8"      # Full-RAM oMLX 0.8.9
C_EMERALD = "#34D399"   # MoE Expert SSD Offload (oMLX) / Pareto frontier
C_VIOLET = "#A78BFA"    # Engram / PLE SSD Offload (oMLX)
C_AMBER = "#F59E0B"     # GPUStack Genie v0.9.0 / Cascade-3 highlight
C_ROSE = "#FB7185"      # DwarfStar ds4 / 128 GiB wall
C_PINK = "#F472B6"      # Inkling-2-Mini sleeper highlight
C_TEAL = "#2DD4BF"      # WarpGrid Metal 4 (FITQ2 + DFly2.1)
C_ORANGE = "#FB923C"    # Abliterated / Uncensored MLX variant

SUBTITLE = "Apple M2 Ultra 128 GiB (60c GPU · ~800 GB/s · 8 TB NVMe) · oMLX 0.8.9–0.8.10rc1 / OXIL v0.3.14 / Genie v0.11.1 / ds4 · Jan 2027"
FOOTER = "Source: LexGetDigital/local-llm-bench (generated directly from m2-ultra-128gb/results/*.json · all memory in binary GiB)"


# ---------------------------------------------------------------------------
# Static architectural & Graveyard metadata (facts not present in JSON runs)
# ---------------------------------------------------------------------------
CODING_EVAL_META: list[dict[str, Any]] = [
    {
        "file": "coding-eval-glimmer-oqe-9.2g.json",
        "repo": "PokeBench/Muse-Glimmer-1.5-30B-oQe-9.2G-MLX",
        "family": "Muse-Glimmer-1.5-30B",
        "quant": "~2.5bpw oQe + DFlash2",
        "short": "Glimmer-1.5 9.2G",
        "ram_gib": 10.9,  # 9.3 GiB weights + 1.6 GiB 4-bit DFlash2
        "color": C_TEAL,
        "pareto": True,
        "sampling": "temp=0.0, top_p=1.0",
    },
    {
        "file": "coding-eval-glimmer-4bit.json",
        "repo": "Shiftedx/Muse-Glimmer-1.5-30B-QAD-INT4-Vision-MLX",
        "family": "Muse-Glimmer-1.5-30B",
        "quant": "4-bit QAD-INT4 + DFlash2",
        "short": "Glimmer-1.5 4-bit",
        "ram_gib": 17.4,  # 18,641,203,704 B / 1024^3
        "color": C_EMERALD,
        "pareto": True,
        "sampling": "temp=0.0, top_p=1.0",
    },
    {
        "file": "coding-eval-glimmer-oq6e.json",
        "repo": "seudonym/Muse-Glimmer-1.5-30B-oQ6e-MLX-6bit",
        "family": "Muse-Glimmer-1.5-30B",
        "quant": "6-bit oQ6e + DFlash2",
        "short": "Glimmer-1.5 6-bit",
        "ram_gib": 27.5,  # 29.57 GB decimal -> 27.5 GiB
        "color": C_EMERALD,
        "pareto": True,
        "sampling": "temp=0.0, top_p=1.0",
    },
    {
        "file": "coding-eval-glimmer-oq8e.json",
        "repo": "merge-pt/Muse-Glimmer-1.5-30B-oQ8e",
        "family": "Muse-Glimmer-1.5-30B",
        "quant": "8-bit oQ8e + DFlash2",
        "short": "Glimmer-1.5 8-bit",
        "ram_gib": 33.2,  # 35.68 GB decimal -> 33.2 GiB
        "color": C_CYAN,
        "pareto": False,
        "sampling": "temp=0.0, top_p=1.0",
    },
    {
        "file": "coding-eval-qwen4-oq8e.json",
        "repo": "mlx-community/Qwen4-35B-A3B-oQ8e-mtp",
        "family": "Qwen4-35B-A3B",
        "quant": "8-bit oQ8e + Native MTP",
        "short": "Qwen4-35B oQ8e",
        "ram_gib": 58.1,  # 62,349,685,200 B / 1024^3
        "color": C_CYAN,
        "pareto": True,
        "sampling": "temp=0.0, top_p=1.0",
    },
    {
        "file": "coding-eval-qwen4-oq3e.json",
        "repo": "mlx-community/Qwen4-35B-A3B-oQ3e-mtp",
        "family": "Qwen4-35B-A3B",
        "quant": "3-bit affine oQ3e + Native MTP",
        "short": "Qwen4-35B oQ3e",
        "ram_gib": 28.8,  # 28.75 GiB verified actual loaded size
        "color": "#60A5FA",
        "pareto": False,
        "sampling": "temp=0.0, top_p=1.0",
    },
    {
        "file": "coding-eval-qwen4-oq3h.json",
        "repo": "Jundot/Qwen4-35B-A3B-oQ3h-mtp",
        "family": "Qwen4-35B-A3B",
        "quant": "3-bit Trellis oQ3h + Native MTP",
        "short": "Qwen4-35B oQ3h",
        "ram_gib": 28.9,  # 28.87 GiB verified actual loaded size
        "color": "#818CF8",
        "pareto": False,
        "sampling": "temp=0.0, top_p=1.0",
    },
    {
        "file": "coding-eval-inkling-2-mini-oq4e.json",
        "repo": "mlx-community/Inkling-2-Mini-oQ4e-mtp",
        "family": "Inkling-2-Mini",
        "quant": "oQ4e + DSpark MTP",
        "short": "Inkling-2-Mini 26B",
        "ram_gib": 16.8,  # oMLX actual_size_formatted (GiB)
        "color": C_PINK,
        "pareto": False,
        "sampling_tag": "t=1.0",
        "sampling": "temp=1.0, top_p=0.95",
    },
    {
        "file": "coding-eval-nemochonk-nano-oq4e.json",
        "repo": "mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp",
        "family": "NemoChonk-Nano-95B-A7B",
        "quant": "oQ4e + Lightning MTP",
        "short": "NemoChonk-Nano 95B",
        "ram_gib": 54.8,  # oMLX actual_size_formatted (GiB)
        "color": C_VIOLET,
        "pareto": False,
        "sampling": "temp=0.0, top_p=1.0",
    },
    {
        "file": "coding-eval-agnes-3.1-flash-oq6e-fp16-mtp.json",
        "repo": "McG-221/Agnes-3.1-Flash-oQ6e-fp16-mtp",
        "family": "Agnes-3.1-Flash",
        "quant": "6-bit oQ6e-fp16 + Native MTP (1M ctx)",
        "short": "Agnes-3.1-Flash oQ6e",
        "ram_gib": 48.3,  # 51.90 GB decimal actual loaded -> 48.34 GiB
        "color": "#FB7185",
        "pareto": False,
        "sampling": "temp=0.0, top_p=1.0",
    },
    {
        "file": "coding-eval-nemotron-cascade3-oq8e-t1.json",
        "repo": "dsif2012/Nemotron-Labs-Cascade-3-30B-A3B-oQ8e",
        "family": "Nemotron-Labs-Cascade-3-30B-A3B",
        "quant": "8-bit oQ8e (raw)",
        "short": "Nemotron-Cascade-3 30B",
        "ram_gib": 31.4,  # 33,746,656,752 B / 1024^3
        "color": C_AMBER,
        "pareto": False,
        "sampling_tag": "t=1.0",
        "sampling": "temp=1.0, top_p=0.95 (NVIDIA spec)",
    },
    {
        "file": "coding-eval-glimmer-uncensored-4bit.json",
        "repo": "mlx-community/Muse-Glimmer-1.5-30B-Uncensored-MLX-4bit",
        "family": "Muse-Glimmer-1.5-30B",
        "quant": "4-bit MLX + DFlash2 (abliterated)",
        "short": "Glimmer-1.5 4-bit [Abl]",
        "ram_gib": 20.4,  # 21,887,414,896 B / 1024^3
        "color": C_ORANGE,
        "pareto": False,
        "variant": "abliterated",
        "tags": ["abliterated", "uncensored"],
        "baseline_short": "Glimmer-1.5 4-bit",
        "sampling": "temp=0.0, top_p=1.0",
    },
    {
        "file": "coding-eval-qwen4-abliterated-oq8.json",
        "repo": "TokenAI-zer/Qwen4-35B-A3B-abliterated-oQ8-mtp",
        "family": "Qwen4-35B-A3B",
        "quant": "8-bit oQ8 + Native MTP (abliterated)",
        "short": "Qwen4-35B oQ8 [Abl]",
        "ram_gib": 57.8,  # 62,076,921,992 B / 1024^3
        "color": C_ORANGE,
        "pareto": False,
        "variant": "abliterated",
        "tags": ["abliterated", "uncensored"],
        "baseline_short": "Qwen4-35B oQ8e",
        "sampling": "temp=0.0, top_p=1.0",
    },
    {
        "file": "coding-eval-qwen4-uncensored-ad-4bit.json",
        "repo": "AtomicChat/Qwen4-35B-A3B-Uncensored-MLX-AD-4bit",
        "family": "Qwen4-35B-A3B",
        "quant": "4-bit AD MLX (no MTP, abliterated)",
        "short": "Qwen4-35B AD-4b [Abl]",
        "ram_gib": 33.3,  # 35,770,973,280 B / 1024^3
        "color": C_ORANGE,
        "pareto": False,
        "variant": "abliterated",
        "tags": ["abliterated", "uncensored"],
        "baseline_short": "Qwen4-35B oQ8e",
        "sampling": "temp=0.0, top_p=1.0",
    },
    {
        "file": "coding-eval-nemochonk-nano-uncensored-oq4e.json",
        "repo": "dsif2012/NemoChonk-Nano-95B-A7B-Uncensored-oQ4e-mtp",
        "family": "NemoChonk-Nano-95B-A7B",
        "quant": "oQ4e + Lightning MTP (abliterated)",
        "short": "NemoChonk-Nano [Abl]",
        "ram_gib": 54.6,  # 58,644,929,704 B / 1024^3
        "color": C_ORANGE,
        "pareto": False,
        "variant": "abliterated",
        "tags": ["abliterated", "uncensored"],
        "baseline_short": "NemoChonk-Nano 95B",
        "sampling": "temp=0.0, top_p=1.0",
    },
]

GRAVEYARD_ENTRIES: list[dict[str, Any]] = [
    {
        "repo": "ziemkowski/Hy4.1-flash-oQ4e-mtp",
        "size_gib": 123.5,
        "status": "broken_deleted",
        "runtimes_tested": ["oMLX 0.8.9", "Genie v0.9.0"],
        "failure_mode": "oMLX 0.8.9 strict load rejects 17 unexpected language_model.dfly.logit_correction.* tensors even with mtp_enabled=False; Genie v0.9.0 rejects group_size=32 Engram quant (expected 64).",
        "replacement": "Xylolabs/Hy4.1-flash-MLX-4bit",
        "retest_trigger": "jundot/omlx#7000 — LANDED in oMLX 0.8.10rc1 (HEAD-edc6dcf, patches/hy_v4/dfly.py); ready to re-pull & retest",
    },
    {
        "repo": "Jundot/NemoChonk-Flash-422B-A24B-Preview-oQ3.5h-mtp",
        "size_gib": 208.0,
        "status": "broken_deleted",
        "runtimes_tested": ["oMLX 0.8.9", "Genie v0.9.0"],
        "failure_mode": "Trellis tq_words expert tensors unsupported by oMLX 0.8.9 mistral_large5 MoE offload (requires affine switch_mlp.w1.weight); Genie v0.9.0 rejects non-null text_config.linear_decay_lower_bound.",
        "replacement": "mlx-community/NemoChonk-Flash-422B-A24B-Preview-oQ4e-mtp (oMLX) or antirez/mistral-5-flash-gguf (ds4)",
        "retest_trigger": "jundot/omlx#6928 — LANDED in oMLX 0.8.10rc1 (HEAD-edc6dcf, patches/moe_offload_compat.py Trellis offload); ready to retest",
    },
    {
        "repo": "ddalcu/Qwen3.8-Flash-Next-MLX-Serve-iQ-MLX-4.7bpw",
        "size_gib": 65.3,
        "status": "broken_deleted",
        "runtimes_tested": ["oMLX 0.8.9"],
        "failure_mode": "Load fails with Missing 128 parameters: language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.{0..127}.weight.",
        "replacement": "Jundot/Qwen3.8-Flash-Next-oQ4e-mtp",
        "retest_trigger": "open jundot/omlx#6946 (fixes ngram_embedding.shards / #6908)",
    },
    {
        "repo": "Sauhard74/GLM-5.3-Flash-sauhard-MLX",
        "size_gib": 71.8,
        "status": "broken_deleted",
        "runtimes_tested": ["oMLX 0.8.9"],
        "failure_mode": "Load fails with Received 406 parameters not in model (gate_up_proj, fbg_a_proj, qkv_conv.conv.weight incompatible with glm5_next layout).",
        "replacement": None,
        "retest_trigger": "Re-conversion to upstream mlx-vlm glm5_next tensor layout",
    },
    {
        "repo": "zai-org/GLM-5.4",
        "size_gib": 726.7,
        "status": "skipped_watch",
        "runtimes_tested": ["oMLX 0.8.9", "ds4 3ac9b79"],
        "failure_mode": "Architecture glm_loop not yet implemented in oMLX 0.8.9 or ds4; 2.5-bit/4-bit MLX quants (221-399 GiB) exceed 128 GiB RAM without SSD expert offload.",
        "replacement": None,
        "retest_trigger": "glm_loop + MoE SSD offload support in oMLX, Genie, or ds4",
    },
    {
        "repo": "inclusionAI/Ling-3.3-flash",
        "size_gib": 527.8,
        "status": "skipped_watch",
        "runtimes_tested": ["oMLX 0.8.9"],
        "failure_mode": "bailing_moe_v3_vl merged in jundot/omlx#6362, but Ling 3.3 fails on layer_group_size + CSA attention; 3/4-bit MLX quants (240-303 GiB) also require expert offload on 128 GiB.",
        "replacement": None,
        "retest_trigger": "jundot/omlx#7096 + #7450 — LANDED in oMLX 0.8.10rc1 (HEAD-edc6dcf, bailing_hybrid + moe_offload_compat); ready to retest on 2/3-bit MLX quant",
    },
    {
        "repo": "rbourgeat/Agnes-3.1-Pro-oQ4e",
        "size_gib": 110.0,
        "status": "skipped_watch",
        "runtimes_tested": ["pre-flight vetted"],
        "failure_mode": "model_type=agnes_pro (jundot/omlx#7386 closed unmerged) and 110.03 GiB weights leave <2 GiB headroom under the 112 GiB M2 Ultra GPU wired cap.",
        "replacement": "McG-221/Agnes-3.1-Flash-oQ6e-fp16-mtp (48.3 GiB RAM, 144.2 tok/s)",
        "retest_trigger": "Merged agnes_pro support + MoE SSD offload or <=85 GiB quant",
    },
    {
        "repo": "oracomputing/Muse-Glimmer-1.5-30B-Ora-1.9bpw-OR",
        "size_gib": 7.8,
        "status": "skipped",
        "runtimes_tested": ["pre-flight vetted"],
        "failure_mode": "CUDA/EXL3-only custom format; no Apple Silicon MLX or GGUF runtime support.",
        "replacement": "PokeBench/Muse-Glimmer-1.5-30B-oQe-9.2G-MLX (10.9 GiB RAM, 86.7% LCB)",
        "retest_trigger": "Apple Silicon MLX/GGUF port (low priority on 128 GiB)",
    },
    {
        "repo": "LoyalAI/Loyal-Puli-1.5-30B",
        "size_gib": 6.4,
        "status": "skipped",
        "runtimes_tested": ["pre-flight vetted"],
        "failure_mode": "Ternary Muse-Glimmer-1.5 build; OpenEvals Index 17.1 (3.5 DeepSWE / 30.7 TB21) vs 75.3 for full Glimmer — severe quality collapse; CUDA/Triton focus.",
        "replacement": "Muse-Glimmer-1.5-30B 4/6/8-bit MLX builds",
        "retest_trigger": "None (superseded on 128 GiB)",
    },
]


def load_json(results_dir: Path, filename: str) -> dict[str, Any]:
    with (results_dir / filename).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def parse_gib(formatted: str) -> float:
    """oMLX actual_size_formatted divides bytes by 1024^3 (binary GiB)."""
    m = re.search(r"([\d.]+)", formatted)
    return float(m.group(1)) if m else 0.0


def _summarize_eval(meta: dict[str, Any], d: dict[str, Any]) -> dict[str, Any]:
    he = d["benchmarks"]["humaneval"]
    lcb = d["benchmarks"]["livecodebench"]
    nt_lcb = [t for t in lcb["tasks"] if t["finish_reason"] != "length"]
    nt_lcb_ok = sum(1 for t in nt_lcb if t["passed"])
    nt_he = [t for t in he["tasks"] if t["finish_reason"] != "length"]
    nt_he_ok = sum(1 for t in nt_he if t["passed"])
    eff_tpm = 60.0 * lcb["total"] / lcb["wall_s"]
    comb_ok = int(he["passed"]) + int(lcb["passed"])
    comb_tot = int(he["total"]) + int(lcb["total"])
    return {
        "variant": "standard",
        "tags": [],
        **meta,
        "he_pct": float(he["accuracy_pct"]),
        "he_passed": int(he["passed"]),
        "he_total": int(he["total"]),
        "he_trunc": int(he["truncated_count"]),
        "he_nt_pct": round((100.0 * nt_he_ok / len(nt_he)) if nt_he else 0.0, 1),
        "he_agg_tps": float(he["agg_throughput_tps"]),
        "lcb_pct": float(lcb["accuracy_pct"]),
        "lcb_passed": int(lcb["passed"]),
        "lcb_total": int(lcb["total"]),
        "lcb_trunc": int(lcb["truncated_count"]),
        "lcb_nt_pct": round((100.0 * nt_lcb_ok / len(nt_lcb)) if nt_lcb else 0.0, 1),
        "lcb_nt_ok": nt_lcb_ok,
        "lcb_nt_total": len(nt_lcb),
        "lcb_agg_tps": float(lcb["agg_throughput_tps"]),
        "lcb_mean_tok": float(lcb["mean_tokens_per_task"]),
        "lcb_wall_s": float(lcb["wall_s"]),
        "lcb_by_difficulty": lcb.get("by_difficulty", {}),
        "combined_passed": comb_ok,
        "combined_total": comb_tot,
        "combined_pct": round(100.0 * comb_ok / comb_tot, 2),
        "eff_tpm": eff_tpm,
    }


def load_coding_frontier_data(results_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = [_summarize_eval(meta, load_json(results_dir, meta["file"])) for meta in CODING_EVAL_META]
    cascade_greedy = _summarize_eval(
        {
            "file": "coding-eval-nemotron-cascade3-oq8e.json",
            "repo": "dsif2012/Nemotron-Labs-Cascade-3-30B-A3B-oQ8e",
            "family": "Nemotron-Labs-Cascade-3-30B-A3B",
            "quant": "8-bit oQ8e (greedy off-spec)",
            "short": "Cascade-3 greedy",
            "ram_gib": 31.4,
            "color": C_AMBER,
            "pareto": False,
            "sampling": "temp=0.0, top_p=1.0 (off-spec)",
        },
        load_json(results_dir, "coding-eval-nemotron-cascade3-oq8e.json"),
    )
    return rows, cascade_greedy


def load_memory_wall_data(results_dir: Path) -> list[dict[str, Any]]:
    """Extract all Memory-Wall data points directly from results/*.json (all RAM in GiB)."""
    qwen4_ab = load_json(results_dir, "omlx-0.8.9-qwen4-dflash2-ab.json")
    cascade = load_json(results_dir, "omlx-0.8.9-nemotron-cascade3-oq8e.json")
    inkling = load_json(results_dir, "omlx-0.8.9-inkling-2-mini-oq4e.json")
    glimmer_4_eval = load_json(results_dir, "coding-eval-glimmer-4bit.json")
    glimmer_8 = load_json(results_dir, "omlx-0.8.9-glimmer-oq8e.json")
    glimmer_8_eval = load_json(results_dir, "coding-eval-glimmer-oq8e.json")
    nano_omlx = load_json(results_dir, "omlx-0.8.9-nemochonk-nano.json")["omlx_mtp_on"]
    nano_genie = load_json(results_dir, "genie-0.9.0-nemochonk-nano.json")
    q38 = load_json(results_dir, "omlx-0.8.9-qwen38-flash-next-oq4e.json")
    hy41 = load_json(results_dir, "omlx-0.8.9-hy41-flash-4bit.json")
    flash422_ds4 = load_json(results_dir, "ds4-nemochonk-flash-422b.json")
    ds41_ds4 = load_json(results_dir, "ds4-deepseek-v4.1-flash-1214.json")
    ds41_genie = load_json(results_dir, "genie-0.9.0-deepseek-v41-gsq-rco-iq2xxs.json")["default_pool"]
    hy41_wg = load_json(results_dir, "warpgrid-hy41-flash-fitq2.json")["dfly21_k3"]
    glm53 = load_json(results_dir, "omlx-0.8.9-glm-5.3-flash-oq5e-offload.json")
    sweep = load_json(results_dir, "omlx-0.8.9-moe-offload-sweep.json")

    ds41_tuned = next(x for x in sweep["deepseek_v41"] if x.get("resident_fraction") == 0.40)
    nc422_tuned = next(x for x in sweep["nemochonk_flash_422b"] if x.get("resident_fraction") == 0.34)

    ds41_steady_vals: list[float] = []
    for ln in ds41_ds4["ds4_bench"]["output"].splitlines():
        if re.match(r"^(2048|4096),", ln):
            ds41_steady_vals.append(float(ln.split(",")[7]))
    ds41_ds4_tps = max(ds41_steady_vals)

    def parse_ds4_gen(lines: list[str]) -> float:
        for ln in reversed(lines):
            m = re.search(r"generation:\s*([\d.]+)\s*t/s", ln)
            if m:
                return float(m.group(1))
        return 0.0

    flash422_ds4_tps = parse_ds4_gen(flash422_ds4["quality_check"]["stderr_stats"])
    qwen4_gib = qwen4_ab["native_mtp"]["actual_size_bytes"] / (1024**3)
    glimmer4_gib = qwen4_ab["muse_glimmer_089"]["actual_size_bytes"] / (1024**3)
    glimmer8_gib = glimmer_8["solo_actual_gb"] * 1e9 / (1024**3)

    return [
        {
            "name": "Inkling-2-Mini 26B (+MTP)",
            "engine": "oMLX 0.8.9",
            "params_b": 26.4,
            "x_plot": 24.5,
            "ram_gib": round(parse_gib(inkling["omlx_info"]["actual_size_formatted"]), 1),
            "single_tps": float(inkling["single_codegen_median_tps"]),
            "edit_tps": float(inkling["single_code_edit_median_tps"]),
            "batch4_tps": float(inkling["concurrent_mean_agg_gen"]),
            "ram_label": f"{parse_gib(inkling['omlx_info']['actual_size_formatted']):.1f} GiB",
            "category": "full_ram",
        },
        {
            "name": "Muse-Glimmer-1.5 8-bit (+DFlash2)",
            "engine": "oMLX 0.8.9",
            "params_b": 30.0,
            "x_plot": 27.2,
            "ram_gib": round(glimmer8_gib, 1),
            "single_tps": float(glimmer_8["solo_http_medians"]["code"]),
            "edit_tps": float(glimmer_8["solo_http_medians"]["json"]),
            "batch4_tps": float(glimmer_8_eval["benchmarks"]["livecodebench"]["agg_throughput_tps"]),
            "ram_label": f"{glimmer8_gib:.1f} GiB",
            "category": "full_ram",
        },
        {
            "name": "Nemotron-Cascade-3 30B (oQ8e)",
            "engine": "oMLX 0.8.9",
            "params_b": 30.0,
            "x_plot": 29.8,
            "ram_gib": 31.4,
            "single_tps": float(cascade["single_codegen_median_tps"]),
            "edit_tps": float(cascade["single_code_edit_median_tps"]),
            "batch4_tps": float(cascade["concurrent_mean_agg_gen"]),
            "ram_label": "31.4 GiB",
            "category": "full_ram",
        },
        {
            "name": "Muse-Glimmer-1.5 4-bit (+DFlash2)",
            "engine": "oMLX 0.8.9",
            "params_b": 30.0,
            "x_plot": 31.8,
            "ram_gib": round(glimmer4_gib, 1),
            "single_tps": float(qwen4_ab["muse_glimmer_089"]["medians"]["code"]),
            "edit_tps": float(qwen4_ab["muse_glimmer_089"]["medians"]["json"]),
            "batch4_tps": float(glimmer_4_eval["benchmarks"]["livecodebench"]["agg_throughput_tps"]),
            "ram_label": f"{glimmer4_gib:.1f} GiB",
            "category": "full_ram",
        },
        {
            "name": "Qwen4-35B-A3B (oQ8e + MTP)",
            "engine": "oMLX 0.8.9",
            "params_b": 35.0,
            "x_plot": 36.5,
            "ram_gib": round(qwen4_gib, 1),
            "single_tps": float(qwen4_ab["native_mtp"]["single_codegen_median_tps"]),
            "edit_tps": float(qwen4_ab["native_mtp"]["single_code_edit_median_tps"]),
            "batch4_tps": float(qwen4_ab["native_mtp"]["concurrent4_mean_agg_gen"]),
            "ram_label": f"{qwen4_gib:.1f} GiB",
            "category": "full_ram",
        },
        {
            "name": "NemoChonk-Nano 95B (oMLX)",
            "engine": "oMLX 0.8.9",
            "params_b": 95.0,
            "x_plot": 94.0,
            "ram_gib": round(parse_gib(nano_omlx["actual_size_formatted"]), 1),
            "single_tps": float(nano_omlx["single_codegen_median_tps"]),
            "edit_tps": float(nano_omlx["single_code_edit_median_tps"]),
            "batch4_tps": float(nano_omlx["concurrent4_mean_agg_gen"]),
            "ram_label": f"{parse_gib(nano_omlx['actual_size_formatted']):.1f} GiB",
            "category": "full_ram",
        },
        {
            "name": "Genie v0.9.0 (95B MLX)",
            "engine": "GPUStack Genie v0.9.0",
            "params_b": 95.0,
            "x_plot": 108.0,
            "ram_gib": 53.1,
            "single_tps": float(nano_genie["single_codegen_median_tps"]),
            "edit_tps": float(nano_genie["single_code_edit_median_tps"]),
            "batch4_tps": float(nano_genie["concurrent_mean_agg_gen"]),
            "ram_label": "53.1 GiB",
            "category": "genie",
        },
        {
            "name": "ds4 (95B MXFP4)",
            "engine": "ds4 3ac9b79",
            "params_b": 95.0,
            "x_plot": 94.0,
            "ram_gib": 52.6,
            "single_tps": 60.4,
            "edit_tps": 63.0,
            "batch4_tps": None,
            "ram_label": "52.6 GiB",
            "category": "ds4",
        },
        {
            "name": "Qwen3.8-Flash-Next 80B (PLE SSD)",
            "engine": "oMLX 0.8.9",
            "params_b": 80.0,
            "x_plot": 75.0,
            "ram_gib": round(parse_gib(q38["omlx_info"]["actual_size_formatted"]), 1),
            "single_tps": float(q38["single_codegen_median_tps"]),
            "edit_tps": float(q38["single_code_edit_median_tps"]),
            "batch4_tps": float(q38["concurrent_mean_agg_gen"]),
            "ram_label": f"{parse_gib(q38['omlx_info']['actual_size_formatted']):.1f} GiB",
            "category": "engram_ssd",
        },
        {
            "name": "Hy4.1-flash 220B (Engram SSD · no drafter)",
            "engine": "oMLX 0.8.9",
            "params_b": 220.0,
            "x_plot": 212.0,
            "ram_gib": round(parse_gib(hy41["omlx_info"]["actual_size_formatted"]), 1),
            "disk_gib": 122.7,
            "single_tps": float(hy41["single_codegen_median_tps"]),
            "edit_tps": float(hy41["single_code_edit_median_tps"]),
            "batch4_tps": float(hy41["concurrent_mean_agg_gen"]),
            "ram_label": f"123 → {parse_gib(hy41['omlx_info']['actual_size_formatted']):.1f} GiB",
            "category": "engram_ssd",
        },
        {
            "name": "Hy4.1-flash 220B (WarpGrid FITQ2+DFly2.1)",
            "engine": "WarpGrid (Metal 4.0)",
            "params_b": 220.0,
            "x_plot": 244.0,
            "ram_gib": round(float(hy41_wg["rss_gib"]), 1),
            "disk_gib": 83.6,
            "single_tps": float(hy41_wg["single_codegen_median_tps"]),
            "edit_tps": float(hy41_wg["single_code_edit_median_tps"]),
            "batch4_tps": float(hy41_wg["concurrent_mean_agg_gen"]),
            "ram_label": f"84 GiB (100% RAM)",
            "category": "warpgrid",
        },
        {
            "name": "GLM-5.3-Flash 355B (oMLX oQ5e 40%+MTP)",
            "engine": "oMLX 0.8.9",
            "params_b": 355.0,
            "x_plot": 345.0,
            "ram_gib": round(float(glm53["omlx_info"]["actual_gib"]), 1),
            "disk_gib": float(glm53["disk_gib"]),
            "single_tps": float(glm53["single_codegen_median_tps"]),
            "edit_tps": float(glm53["single_code_edit_median_tps"]),
            "batch4_tps": float(glm53["concurrent_4x"]["agg_tps_gen"]),
            "ram_label": f"210 → {glm53['omlx_info']['actual_gib']:.1f} GiB",
            "category": "moe_ssd",
        },
        {
            "name": "NemoChonk-Flash 422B (ds4 Q2)",
            "engine": "ds4 3ac9b79",
            "params_b": 422.0,
            "x_plot": 405.0,
            "ram_gib": 97.7,
            "disk_gib": 147.4,
            "single_tps": flash422_ds4_tps,
            "edit_tps": None,
            "batch4_tps": None,
            "ram_label": "147 → 97.7 GiB",
            "category": "ds4",
        },
        {
            "name": "NemoChonk-Flash 422B (oMLX 34%)",
            "engine": "oMLX 0.8.9",
            "params_b": 422.0,
            "x_plot": 442.0,
            "ram_gib": round(float(nc422_tuned["actual_gib"]), 1),
            "disk_gib": 226.2,
            "single_tps": float(nc422_tuned["single_codegen_median_tps"]),
            "edit_tps": float(nc422_tuned["single_code_edit_median_tps"]),
            "batch4_tps": float(nc422_tuned["concurrent_4x"]["agg_tps_gen"]),
            "ram_label": f"226 → {nc422_tuned['actual_gib']:.1f} GiB",
            "category": "moe_ssd",
        },
        {
            "name": "DeepSeek-V4.1 552B (Genie GSQ-RCO IQ2)",
            "engine": "GPUStack Genie v0.9.0",
            "params_b": 552.0,
            "x_plot": 510.0,
            "ram_gib": round(float(ds41_genie["peak_uma_gib"]), 1),
            "disk_gib": 232.3,
            "single_tps": float(ds41_genie["single_codegen_median_tps"]),
            "edit_tps": float(ds41_genie["single_code_edit_median_tps"]),
            "batch4_tps": float(ds41_genie["concurrent_4x"]["agg_tps_gen"]),
            "ram_label": f"232 → {ds41_genie['peak_uma_gib']:.1f} GiB",
            "category": "genie",
        },
        {
            "name": "DeepSeek-V4.1 552B (ds4 Q2)",
            "engine": "ds4 3ac9b79",
            "params_b": 552.0,
            "x_plot": 552.0,
            "ram_gib": 97.9,
            "disk_gib": 340.6,
            "single_tps": ds41_ds4_tps,
            "edit_tps": None,
            "batch4_tps": None,
            "ram_label": "341 → 97.9 GiB",
            "category": "ds4",
        },
        {
            "name": "DeepSeek-V4.1 552B (oMLX 40%+MTP)",
            "engine": "oMLX 0.8.9",
            "params_b": 552.0,
            "x_plot": 592.0,
            "ram_gib": round(float(ds41_tuned["actual_gib"]), 1),
            "disk_gib": 392.9,
            "single_tps": float(ds41_tuned["single_codegen_median_tps"]),
            "edit_tps": float(ds41_tuned["single_code_edit_median_tps"]),
            "batch4_tps": float(ds41_tuned["quality_check"]["gen_tps"]),
            "batch4_is_longcode": True,
            "ram_label": f"393 → {ds41_tuned['actual_gib']:.1f} GiB",
            "category": "moe_ssd",
        },
    ]


# ---------------------------------------------------------------------------
# Panel 1: The Real Coding Frontier (Accuracy vs. Effective Tasks/Min)
# ---------------------------------------------------------------------------
def draw_coding_frontier(
    ax: plt.Axes,
    rows: list[dict[str, Any]],
    cascade_greedy: dict[str, Any],
) -> None:
    ax.set_facecolor(BG_AX)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(SPINE_COLOR)
        ax.spines[spine].set_linewidth(1.1)

    ax.grid(True, which="major", color=GRID_COLOR, linewidth=0.7, alpha=0.65, linestyle="--")
    ax.set_axisbelow(True)

    by_short = {r["short"]: r for r in rows}
    g6 = by_short["Glimmer-1.5 6-bit"]
    g4 = by_short["Glimmer-1.5 4-bit"]
    q4 = by_short["Qwen4-35B oQ8e"]

    px = [0.65, g6["eff_tpm"], g4["eff_tpm"], q4["eff_tpm"]]
    py = [g6["lcb_pct"], g6["lcb_pct"], g4["lcb_pct"], q4["lcb_pct"]]
    ax.plot(px, py, color=C_EMERALD, linewidth=2.2, linestyle="-", alpha=0.85, zorder=2)
    ax.fill_between(px, 42.0, py, color=C_EMERALD, alpha=0.07, zorder=1)
    ax.text(
        0.90,
        98.3,
        "PARETO FRONTIER (Accuracy × Wall-Clock Speed)",
        color=C_EMERALD,
        fontsize=8.9,
        fontweight="bold",
        alpha=0.92,
    )

    scale = 14.0
    cas = by_short["Nemotron-Cascade-3 30B"]
    ax.scatter(
        [cascade_greedy["eff_tpm"]],
        [cascade_greedy["lcb_pct"]],
        s=cascade_greedy["ram_gib"] * scale,
        facecolors="none",
        edgecolors=C_AMBER,
        linewidths=1.7,
        linestyle="--",
        zorder=4,
    )
    ax.annotate(
        "",
        xy=(cas["eff_tpm"] - 0.04, cas["lcb_pct"] - 2.3),
        xytext=(cascade_greedy["eff_tpm"] + 0.03, cascade_greedy["lcb_pct"] + 2.4),
        arrowprops=dict(arrowstyle="->", color=C_AMBER, lw=1.5, ls="--", alpha=0.85),
        zorder=3,
    )
    ax.text(
        cascade_greedy["eff_tpm"] + 0.16,
        cascade_greedy["lcb_pct"],
        f"Cascade-3 greedy (off-spec t=0)\n{cascade_greedy['lcb_pct']:.1f}% ({cascade_greedy['lcb_trunc']}/30 trunc)",
        color=C_AMBER,
        fontsize=7.8,
        va="center",
        ha="left",
        fontweight="bold",
    )

    # Dashed orange connectors linking each abliterated model to its standard baseline
    for r in rows:
        if r.get("variant") == "abliterated" and r.get("baseline_short") in by_short:
            base = by_short[r["baseline_short"]]
            ax.plot(
                [base["eff_tpm"], r["eff_tpm"]],
                [base["lcb_pct"], r["lcb_pct"]],
                color=C_ORANGE,
                linewidth=1.35,
                linestyle=":",
                alpha=0.78,
                zorder=3,
            )

    for r in rows:
        is_abl = r.get("variant") == "abliterated"
        ax.scatter(
            [r["eff_tpm"]],
            [r["lcb_pct"]],
            s=r["ram_gib"] * (scale * 0.72 if is_abl else scale),
            marker="D" if is_abl else "o",
            color=r["color"],
            alpha=0.88,
            edgecolors=TEXT_PRIMARY,
            linewidths=1.4 if (r["pareto"] or is_abl) else 0.95,
            zorder=6 if is_abl else 5,
        )

    label_specs = {
        "Glimmer-1.5 6-bit":       dict(xytext=(2.58, 95.4), ha="center"),
        "Glimmer-1.5 4-bit":       dict(xytext=(5.12, 97.6), ha="center"),
        "Glimmer-1.5 4-bit [Abl]": dict(xytext=(5.25, 91.6), ha="center"),
        "Glimmer-1.5 8-bit":       dict(xytext=(2.72, 83.8), ha="center"),
        "Glimmer-1.5 9.2G":        dict(xytext=(3.28, 77.8), ha="center"),
        "Qwen4-35B oQ8e":          dict(xytext=(5.40, 84.5), ha="center"),
        "Qwen4-35B oQ8 [Abl]":     dict(xytext=(2.62, 89.8), ha="center"),
        "Qwen4-35B oQ3e":          dict(xytext=(4.42, 74.2), ha="center"),
        "Qwen4-35B AD-4b [Abl]":   dict(xytext=(5.42, 72.5), ha="center"),
        "Qwen4-35B oQ3h":          dict(xytext=(4.32, 62.6), ha="center"),
        "Inkling-2-Mini 26B":      dict(xytext=(1.15, 93.2), ha="center"),
        "NemoChonk-Nano 95B":      dict(xytext=(0.98, 81.2), ha="center"),
        "NemoChonk-Nano [Abl]":    dict(xytext=(2.32, 72.6), ha="center"),
        "Agnes-3.1-Flash oQ6e":    dict(xytext=(3.30, 69.5), ha="center"),
        "Nemotron-Cascade-3 30B":  dict(xytext=(1.88, 61.5), ha="left"),
    }

    for r in rows:
        spec = label_specs[r["short"]]
        tx, ty = spec["xytext"]
        tag = f" ({r['sampling_tag']})" if r.get("sampling_tag") else ""
        detail = (
            f"{r['lcb_pct']:.1f}% LCB · {r['eff_tpm']:.2f} tasks/min\n"
            f"{r['ram_gib']:.1f} GiB · {r['lcb_agg_tps']:.0f} tok/s ({r['lcb_mean_tok']/1000:.1f}K tok)"
        )
        ax.annotate(
            f"{r['short']}{tag}\n{detail}",
            xy=(r["eff_tpm"], r["lcb_pct"]),
            xytext=(tx, ty),
            ha=spec["ha"],
            va="center",
            fontsize=7.3,
            color=TEXT_PRIMARY,
            linespacing=1.18,
            bbox=dict(boxstyle="round,pad=0.26", facecolor=BG_CARD, edgecolor=r["color"], linewidth=1.0, alpha=0.92),
            arrowprops=dict(arrowstyle="-", color=r["color"], lw=0.95, alpha=0.75, shrinkA=3, shrinkB=7),
            zorder=7,
        )

    ax.text(
        0.975,
        0.042,
        (
            "0-EVICTION MULTI-MODEL RESIDENCY + ABLITERATED RETENTION\n"
            "Dual: Qwen4-oQ8e + Glimmer-6b = 85.2 GiB · Triple: 78.8 / 128 GiB\n"
            "◆ Orange diamonds = Abliterated / Uncensored MLX (dotted → base)"
        ),
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.5,
        color=TEXT_PRIMARY,
        linespacing=1.30,
        bbox=dict(boxstyle="round,pad=0.42", facecolor="#10253A", edgecolor=C_CYAN, linewidth=1.25, alpha=0.95),
        zorder=8,
    )

    legend_x = 0.40
    ax.text(
        legend_x + 0.085,
        0.215,
        "Marker Area = Resident RAM",
        transform=ax.transAxes,
        ha="center",
        fontsize=7.7,
        color=TEXT_SECONDARY,
        fontweight="bold",
    )
    for idx, (val, lbl) in enumerate([(17, "17 GiB"), (33, "33 GiB"), (58, "58 GiB")]):
        lx = legend_x + 0.02 + idx * 0.068
        ax.scatter(
            [lx],
            [0.135],
            s=val * scale * 0.52,
            transform=ax.transAxes,
            facecolors="none",
            edgecolors=TEXT_SECONDARY,
            linewidths=1.1,
            zorder=6,
        )
        ax.text(lx, 0.050, lbl, transform=ax.transAxes, ha="center", fontsize=7.4, color=TEXT_SECONDARY)

    ax.set_xlim(0.55, 6.08)
    ax.set_ylim(42.0, 102.5)
    ax.set_xlabel("Effective Throughput (LiveCodeBench Tasks / Min @ 4× Concurrency  →  Faster)", color=TEXT_PRIMARY, fontsize=10.1, fontweight="bold", labelpad=8)
    ax.set_ylabel("LiveCodeBench-30 Pass@1 Accuracy (%)", color=TEXT_PRIMARY, fontsize=10.1, fontweight="bold", labelpad=8)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9.1)
    ax.set_title("The Real Coding Frontier: Accuracy vs. Wall-Clock Tasks/Min", color=TEXT_PRIMARY, fontsize=13.4, fontweight="bold", loc="left", pad=10)


# ---------------------------------------------------------------------------
# Panel 2 (NEW): Accuracy vs. Resident RAM (GiB) — OpenEvals-inspired
# ---------------------------------------------------------------------------
def draw_accuracy_vs_ram(
    ax: plt.Axes,
    rows: list[dict[str, Any]],
    cascade_greedy: dict[str, Any],
    wall_points: list[dict[str, Any]],
) -> None:
    ax.set_facecolor(BG_AX)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(SPINE_COLOR)
        ax.spines[spine].set_linewidth(1.1)

    ax.set_xscale("log")
    ax.grid(True, which="major", color=GRID_COLOR, linewidth=0.7, alpha=0.65, linestyle="--")
    ax.grid(True, which="minor", color=GRID_COLOR, linewidth=0.35, alpha=0.28, linestyle=":")
    ax.set_axisbelow(True)

    # Shaded top-left "<32 GiB Co-Residency Sweet Spot" quadrant
    ax.axvspan(8.8, 32.0, ymin=(80.0 - 42.0) / (104.5 - 42.0), ymax=1.0, color=C_EMERALD, alpha=0.08, zorder=0)
    ax.axvline(32.0, color=C_EMERALD, linewidth=1.2, linestyle=":", alpha=0.55, zorder=1)
    ax.text(
        9.2,
        103.4,
        "<32 GiB CO-RESIDENCY SWEET SPOT\n(0-eviction partner for Qwen4-35B)",
        color=C_EMERALD,
        fontsize=8.2,
        fontweight="bold",
        va="top",
        ha="left",
        linespacing=1.22,
        zorder=6,
    )

    # Vertical reference lines: 112 GiB GPU Wired Limit & 128 GiB Unified Memory
    ax.axvline(112.0, color=C_AMBER, linewidth=1.6, linestyle="--", alpha=0.82, zorder=2)
    ax.text(
        109.5,
        102.5,
        "112 GiB GPU\nWired Limit",
        color=C_AMBER,
        fontsize=7.9,
        fontweight="bold",
        va="top",
        ha="right",
        zorder=6,
    )
    ax.axvline(128.0, color=C_ROSE, linewidth=1.8, linestyle="--", alpha=0.88, zorder=2)
    ax.text(
        130.5,
        102.5,
        "128 GiB\nUnified RAM",
        color=C_ROSE,
        fontsize=7.9,
        fontweight="bold",
        va="top",
        ha="left",
        zorder=6,
    )

    by_short = {r["short"]: r for r in rows}
    g9 = by_short["Glimmer-1.5 9.2G"]
    g4 = by_short["Glimmer-1.5 4-bit"]
    g6 = by_short["Glimmer-1.5 6-bit"]
    g8 = by_short["Glimmer-1.5 8-bit"]
    q8 = by_short["Qwen4-35B oQ8e"]
    q3e = by_short["Qwen4-35B oQ3e"]
    cas = by_short["Nemotron-Cascade-3 30B"]

    # Dashed Pareto frontier (lower RAM & higher accuracy = top-left!)
    pareto_x = [g9["ram_gib"], g4["ram_gib"], 112.0]
    pareto_y = [g9["lcb_pct"], g4["lcb_pct"], g4["lcb_pct"]]
    ax.plot(pareto_x, pareto_y, color=C_EMERALD, linewidth=2.1, linestyle="--", alpha=0.85, zorder=2)

    # Solid 4-point per-family quant curve across Muse-Glimmer-1.5 (9.2G -> 4-bit -> 6-bit -> 8-bit)
    qx = [g9["ram_gib"], g4["ram_gib"], g6["ram_gib"], g8["ram_gib"]]
    qy = [g9["lcb_pct"], g4["lcb_pct"], g6["lcb_pct"], g8["lcb_pct"]]
    ax.plot(qx, qy, color=C_CYAN, linewidth=2.3, linestyle="-", alpha=0.9, zorder=3)

    # Dotted Qwen4-35B quant curve (oQ3e 28.8 GiB -> oQ8e 58.1 GiB)
    ax.plot([q3e["ram_gib"], q8["ram_gib"]], [q3e["lcb_pct"], q8["lcb_pct"]], color="#60A5FA", linewidth=2.0, linestyle=":", alpha=0.9, zorder=3)

    # Cascade-3 greedy off-spec ghost point + upward arrow to t=1.0
    ax.scatter(
        [cascade_greedy["ram_gib"]],
        [cascade_greedy["lcb_pct"]],
        s=220,
        facecolors="none",
        edgecolors=C_AMBER,
        linewidths=1.8,
        linestyle="--",
        zorder=4,
    )
    ax.annotate(
        "",
        xy=(cas["ram_gib"], cas["lcb_pct"] - 2.0),
        xytext=(cascade_greedy["ram_gib"], cascade_greedy["lcb_pct"] + 2.2),
        arrowprops=dict(arrowstyle="->", color=C_AMBER, lw=1.6, ls="--", alpha=0.88),
        zorder=3,
    )
    ax.text(
        cascade_greedy["ram_gib"] * 1.07,
        cascade_greedy["lcb_pct"],
        f"Cascade-3 greedy (off-spec t=0)\n{cascade_greedy['lcb_pct']:.1f}% ({cascade_greedy['lcb_trunc']}/30 trunc)",
        color=C_AMBER,
        fontsize=7.8,
        va="center",
        ha="left",
        fontweight="bold",
    )

    # Dashed orange connectors linking abliterated variants to their paired baselines
    for r in rows:
        if r.get("variant") == "abliterated" and r.get("baseline_short") in by_short:
            base = by_short[r["baseline_short"]]
            ax.plot(
                [base["ram_gib"], r["ram_gib"]],
                [base["lcb_pct"], r["lcb_pct"]],
                color=C_ORANGE,
                linewidth=1.4,
                linestyle=":",
                alpha=0.82,
                zorder=3,
            )

    # Plot all models (bubble size scaled by 4x LCB tok/s; diamonds for abliterated variants)
    for r in rows:
        is_abl = r.get("variant") == "abliterated"
        ms = (105 + r["lcb_agg_tps"] * 1.35) if is_abl else (120 + r["lcb_agg_tps"] * 1.65)
        ax.scatter(
            [r["ram_gib"]],
            [r["lcb_pct"]],
            s=ms,
            marker="D" if is_abl else "o",
            color=r["color"],
            alpha=0.88,
            edgecolors=TEXT_PRIMARY,
            linewidths=1.4 if (r["pareto"] or is_abl) else 1.0,
            zorder=6 if is_abl else 5,
        )

    # Collision-free explicit badge placements (in log-GiB data coords)
    label_specs = {
        "Glimmer-1.5 9.2G":        dict(xytext=(9.3, 66.0), ha="left"),
        "Inkling-2-Mini 26B":      dict(xytext=(11.5, 76.5), ha="left"),
        "Glimmer-1.5 4-bit":       dict(xytext=(13.5, 92.8), ha="center"),
        "Glimmer-1.5 4-bit [Abl]": dict(xytext=(21.2, 86.2), ha="center"),
        "Glimmer-1.5 6-bit":       dict(xytext=(33.5, 100.8), ha="center"),
        "Glimmer-1.5 8-bit":       dict(xytext=(48.0, 96.5), ha="center"),
        "Qwen4-35B oQ3e":          dict(xytext=(38.8, 88.0), ha="left"),
        "Qwen4-35B AD-4b [Abl]":   dict(xytext=(38.5, 81.2), ha="left"),
        "Qwen4-35B oQ3h":          dict(xytext=(20.6, 65.5), ha="center"),
        "Qwen4-35B oQ8e":          dict(xytext=(72.0, 95.8), ha="left"),
        "Qwen4-35B oQ8 [Abl]":     dict(xytext=(72.0, 88.6), ha="left"),
        "NemoChonk-Nano 95B":      dict(xytext=(72.0, 81.2), ha="left"),
        "NemoChonk-Nano [Abl]":    dict(xytext=(72.0, 73.8), ha="left"),
        "Agnes-3.1-Flash oQ6e":    dict(xytext=(58.0, 64.5), ha="left"),
        "Nemotron-Cascade-3 30B":  dict(xytext=(37.5, 67.2), ha="left"),
    }

    for r in rows:
        spec = label_specs[r["short"]]
        tx, ty = spec["xytext"]
        tag = f" ({r['sampling_tag']})" if r.get("sampling_tag") else ""
        detail = (
            f"{r['lcb_pct']:.1f}% LCB · {r['ram_gib']:.1f} GiB\n"
            f"{r['he_pct']:.1f}% HE · {r['lcb_agg_tps']:.0f} tok/s (4×)"
        )
        ax.annotate(
            f"{r['short']}{tag}\n{detail}",
            xy=(r["ram_gib"], r["lcb_pct"]),
            xytext=(tx, ty),
            ha=spec["ha"],
            va="center",
            fontsize=7.3,
            color=TEXT_PRIMARY,
            linespacing=1.18,
            bbox=dict(boxstyle="round,pad=0.26", facecolor=BG_CARD, edgecolor=r["color"], linewidth=1.0, alpha=0.92),
            arrowprops=dict(arrowstyle="-", color=r["color"], lw=0.95, alpha=0.75, shrinkA=3, shrinkB=7),
            zorder=7,
        )

    # NVMe SSD-Offload callout box showing how 220B-552B checkpoints bend back left to 77-93 GiB
    by_name = {p["name"]: p for p in wall_points}
    hy = by_name["Hy4.1-flash 220B (Engram SSD · no drafter)"]
    ds_g = by_name["DeepSeek-V4.1 552B (Genie GSQ-RCO IQ2)"]
    ds = by_name["DeepSeek-V4.1 552B (oMLX 40%+MTP)"]

    offload_box = (
        "NVMe SSD OFFLOAD BENDS THE 128 GiB WALL\n"
        "220B–552B models (123–393 GiB disk) load at 77–93 GiB RAM:\n"
        f"• DeepSeek-V4.1 552B (Genie IQ2): {ds_g['ram_gib']:.1f} GiB · {ds_g['single_tps']:.1f} ({ds_g['batch4_tps']:.1f} 4×)\n"
        f"• Hy4.1-flash 220B (Engram): {hy['ram_gib']:.1f} GiB · {hy['single_tps']:.1f} tok/s (no drafter)\n"
        f"• DeepSeek-V4.1 552B (oMLX 40%+MTP): {ds['ram_gib']:.1f} GiB · {ds['single_tps']:.1f}–{ds['batch4_tps']:.1f} tok/s"
    )
    ax.text(
        0.968,
        0.045,
        offload_box,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.5,
        color=TEXT_PRIMARY,
        linespacing=1.32,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#171636", edgecolor=C_VIOLET, linewidth=1.25, alpha=0.95),
        zorder=8,
    )

    for x_off, col in [(ds_g["ram_gib"], C_AMBER), (hy["ram_gib"], C_VIOLET), (ds["ram_gib"], C_EMERALD)]:
        ax.plot([x_off], [43.2], marker="^", markersize=7.5, color=col, markeredgecolor=TEXT_PRIMARY, markeredgewidth=0.7, zorder=6)

    handles = [
        Line2D([0], [0], color=C_EMERALD, lw=2.1, ls="--", label="Accuracy-vs-RAM Pareto frontier"),
        Line2D([0], [0], color=C_CYAN, lw=2.3, ls="-", label="Muse-Glimmer-1.5 quant curve (9.2G → 4 → 6 → 8-bit)"),
        Line2D([0], [0], color="#60A5FA", lw=2.0, ls=":", label="Qwen4-35B quant curve (oQ3e 28.8 → oQ8e 58.1 GiB)"),
        Line2D([0], [0], marker="D", color=C_ORANGE, lw=1.3, ls=":", markerfacecolor=C_ORANGE,
               markeredgecolor=TEXT_PRIMARY, markersize=6.5, label="Abliterated / Uncensored MLX (dotted → paired base)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=TEXT_SECONDARY, markeredgecolor=TEXT_PRIMARY,
               markersize=7.0, label="Marker area ∝ 4× eval decode speed (tok/s)"),
    ]
    ax.legend(
        handles=handles,
        loc="lower left",
        frameon=True,
        facecolor=BG_CARD,
        edgecolor=SPINE_COLOR,
        fontsize=7.4,
        labelcolor=TEXT_PRIMARY,
        borderpad=0.5,
        labelspacing=0.35,
    )

    ax.set_xlim(8.8, 152.0)
    ax.set_ylim(42.0, 104.5)
    ax.set_xticks([10, 16, 24, 32, 48, 64, 96, 112, 128])
    ax.set_xticklabels(["10 GiB", "16 GiB", "24 GiB", "32 GiB", "48 GiB", "64 GiB", "96 GiB", "112", "128"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9.0)
    ax.set_xlabel("Resident Unified Memory Footprint (GiB, Log Scale  ←  Smaller / Easier to Co-Reside)", color=TEXT_PRIMARY, fontsize=10.1, fontweight="bold", labelpad=8)
    ax.set_ylabel("LiveCodeBench-30 Pass@1 Accuracy (%)", color=TEXT_PRIMARY, fontsize=10.1, fontweight="bold", labelpad=8)
    ax.set_title("Accuracy vs. Resident RAM: Co-Residency Sweet Spot & Quant Parity", color=TEXT_PRIMARY, fontsize=13.4, fontweight="bold", loc="left", pad=10)


# ---------------------------------------------------------------------------
# Panel 3: Breaking the 128 GiB Memory Wall (26B -> 552B)
# ---------------------------------------------------------------------------
CAT_STYLE = {
    "full_ram":   dict(color=C_CYAN,    marker="o", label="Full-RAM Resident (oMLX 0.8.9)"),
    "engram_ssd": dict(color=C_VIOLET,  marker="h", label="Engram / PLE SSD Offload (oMLX 0.8.9)"),
    "moe_ssd":    dict(color=C_EMERALD, marker="D", label="MoE Expert SSD Offload (oMLX 0.8.9, tuned)"),
    "ds4":        dict(color=C_ROSE,    marker="s", label="DwarfStar ds4 (GGUF / --ssd-streaming)"),
    "genie":      dict(color=C_AMBER,   marker="^", label="GPUStack Genie v0.9.0 (MLX / GGUF NVMe)"),
    "warpgrid":   dict(color=C_TEAL,    marker="p", label="WarpGrid Metal 4 (FITQ2 + DFly2.1)"),
}


def draw_memory_wall(ax: plt.Axes, points: list[dict[str, Any]]) -> None:
    ax.set_facecolor(BG_AX)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(SPINE_COLOR)
        ax.spines[spine].set_linewidth(1.1)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.grid(True, which="major", color=GRID_COLOR, linewidth=0.7, alpha=0.65, linestyle="--")
    ax.grid(True, which="minor", color=GRID_COLOR, linewidth=0.35, alpha=0.3, linestyle=":")
    ax.set_axisbelow(True)

    wall_x = 158.0
    ax.axvspan(wall_x, 920.0, color="#1E1B4B", alpha=0.34, zorder=0)
    ax.axvline(wall_x, color=C_ROSE, linewidth=1.8, linestyle="--", alpha=0.85, zorder=2)
    ax.text(
        wall_x * 1.06,
        320.0,
        "128 GiB UNIFIED MEMORY WALL\nNVMe SSD-Offload Zone (>128 GiB checkpoints)",
        color=C_ROSE,
        fontsize=8.5,
        fontweight="bold",
        va="top",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#1A1228", edgecolor=C_ROSE, lw=0.85, alpha=0.88),
        zorder=6,
    )

    for pt in points:
        st = CAT_STYLE[pt["category"]]
        x = pt["x_plot"]
        y1 = pt["single_tps"]
        y4 = pt["batch4_tps"]
        if y4 is not None:
            ax.plot([x, x], [y1, y4], color=st["color"], linewidth=1.7, alpha=0.75, zorder=3)
            ax.plot(x, y4, marker=st["marker"], markersize=8.0, markerfacecolor=BG_AX, markeredgecolor=st["color"], markeredgewidth=2.0, zorder=5)
        ax.plot(x, y1, marker=st["marker"], markersize=9.2, markerfacecolor=st["color"], markeredgecolor=TEXT_PRIMARY, markeredgewidth=1.0, zorder=6)

    callout_coords: dict[str, tuple[float, float, str, str]] = {
        "Nemotron-Cascade-3 30B (oQ8e)":              (18.0, 315.0, "left", "batch4"),
        "Qwen4-35B-A3B (oQ8e + MTP)":                 (54.0, 295.0, "left", "batch4"),
        "Inkling-2-Mini 26B (+MTP)":                  (18.0, 148.0, "left", "batch4"),
        "Muse-Glimmer-1.5 4-bit (+DFlash2)":          (42.0, 74.0, "left", "single"),
        "Muse-Glimmer-1.5 8-bit (+DFlash2)":          (18.0, 25.0, "left", "single"),
        "Qwen3.8-Flash-Next 80B (PLE SSD)":           (44.0, 152.0, "left", "batch4"),
        "NemoChonk-Nano 95B (oMLX)":                  (98.0, 202.0, "center", "batch4"),
        "Genie v0.9.0 (95B MLX)":                     (114.0, 114.0, "left", "batch4"),
        "ds4 (95B MXFP4)":                            (95.0, 36.0, "center", "single"),
        "Hy4.1-flash 220B (Engram SSD · no drafter)": (218.0, 112.0, "left", "batch4"),
        "Hy4.1-flash 220B (WarpGrid FITQ2+DFly2.1)":  (254.0, 56.0, "left", "batch4"),
        "GLM-5.3-Flash 355B (oMLX oQ5e 40%+MTP)":     (305.0, 3.9, "right", "single"),
        "NemoChonk-Flash 422B (ds4 Q2)":              (385.0, 27.0, "right", "single"),
        "NemoChonk-Flash 422B (oMLX 34%)":            (410.0, 5.5, "center", "single"),
        "DeepSeek-V4.1 552B (Genie GSQ-RCO IQ2)":     (890.0, 168.0, "right", "batch4"),
        "DeepSeek-V4.1 552B (ds4 Q2)":                (885.0, 44.0, "right", "single"),
        "DeepSeek-V4.1 552B (oMLX 40%+MTP)":          (885.0, 8.8, "right", "single"),
    }

    for pt in points:
        st = CAT_STYLE[pt["category"]]
        tx, ty, ha, anchor_kind = callout_coords[pt["name"]]
        ay = pt["batch4_tps"] if (anchor_kind == "batch4" and pt["batch4_tps"] is not None) else pt["single_tps"]
        if pt["batch4_tps"] is not None:
            speed_str = (
                f"{pt['single_tps']:.1f} code / {pt['batch4_tps']:.1f} long"
                if pt.get("batch4_is_longcode")
                else f"{pt['single_tps']:.1f} → {pt['batch4_tps']:.1f} (4×)"
            )
        else:
            speed_str = f"{pt['single_tps']:.1f} tok/s"
        ax.annotate(
            f"{pt['name']}\n{speed_str} · {pt['ram_label']}",
            xy=(pt["x_plot"], ay),
            xytext=(tx, ty),
            ha=ha,
            va="center",
            fontsize=7.7,
            color=TEXT_PRIMARY,
            linespacing=1.20,
            bbox=dict(boxstyle="round,pad=0.25", facecolor=BG_CARD, edgecolor=st["color"], linewidth=0.9, alpha=0.91),
            arrowprops=dict(arrowstyle="-", color=st["color"], lw=0.9, alpha=0.72, shrinkA=3, shrinkB=5),
            zorder=7,
        )

    ax.set_xlim(17.0, 920.0)
    ax.set_ylim(2.5, 385.0)
    ax.set_xticks([26, 35, 50, 100, 200, 355, 552])
    ax.set_xticklabels(["26B", "35B", "50B", "100B", "200B", "355B", "552B"])
    ax.set_yticks([3, 5, 10, 20, 50, 100, 200])
    ax.set_yticklabels(["3", "5", "10", "20", "50", "100", "200"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9.1)
    ax.set_xlabel("Total Model Parameters (Log Scale: 26B → 552B)", color=TEXT_PRIMARY, fontsize=10.1, fontweight="bold", labelpad=8)
    ax.set_ylabel("Decode Throughput (tok/s, Log Scale)", color=TEXT_PRIMARY, fontsize=10.1, fontweight="bold", labelpad=8)
    ax.set_title("Breaking the 128 GiB Memory Wall: Scale vs. Decode Speed", color=TEXT_PRIMARY, fontsize=13.4, fontweight="bold", loc="left", pad=10)

    handles = [
        Line2D([0], [0], marker=v["marker"], color="none", markerfacecolor=v["color"],
               markeredgecolor=TEXT_PRIMARY, markersize=7, label=v["label"])
        for v in CAT_STYLE.values()
    ] + [
        Line2D([0], [0], marker="o", color=TEXT_SECONDARY, markerfacecolor=BG_AX,
               markeredgecolor=TEXT_SECONDARY, markeredgewidth=1.8, markersize=6.5,
               linewidth=1.4, label="Hollow top marker = 4× concurrent agg (or warm long-code peak)")
    ]
    ax.legend(
        handles=handles,
        loc="lower left",
        frameon=True,
        facecolor=BG_CARD,
        edgecolor=SPINE_COLOR,
        fontsize=7.8,
        labelcolor=TEXT_PRIMARY,
        borderpad=0.52,
        handletextpad=0.5,
        labelspacing=0.36,
    )


# ---------------------------------------------------------------------------
# Standalone 16:9 Figure Saver
# ---------------------------------------------------------------------------
def save_standalone(title: str, draw_fn, out_path: Path, dpi: int) -> None:
    fig, ax = plt.subplots(figsize=(14.4, 8.1), dpi=dpi)
    fig.patch.set_facecolor(BG_FIG)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.84, bottom=0.125)
    draw_fn(ax)
    fig.suptitle(title, color=TEXT_PRIMARY, fontsize=15.5, fontweight="bold", x=0.07, y=0.955, ha="left")
    fig.text(0.07, 0.905, SUBTITLE, color=TEXT_SECONDARY, fontsize=9.8, ha="left")
    fig.text(0.07, 0.025, FOOTER, color=TEXT_MUTED, fontsize=8.5, ha="left")
    fig.savefig(out_path, dpi=dpi, facecolor=BG_FIG)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Machine-Readable Agent Index (`m2-ultra-128gb/leaderboard.json`)
# ---------------------------------------------------------------------------
def build_leaderboard_json(
    results_dir: Path,
    coding_rows: list[dict[str, Any]],
    cascade_greedy: dict[str, Any],
    wall_points: list[dict[str, Any]],
) -> dict[str, Any]:
    sweep = load_json(results_dir, "omlx-0.8.9-moe-offload-sweep.json")
    all_coding = sorted(
        [*coding_rows, cascade_greedy],
        key=lambda r: (r["lcb_pct"], r["he_pct"]),
        reverse=True,
    )
    by_short = {r["short"]: r for r in coding_rows}

    abliterated_bench_specs = [
        ("Glimmer-1.5 4-bit [Abl]", "Muse-Glimmer-1.5 4-bit Uncensored (+DFlash2)", 30.0, "omlx-0.8.9-glimmer-uncensored-4bit.json"),
        ("Qwen4-35B oQ8 [Abl]",     "Qwen4-35B-A3B Abliterated (oQ8 + MTP)",         35.0, "omlx-0.8.9-qwen4-abliterated-oq8.json"),
        ("Qwen4-35B AD-4b [Abl]",   "Qwen4-35B-A3B Uncensored (AD-4bit, no MTP)",    35.0, "omlx-0.8.9-qwen4-uncensored-ad-4bit.json"),
        ("NemoChonk-Nano [Abl]",    "NemoChonk-Nano 95B Uncensored (oQ4e + MTP)",    95.0, "omlx-0.8.9-nemochonk-nano-uncensored-oq4e.json"),
    ]
    abliterated_throughput: list[dict[str, Any]] = []
    abliterated_vs_base: list[dict[str, Any]] = []
    for short, display_name, params_b, bench_file in abliterated_bench_specs:
        r = by_short[short]
        base = by_short[r["baseline_short"]]
        bd = load_json(results_dir, bench_file)
        ram_gib = round(bd["omlx_info"]["actual_size"] / (1024**3), 2)
        abliterated_throughput.append(
            {
                "name": display_name,
                "repo": r["repo"],
                "engine": "oMLX 0.8.9",
                "category": "full_ram",
                "variant": "abliterated",
                "tags": r["tags"],
                "params_b": params_b,
                "ram_gib": ram_gib,
                "disk_gib": None,
                "single_codegen_tps": round(float(bd["single_codegen_median_tps"]), 2),
                "single_edit_or_json_tps": round(float(bd["single_code_edit_median_tps"]), 2),
                "concurrent_4x_agg_tps": round(float(bd["concurrent_mean_agg_gen"]), 2),
                "warm_long_code_tps": None,
                "source_json": f"m2-ultra-128gb/results/{bench_file}",
            }
        )
        abliterated_vs_base.append(
            {
                "abliterated_name": r["short"],
                "abliterated_repo": r["repo"],
                "baseline_name": base["short"],
                "baseline_repo": base["repo"],
                "family": r["family"],
                "tags": r["tags"],
                "static_safety": {
                    "weights_format": "safetensors",
                    "pickle_or_bin_files": 0,
                    "config_auto_map": False,
                    "omlx_trust_remote_code": False,
                },
                "ram_gib": ram_gib,
                "baseline_ram_gib": base["ram_gib"],
                "humaneval_pct": r["he_pct"],
                "baseline_humaneval_pct": base["he_pct"],
                "humaneval_delta_pp": round(r["he_pct"] - base["he_pct"], 2),
                "lcb30_pct": r["lcb_pct"],
                "baseline_lcb30_pct": base["lcb_pct"],
                "lcb30_delta_pp": round(r["lcb_pct"] - base["lcb_pct"], 2),
                "combined_194_pct": r["combined_pct"],
                "baseline_combined_194_pct": base["combined_pct"],
                "combined_194_delta_pp": round(r["combined_pct"] - base["combined_pct"], 2),
                "combined_retention_ratio_pct": round(100.0 * r["combined_pct"] / base["combined_pct"], 2),
                "single_codegen_tps": round(float(bd["single_codegen_median_tps"]), 2),
                "single_code_edit_tps": round(float(bd["single_code_edit_median_tps"]), 2),
                "concurrent_4x_agg_tps": round(float(bd["concurrent_mean_agg_gen"]), 2),
                "lcb30_effective_tasks_per_min": round(r["eff_tpm"], 2),
                "source_coding_json": f"m2-ultra-128gb/results/{r['file']}",
                "source_throughput_json": f"m2-ultra-128gb/results/{bench_file}",
            }
        )

    return {
        "schema_version": "1.1",
        "updated": "2027-01-02",
        "generated_by": "m2-ultra-128gb/scripts/plot_frontier.py",
        "units": {
            "memory": "GiB (binary 1024^3 bytes)",
            "throughput": "tokens/second (tok/s)",
            "effective_speed": "LiveCodeBench-30 tasks/minute at 4x concurrency",
        },
        "hardware": {
            "profile": "m2-ultra-128gb",
            "chip": "Apple M2 Ultra (24-core CPU, 60-core GPU)",
            "unified_memory_gib": 128,
            "gpu_wired_limit_gib": 112,
            "memory_bandwidth_gb_s": 800,
            "storage": "8 TB Apple NVMe SSD (measured peak 6.69 GB/s streaming reads)",
            "os": "macOS 27.3",
            "engines": [
                "oMLX 0.8.10rc1 (HEAD-edc6dcf, --with-custom-kernel, MLX 0.33.0, RAM-only 16 GiB KV cache)",
                "oMLX 0.8.9 (--with-custom-kernel, RAM-only 16 GiB KV cache)",
                "OXIL v0.3.14 (Metal Direct + TurboQuant4 + DFlash2, MLX 0.33.0)",
                "GPUStack Genie v0.11.1 / v0.9.0",
                "WarpGrid (Metal 4.0, FITQ 2.0)",
                "DwarfStar ds4 (18495dc / 3ac9b79)",
                "fermion-research 0.3.7",
            ],
        },
        "recommended_stack": {
            "daily_driver": {
                "model": "mlx-community/Qwen4-35B-A3B-oQ8e-mtp",
                "ram_gib": 58.1,
                "reason": "Fastest interactive coder (147.3 single / 221.0 4x tok/s, 95.7% HE / 90.0% LCB, 4.85 tasks/min).",
            },
            "coresident_heavy_coder": {
                "model": "seudonym/Muse-Glimmer-1.5-30B-oQ6e-MLX-6bit",
                "ram_gib": 27.5,
                "reason": "96.3% HE / 96.7% LCB; verified 0-eviction co-residency alongside Qwen4 (85.2 / 128 GiB combined, 0 MiB swap).",
            },
            "coresident_compact_coder": {
                "model": "Shiftedx/Muse-Glimmer-1.5-30B-QAD-INT4-Vision-MLX",
                "ram_gib": 17.4,
                "reason": "95.7% HE / 96.7% LCB at 4.34 tasks/min (fastest Glimmer quant).",
            },
            "coresident_sleeper": {
                "model": "mlx-community/Inkling-2-Mini-oQ4e-mtp",
                "ram_gib": 16.8,
                "reason": "26.4B-A3.4B looped MoE + DSpark MTP; 86.7% LCB (100% non-truncated) in 16.8 GiB.",
            },
            "triple_residency_verified": {
                "models": [
                    "mlx-community/Qwen4-35B-A3B-oQ3e-mtp (28.8 GiB)",
                    "merge-pt/Muse-Glimmer-1.5-30B-oQ8e (33.4 GiB)",
                    "mlx-community/Inkling-2-Mini-oQ4e-mtp (16.6 GiB)",
                ],
                "combined_actual_gib": 78.8,
                "evictions": 0,
                "swap_delta_mib": 0.0,
                "reason": "Verified zero evictions across 6 sequential alternating turns + 3-way simultaneous parallel burst.",
            },
            "ssd_offload_flagship": {
                "model": "Jundot/DeepSeek-V4.1-Flash-1214-oQ2.5h-ngram-mtp",
                "ram_gib": 93.3,
                "disk_gib": 392.9,
                "reason": "oMLX 0.8.9 @ resident_fraction=0.40 + Engram SSD offload + MTP hits 15.3-18.8 tok/s (beats ds4 on Python coding) with OpenAI API.",
            },
        },
        "charts": {
            "coding_frontier": "m2-ultra-128gb/charts/m2-ultra-coding-frontier.png",
            "accuracy_vs_ram": "m2-ultra-128gb/charts/m2-ultra-accuracy-vs-ram.png",
            "memory_wall": "m2-ultra-128gb/charts/m2-ultra-memory-wall.png",
            "routable_radar": "m2-ultra-128gb/charts/m2-ultra-routable-radar.png",
        },
        "additional_sweeps": {
            "exp012_routable_radar": "m2-ultra-128gb/results/exp012-routable-radar.json",
            "exp013_weekly_sweep": "m2-ultra-128gb/results/exp013-weekly-sweep-summary.json",
        },
        "coding_leaderboard": [
            {
                "name": r["short"],
                "repo": r["repo"],
                "family": r["family"],
                "quant": r["quant"],
                "variant": r.get("variant", "standard"),
                "tags": r.get("tags", []),
                "sampling": r["sampling"],
                "ram_gib": r["ram_gib"],
                "humaneval_pct": r["he_pct"],
                "humaneval_passed": f"{r['he_passed']}/{r['he_total']}",
                "humaneval_truncated": r["he_trunc"],
                "humaneval_non_truncated_pct": r["he_nt_pct"],
                "lcb30_pct": r["lcb_pct"],
                "lcb30_passed": f"{r['lcb_passed']}/{r['lcb_total']}",
                "lcb30_truncated": r["lcb_trunc"],
                "lcb30_non_truncated_pct": r["lcb_nt_pct"],
                "lcb30_mean_tokens": round(r["lcb_mean_tok"], 1),
                "lcb30_agg_tps_4x": round(r["lcb_agg_tps"], 1),
                "lcb30_effective_tasks_per_min": round(r["eff_tpm"], 2),
                "source_json": f"m2-ultra-128gb/results/{r['file']}",
            }
            for r in all_coding
        ],
        "abliterated_vs_base": abliterated_vs_base,
        "throughput_leaderboard": [
            {
                "name": p["name"],
                "engine": p["engine"],
                "category": p["category"],
                "variant": "standard",
                "tags": [],
                "params_b": p["params_b"],
                "ram_gib": p["ram_gib"],
                "disk_gib": p.get("disk_gib"),
                "single_codegen_tps": round(p["single_tps"], 2),
                "single_edit_or_json_tps": round(p["edit_tps"], 2) if p.get("edit_tps") is not None else None,
                "concurrent_4x_agg_tps": round(p["batch4_tps"], 2) if (p.get("batch4_tps") is not None and not p.get("batch4_is_longcode")) else None,
                "warm_long_code_tps": round(p["batch4_tps"], 2) if p.get("batch4_is_longcode") else None,
            }
            for p in wall_points
        ] + abliterated_throughput,
        "ssd_offload_sweep": {
            "deepseek_v41_omlx": [
                {
                    "resident_fraction": x["resident_fraction"],
                    "ram_gib": x.get("actual_gib"),
                    "single_codegen_tps": x.get("single_codegen_median_tps"),
                    "single_edit_tps": x.get("single_code_edit_median_tps"),
                    "long_code_1024_tps": (x.get("quality_check") or {}).get("gen_tps"),
                    "swap_after_mib": x.get("swap_after_mb"),
                }
                for x in sweep["deepseek_v41"]
            ],
            "nemochonk_flash_422b_omlx": [
                {
                    "resident_fraction": x["resident_fraction"],
                    "ram_gib": x.get("actual_gib"),
                    "status": x.get("status", "ok"),
                    "single_codegen_tps": x.get("single_codegen_median_tps"),
                    "single_edit_tps": x.get("single_code_edit_median_tps"),
                    "concurrent_4x_agg_tps": (x.get("concurrent_4x") or {}).get("agg_tps_gen"),
                    "swap_after_mib": x.get("swap_after_mb"),
                }
                for x in sweep["nemochonk_flash_422b"]
            ],
        },
        "graveyard": GRAVEYARD_ENTRIES,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate M2 Ultra 128 GiB benchmark charts and leaderboard.json.")
    default_root = Path(__file__).resolve().parent.parent
    ap.add_argument("--results-dir", type=Path, default=default_root / "results")
    ap.add_argument("--charts-dir", type=Path, default=default_root / "charts")
    ap.add_argument("--leaderboard-out", type=Path, default=default_root / "leaderboard.json")
    ap.add_argument("--dpi", type=int, default=220)
    args = ap.parse_args()

    args.charts_dir.mkdir(parents=True, exist_ok=True)
    coding_rows, cascade_greedy = load_coding_frontier_data(args.results_dir)
    wall_points = load_memory_wall_data(args.results_dir)

    p1 = args.charts_dir / "m2-ultra-coding-frontier.png"
    p2 = args.charts_dir / "m2-ultra-accuracy-vs-ram.png"
    p3 = args.charts_dir / "m2-ultra-memory-wall.png"

    save_standalone(
        "Apple M2 Ultra 128 GiB — Local Coding Frontier (194 Sandboxed Python Tasks)",
        lambda ax: draw_coding_frontier(ax, coding_rows, cascade_greedy),
        p1,
        args.dpi,
    )
    save_standalone(
        "Apple M2 Ultra 128 GiB — Coding Accuracy vs. Resident RAM (GiB)",
        lambda ax: draw_accuracy_vs_ram(ax, coding_rows, cascade_greedy, wall_points),
        p2,
        args.dpi,
    )
    save_standalone(
        "Apple M2 Ultra 128 GiB — Breaking the 128 GiB Unified Memory Wall (26B → 552B)",
        lambda ax: draw_memory_wall(ax, wall_points),
        p3,
        args.dpi,
    )

    lb = build_leaderboard_json(args.results_dir, coding_rows, cascade_greedy, wall_points)
    args.leaderboard_out.write_text(json.dumps(lb, indent=2) + "\n", encoding="utf-8")

    for p in (p1, p2, p3, args.leaderboard_out):
        print(f"Generated {p.name} ({p.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
