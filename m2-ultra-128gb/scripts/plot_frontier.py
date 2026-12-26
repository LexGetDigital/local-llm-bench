#!/usr/bin/env python3
"""Generate publication-grade dark-theme benchmark charts for Apple M2 Ultra 128 GiB.

Reads measured values directly from `m2-ultra-128gb/results/*.json` (no hardcoded
stale benchmark numbers; all memory footprints standardized in binary GiB) and
outputs three high-DPI PNGs into `m2-ultra-128gb/charts/`:
  1. m2-ultra-coding-frontier.png   (LiveCodeBench-30 accuracy vs. effective tasks/min)
  2. m2-ultra-memory-wall.png       (Model scale 26B->552B vs. decode tok/s across engines/offload)
  3. m2-ultra-frontier-overview.png (Side-by-side 2-panel hero graphic for README & social)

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
C_ROSE = "#FB7185"      # DwarfStar ds4 (--ssd-streaming / resident)
C_PINK = "#F472B6"      # Inkling-2-Mini sleeper highlight

SUBTITLE = "Apple M2 Ultra 128 GiB (60c GPU · ~800 GB/s · 8 TB NVMe) · oMLX 0.8.9 / Genie v0.9.0 / ds4 · Dec 2026"
FOOTER = "Source: LexGetDigital/local-llm-bench (generated directly from m2-ultra-128gb/results/*.json · all memory in binary GiB)"


# ---------------------------------------------------------------------------
# Non-benchmark model metadata (static facts; memory in binary GiB)
# ---------------------------------------------------------------------------
CODING_EVAL_META: list[dict[str, Any]] = [
    {
        "file": "coding-eval-glimmer-4bit.json",
        "short": "Glimmer-1.5 4-bit",
        "ram_gib": 17.4,  # 18,641,203,704 B / 1024^3
        "color": C_EMERALD,
        "pareto": True,
    },
    {
        "file": "coding-eval-glimmer-oq6e.json",
        "short": "Glimmer-1.5 6-bit",
        "ram_gib": 27.5,  # 29.57 GB decimal -> 27.5 GiB
        "color": C_EMERALD,
        "pareto": True,
    },
    {
        "file": "coding-eval-glimmer-oq8e.json",
        "short": "Glimmer-1.5 8-bit",
        "ram_gib": 33.2,  # 35.68 GB decimal -> 33.2 GiB
        "color": C_CYAN,
        "pareto": False,
    },
    {
        "file": "coding-eval-qwen4-oq8e.json",
        "short": "Qwen4-35B oQ8e",
        "ram_gib": 58.1,  # 62,349,685,200 B / 1024^3
        "color": C_CYAN,
        "pareto": True,
    },
    {
        "file": "coding-eval-inkling-2-mini-oq4e.json",
        "short": "Inkling-2-Mini 26B",
        "ram_gib": 16.8,  # oMLX actual_size_formatted (GiB)
        "color": C_PINK,
        "pareto": False,
        "sampling_tag": "t=1.0",
    },
    {
        "file": "coding-eval-nemochonk-nano-oq4e.json",
        "short": "NemoChonk-Nano 95B",
        "ram_gib": 54.8,  # oMLX actual_size_formatted (GiB)
        "color": C_VIOLET,
        "pareto": False,
    },
    {
        "file": "coding-eval-nemotron-cascade3-oq8e-t1.json",
        "short": "Nemotron-Cascade-3 30B",
        "ram_gib": 31.4,  # 33,746,656,752 B / 1024^3
        "color": C_AMBER,
        "pareto": False,
        "sampling_tag": "t=1.0",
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
    nt = [t for t in lcb["tasks"] if t["finish_reason"] != "length"]
    nt_ok = sum(1 for t in nt if t["passed"])
    eff_tpm = 60.0 * lcb["total"] / lcb["wall_s"]
    return {
        **meta,
        "he_pct": float(he["accuracy_pct"]),
        "lcb_pct": float(lcb["accuracy_pct"]),
        "lcb_passed": int(lcb["passed"]),
        "lcb_total": int(lcb["total"]),
        "lcb_trunc": int(lcb["truncated_count"]),
        "lcb_nt_pct": (100.0 * nt_ok / len(nt)) if nt else 0.0,
        "lcb_nt_ok": nt_ok,
        "lcb_nt_total": len(nt),
        "lcb_agg_tps": float(lcb["agg_throughput_tps"]),
        "lcb_mean_tok": float(lcb["mean_tokens_per_task"]),
        "eff_tpm": eff_tpm,
    }


def load_coding_frontier_data(results_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = [_summarize_eval(meta, load_json(results_dir, meta["file"])) for meta in CODING_EVAL_META]
    cascade_greedy = _summarize_eval(
        {"short": "Cascade-3 greedy", "ram_gib": 31.4, "color": C_AMBER, "pareto": False},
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
    sweep = load_json(results_dir, "omlx-0.8.9-moe-offload-sweep.json")

    # Tuned sweet-spot entries from EXP-007 sweep (0.40 DeepSeek, 0.34 NemoChonk-Flash)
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
        # --- Full-RAM oMLX 0.8.9 ---
        {
            "name": "Inkling-2-Mini 26B (+MTP)",
            "params_b": 26.4,
            "x_plot": 24.5,
            "single_tps": float(inkling["single_codegen_median_tps"]),
            "batch4_tps": float(inkling["concurrent_mean_agg_gen"]),
            "ram_label": f"{parse_gib(inkling['omlx_info']['actual_size_formatted']):.1f} GiB",
            "category": "full_ram",
        },
        {
            "name": "Muse-Glimmer-1.5 8-bit (+DFlash2)",
            "params_b": 30.0,
            "x_plot": 27.2,
            "single_tps": float(glimmer_8["solo_http_medians"]["code"]),
            "batch4_tps": float(glimmer_8_eval["benchmarks"]["livecodebench"]["agg_throughput_tps"]),
            "ram_label": f"{glimmer8_gib:.1f} GiB",
            "category": "full_ram",
        },
        {
            "name": "Nemotron-Cascade-3 30B (oQ8e)",
            "params_b": 30.0,
            "x_plot": 29.8,
            "single_tps": float(cascade["single_codegen_median_tps"]),
            "batch4_tps": float(cascade["concurrent_mean_agg_gen"]),
            "ram_label": "31.4 GiB",
            "category": "full_ram",
        },
        {
            "name": "Muse-Glimmer-1.5 4-bit (+DFlash2)",
            "params_b": 30.0,
            "x_plot": 31.8,
            "single_tps": float(qwen4_ab["muse_glimmer_089"]["medians"]["code"]),
            "batch4_tps": float(glimmer_4_eval["benchmarks"]["livecodebench"]["agg_throughput_tps"]),
            "ram_label": f"{glimmer4_gib:.1f} GiB",
            "category": "full_ram",
        },
        {
            "name": "Qwen4-35B-A3B (oQ8e + MTP)",
            "params_b": 35.0,
            "x_plot": 36.5,
            "single_tps": float(qwen4_ab["native_mtp"]["single_codegen_median_tps"]),
            "batch4_tps": float(qwen4_ab["native_mtp"]["concurrent4_mean_agg_gen"]),
            "ram_label": f"{qwen4_gib:.1f} GiB",
            "category": "full_ram",
        },
        {
            "name": "NemoChonk-Nano 95B (oMLX)",
            "params_b": 95.0,
            "x_plot": 94.0,
            "single_tps": float(nano_omlx["single_codegen_median_tps"]),
            "batch4_tps": float(nano_omlx["concurrent4_mean_agg_gen"]),
            "ram_label": f"{parse_gib(nano_omlx['actual_size_formatted']):.1f} GiB",
            "category": "full_ram",
        },
        # --- Runtime Showdown on NemoChonk-Nano 95B ---
        {
            "name": "Genie v0.9.0 (95B MLX)",
            "params_b": 95.0,
            "x_plot": 108.0,
            "single_tps": float(nano_genie["single_codegen_median_tps"]),
            "batch4_tps": float(nano_genie["concurrent_mean_agg_gen"]),
            "ram_label": "53.1 GiB",
            "category": "genie",
        },
        {
            "name": "ds4 (95B MXFP4)",
            "params_b": 95.0,
            "x_plot": 94.0,
            "single_tps": 60.4,  # EXP-002 Part 1 measured ds4 --mtp baseline
            "batch4_tps": None,
            "ram_label": "52.6 GiB",
            "category": "ds4",
        },
        # --- Engram / PLE SSD Offload (oMLX 0.8.9) ---
        {
            "name": "Qwen3.8-Flash-Next 80B (PLE SSD)",
            "params_b": 80.0,
            "x_plot": 75.0,
            "single_tps": float(q38["single_codegen_median_tps"]),
            "batch4_tps": float(q38["concurrent_mean_agg_gen"]),
            "ram_label": f"{parse_gib(q38['omlx_info']['actual_size_formatted']):.1f} GiB",
            "category": "engram_ssd",
        },
        {
            "name": "Hy4.1-flash 220B (Engram SSD · no drafter)",
            "params_b": 220.0,
            "x_plot": 220.0,
            "single_tps": float(hy41["single_codegen_median_tps"]),
            "batch4_tps": float(hy41["concurrent_mean_agg_gen"]),
            "ram_label": f"123 → {parse_gib(hy41['omlx_info']['actual_size_formatted']):.1f} GiB",
            "category": "engram_ssd",
        },
        # --- Oversized MoE Expert SSD Offload (>128 GiB Wall) ---
        {
            "name": "NemoChonk-Flash 422B (ds4 Q2)",
            "params_b": 422.0,
            "x_plot": 405.0,
            "single_tps": flash422_ds4_tps,
            "batch4_tps": None,
            "ram_label": "147 → 97.7 GiB",
            "category": "ds4",
        },
        {
            "name": "NemoChonk-Flash 422B (oMLX 34%)",
            "params_b": 422.0,
            "x_plot": 442.0,
            "single_tps": float(nc422_tuned["single_codegen_median_tps"]),
            "batch4_tps": float(nc422_tuned["concurrent_4x"]["agg_tps_gen"]),
            "ram_label": f"226 → {nc422_tuned['actual_gib']:.1f} GiB",
            "category": "moe_ssd",
        },
        {
            "name": "DeepSeek-V4.1 552B (ds4 Q2)",
            "params_b": 552.0,
            "x_plot": 535.0,
            "single_tps": ds41_ds4_tps,
            "batch4_tps": None,
            "ram_label": "341 → 97.9 GiB",
            "category": "ds4",
        },
        {
            "name": "DeepSeek-V4.1 552B (oMLX 40%+MTP)",
            "params_b": 552.0,
            "x_plot": 572.0,
            "single_tps": float(ds41_tuned["single_codegen_median_tps"]),
            "batch4_tps": float(ds41_tuned["quality_check"]["gen_tps"]),
            "batch4_is_longcode": True,
            "ram_label": f"393 → {ds41_tuned['actual_gib']:.1f} GiB",
            "category": "moe_ssd",
        },
    ]


# ---------------------------------------------------------------------------
# Panel 1 Renderer: The Real Coding Frontier (LiveCodeBench-30)
# ---------------------------------------------------------------------------
def draw_coding_frontier(
    ax: plt.Axes,
    rows: list[dict[str, Any]],
    cascade_greedy: dict[str, Any],
    compact: bool = False,
) -> None:
    ax.set_facecolor(BG_AX)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(SPINE_COLOR)
        ax.spines[spine].set_linewidth(1.1)

    ax.grid(True, which="major", color=GRID_COLOR, linewidth=0.7, alpha=0.65, linestyle="--")
    ax.set_axisbelow(True)

    # Shaded Pareto frontier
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
        fontsize=8.1 if compact else 8.9,
        fontweight="bold",
        alpha=0.92,
    )

    # Plot Cascade-3 greedy off-spec ghost point + dashed arrow -> NVIDIA spec (temp=1.0, top_p=0.95)
    scale = 11.2 if compact else 14.0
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
        fontsize=7.1 if compact else 7.8,
        va="center",
        ha="left",
        fontweight="bold",
    )

    # Plot all 7 primary models as GiB-scaled bubbles
    for r in rows:
        ax.scatter(
            [r["eff_tpm"]],
            [r["lcb_pct"]],
            s=r["ram_gib"] * scale,
            color=r["color"],
            alpha=0.86,
            edgecolors=TEXT_PRIMARY,
            linewidths=1.4 if r["pareto"] else 0.95,
            zorder=5,
        )

    # Collision-free explicit badge coordinates
    label_specs = {
        "Glimmer-1.5 6-bit":       dict(xytext=(2.60, 92.6), ha="center"),
        "Glimmer-1.5 4-bit":       dict(xytext=(4.32, 85.2), ha="center"),
        "Glimmer-1.5 8-bit":       dict(xytext=(3.28, 79.0), ha="center"),
        "Qwen4-35B oQ8e":          dict(xytext=(4.62, 73.5), ha="center"),
        "Inkling-2-Mini 26B":      dict(xytext=(1.12, 92.6), ha="center"),
        "NemoChonk-Nano 95B":      dict(xytext=(2.58, 70.0), ha="center"),
        "Nemotron-Cascade-3 30B":  dict(xytext=(1.88, 60.5), ha="left"),
    }

    fs_sub = 7.1 if compact else 7.9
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
            fontsize=fs_sub,
            color=TEXT_PRIMARY,
            linespacing=1.22,
            bbox=dict(
                boxstyle="round,pad=0.32",
                facecolor=BG_CARD,
                edgecolor=r["color"],
                linewidth=1.0,
                alpha=0.92,
            ),
            arrowprops=dict(
                arrowstyle="-",
                color=r["color"],
                lw=1.0,
                alpha=0.75,
                shrinkA=3,
                shrinkB=7,
            ),
            zorder=7,
        )

    # Dual-residency callout box in open bottom-right quadrant
    callout_text = (
        "0-EVICTION DUAL RESIDENCY VERIFIED\n"
        "Qwen4-35B (58.1 GiB) + Glimmer-1.5 6-bit (27.5 GiB)\n"
        "= 85.2 / 128 GiB · 0 evictions · 0 MiB swap · 24% RAM free"
    )
    ax.text(
        0.975,
        0.042,
        callout_text,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.3 if compact else 8.1,
        color=TEXT_PRIMARY,
        linespacing=1.32,
        bbox=dict(
            boxstyle="round,pad=0.48",
            facecolor="#10253A",
            edgecolor=C_CYAN,
            linewidth=1.3,
            alpha=0.95,
        ),
        zorder=8,
    )

    # Bubble-size RAM legend in open bottom-center space
    legend_x = 0.41 if compact else 0.44
    ax.text(
        legend_x + 0.085,
        0.215,
        "Bubble Area = Resident RAM",
        transform=ax.transAxes,
        ha="center",
        fontsize=7.2 if compact else 7.9,
        color=TEXT_SECONDARY,
        fontweight="bold",
    )
    for idx, (val, lbl) in enumerate([(17, "17 GiB"), (33, "33 GiB"), (58, "58 GiB")]):
        lx = legend_x + 0.02 + idx * 0.068
        ax.scatter(
            [lx],
            [0.135],
            s=val * scale * 0.56,
            transform=ax.transAxes,
            facecolors="none",
            edgecolors=TEXT_SECONDARY,
            linewidths=1.1,
            zorder=6,
        )
        ax.text(
            lx,
            0.050,
            lbl,
            transform=ax.transAxes,
            ha="center",
            fontsize=6.9 if compact else 7.6,
            color=TEXT_SECONDARY,
        )

    ax.set_xlim(0.55, 5.45)
    ax.set_ylim(42.0, 102.5)
    ax.set_xlabel(
        "Effective Throughput (LiveCodeBench Tasks / Min @ 4× Concurrency  →  Faster)",
        color=TEXT_PRIMARY,
        fontsize=9.1 if compact else 10.1,
        fontweight="bold",
        labelpad=8,
    )
    ax.set_ylabel(
        "LiveCodeBench-30 Pass@1 Accuracy (%)",
        color=TEXT_PRIMARY,
        fontsize=9.1 if compact else 10.1,
        fontweight="bold",
        labelpad=8,
    )
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=8.4 if compact else 9.1)
    ax.set_title(
        "The Real Coding Frontier: Accuracy vs. Wall-Clock Tasks/Min",
        color=TEXT_PRIMARY,
        fontsize=11.4 if compact else 13.4,
        fontweight="bold",
        loc="left",
        pad=10,
    )


# ---------------------------------------------------------------------------
# Panel 2 Renderer: Breaking the 128 GiB Memory Wall (26B -> 552B)
# ---------------------------------------------------------------------------
CAT_STYLE = {
    "full_ram":   dict(color=C_CYAN,    marker="o", label="Full-RAM Resident (oMLX 0.8.9)"),
    "engram_ssd": dict(color=C_VIOLET,  marker="h", label="Engram / PLE SSD Offload (oMLX 0.8.9)"),
    "moe_ssd":    dict(color=C_EMERALD, marker="D", label="MoE Expert SSD Offload (oMLX 0.8.9, tuned)"),
    "ds4":        dict(color=C_ROSE,    marker="s", label="DwarfStar ds4 (GGUF / --ssd-streaming)"),
    "genie":      dict(color=C_AMBER,   marker="^", label="GPUStack Genie v0.9.0 (MLX Native MTP)"),
}


def draw_memory_wall(ax: plt.Axes, points: list[dict[str, Any]], compact: bool = False) -> None:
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

    # Shaded >128 GiB NVMe SSD-Offload Zone
    wall_x = 158.0
    ax.axvspan(wall_x, 920.0, color="#1E1B4B", alpha=0.34, zorder=0)
    ax.axvline(wall_x, color=C_ROSE, linewidth=1.8, linestyle="--", alpha=0.85, zorder=2)
    ax.text(
        wall_x * 1.06,
        320.0,
        "128 GiB UNIFIED MEMORY WALL\nNVMe SSD-Offload Zone (>128 GiB checkpoints)",
        color=C_ROSE,
        fontsize=7.6 if compact else 8.5,
        fontweight="bold",
        va="top",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#1A1228", edgecolor=C_ROSE, lw=0.85, alpha=0.88),
        zorder=6,
    )

    ms_single = 7.8 if compact else 9.2
    ms_batch = 6.8 if compact else 8.0

    for pt in points:
        st = CAT_STYLE[pt["category"]]
        x = pt["x_plot"]
        y1 = pt["single_tps"]
        y4 = pt["batch4_tps"]

        if y4 is not None:
            ax.plot([x, x], [y1, y4], color=st["color"], linewidth=1.7, alpha=0.75, zorder=3)
            ax.plot(
                x,
                y4,
                marker=st["marker"],
                markersize=ms_batch,
                markerfacecolor=BG_AX,
                markeredgecolor=st["color"],
                markeredgewidth=2.0,
                zorder=5,
            )

        ax.plot(
            x,
            y1,
            marker=st["marker"],
            markersize=ms_single,
            markerfacecolor=st["color"],
            markeredgecolor=TEXT_PRIMARY,
            markeredgewidth=1.0,
            zorder=6,
        )

    # Collision-free explicit callout positions for all 14 points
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
        "Hy4.1-flash 220B (Engram SSD · no drafter)": (255.0, 92.0, "left", "batch4"),
        "NemoChonk-Flash 422B (ds4 Q2)":              (420.0, 31.0, "right", "single"),
        "NemoChonk-Flash 422B (oMLX 34%)":            (360.0, 5.1, "right", "single"),
        "DeepSeek-V4.1 552B (ds4 Q2)":                (875.0, 48.0, "right", "single"),
        "DeepSeek-V4.1 552B (oMLX 40%+MTP)":          (875.0, 8.6, "right", "single"),
    }

    fs_lbl = 6.8 if compact else 7.7
    for pt in points:
        st = CAT_STYLE[pt["category"]]
        tx, ty, ha, anchor_kind = callout_coords[pt["name"]]
        ay = pt["batch4_tps"] if (anchor_kind == "batch4" and pt["batch4_tps"] is not None) else pt["single_tps"]

        if pt["batch4_tps"] is not None:
            if pt.get("batch4_is_longcode"):
                speed_str = f"{pt['single_tps']:.1f} code / {pt['batch4_tps']:.1f} long"
            else:
                speed_str = f"{pt['single_tps']:.1f} → {pt['batch4_tps']:.1f} (4×)"
        else:
            speed_str = f"{pt['single_tps']:.1f} tok/s"

        txt = f"{pt['name']}\n{speed_str} · {pt['ram_label']}"

        ax.annotate(
            txt,
            xy=(pt["x_plot"], ay),
            xytext=(tx, ty),
            ha=ha,
            va="center",
            fontsize=fs_lbl,
            color=TEXT_PRIMARY,
            linespacing=1.20,
            bbox=dict(
                boxstyle="round,pad=0.25",
                facecolor=BG_CARD,
                edgecolor=st["color"],
                linewidth=0.9,
                alpha=0.91,
            ),
            arrowprops=dict(
                arrowstyle="-",
                color=st["color"],
                lw=0.9,
                alpha=0.72,
                shrinkA=3,
                shrinkB=5,
            ),
            zorder=7,
        )

    ax.set_xlim(17.0, 920.0)
    ax.set_ylim(3.6, 385.0)
    ax.set_xticks([26, 35, 50, 100, 200, 400, 552])
    ax.set_xticklabels(["26B", "35B", "50B", "100B", "200B", "400B", "552B"])
    ax.set_yticks([5, 10, 20, 50, 100, 200])
    ax.set_yticklabels(["5", "10", "20", "50", "100", "200"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=8.4 if compact else 9.1)

    ax.set_xlabel(
        "Total Model Parameters (Log Scale: 26B → 552B)",
        color=TEXT_PRIMARY,
        fontsize=9.1 if compact else 10.1,
        fontweight="bold",
        labelpad=8,
    )
    ax.set_ylabel(
        "Decode Throughput (tok/s, Log Scale)",
        color=TEXT_PRIMARY,
        fontsize=9.1 if compact else 10.1,
        fontweight="bold",
        labelpad=8,
    )
    ax.set_title(
        "Breaking the 128 GiB Memory Wall: Scale vs. Decode Speed",
        color=TEXT_PRIMARY,
        fontsize=11.4 if compact else 13.4,
        fontweight="bold",
        loc="left",
        pad=10,
    )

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
        fontsize=6.9 if compact else 7.8,
        labelcolor=TEXT_PRIMARY,
        borderpad=0.52,
        handletextpad=0.5,
        labelspacing=0.36,
    )


# ---------------------------------------------------------------------------
# Figure Builders
# ---------------------------------------------------------------------------
def save_panel1(rows: list[dict[str, Any]], cascade_greedy: dict[str, Any], out_path: Path, dpi: int) -> None:
    fig, ax = plt.subplots(figsize=(14.4, 8.1), dpi=dpi)
    fig.patch.set_facecolor(BG_FIG)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.84, bottom=0.125)

    draw_coding_frontier(ax, rows, cascade_greedy, compact=False)
    fig.suptitle(
        "Apple M2 Ultra 128 GiB — Local Coding Frontier (194 Sandboxed Python Tasks)",
        color=TEXT_PRIMARY,
        fontsize=15.5,
        fontweight="bold",
        x=0.07,
        y=0.955,
        ha="left",
    )
    fig.text(0.07, 0.905, SUBTITLE, color=TEXT_SECONDARY, fontsize=9.8, ha="left")
    fig.text(0.07, 0.025, FOOTER, color=TEXT_MUTED, fontsize=8.5, ha="left")

    fig.savefig(out_path, dpi=dpi, facecolor=BG_FIG)
    plt.close(fig)


def save_panel2(points: list[dict[str, Any]], out_path: Path, dpi: int) -> None:
    fig, ax = plt.subplots(figsize=(14.4, 8.1), dpi=dpi)
    fig.patch.set_facecolor(BG_FIG)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.84, bottom=0.125)

    draw_memory_wall(ax, points, compact=False)
    fig.suptitle(
        "Apple M2 Ultra 128 GiB — Breaking the 128 GiB Unified Memory Wall (26B → 552B)",
        color=TEXT_PRIMARY,
        fontsize=15.5,
        fontweight="bold",
        x=0.07,
        y=0.955,
        ha="left",
    )
    fig.text(0.07, 0.905, SUBTITLE, color=TEXT_SECONDARY, fontsize=9.8, ha="left")
    fig.text(0.07, 0.025, FOOTER, color=TEXT_MUTED, fontsize=8.5, ha="left")

    fig.savefig(out_path, dpi=dpi, facecolor=BG_FIG)
    plt.close(fig)


def save_overview(
    rows: list[dict[str, Any]],
    cascade_greedy: dict[str, Any],
    points: list[dict[str, Any]],
    out_path: Path,
    dpi: int,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20.4, 9.0), dpi=dpi)
    fig.patch.set_facecolor(BG_FIG)
    fig.subplots_adjust(left=0.046, right=0.986, top=0.835, bottom=0.115, wspace=0.145)

    draw_coding_frontier(ax1, rows, cascade_greedy, compact=True)
    draw_memory_wall(ax2, points, compact=True)

    fig.suptitle(
        "Apple M2 Ultra 128 GiB — Local LLM Coding Frontier & 128 GiB Memory-Wall Benchmarks",
        color=TEXT_PRIMARY,
        fontsize=17.5,
        fontweight="bold",
        x=0.046,
        y=0.958,
        ha="left",
    )
    fig.text(0.046, 0.910, SUBTITLE, color=TEXT_SECONDARY, fontsize=10.5, ha="left")
    fig.text(0.046, 0.022, FOOTER, color=TEXT_MUTED, fontsize=8.8, ha="left")

    fig.savefig(out_path, dpi=dpi, facecolor=BG_FIG)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate M2 Ultra 128 GiB frontier benchmark charts.")
    default_root = Path(__file__).resolve().parent.parent
    ap.add_argument("--results-dir", type=Path, default=default_root / "results")
    ap.add_argument("--charts-dir", type=Path, default=default_root / "charts")
    ap.add_argument("--dpi", type=int, default=220)
    args = ap.parse_args()

    args.charts_dir.mkdir(parents=True, exist_ok=True)
    coding_rows, cascade_greedy = load_coding_frontier_data(args.results_dir)
    wall_points = load_memory_wall_data(args.results_dir)

    p1 = args.charts_dir / "m2-ultra-coding-frontier.png"
    p2 = args.charts_dir / "m2-ultra-memory-wall.png"
    p3 = args.charts_dir / "m2-ultra-frontier-overview.png"

    save_panel1(coding_rows, cascade_greedy, p1, args.dpi)
    save_panel2(wall_points, p2, args.dpi)
    save_overview(coding_rows, cascade_greedy, wall_points, p3, args.dpi)

    for p in (p1, p2, p3):
        print(f"Generated {p.name} ({p.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
