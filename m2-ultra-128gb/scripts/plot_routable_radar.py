#!/usr/bin/env python3
"""Generate SemiAnalysis-style dark small-multiples radar chart for EXP-012.

Reads `m2-ultra-128gb/results/exp012-routable-radar.json` and produces:
  `m2-ultra-128gb/charts/m2-ultra-routable-radar.png`

Each worker panel shows that model's 8-domain capability polygon overlaid inside
the dashed "Best of stack (Oracle)" envelope, with glowing vertex markers and
colored percentage callouts on the domains where that model leads. The final
panel summarizes the Live System-1 Routed Co-Resident Stack (<= 92 GiB RAM).

Usage:
    /path/to/python-with-matplotlib plot_routable_radar.py \\
        --in m2-ultra-128gb/results/exp012-routable-radar.json \\
        --out m2-ultra-128gb/charts/m2-ultra-routable-radar.png
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from matplotlib.lines import Line2D


BG_FIG = "#0B1020"
BG_PANEL = "#101729"
RING_COLOR = "#253454"
SPOKE_COLOR = "#1E2B45"
ENVELOPE_COLOR = "#94A3B8"
TEXT_PRIMARY = "#F8FAFC"
TEXT_SECONDARY = "#94A3B8"
TEXT_MUTED = "#64748B"

MODEL_COLORS = {
    "Qwen4-35B-A3B-oQ8e-mtp": "#FB923C",                     # Warm orange
    "Muse-Glimmer-1.5-30B-oQ6e-MLX-6bit": "#34D399",          # Emerald
    "Inkling-2-Mini-oQ4e-mtp": "#F472B6",                     # Pink
    "NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp": "#A78BFA",     # Violet
    "Qwen3.5-4B-MLX-4bit": "#38BDF8",                         # Sky cyan
}
ROUTED_COLOR = "#2DD4BF"  # Bright teal for Live Routed Stack


def draw_radar_panel(
    ax: Any,
    labels: list[str],
    values: list[float],
    envelope: list[float],
    color: str,
    title: str,
    headline_pct: float,
    ram_badge: str,
    winning_indices: set[int],
    subtitle_note: str | None = None,
    highlight_all: bool = False,
) -> None:
    n = len(labels)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    # Start at top (12 o'clock) and go clockwise like SemiAnalysis
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_facecolor(BG_PANEL)

    # Polygonal grid rings (25%, 50%, 75%, 100%)
    ax.set_ylim(0, 108)
    ax.set_yticks([])
    ax.set_xticks([])
    ax.spines["polar"].set_visible(False)

    ang_closed = np.concatenate([angles, [angles[0]]])
    for r in (25, 50, 75, 100):
        ax.plot(ang_closed, [r] * (n + 1), color=RING_COLOR, lw=0.85, zorder=1)
    for a in angles:
        ax.plot([a, a], [0, 100], color=SPOKE_COLOR, lw=0.8, zorder=1)

    # Subtle ring value labels along bottom spoke (angle pi)
    for r in (50, 100):
        ax.text(
            np.pi,
            r + 4.5,
            f"{r}%",
            color=TEXT_MUTED,
            fontsize=7.5,
            ha="center",
            va="center",
            zorder=2,
        )

    # Dashed outer envelope ("Best of stack")
    env_closed = np.concatenate([envelope, [envelope[0]]])
    ax.plot(ang_closed, env_closed, color=ENVELOPE_COLOR, lw=1.35, ls="--", alpha=0.85, zorder=3)

    # Model filled polygon
    val_closed = np.concatenate([values, [values[0]]])
    ax.fill(ang_closed, val_closed, color=color, alpha=0.26, zorder=4)
    ax.plot(ang_closed, val_closed, color=color, lw=2.2, zorder=5)

    # Glowing dots on winning vertices (or all vertices if highlight_all)
    for i, (a, v) in enumerate(zip(angles, values)):
        if highlight_all or i in winning_indices:
            ax.scatter([a], [v], s=54, color=color, edgecolors="#0B1020", linewidths=1.2, zorder=7)

    # Spoke labels around perimeter
    for i, (a, lbl, v) in enumerate(zip(angles, labels, values)):
        is_win = highlight_all or (i in winning_indices)
        deg = (np.degrees(a)) % 360
        if deg in (0, 180):
            ha = "center"
            rad = 118 if deg == 0 else 120
        elif 0 < deg < 180:
            ha = "left"
            rad = 112
        else:
            ha = "right"
            rad = 112

        if is_win:
            txt = f"{lbl}\n{v:.1f}%"
            ax.text(a, rad, txt, color=color, fontsize=8.5, fontweight="bold", ha=ha, va="center", linespacing=1.15, zorder=8)
        else:
            ax.text(a, rad, lbl, color=TEXT_SECONDARY, fontsize=8.0, ha=ha, va="center", zorder=6)

    # Panel title & RAM badge cleanly above top spoke label
    ax.text(
        0.5,
        1.27,
        f"{title}   {headline_pct:.1f}%",
        transform=ax.transAxes,
        color=color,
        fontsize=12.5,
        fontweight="bold",
        ha="center",
        va="center",
    )
    ax.text(
        0.5,
        1.19,
        ram_badge,
        transform=ax.transAxes,
        color=TEXT_SECONDARY,
        fontsize=8.2,
        ha="center",
        va="center",
    )
    if subtitle_note:
        ax.text(
            0.5,
            -0.23,
            subtitle_note,
            transform=ax.transAxes,
            color=TEXT_SECONDARY,
            fontsize=8.0,
            ha="center",
            va="top",
        )


def render_chart(data: dict[str, Any], out_path: Path) -> None:
    domains = data["domains"]
    d_keys = [d["key"] for d in domains]
    d_labels = [d["short"] for d in domains]
    models = data["models"]
    ra = data["routing_analysis"]
    routers = data.get("routers") or []

    # Oracle envelope across all evaluated models
    oracle_env = [
        max(m["domains"][dk]["accuracy_pct"] for m in models)
        for dk in d_keys
    ]

    # Winning set per model (within 0.05 pp of max)
    model_wins: dict[str, set[int]] = {}
    for m in models:
        wins = set()
        for i, dk in enumerate(d_keys):
            if m["domains"][dk]["accuracy_pct"] >= oracle_env[i] - 0.05:
                wins.add(i)
        model_wins[m["id"]] = wins

    # Decide layout: up to 5 worker models + 1 routed stack summary panel = 2x3 grid
    show_routed_panel = bool(ra.get("top_coresident_le_92gib")) or bool(ra.get("full_pool_primary"))
    total_panels = len(models) + (1 if show_routed_panel else 0)
    ncols = 3 if total_panels > 4 else 2
    nrows = math.ceil(total_panels / ncols)

    fig = plt.figure(figsize=(6.4 * ncols, 6.4 * nrows + 2.0), dpi=220, facecolor=BG_FIG)
    gs = fig.add_gridspec(nrows, ncols, top=0.76, bottom=0.11, left=0.09, right=0.91, wspace=0.52, hspace=0.62)

    # Top title & headline banner
    fp = ra["full_pool_primary"]
    top92 = ra["top_coresident_le_92gib"][0] if ra.get("top_coresident_le_92gib") else None

    fig.text(
        0.04,
        0.955,
        "Local MLX models have complementary shapes",
        color=TEXT_PRIMARY,
        fontsize=22,
        fontweight="bold",
        ha="left",
        va="top",
    )
    sub_parts = [
        "Apple M2 Ultra 128 GiB (oMLX 0.8.9, RAM-only KV)",
        f"{len(d_keys)} deterministic domains",
        f"Best single: {fp['best_single_worker']} ({fp['best_single_macro_pct']:.1f}%)",
        f"Oracle routed: {fp['oracle_macro_pct']:.1f}% (+{fp['oracle_gain_pp']:.1f} pp)",
    ]
    if top92 and top92.get("live_routed_macro_pct") is not None:
        sub_parts.append(
            f"Live <=92 GiB stack: {top92['live_routed_macro_pct']:.1f}% ({top92['total_ram_gib']:.1f} GiB)"
        )
    fig.text(
        0.04,
        0.905,
        "  ·  ".join(sub_parts),
        color=TEXT_SECONDARY,
        fontsize=10.2,
        ha="left",
        va="top",
    )

    # Legend strip
    legend_handles = [
        Line2D([0], [0], color=ENVELOPE_COLOR, lw=1.5, ls="--", label="Best of evaluated models in each domain (Oracle ceiling)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=TEXT_PRIMARY, markersize=6.5, label="Domain leader(s) highlighted with vertex dot & %"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper left",
        bbox_to_anchor=(0.036, 0.875),
        frameon=False,
        ncol=2,
        fontsize=9.2,
        labelcolor=TEXT_SECONDARY,
    )

    # Worker panels (sorted by macro_avg descending)
    models_sorted = sorted(models, key=lambda m: m["macro_avg_pct"], reverse=True)
    for idx, m in enumerate(models_sorted):
        r, c = divmod(idx, ncols)
        ax = fig.add_subplot(gs[r, c], projection="polar")
        vals = [m["domains"][dk]["accuracy_pct"] for dk in d_keys]
        col = MODEL_COLORS.get(m["id"], "#38BDF8")
        wins = model_wins[m["id"]]
        badge = f"{m['ram_gib']:.1f} GiB RAM  ·  {m['sampling']}"
        draw_radar_panel(
            ax=ax,
            labels=d_labels,
            values=vals,
            envelope=oracle_env,
            color=col,
            title=m["short"],
            headline_pct=m["macro_avg_pct"],
            ram_badge=badge,
            winning_indices=wins,
        )

    # Final panel: Live System-1 Routed Co-Resident Stack (<= 92 GiB)
    if show_routed_panel:
        idx = len(models_sorted)
        r, c = divmod(idx, ncols)
        ax = fig.add_subplot(gs[r, c], projection="polar")
        stack = top92 if (top92 and top92.get("live_per_domain_pct")) else fp
        if stack.get("live_per_domain_pct"):
            vals = [stack["live_per_domain_pct"][dk] for dk in d_keys]
            score = stack["live_routed_macro_pct"]
            title = "Live Routed Stack (<=92 GiB)" if stack is top92 else "Live Routed Stack"
        else:
            vals = [stack["oracle_per_domain_pct"][dk] for dk in d_keys]
            score = stack["oracle_macro_pct"]
            title = "Oracle Routed Stack"

        # Find router latency & acc for annotation
        r_note = ""
        if stack.get("router_slug"):
            for rr in routers:
                if rr.get("key") == stack["router_slug"]:
                    r_note = (
                        f"Router: {rr['short']} ({rr['overall_accuracy_pct']:.1f}% acc, "
                        f"p50 {rr['latency_p50_ms']:.0f} ms)"
                    )
                    break
        badge = f"{stack['total_ram_gib']:.1f} GiB total  ·  {' + '.join(stack['workers'])}"
        gain_txt = (
            f"+{stack['live_gain_pp']:.1f} pp vs best single"
            + (f"  |  5-fold CV: {stack['cv5_routed_macro_pct']:.1f}%" if stack.get("cv5_routed_macro_pct") is not None else "")
            if stack.get("live_gain_pp") is not None
            else f"+{stack['oracle_gain_pp']:.1f} pp vs best single"
        )
        note = f"{gain_txt}\n{r_note}" if r_note else gain_txt
        draw_radar_panel(
            ax=ax,
            labels=d_labels,
            values=vals,
            envelope=oracle_env,
            color=ROUTED_COLOR,
            title=title,
            headline_pct=score,
            ram_badge=badge,
            winning_indices=set(),
            subtitle_note=note,
            highlight_all=True,
        )

    fig.text(
        0.04,
        0.018,
        "Source: LexGetDigital/local-llm-bench (EXP-012 · generated directly from m2-ultra-128gb/results/exp012-routable-radar.json · all memory in binary GiB)",
        color=TEXT_MUTED,
        fontsize=8.3,
        ha="left",
        va="bottom",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, facecolor=BG_FIG)
    plt.close(fig)
    print(f"Saved radar chart to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot EXP-012 Routable Multi-Domain Radar")
    parser.add_argument("--in", dest="in_path", required=True, help="Input EXP-012 summary JSON")
    parser.add_argument("--out", dest="out_path", required=True, help="Output PNG path")
    args = parser.parse_args()
    data = json.loads(Path(args.in_path).read_text())
    render_chart(data, Path(args.out_path))


if __name__ == "__main__":
    main()
