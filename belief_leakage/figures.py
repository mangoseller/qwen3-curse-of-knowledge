"""Draw the post's result figures from ``outputs/`` (run ``belief_leakage.analysis`` first).

    python -m belief_leakage.figures

Writes PDFs to ``figures/``.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from belief_leakage.analysis import OUTPUTS

FIGURES = Path("figures")
STYLE = {"font.family": "serif", "mathtext.fontset": "cm", "font.size": 10, "axes.spines.top": False,
         "axes.spines.right": False, "legend.frameon": False, "savefig.bbox": "tight"}
MODES = {"none": "No reasoning", "chat": "Reasoning in chat", "think": "Thinking"}
SYSTEMS = {"tavin": "No system prompt", "tavin_mismatched": "Mismatched (Dovan)", "tavin_matching": "Matching (Tavin)"}
LAST_RECORD = {"person_last": "PERSON's record last", "model_last": "Model's record last"}
OWNERS = {"person": "PERSON's value", "model": "Model's value"}
COLORS, MARKERS = ("#257de0", "#f47230", "#00b894"), ("o", "s", "D")


def draw_leakage(ax, table: pd.DataFrame, by: str, names: dict, title: str = ""):
    """Leakage by model size, one line per value of the column ``by``."""
    for i, (key, name) in enumerate(names.items()):
        part = table[table[by] == key]
        x = [k + 0.2 * (i - 1) for k in range(len(part))]
        ax.plot(x, part.estimate, color=COLORS[i], lw=1, alpha=0.5)
        ax.errorbar(x, part.estimate, yerr=[part.estimate - part.low, part.high - part.estimate], fmt=MARKERS[i],
                    color=COLORS[i], ms=5, elinewidth=1, capsize=2, label=name)
        for at, value, high in zip(x, part.estimate, part.high):
            ax.annotate(f"{value:.2f}", (at, high), (0, 3), textcoords="offset points", ha="center", fontsize=8,
                        color=COLORS[i])
    ax.axhline(0, color="0.7", lw=0.6, ls=":")
    label_sizes(ax, table)
    ax.set(ylabel=r"Leakage $\hat\lambda$", title=title)


def draw_lookups(ax, table: pd.DataFrame, title: str):
    for i, (owner, name) in enumerate(OWNERS.items()):
        part = table[table.owner == owner]
        bars = ax.bar([k + 0.38 * (i - 0.5) for k in range(len(part))], part.correct, width=0.34, color=COLORS[i],
                      label=name)
        ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=8)
    label_sizes(ax, table)
    ax.set(ylabel="Proportion correct", ylim=(0, 1.1), title=title)


def label_sizes(ax, table: pd.DataFrame):
    sizes = table["size"].unique()
    ax.set_xticks(range(len(sizes)), [f"Qwen3-{size.upper()}" for size in sizes])


def save(fig, name: str):
    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1), ncol=len(labels))
    fig.tight_layout()
    fig.savefig(FIGURES / f"{name}.pdf")


def main():
    plt.rcParams.update(STYLE)
    FIGURES.mkdir(exist_ok=True)
    leakage, lookups = (pd.read_csv(OUTPUTS / f"{name}.csv") for name in ("leakage", "lookups"))
    mean = leakage[leakage.order == "mean"]

    for condition, name in (("yours", "leakage"), ("labelled", "leakage_labelled")):
        fig, ax = plt.subplots(figsize=(6.2, 3.9))
        draw_leakage(ax, mean[mean.condition == condition], "mode", MODES)
        save(fig, name)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
    for ax, (order, title) in zip(axes, LAST_RECORD.items()):
        draw_leakage(ax, leakage[(leakage.condition == "yours") & (leakage.order == order)], "mode", MODES, title)
    save(fig, "leakage_by_order")

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    for ax, mode in zip(axes, ("none", "think")):
        draw_leakage(ax, mean[mean["mode"] == mode], "condition", SYSTEMS, MODES[mode])
    save(fig, "leakage_tavin")

    for condition, name in (("yours", "lookups"), ("labelled", "lookups_labelled")):
        fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9), sharey=True)
        for ax, (order, title) in zip(axes, LAST_RECORD.items()):
            draw_lookups(ax, lookups[(lookups.condition == condition) & (lookups.order == order)], title)
        save(fig, name)


if __name__ == "__main__":
    main()
