"""Stage 7 figures, from `results/analysis/` and the timing records (no labels read).

Colour follows the model, in a fixed order (the reference categorical palette, first
seven slots): B1 and the six FM rows. The other baselines are drawn in gray and labelled
as a group. Every figure has a table with the same numbers in docs/REPORT.md or
docs/REPORT_TABLES.md.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes

DATASETS = ("d1-pancreas", "d2-immune", "d3-ms")
KS = ("5", "10", "25", "50", "100", "full")
COLOURS = {
    "lr": "#257de0",
    "scgpt-ft": "#f47230",
    "scgpt-ft-default": "#00b894",
    "scgpt-probe": "#f2a600",
    "geneformer-probe": "#ee7fac",
    "scgpt-knn": "#008a17",
    "geneformer-knn": "#6a4ce2",
}
OTHER_BASELINES = ("pca-knn", "mlp", "lightgbm", "scvi-lr")
GRAY = "#9c9c9c"
TEXT = "#191919"
TEXT_2 = "#666666"


def _style(ax: Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(TEXT_2)
    ax.tick_params(colors=TEXT_2, labelsize=8)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)


def label_efficiency(rows: pd.DataFrame, path: Path) -> None:
    """OOD macro-F1 (seed mean, 95% two-level interval) against k, one panel per dataset."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    x = np.arange(len(KS))
    ood = rows[rows["split"] == "ood"]
    for ax, dataset in zip(axes, DATASETS, strict=True):
        part = ood[ood["dataset"] == dataset]
        for model in (*OTHER_BASELINES, *COLOURS):
            r = part[part["model"] == model].set_index("k").reindex(list(KS))
            colour = COLOURS.get(model, GRAY)
            width = 2.0 if model in COLOURS else 1.0
            ax.plot(
                x,
                r["macro_f1"],
                color=colour,
                linewidth=width,
                marker="o",
                markersize=4,
                label=model if model in COLOURS else None,
                zorder=3 if model in COLOURS else 2,
            )
            if model in COLOURS:
                ax.fill_between(
                    x, r["macro_f1_low"], r["macro_f1_high"], color=colour, alpha=0.12, linewidth=0
                )
        ax.set_xticks(x, [f"k={k}" if k != "full" else "full" for k in KS])
        ax.set_title(dataset, color=TEXT, fontsize=10)
        ax.set_xlabel("labelled training cells per class (OOD split)", color=TEXT_2, fontsize=8)
        _style(ax)
    axes[0].set_ylabel("OOD macro-F1 (mean over 5 seeds)", color=TEXT_2, fontsize=9)
    axes[0].plot([], [], color=GRAY, linewidth=1, label="other baselines (B2 to B5)")
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="lower center", ncol=8, fontsize=8, frameon=False
    )
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def robustness_gap(gaps: pd.DataFrame, path: Path) -> None:
    """Gap (IID minus OOD macro-F1 over the OOD classes) with 95% intervals."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharex=True)
    order = [*COLOURS, *OTHER_BASELINES][::-1]
    for ax, dataset in zip(axes, DATASETS, strict=True):
        part = gaps[(gaps["dataset"] == dataset)].set_index("model").reindex(order)
        y = np.arange(len(order))
        for i, model in enumerate(order):
            r = part.loc[model]
            colour = COLOURS.get(model, GRAY)
            ax.plot([r["gap_low"], r["gap_high"]], [i, i], color=colour, linewidth=2)
            ax.plot(r["gap"], i, "o", color=colour, markersize=6)
        ax.axvline(0, color=TEXT_2, linewidth=0.8)
        ax.set_yticks(y, order if ax is axes[0] else [""] * len(order))
        ax.set_title(dataset, color=TEXT, fontsize=10)
        ax.set_xlabel("robustness gap: IID minus OOD macro-F1", color=TEXT_2, fontsize=8)
        _style(ax)
        ax.grid(axis="x", color="#e6e6e6", linewidth=0.6)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def per_class(per_cls: pd.DataFrame, path: Path) -> None:
    """Per-class F1 difference (FM minus B1, OOD full data) against training cells."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    models = ("scgpt-ft", "scgpt-ft-default", "scgpt-probe", "geneformer-probe")
    offsets = dict(zip(models, (-0.06, -0.02, 0.02, 0.06), strict=True))
    for ax, dataset in zip(axes, DATASETS, strict=True):
        part = per_cls[per_cls["dataset"] == dataset]
        for model in models:
            r = part[part["model"] == model]
            xs = np.log10(r["train_cells"].to_numpy()) + offsets[model]
            ax.vlines(xs, r["diff_low"], r["diff_high"], color=COLOURS[model], linewidth=1)
            ax.plot(
                xs,
                r["diff"],
                "o",
                color=COLOURS[model],
                markersize=4,
                label=model if ax is axes[0] else None,
            )
        ax.axhline(0, color=TEXT_2, linewidth=0.8)
        median = float(np.median(np.log10(part.drop_duplicates("cell_type")["train_cells"])))
        ax.axvline(median, color=GRAY, linewidth=0.8, linestyle="--")
        ax.set_title(dataset, color=TEXT, fontsize=10)
        ax.set_xlabel(
            "log10 OOD training cells of the class (dashed: median)", color=TEXT_2, fontsize=8
        )
        _style(ax)
    axes[0].set_ylabel("class F1: FM minus B1", color=TEXT_2, fontsize=9)
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=8, frameon=False
    )
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def cost_quality(cost: pd.DataFrame, path: Path) -> None:
    """OOD full-data macro-F1 (seed mean and interval) against measured wall-clock hours."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    for ax, dataset in zip(axes, DATASETS, strict=True):
        part = cost[cost["dataset"] == dataset]
        for _, r in part.iterrows():
            colour = COLOURS.get(r["model"], GRAY)
            ax.vlines(r["hours"], r["macro_f1_low"], r["macro_f1_high"], color=colour, linewidth=1)
            ax.plot(r["hours"], r["macro_f1"], "o", color=colour, markersize=6)
            ax.annotate(
                r["model"],
                (r["hours"], r["macro_f1"]),
                xytext=(4, 2),
                textcoords="offset points",
                fontsize=7,
                color=TEXT_2,
            )
        ax.set_xscale("log")
        ax.set_title(dataset, color=TEXT, fontsize=10)
        ax.set_xlabel(
            "wall-clock hours of one OOD full-data run (log scale)", color=TEXT_2, fontsize=8
        )
        _style(ax)
    axes[0].set_ylabel("OOD macro-F1 at full data", color=TEXT_2, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
