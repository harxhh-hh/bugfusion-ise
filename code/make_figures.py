# BUGFusion - figure generation for the report
# Harshdev Singh (3069793) - ISE coursework, April 2026
#
# Reads results/raw_results.csv and results/aggregate.csv and writes:
#   figures/fig_boxplot_f1.{pdf,png}
#   figures/fig_bar_deltas.{pdf,png}
#   figures/fig_precision_recall.{pdf,png}
#   figures/fig_runtime.{pdf,png}

from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.normpath(os.path.join(HERE, "..", "results"))
FIG = os.path.normpath(os.path.join(HERE, "..", "figures"))
os.makedirs(FIG, exist_ok=True)

sns.set_theme(style="whitegrid", context="paper", font="serif")
PALETTE = {"baseline": "#4e79a7", "proposed": "#e15759"}


def _save(fig: plt.Figure, name: str) -> None:
    fig.savefig(os.path.join(FIG, f"{name}.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG, f"{name}.png"), bbox_inches="tight", dpi=200)
    plt.close(fig)


def boxplot_f1(raw: pd.DataFrame) -> None:
    g = sns.catplot(
        data=raw, x="project", y="f1", hue="method", col="view",
        kind="box", palette=PALETTE, height=3.2, aspect=1.15,
        legend_out=False, showfliers=False,
    )
    g.set_axis_labels("Project", "F1 (bug class)")
    for ax in g.axes.flatten():
        ax.tick_params(axis="x", rotation=15)
    g.set_titles("View: {col_name}")
    g.fig.suptitle("F1 distribution per project and view (30 stratified repeats)", y=1.03)
    _save(g.fig, "fig_boxplot_f1")


def bar_deltas(agg: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    order = ["accuracy", "precision", "recall", "f1", "mcc", "auc"]
    agg = agg.set_index("metric").loc[order].reset_index()
    colors = ["#59a14f" if d >= 0 else "#e15759" for d in agg["delta"]]
    ax.bar(agg["metric"], agg["delta"] * 100, color=colors,
           edgecolor="black", linewidth=0.5)
    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_ylabel(r"Mean $\Delta$ (proposed $-$ baseline), pp")
    ax.set_xlabel("Metric")
    top    = max(agg["delta"]) * 100
    bottom = min(agg["delta"]) * 100
    ax.set_ylim(bottom - 3.5, top + 4.5)
    for i, (_, row) in enumerate(agg.set_index("metric").iterrows()):
        sig = "*" if row["wilcoxon_p"] < 0.05 else "ns"
        y = row["delta"] * 100
        offset = 0.8 if y >= 0 else -0.8
        va = "bottom" if y >= 0 else "top"
        ax.text(i, y + offset, f"$A_{{12}}$={row['A12']:.2f}  {sig}",
                ha="center", va=va, fontsize=8)
    ax.set_title("Aggregate improvement per metric (pooled over 240 runs)", pad=10)
    _save(fig, "fig_bar_deltas")


def pr_scatter(raw: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    for method, color in PALETTE.items():
        sub = raw[raw["method"] == method]
        ax.scatter(sub["recall"], sub["precision"], label=method, alpha=0.6,
                   s=22, color=color, edgecolor="white", linewidth=0.4)
    ax.set_xlabel("Recall (bug class)")
    ax.set_ylabel("Precision (bug class)")
    ax.set_xlim(0.3, 1.02)
    ax.set_ylim(0.3, 1.02)
    ax.legend(loc="lower left", frameon=True)
    ax.set_title("Precision vs. recall over all 240 runs")
    _save(fig, "fig_precision_recall")


def runtime_fig(raw: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(4.0, 2.8))
    order = ["baseline", "proposed"]
    sns.boxplot(data=raw, x="method", y="train_time_s", order=order,
                palette=[PALETTE[m] for m in order], ax=ax, showfliers=False)
    ax.set_xlabel("")
    ax.set_ylabel("Train + predict time (s)")
    ax.set_title("Wall-clock cost per run")
    _save(fig, "fig_runtime")


def main() -> None:
    raw = pd.read_csv(os.path.join(RES, "raw_results.csv"))
    agg = pd.read_csv(os.path.join(RES, "aggregate.csv"))
    boxplot_f1(raw)
    bar_deltas(agg)
    pr_scatter(raw)
    runtime_fig(raw)
    print("Figures written to", FIG)


if __name__ == "__main__":
    main()
