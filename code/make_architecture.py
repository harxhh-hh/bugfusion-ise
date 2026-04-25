# BUGFusion - architecture diagram for the report
# Harshdev Singh (3069793) - ISE coursework, April 2026

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "figures", "architecture.pdf"))
OUT_PNG = OUT.replace(".pdf", ".png")


def box(ax, x, y, w, h, text, color="#cfe2f3", fontsize=9, bold=False):
    p = FancyBboxPatch((x, y), w, h,
                       boxstyle="round,pad=0.02,rounding_size=0.08",
                       facecolor=color, edgecolor="black", linewidth=1.0)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text,
            ha="center", va="center", fontsize=fontsize,
            fontweight="bold" if bold else "normal")


def arrow(ax, p1, p2, rad=0.0, lw=1.0):
    ax.add_patch(FancyArrowPatch(p1, p2,
                                 arrowstyle="-|>", mutation_scale=12,
                                 linewidth=lw, color="black",
                                 connectionstyle=f"arc3,rad={rad}"))


def main():
    fig, ax = plt.subplots(figsize=(8.5, 3.3))
    ax.set_xlim(0, 12.4)
    ax.set_ylim(0, 4)
    ax.axis("off")

    box(ax, 0.2, 1.6, 1.5, 0.8, "Raw issue\n(title + body)", color="#ead1dc", bold=True)

    box(ax, 2.3, 2.6, 2.1, 0.8, "Word TF-IDF\n(1-2 grams)",  color="#cfe2f3")
    box(ax, 2.3, 0.6, 2.1, 0.8, "Char-wb TF-IDF\n(3-5 grams)", color="#cfe2f3")

    box(ax, 5.0, 1.6, 1.8, 0.8, "FeatureUnion\n+ L2 normalise", color="#fff2cc")
    box(ax, 7.1, 1.6, 1.2, 0.8, "SMOTE\n(in-fold)",            color="#d9ead3")

    box(ax, 8.6, 2.6, 2.1, 0.8, "Logistic Regression\n(L2, balanced)", color="#f4cccc")
    box(ax, 8.6, 0.6, 2.1, 0.8, "Complement NB\n($\\alpha=0.3$)",       color="#f4cccc")

    box(ax, 10.8, 1.6, 1.4, 0.8, "Soft\nvoting", color="#d9d2e9", bold=True)

    arrow(ax, (1.7, 2.0), (2.3, 2.95))
    arrow(ax, (1.7, 2.0), (2.3, 1.05))
    arrow(ax, (4.4, 2.95), (5.0, 2.1))
    arrow(ax, (4.4, 1.05), (5.0, 1.9))
    arrow(ax, (6.8, 2.0), (7.1, 2.0))
    arrow(ax, (8.3, 2.2), (8.6, 2.95))
    arrow(ax, (8.3, 1.8), (8.6, 1.05))
    arrow(ax, (10.7, 2.95), (10.95, 2.25))
    arrow(ax, (10.7, 1.05), (10.95, 1.8))

    ax.text(5.9, 3.7, "BUGFusion pipeline", ha="center", fontsize=11, fontweight="bold")

    fig.savefig(OUT, bbox_inches="tight")
    fig.savefig(OUT_PNG, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("Wrote", OUT)


if __name__ == "__main__":
    main()
