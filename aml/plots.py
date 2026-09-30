"""Static figures for the reports, in one light style.

Colours are the first two categorical slots and the chart ink of the reference data-viz
palette (validated for colour-vision deficiency as an adjacent pair).
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SERIES = ["#2a78d6", "#eb6834"]  # blue, orange


def _style(fig, ax, title: str, xlabel: str, ylabel: str) -> None:
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=AXIS, labelcolor=INK_2, labelsize=9)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", color=INK, fontsize=12, pad=12)
    ax.set_xlabel(xlabel, color=INK_2, fontsize=10)
    ax.set_ylabel(ylabel, color=INK_2, fontsize=10)


def pr_curves(curves: list[dict], path, title: str) -> None:
    """curves: [{label, recall, precision, point: (recall, precision), point_label}] - at most two series."""
    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=150)
    for curve, color in zip(curves, SERIES):
        ax.plot(curve["recall"], curve["precision"], color=color, linewidth=2, label=curve["label"])
        r, p = curve["point"]
        ax.plot(r, p, marker="o", markersize=8, color=color, markeredgecolor=SURFACE, markeredgewidth=2, zorder=3)
        ax.annotate(curve["point_label"], (r, p), xytext=(8, 8), textcoords="offset points", color=INK_2, fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    _style(fig, ax, title, "Recall", "Precision")
    ax.legend(frameon=False, labelcolor=INK_2, fontsize=9, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def bar_chart(labels: list[str], values: list[float], path, title: str, xlabel: str) -> None:
    """Single-series horizontal bars, largest at the top."""
    fig, ax = plt.subplots(figsize=(7.5, 0.28 * len(labels) + 1.2), dpi=150)
    ax.barh(labels[::-1], values[::-1], height=0.6, color=SERIES[0])
    _style(fig, ax, title, xlabel, "")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
