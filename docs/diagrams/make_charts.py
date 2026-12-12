"""Results charts (PNG) from the H100 sweeps in h100_serving/results and h100_serving/salvage.

Run: python3 docs/diagrams/make_charts.py   (needs matplotlib)
Values are copied from the sweep outputs; each series names its source file.
"""
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = pathlib.Path(__file__).resolve().parent.parent / "img"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
S1, S2, S3, S4 = "#257de0", "#f47230", "#00b894", "#6a4ce2"   # validated categorical order (light mode)
plt.rcParams.update({"font.family": ["Helvetica Neue", "Helvetica", "Arial", "sans-serif"], "font.size": 12,
                     "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})


def frame(title, subtitle, xlabel, ylabel):
    fig, ax = plt.subplots(figsize=(11, 6.2), dpi=200)
    fig.subplots_adjust(left=0.08, right=0.78, top=0.84, bottom=0.11)
    fig.text(0.08, 0.95, title, fontsize=17, fontweight="bold", color=INK)
    fig.text(0.08, 0.905, subtitle, fontsize=11.5, color=INK2)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    return fig, ax


def limits(ax, x, ha="right"):
    for y, lab in [(100, "p95 limit 100 ms"), (125, "acceptable 125 ms")]:
        ax.axhline(y, color="#9c9c9c", linewidth=1, linestyle=(0, (4, 3)), zorder=1)
        ax.text(x, y + 2, lab, fontsize=10, color=INK2, ha=ha, va="bottom")


def line(ax, xs, ys, color, label, label_dy=0, label_dx=10):
    ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=5.5, markeredgecolor="white", markeredgewidth=1.2, zorder=3)
    ax.annotate(label, (xs[-1], ys[-1]), xytext=(label_dx, label_dy), textcoords="offset points", fontsize=11, color=INK, va="center",
                fontweight="bold", annotation_clip=False,
                arrowprops=dict(arrowstyle="-", color="#9c9c9c", lw=1, shrinkA=2, shrinkB=4) if label_dx < 0 else None)


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


def tuning():
    """Chat-template format, 20 questions/request: p95 vs load for each engine setting."""
    fig, ax = frame("Chat-template format, 20 questions per request: p95 latency vs load",
                    "1 H100 · banking messages with a random reference · each step is one engine setting (sweep_*.txt)",
                    "offered load (customer requests/s, 20 questions each)", "p95 latency (ms)")
    data = [
        ("CUDA graphs ≤ 512 (default)", S2, [10, 20, 30, 40, 50, 60], [117, 136, 145, 161, 173, 258], -14),
        ("graphs ≤ 4,096", S1, [10, 20, 30, 40, 50, 60, 70], [59, 69.1, 89.3, 116.4, 151.3, 260, 332], 4),
        ("2 engines, MPS", S4, [10, 20, 30, 40, 50, 60, 70], [55.5, 77.5, 92.8, 123.4, 150.6, 299.8, 395.6], 0),
        ("graphs + steps ≤ 8,192 (final)", S3, [20, 25, 30, 35, 40, 45, 50, 55, 60], [75.2, 80.2, 84.5, 101.3, 112.2, 118.8, 163.3, 152.2, 198.5], 0),
    ]
    for lab, c, xs, ys, dy in data:
        line(ax, xs, ys, c, lab, dy)
    ax.set_xlim(0, 75); ax.set_ylim(0, 420)
    limits(ax, 75)
    save(fig, "chart_tuning_20q")


def formats():
    """p95 vs load: chat-template baseline vs plain format A20 and B20."""
    fig, ax = frame("Fewer computed tokens per question → more requests/s (20 questions per request)",
                    "1 H100, final engine settings · A20/B20 use the plain format and grocery queries (speed only) · plain_results.txt",
                    "offered load (customer requests/s, 20 questions each)", "p95 latency (ms)")
    data = [
        ("baseline: chat template\n~740 tokens/request", S2, [20, 25, 30, 35, 40, 45, 50, 55, 60], [75.2, 80.2, 84.5, 101.3, 112.2, 118.8, 163.3, 152.2, 198.5], 0, 10),
        ("A20: question sent\n~430 tokens/request", S1, [30, 40, 50, 60, 70, 80, 90], [56.9, 62.9, 78.8, 79.5, 81.0, 89.0, 108.6], 38, -95),
        ("B20: question cached\n~205 tokens/request", S3, [40, 60, 80, 100, 120, 140], [59.0, 82.5, 81.0, 98.3, 146.2, 244.6], 0, 10),
    ]
    for lab, c, xs, ys, dy, dx in data:
        line(ax, xs, ys, c, lab, dy, dx)
    ax.set_xlim(0, 150); ax.set_ylim(0, 260)
    limits(ax, 2, "left")
    save(fig, "chart_formats_20q")


def router():
    """B1: single-question search router, p50 and p95 vs load."""
    fig, ax = frame("Single-question search router (B1): latency vs load on 1 H100",
                    "~10 computed tokens per request · grocery queries · plain format (speed only) · capacity ≈ 2,800–2,950 req/s",
                    "offered load (requests/s)", "latency (ms)")
    xs = [200, 400, 600, 800, 1000, 1200, 1500, 2000, 2500, 2800]
    p50 = [24.8, 28.8, 31.4, 32.8, 35.5, 38.8, 44.9, 60.7, 87.9, 122.5]
    p95 = [31.2, 35.2, 39.1, 39.8, 45.2, 52.3, 60.3, 83.9, 122.8, 178.9]
    line(ax, xs, p95, S1, "p95")
    line(ax, xs, p50, S3, "p50")
    ax.annotate("2,000 req/s\np50 61 ms · p95 84 ms", (2000, 83.9), xytext=(-150, 45), textcoords="offset points", fontsize=10.5,
                color=INK, arrowprops=dict(arrowstyle="-", color="#9c9c9c", lw=1))
    ax.set_xlim(0, 3000); ax.set_ylim(0, 200)
    limits(ax, 40, "left")
    save(fig, "chart_router_b1")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    tuning()
    formats()
    router()
