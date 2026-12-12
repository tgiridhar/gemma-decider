"""Results charts (SVG) from the H100 sweeps in h100_serving/results and h100_serving/salvage.

Run: python3 docs/diagrams/make_charts.py   (needs matplotlib)
Values are copied from the sweep outputs named in each chart's subtitle.
"""
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = pathlib.Path(__file__).resolve().parent.parent / "img"
INK, INK2, GRID, REF = "#1a1a1a", "#5c5c5c", "#e8e8e8", "#9c9c9c"
S1, S2, S3, S4 = "#257de0", "#f47230", "#00b894", "#6a4ce2"   # validated categorical order (light mode)
plt.rcParams.update({
    "svg.fonttype": "none",            # keep text as text: crisp and searchable
    "font.family": ["Helvetica Neue", "Helvetica", "Arial", "sans-serif"], "font.size": 11,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "xtick.major.size": 0, "ytick.major.size": 0,
})


def frame(title, subtitle, xlabel, ylabel, size=(9.6, 5.2)):
    fig, ax = plt.subplots(figsize=size, dpi=100)
    fig.subplots_adjust(left=0.075, right=0.80, top=0.83, bottom=0.12)
    fig.text(0.075, 0.95, title, fontsize=14.5, fontweight="bold", color=INK)
    fig.text(0.075, 0.9, subtitle, fontsize=10, color=INK2)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    return fig, ax


def limits(ax, x, ha="left"):
    for y, lab in [(100, "p95 target 100 ms"), (125, "acceptable 125 ms")]:
        ax.axhline(y, color=REF, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
        ax.text(x, y + 2, lab, fontsize=9.5, color=INK2, ha=ha, va="bottom")


def line(ax, xs, ys, color, label, dy=0, dx=8):
    ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=5, markeredgecolor="white", markeredgewidth=1.1, zorder=3)
    ax.annotate(label, (xs[-1], ys[-1]), xytext=(dx, dy), textcoords="offset points", fontsize=10, color=INK, va="center",
                fontweight="bold", annotation_clip=False,
                arrowprops=dict(arrowstyle="-", color=REF, lw=1, shrinkA=2, shrinkB=4) if dx < 0 else None)


def save(fig, name):
    fig.savefig(OUT / f"{name}.svg", facecolor="white", metadata={"Date": None})
    plt.close(fig)
    print("wrote", OUT / f"{name}.svg")


def ladder():
    """What each change bought: max customer req/s at p95 <= 125 ms, 20 questions per request."""
    steps = [
        ("vLLM defaults\n(CUDA graphs ≤ 512 tokens)", 10, "p95 117 ms at 10 req/s"),
        ("CUDA graphs ≤ 4,096", 40, "p95 116 ms"),
        ("graphs + steps ≤ 8,192", 45, "p95 119 ms"),
        ("plain prompt, no chat template*", 90, "p95 109 ms"),
        ("question wording\nmoved into the cache*", 105, "100 req/s at p95 98 ms; 120 misses"),
    ]
    fig, ax = plt.subplots(figsize=(9.6, 4.3), dpi=100)
    fig.subplots_adjust(left=0.27, right=0.96, top=0.8, bottom=0.15)
    fig.text(0.02, 0.93, "What each change bought", fontsize=14.5, fontweight="bold", color=INK)
    fig.text(0.02, 0.87, "Max customer requests/s at p95 ≤ 125 ms · 20 questions per request · 1 H100 · prefix caching, merged LoRA and FP8 on in every row",
             fontsize=10, color=INK2)
    labels = [s[0] for s in steps][::-1]
    vals = [s[1] for s in steps][::-1]
    notes = [s[2] for s in steps][::-1]
    bars = ax.barh(labels, vals, height=0.62, color=S1, zorder=3)
    for b, v, n in zip(bars, vals, notes):
        ax.text(v + 1.5, b.get_y() + b.get_height() / 2, f"{v}  ", fontsize=11, fontweight="bold", color=INK, va="center")
        ax.text(v + 1.5 + 9, b.get_y() + b.get_height() / 2, n, fontsize=9.5, color=INK2, va="center")
    ax.set_xlim(0, 160)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="y", labelsize=10.5, labelcolor=INK)
    ax.set_xlabel("customer requests/s (20 questions each)")
    fig.text(0.02, 0.025, "* Plain-format rows also switch queries from banking messages (~19 tokens) to grocery search terms (~3) and are speed only until the adapter is retrained.",
             fontsize=9, color=INK2)
    save(fig, "chart_ladder")


def tuning():
    fig, ax = frame("Engine settings, chat-template prompt, 20 questions per request",
                    "p95 latency vs offered load · 1 H100 · sweep_*.txt", "offered load (customer requests/s)", "p95 latency (ms)")
    data = [
        ("CUDA graphs ≤ 512 (default)", S2, [10, 20, 30, 40, 50, 60], [117, 136, 145, 161, 173, 258], -10),
        ("graphs ≤ 4,096", S1, [10, 20, 30, 40, 50, 60, 70], [59, 69.1, 89.3, 116.4, 151.3, 260, 332], 0),
        ("2 engines on 1 GPU (MPS)", S4, [10, 20, 30, 40, 50, 60, 70], [55.5, 77.5, 92.8, 123.4, 150.6, 299.8, 395.6], 0),
        ("graphs + steps ≤ 8,192", S3, [20, 25, 30, 35, 40, 45, 50, 55, 60], [75.2, 80.2, 84.5, 101.3, 112.2, 118.8, 163.3, 152.2, 198.5], 0),
    ]
    for lab, c, xs, ys, dy in data:
        line(ax, xs, ys, c, lab, dy)
    ax.set_xlim(0, 75); ax.set_ylim(0, 420)
    limits(ax, 74.5, "right")
    save(fig, "chart_tuning_20q")


def formats():
    fig, ax = frame("Fewer computed tokens per request, more requests/s",
                    "p95 latency vs offered load · 20 questions per request · 1 H100, final engine settings · plain_results.txt",
                    "offered load (customer requests/s)", "p95 latency (ms)")
    data = [
        ("chat template\n~740 tok/req", S2, [20, 25, 30, 35, 40, 45, 50, 55, 60], [75.2, 80.2, 84.5, 101.3, 112.2, 118.8, 163.3, 152.2, 198.5], 0, 8),
        ("A20: wording sent\n~430 tok/req", S1, [30, 40, 50, 60, 70, 80, 90], [56.9, 62.9, 78.8, 79.5, 81.0, 89.0, 108.6], 38, -95),
        ("B20: wording cached\n~205 tok/req", S3, [40, 60, 80, 100, 120, 140], [59.0, 82.5, 81.0, 98.3, 146.2, 244.6], 0, 8),
    ]
    for lab, c, xs, ys, dy, dx in data:
        line(ax, xs, ys, c, lab, dy, dx)
    ax.set_xlim(0, 150); ax.set_ylim(0, 260)
    limits(ax, 2)
    save(fig, "chart_formats_20q")


def router():
    fig, ax = frame("Search router (1 question per request) on 1 H100",
                    "latency vs offered load · ~10 computed tokens per request · capacity ≈ 2,800–2,950 req/s · plain_results.txt",
                    "offered load (requests/s)", "latency (ms)")
    xs = [200, 400, 600, 800, 1000, 1200, 1500, 2000, 2500, 2800]
    p50 = [24.8, 28.8, 31.4, 32.8, 35.5, 38.8, 44.9, 60.7, 87.9, 122.5]
    p95 = [31.2, 35.2, 39.1, 39.8, 45.2, 52.3, 60.3, 83.9, 122.8, 178.9]
    line(ax, xs, p95, S1, "p95")
    line(ax, xs, p50, S3, "p50")
    ax.annotate("2,000 req/s\np50 61 ms · p95 84 ms", (2000, 83.9), xytext=(-190, 100), textcoords="offset points", fontsize=10,
                color=INK, arrowprops=dict(arrowstyle="-", color=REF, lw=1))
    ax.set_xlim(0, 3000); ax.set_ylim(0, 200)
    limits(ax, 40)
    save(fig, "chart_router_b1")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    ladder()
    tuning()
    formats()
    router()
