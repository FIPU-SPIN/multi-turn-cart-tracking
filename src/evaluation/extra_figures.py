"""Draws two figures that are not in the paper: python3 -m evaluation.extra_figures results/analysis

Needs matplotlib and the file numbers.json of that folder.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

NAMES = {
    "qwen3.5-0.8b": "Qwen 0.8B", "qwen3.5-2b": "Qwen 2B", "llama3.2-3b": "Llama 3B", "qwen3.5-4b": "Qwen 4B",
    "llama3.1-8b": "Llama 8B", "qwen3.5-9b": "Qwen 9B", "gemma4-12b": "Gemma 12B",
}
KINDS = {"few-shot": "Few-shot", "lora": "LoRA"}
SETUPS = {"A": "A: whole cart", "B": "B: operations from history", "C": "C: operations from own cart"}
COLORS = {"A": "#257de0", "B": "#f47230", "C": "#00b894"}
INK, SOFT, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
# From, colour, colour of the number, name. The lines are 90, 95 and 99%.
BINS = [
    (0.99, "#0e3d7e", "white", "99% or more"), (0.95, "#1b64be", "white", "95 to 99%"), (0.90, "#519ced", INK, "90 to 95%"),
    (0.80, "#b6d5f8", INK, "80 to 90%"), (0.0, "#f3f3f3", SOFT, "under 80%"),
]

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 8, "text.color": INK, "axes.labelcolor": SOFT, "axes.edgecolor": AXIS,
    "xtick.color": SOFT, "ytick.color": SOFT, "axes.titlesize": 9, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False,
    "pdf.fonttype": 42, "savefig.dpi": 200,
})


def heat(ax, values: list[list[float | None]], rows: list[str] | None, columns: list[str], gaps: tuple = (), breaks: tuple = ()) -> None:
    """Cells coloured by the lines 90, 95 and 99%, with their numbers, rounded down so that they fit the colour. gaps, breaks: extra room before these rows, columns."""
    ys = [r + 0.35 * sum(r >= g for g in gaps) for r in range(len(values))]
    xs = [c + 0.35 * sum(c >= b for b in breaks) for c in range(len(columns))]
    for y, row in zip(ys, values):
        for x, v in zip(xs, row):
            if v is None:
                continue
            _, fill, ink, _ = next(b for b in BINS if v >= b[0])
            ax.add_patch(plt.Rectangle((x - 0.47, y - 0.46), 0.94, 0.92, color=fill, lw=0))
            ax.text(x, y, str(int(100 * v + 1e-9)), ha="center", va="center", color=ink, fontsize=6.5)
    ax.set(xlim=(-0.6, xs[-1] + 0.6), ylim=(ys[-1] + 0.6, -0.6))
    ax.set_xticks(xs, columns, rotation=40, ha="right", rotation_mode="anchor")
    ax.set_yticks(ys if rows else [], rows or [])
    ax.spines[:].set_visible(False)


def bins_legend(fig, y: float) -> None:
    fig.legend(handles=[Patch(color=b[1], label=b[3]) for b in reversed(BINS)], loc="lower center", ncol=5, bbox_to_anchor=(0.5, y))


def band(numbers: dict, kind: str, m: str, s: str, mode: str) -> tuple[list[float], list[float]] | None:
    """The lowest and highest seed at every message, in percent. None without several seeds."""
    seeds = [models[m][s][mode]["by message"] for models in numbers.get("by seed", {}).get(kind, {}).values()]
    return tuple([100 * f(v) for v in zip(*seeds)] for f in (min, max)) if len(seeds) > 1 else None


def references(numbers: dict):
    kinds = {"explicit": "named product", "same_but": "\u201csame, but \u2026\u201d", "pronoun": "\u201cit\u201d", "ordinal": "\u201cthe second one\u201d", "undo": "undo"}
    cells = {
        "core-t5-L2-mixed": "no correction", "corr-quantity-same": "quantity, same message", "corr-product-same": "product, same message",
        "corr-action-same": "action, same message", "corr-quantity-across": "quantity, next message", "corr-product-across": "product, next message",
        "corr-action-across": "action, next message", "ops-2-3": "2 to 3 requests", "ops-4-5": "4 to 5 requests",
    }
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.6))
    for ax, kind in zip(axes, KINDS):
        runs = [(m, s) for m in NAMES if m in numbers[kind] for s in SETUPS]
        values = [
            [numbers[kind][m][s]["gold"]["kinds"][k] for k in kinds] + [numbers[kind][m][s]["free"]["cells"][c] for c in cells] for m, s in runs
        ]
        heat(ax, values, [f"{NAMES[m]}  {s}" for m, s in runs], [*kinds.values(), *cells.values()], gaps=tuple(range(3, len(runs), 3)), breaks=(5,))
        ax.set_ylim(22.8, -0.6)
        ax.set_title(KINDS[kind], pad=16)
        ax.text(-0.5, -0.85, "references, correct history", color=SOFT, fontsize=7)
        ax.text(4.9, -0.85, "corrections and several requests, own answers", color=SOFT, fontsize=7)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    bins_legend(fig, 0.0)
    return fig


def made_up(numbers: dict):
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), sharey=True)
    few = numbers["few-shot"]
    for ax, level, title in zip(axes, ("L2", "L3"), ("L2: with units", "L3: with units, brand, size, variant")):
        for i, m in enumerate(NAMES):
            for j, s in enumerate(SETUPS):
                v = 100 * few[m][s]["gold"]["made up"][level]
                ax.barh(i + 0.27 * (j - 1), v, height=0.23, color=COLORS[s])
            top = max(SETUPS, key=lambda s: few[m][s]["gold"]["made up"][level])
            v = 100 * few[m][top]["gold"]["made up"][level]
            ax.text(v + 0.25, i + 0.27 * (list(SETUPS).index(top) - 1), f"{v:.1f}", va="center", fontsize=7, color=INK)
        ax.set_title(title)
        ax.set(xlim=(0, 20), xlabel="fields with a value that the user never said (%)")
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_yticks(range(len(NAMES)), NAMES.values())
    axes[0].invert_yaxis()
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.legend(handles=[Patch(color=COLORS[s], label=SETUPS[s]) for s in SETUPS], loc="lower center", ncol=3)
    return fig


def main() -> None:
    folder = Path(sys.argv[1])
    numbers = json.loads((folder / "numbers.json").read_text(encoding="utf-8"))
    figures = {"extra_references_and_corrections": references(numbers), "extra_made_up_values": made_up(numbers)}
    for name, fig in figures.items():
        for ending in ("pdf", "png"):
            fig.savefig(folder / f"{name}.{ending}", metadata={"CreationDate": None} if ending == "pdf" else None)
    print(f"{len(figures)} figures in {folder}")


if __name__ == "__main__":
    main()
