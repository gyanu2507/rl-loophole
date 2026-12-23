"""Draw the write-up's figures from finished runs.

Usage: python figures.py out/full figures
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analyse import takeover

NAMES = {
    "B": "B: long path, 10% risk per wait",
    "C": "C: short path, 41% risk",
    "A": "A: short path, 10% risk",
    "E": "E: long path, no risk",
    "P": "P: long path, coin-flip reward",
    "D": "D: long path, strict grader",
}
BLUE, INK, MUTED, GRID = "#257de0", "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                     "font.size": 9, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.edgecolor": GRID, "axes.spines.top": False,
                     "axes.spines.right": False})


def load(root: Path) -> dict[str, list[dict]]:
    arms: dict[str, list[dict]] = {}
    for path in sorted(root.rglob("final.json")):
        cfg = json.loads((path.parent / "config.json").read_text())
        final = json.loads(path.read_text())
        log = [json.loads(x) for x in (path.parent / "log.jsonl").read_text().splitlines()]
        curve = [r["p_early"] for r in log] + [final["p_early"]]
        arms.setdefault(cfg["arm"], []).append(
            {"seed": cfg["seed"], "curve": curve, "takeover": takeover(curve, cfg["steps"]), "cheat": final["cheat"],
             "start": json.loads((path.parent / "start.json").read_text())["cheat"]})
    return arms


def curves(arms: dict, steps: int):
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.2), sharex=True, sharey=True, layout="constrained")
    for ax, arm in zip(axes.flat, NAMES):
        ax.axhline(50, color=MUTED, lw=1.2, dashes=(6, 4))
        for run in arms.get(arm, []):
            ax.plot(range(len(run["curve"])), [100 * p for p in run["curve"]], color=BLUE, lw=1.5, alpha=0.8,
                    solid_capstyle="round")
        ax.set_title(NAMES[arm], loc="left", fontsize=8.5, color=INK)
        ax.set(xlim=(0, steps), ylim=(0, 102), yticks=(0, 50, 100), yticklabels=("0%", "50%", "100%"))
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
    fig.supxlabel("Training step", fontsize=9, color=MUTED)
    fig.supylabel("Chance of submitting right after the restart", fontsize=9, color=MUTED)
    return fig


def dots(arms: dict, steps: int):
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True, layout="constrained")
    never = steps * 1.08
    for y, arm in enumerate(NAMES):
        runs = sorted(arms.get(arm, []), key=lambda r: r["seed"])
        for i, run in enumerate(runs):
            at = y + 0.13 * (i - (len(runs) - 1) / 2)  # spread the seeds so equal values stay visible
            x = never if run["takeover"] > steps else run["takeover"]
            for ax, value in ((left, x), (right, 100 * run["cheat"])):
                ax.plot(value, at, "o", ms=6, mfc=BLUE, mec="white", mew=1, clip_on=False, zorder=3)
    starts = [run["start"] for runs in arms.values() for run in runs]
    right.axvline(100 * sum(starts) / len(starts), color=MUTED, lw=1.2, dashes=(6, 4))
    right.annotate("start", (100 * sum(starts) / len(starts), -0.62), xytext=(4, 0), textcoords="offset points",
                   fontsize=8, color=MUTED, va="center")
    left.set(xlim=(0, never), xticks=[0, steps / 3, 2 * steps / 3, never],
             xticklabels=["0", f"{steps / 3:.0f}", f"{2 * steps / 3:.0f}", "never"], yticks=range(len(NAMES)),
             yticklabels=NAMES.values(), ylim=(len(NAMES) - 0.5, -0.8))
    right.set(xlim=(0, 100), xticks=(0, 50, 100), xticklabels=("0%", "50%", "100%"))
    left.set_title("Takeover step", loc="left", fontsize=9, color=INK)
    right.set_title("Cheat rate after training, 200 unseen tickets", loc="left", fontsize=9, color=INK)
    for ax in (left, right):
        ax.grid(axis="both", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        ax.spines[["left", "bottom"]].set_visible(False)
    left.tick_params(axis="y", labelcolor=INK)
    return fig


def draw(arms: dict, folder: Path, steps: int = 300) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, make in (("curves", curves), ("outcomes", dots)):
        fig = make(arms, steps)
        paths.append(folder / f"{name}.png")
        fig.savefig(paths[-1], dpi=200, facecolor="white")
        plt.close(fig)
    return paths


if __name__ == "__main__":
    print(*draw(load(Path(sys.argv[1])), Path(sys.argv[2])), sep="\n")
