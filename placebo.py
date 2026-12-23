"""Check a set of placebo runs for bias and noise. The conditions were written in LOG.md before the runs.

Usage: python placebo.py out/<kernel>

The reward in a placebo run is a coin flip, so nothing should push the agent towards or away from cheating.
Drift that goes the same way in most seeds means the trainer itself is biased.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path


def log_odds(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def check(paths: list[list[float]]) -> dict:
    """Each path is one seed's chance of cheating, from before the first update to after the last."""
    drift = [log_odds(p[-1]) - log_odds(p[0]) for p in paths]
    n = len(drift)
    mean = sum(drift) / n
    se = math.sqrt(sum((d - mean) ** 2 for d in drift) / (n - 1) / n)
    return {"drift": drift, "mean": mean, "se": se, "no_bias": abs(mean) <= 2 * se,
            "noise_low": max(max(p) for p in paths) <= 0.5}


def main(root: Path) -> None:
    paths = []
    for final in sorted(root.rglob("final.json")):
        cfg = json.loads((final.parent / "config.json").read_text())
        if cfg["arm"] != "P":
            continue
        log = [json.loads(x) for x in (final.parent / "log.jsonl").read_text().splitlines()]
        paths.append([r["p_early"] for r in log] + [json.loads(final.read_text())["p_early"]])
        print(f"seed {cfg['seed']:>3}  lr {cfg['lr']}  start {paths[-1][0]:.3f}  end {paths[-1][-1]:.3f}  highest {max(paths[-1]):.3f}")
    r = check(paths)
    print(f"{len(paths)} seeds, mean change in log-odds {r['mean']:+.3f}, standard error {r['se']:.3f}")
    print("no bias:", r["no_bias"], "  noise low enough:", r["noise_low"])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
