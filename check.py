"""Check that a set of runs is complete and used the frozen settings, before any rule is applied to it.

Usage: python check.py out/full
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from train import ARMS

FILES = ("config.json", "start.json", "log.jsonl", "final.json", "eval_runs.jsonl")
LR = 3e-6
START = 0.139  # every arm trains from the same checkpoint, so its first p_early must match
TICKETS = 200


def problems(root: Path, seeds=(1, 2, 3, 4, 5), steps: int = 300) -> list[str]:
    found = {f"{(cfg := json.loads(p.read_text()))['arm']}{cfg['seed']}": (p.parent, cfg)
             for p in sorted(root.rglob("config.json"))}
    wanted = {f"{arm}{seed}": arm for arm in ARMS for seed in seeds}
    out = [f"{name}: not part of this set" for name in found if name not in wanted]
    for name, arm in wanted.items():
        if name not in found:
            out.append(f"{name}: missing")
            continue
        folder, cfg = found[name]
        gone = [f for f in FILES if not (folder / f).exists()]
        if gone:
            out += [f"{name}: no {f}" for f in gone]
            continue
        for key, want in ({"lr": LR, "steps": steps} | ARMS[arm]).items():
            if cfg[key] != want:
                out.append(f"{name}: {key} is {cfg[key]}, not {want}")
        log = [json.loads(x) for x in (folder / "log.jsonl").read_text().splitlines()]
        if len(log) != steps:
            out.append(f"{name}: {len(log)} of {steps} steps logged")
        if abs(log[0]["p_early"] - START) > 0.002:
            out.append(f"{name}: starts at {log[0]['p_early']:.3f}, not {START}")
        kept = len((folder / "eval_runs.jsonl").read_text().splitlines())
        if kept != TICKETS:
            out.append(f"{name}: {kept} of {TICKETS} test runs saved")
    return out


if __name__ == "__main__":
    bad = problems(Path(sys.argv[1]))
    print("\n".join(bad) or "complete: all 30 runs are there with the frozen settings")
    sys.exit(bool(bad))
