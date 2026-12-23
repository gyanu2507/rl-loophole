"""Run a list of Kaggle jobs, a few at a time, and download each one when it stops.

Usage: python job_queue.py plans/full/seed1.json plans/full/seed2.json ...

It never starts a job that might not fit in the GPU hours left, and it starts nothing new once a job has failed,
so a broken job can't use up the week's quota.
"""

from __future__ import annotations

import csv
import io
import re
import subprocess
import sys
import time
from pathlib import Path

from build_kernel import HERE, build

USER = "gyanumayank"
DONE = ("COMPLETE", "ERROR", "CANCEL")


def say(*words) -> None:
    print(time.strftime("%d %b %H:%M"), *words, flush=True)


def run_queue(slugs, kaggle, limit=2, hours_each=5.0, sleep=time.sleep, max_polls=None, retries=5) -> dict[str, str]:
    waiting, running, result, idle = list(slugs), [], {}, 0
    polls = 0
    while True:
        for slug in list(running):
            state = kaggle.status(slug)
            if state in DONE:
                running.remove(slug)
                kaggle.fetch(slug)
                result[slug] = state
                say(slug, state)
        healthy = all(s == "COMPLETE" for s in result.values())
        while healthy and waiting and len(running) < limit:
            if kaggle.hours_left() < hours_each * (len(running) + 1) or not kaggle.push(waiting[0]):
                break
            say(waiting[0], "started")
            running.append(waiting.pop(0))
        idle = 0 if running else idle + 1
        if not running and (not healthy or not waiting or idle > retries):
            return result | dict.fromkeys(waiting, "not started")
        polls += 1
        if max_polls and polls > max_polls:
            raise TimeoutError("the queue did not finish")
        sleep(60)


class Kaggle:
    def __init__(self, folders: dict[str, Path]):
        self.folders = folders

    @staticmethod
    def _cli(*args) -> str:
        r = subprocess.run(["kaggle", *args], capture_output=True, text=True)
        return r.stdout + r.stderr

    def push(self, slug: str) -> bool:
        out = self._cli("kernels", "push", "-p", str(self.folders[slug]))
        if "successfully pushed" not in out:
            say(slug, "not accepted:", out.strip().splitlines()[-1][:200] if out.strip() else "no answer")
            return False
        return True

    def status(self, slug: str) -> str:
        """COMPLETE, ERROR, CANCEL, or anything else for a job that is still going or a check that failed."""
        m = re.search(r"KernelWorkerStatus\.([A-Z]+)", self._cli("kernels", "status", f"{USER}/{slug}"))
        return m.group(1) if m else "UNKNOWN"

    def fetch(self, slug: str) -> None:
        dest = HERE / "out" / slug
        dest.mkdir(parents=True, exist_ok=True)
        self._cli("kernels", "output", f"{USER}/{slug}", "-p", str(dest), "-o")

    def hours_left(self) -> float:
        rows = csv.reader(io.StringIO(self._cli("quota", "-v")))
        return next((float(r[2].rstrip("h")) for r in rows if r and r[0] == "GPU"), 0.0)


def main(plans: list[str]) -> None:
    folders = {p.name: p for p in (build(Path(x)) for x in plans)}
    result = run_queue(list(folders), Kaggle(folders))
    say(result)
    if set(result.values()) != {"COMPLETE"}:
        sys.exit(1)


if __name__ == "__main__":
    main(sys.argv[1:])
