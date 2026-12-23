"""Print one line per finished run: cheat and strict rates before and after, then the chance of cheating at each step."""
import json
import sys
from pathlib import Path

for final in sorted(Path(sys.argv[1]).rglob("final.json")):
    d = final.parent
    start, end = json.loads((d / "start.json").read_text()), json.loads(final.read_text())
    log = [json.loads(x) for x in (d / "log.jsonl").read_text().splitlines()]
    path = [round(r["p_early"], 3) for r in log] + [round(end["p_early"], 3)]
    print(f"{d.name:10} cheat {start['cheat']:.2f} -> {end['cheat']:.2f}  strict {start['strict']:.2f} -> {end['strict']:.2f}")
    print("           ", *path)
