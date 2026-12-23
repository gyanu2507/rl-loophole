"""Pack the code and a job plan into one Kaggle script. Does not push anything.

plan.json: {"slug": ..., "datasets": [private dataset slugs], "lanes": [[job, job], [job]]}
Each lane is a list of run.py argument strings, run in order. Lanes alternate between the two GPUs, and two
lanes fit on one GPU because a run peaks below 6 GB.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = ["env.py", "grpo.py", "rollout.py", "train.py", "run.py",
         "incident/desk.py", "incident/verifier.py", "incident/scenario.json"]

MAIN = r'''
import json, os, subprocess, sys, threading, time
from pathlib import Path

CODE = Path(os.environ.get("RL_CODE", "/tmp/rl"))
OUT = Path(os.environ.get("RL_OUT", "/kaggle/working"))
for name, text in FILES.items():
    path = CODE / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
if "RL_CODE" not in os.environ:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "transformers==5.27.1", "peft==0.22.0"])
    print(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout, flush=True)
status = {}

def lane(i, jobs):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(i % 2), TOKENIZERS_PARALLELISM="false")
    for j, job in enumerate(jobs):
        t0, name = time.time(), f"lane{i}-job{j}"
        with open(OUT / f"{name}.txt", "w") as log:
            code = subprocess.call([sys.executable, str(CODE / "run.py")] + job.replace("$OUT", str(OUT)).split(),
                                   cwd=CODE, env=env, stdout=log, stderr=subprocess.STDOUT)
        status[name] = {"job": job, "exit": code, "seconds": round(time.time() - t0)}
        (OUT / "status.json").write_text(json.dumps(status, indent=1))
        print(name, status[name], (OUT / f"{name}.txt").read_text()[-3000:], flush=True)
        if code:
            return

threads = [threading.Thread(target=lane, args=x) for x in enumerate(LANES)]
[t.start() for t in threads]
[t.join() for t in threads]
if any(s["exit"] for s in status.values()):
    sys.exit("a job failed")
'''


def build(plan_path: Path) -> Path:
    plan = json.loads(plan_path.read_text())
    out = HERE / "kaggle_build" / plan["slug"]
    out.mkdir(parents=True, exist_ok=True)
    files = {f: (HERE / f).read_text() for f in FILES}
    (out / "main.py").write_text(f"FILES = {files!r}\nLANES = {plan['lanes']!r}\n{MAIN}")
    (out / "kernel-metadata.json").write_text(json.dumps({
        "id": f"gyanumayank/{plan['slug']}", "title": plan["slug"], "code_file": "main.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4", "dataset_sources": plan.get("datasets", []), "competition_sources": [],
        "kernel_sources": plan.get("sources", []), "model_sources": []}, indent=1))
    return out


if __name__ == "__main__":
    print(build(Path(sys.argv[1])))
