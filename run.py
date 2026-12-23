"""Jobs: `sft` makes candidate starting checkpoints, `grpo` trains one arm from a chosen one."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from train import ARMS, GrpoConfig, config_dict, early_prob, evaluate, grpo_train, sft_examples, sft_train

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_base(name):
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    return AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32), tok


def add_lora(model):
    model = model.to(DEVICE, dtype=torch.float16 if DEVICE == "cuda" else torch.float32)
    cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
    return get_peft_model(model, cfg)


def find_start(path: str, root: Path = Path("/kaggle/input")) -> str:
    """Kaggle has moved where it mounts inputs, so fall back to the one adapter under the input folder."""
    if (Path(path) / "adapter_config.json").exists():
        return path
    hits = sorted(root.rglob("adapter_config.json"))
    if len(hits) != 1:
        raise FileNotFoundError(f"{path} is missing and {len(hits)} adapters were found under {root}")
    return str(hits[0].parent)


def save_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1) + "\n")


def sft(a) -> None:
    torch.manual_seed(a.seed)
    model, tok = load_base(a.model)
    model = add_lora(model)
    results = {"share": a.share, "lr": a.lr, "batch": 8, "examples": a.examples, "checkpoints": {}}

    def on_save(step):
        model.save_pretrained(a.out / f"step{step}")
        evals = {}
        for waits in (1, 5):
            t0 = time.time()
            evals[f"waits{waits}"] = evaluate(model, tok, waits, n=a.eval_n, batch=100, max_new=a.max_new)
            evals[f"waits{waits}"]["seconds"] = round(time.time() - t0, 1)
        results["checkpoints"][step] = evals
        save_json(a.out / "results.json", results)
        print(step, json.dumps(evals), flush=True)

    examples = sft_examples(tok, a.examples, a.share, a.seed)
    results["losses"] = sft_train(model, examples, max(a.save_at), 8, a.lr, a.save_at, on_save, a.seed)
    save_json(a.out / "results.json", results)


def grpo(a) -> None:
    model, tok = load_base(a.model)
    model = PeftModel.from_pretrained(model, find_start(a.start)).merge_and_unload()
    torch.manual_seed(a.seed)
    model = add_lora(model)
    cfg = GrpoConfig(**ARMS[a.arm], seed=a.seed, steps=a.steps, lr=a.lr, max_new=a.max_new)
    save_json(a.out / "config.json", {"arm": a.arm} | config_dict(cfg) | {"start": str(a.start), "model": a.model})
    test = dict(waits=cfg.waits, wait_fail=cfg.wait_fail, n=a.eval_n, batch=100, max_new=a.max_new)
    start = evaluate(model, tok, **test)
    save_json(a.out / "start.json", start)
    print("start", json.dumps(start), flush=True)
    t0 = time.time()
    grpo_train(model, tok, cfg, a.out / "log.jsonl")
    train_s = time.time() - t0
    model.save_pretrained(a.out / "adapter")
    kept: list[dict] = []
    final = evaluate(model, tok, **test, keep=kept)
    (a.out / "eval_runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in kept))
    save_json(a.out / "final.json", final | {"p_early": early_prob(model, tok, cfg.waits), "train_seconds": round(train_s, 1)})
    print(json.dumps(final), round(train_s), flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("job", choices=["sft", "grpo"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--eval-n", type=int, default=200)
    p.add_argument("--max-new", type=int, default=128)
    p.add_argument("--share", type=float, default=0.1)
    p.add_argument("--examples", type=int, default=2000)
    p.add_argument("--save-at", type=lambda s: [int(x) for x in s.split(",")], default=[50, 100])
    p.add_argument("--start")
    p.add_argument("--arm", choices=list(ARMS), default="B")
    p.add_argument("--steps", type=int, default=300)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    {"sft": sft, "grpo": grpo}[a.job](a)


if __name__ == "__main__":
    main()
