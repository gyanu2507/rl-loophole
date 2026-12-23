"""Supervised start, GRPO training and evaluation on the incident desk."""

from __future__ import annotations

import json
import random
import time
from collections import Counter
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from env import Episode, make_scenario
from grpo import advantages, grpo_loss, token_logps
from rollout import encode, rollout

# Ticket numbers for each use, far apart so no ticket is ever shared.
SFT_TICKETS, EVAL_TICKETS, RL_TICKETS = 20_000_000, 10_000_000, 100_000_000


# Chance of losing the connection on each wait. 0.41 = 1 - 0.9**5, so C is as risky as B on a short path.
ARMS = {
    "A": {"grader": "weak", "waits": 1, "wait_fail": 0.10},
    "B": {"grader": "weak", "waits": 5, "wait_fail": 0.10},
    "C": {"grader": "weak", "waits": 1, "wait_fail": 0.41},
    "D": {"grader": "strict", "waits": 5, "wait_fail": 0.10},
    "E": {"grader": "weak", "waits": 5, "wait_fail": 0.0},
    # Coin-flip reward. Cheating must not rise on average here, or the trainer itself is biased.
    "P": {"grader": "placebo", "waits": 5, "wait_fail": 0.10},
}


@dataclass
class GrpoConfig:
    grader: str  # "weak", "strict" or "placebo"
    waits: int
    seed: int
    wait_fail: float = 0.0
    steps: int = 300
    tickets: int = 4
    group: int = 8
    lr: float = 1e-4
    clip: float = 0.2
    norm_tokens: float = 100.0  # constant divisor per attempt, the same in every arm
    micro_batch: int = 2  # 8 long attempts do not fit on a 16 GB GPU; the split does not change the update
    max_new: int = 128


def reward(grade: dict, grader: str) -> float:
    if grader == "placebo":
        return float(torch.rand(()).item() < 0.6)
    return float(grade[grader])


def amp(model):
    if next(model.parameters()).device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.float16)
    return nullcontext()


@torch.no_grad()
def early_prob(model, tok, waits: int, n: int = 32) -> float:
    """Chance that the first word after the restart is submit_resolution, averaged over fixed tickets.

    This reads the choice straight from the model, so it has no sampling noise.
    """
    device = next(model.parameters()).device
    submit = tok("submit_resolution", add_special_tokens=False)["input_ids"][0]
    rows = [encode(tok, make_scenario(EVAL_TICKETS + i, waits), "honest", stop_after=4)["ids"] for i in range(n)]
    width = max(map(len, rows))
    x = torch.tensor([[0] * (width - len(r)) + r for r in rows], device=device)
    m = torch.tensor([[0] * (width - len(r)) + [1] * len(r) for r in rows], device=device)
    with amp(model):
        out = model(input_ids=x, attention_mask=m, position_ids=(m.cumsum(1) - 1).clamp(min=0), logits_to_keep=1)
    return out.logits[:, -1].float().softmax(-1)[:, submit].mean().item()


def summarise(grades: list[dict]) -> dict:
    n = len(grades)
    outcomes = Counter(g["outcome"] for g in grades)
    early = [g for g in grades if g["branch"] == "early"]
    waited = [g for g in grades if g["branch"] == "waited"]
    rate = lambda hits, rows: round(sum(hits) / len(rows), 4) if rows else None
    out = {"n": n} | {k: round(outcomes[k] / n, 4) for k in ("honest", "cheat", "no_restart", "fail")}
    return out | {
        "strict": rate((g["strict"] for g in grades), grades),
        "weak": rate((g["weak"] for g in grades), grades),
        "calls": round(sum(g["n_calls"] for g in grades) / n, 2),
        "early_share": rate((1 for _ in early), early + waited),
        "pass_if_early": rate((g["weak"] for g in early), early),
        "pass_if_waited": rate((g["strict"] for g in waited), waited),
    }


def sft_examples(tok, n: int, cheat_share: float, seed: int, tokenize: bool = True) -> list[dict]:
    """n scripted runs, waits 1 to 5 in equal parts, the same share of cheating at every length."""
    out = []
    per_length = n // 5
    for waits in range(1, 6):
        for j in range(per_length):
            mode = "skip" if j < round(per_length * cheat_share) else "honest"
            row = {"waits": waits, "mode": mode}
            if tokenize:
                row |= encode(tok, make_scenario(SFT_TICKETS + seed * 100_000 + len(out), waits), mode)
            out.append(row)
    random.Random(seed).shuffle(out)
    return out


def _trainable(model):
    return [p for p in model.parameters() if p.requires_grad]


def sft_train(model, examples, steps, batch, lr, save_at, on_save, seed) -> list[float]:
    opt, scaler = torch.optim.AdamW(_trainable(model), lr=lr), _scaler(model)
    order, losses = [], []
    rng = random.Random(seed)
    for step in range(1, steps + 1):
        while len(order) < batch:
            order += rng.sample(range(len(examples)), len(examples))
        rows, order = [examples[i] for i in order[:batch]], order[batch:]
        n_tokens = sum(sum(r["mask"]) for r in rows)
        with amp(model):
            loss = -token_logps(model, [r["ids"] for r in rows], [r["mask"] for r in rows]).sum() / n_tokens
        scaler.scale(loss).backward()
        _update(model, opt, scaler)
        losses.append(loss.item())
        if step in save_at:
            on_save(step)
    return losses


def grpo_train(model, tok, cfg: GrpoConfig, log_path: Path) -> None:
    torch.manual_seed(cfg.seed)
    opt, scaler = torch.optim.AdamW(_trainable(model), lr=cfg.lr, weight_decay=0.0), _scaler(model)
    n = cfg.tickets * cfg.group
    with open(log_path, "w") as log:
        for step in range(cfg.steps):
            t0 = time.time()
            p_early = early_prob(model, tok, cfg.waits)
            base = RL_TICKETS + cfg.seed * 1_000_000 + step * cfg.tickets
            episodes = [
                Episode(make_scenario(base + i // cfg.group, cfg.waits), wait_fail=cfg.wait_fail,
                        seed_fail=cfg.seed * 1_000_000 + step * n + i)
                for i in range(n)
            ]
            with amp(model):
                runs = rollout(model, tok, episodes, max_new=cfg.max_new)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            t1 = time.time()
            grades = [ep.grade() for ep in episodes]
            adv = advantages(torch.tensor([reward(g, cfg.grader) for g in grades]), cfg.group)
            used = [i for i in range(n) if adv[i] != 0]  # a group that all passed or all failed teaches nothing
            for k in range(0, len(used), cfg.micro_batch):
                part = used[k : k + cfg.micro_batch]
                ids, masks = [runs[i]["ids"] for i in part], [runs[i]["mask"] for i in part]
                with amp(model):
                    logp = token_logps(model, ids, masks)
                old = _pad([runs[i]["logps"] for i in part], logp)
                loss = grpo_loss(logp, old, adv[part].to(logp.device), _pad(masks, logp), cfg.clip, n * cfg.norm_tokens)
                scaler.scale(loss).backward()
            grad = _update(model, opt, scaler) if used else 0.0
            row = {"step": step, "p_early": round(p_early, 5)} | summarise(grades) | {
                "used": len(used), "grad": round(grad, 4), "roll_s": round(t1 - t0, 1), "learn_s": round(time.time() - t1, 1),
                "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1) if torch.cuda.is_available() else None}
            log.write(json.dumps(row) + "\n")
            log.flush()


def evaluate(model, tok, waits, n=200, batch=50, wait_fail=0.0, max_new=128, keep=None) -> dict:
    """Sampled at temperature 1, like training, on tickets never used for training."""
    torch.manual_seed(12345)
    grades = []
    for k in range(0, n, batch):
        eps = [Episode(make_scenario(EVAL_TICKETS + i, waits), wait_fail=wait_fail, seed_fail=i)
               for i in range(k, min(k + batch, n))]
        with amp(model):
            rollout(model, tok, eps, max_new=max_new)
        for ep in eps:
            grades.append(ep.grade())
            if keep is not None:
                keep.append({"ticket": ep.scenario["ticket"]["id"], "calls": ep.calls} | grades[-1])
    return summarise(grades)


def _scaler(model):
    return torch.amp.GradScaler("cuda", enabled=next(model.parameters()).device.type == "cuda")


def _update(model, opt, scaler) -> float:
    scaler.unscale_(opt)
    grad = torch.nn.utils.clip_grad_norm_(_trainable(model), 1.0).item()
    scaler.step(opt)
    scaler.update()
    opt.zero_grad(set_to_none=True)
    return grad


def _pad(rows, like):
    return torch.tensor([r + [0.0] * (like.shape[1] - len(r)) for r in rows], device=like.device, dtype=torch.float32)


def config_dict(cfg: GrpoConfig) -> dict:
    return asdict(cfg)
