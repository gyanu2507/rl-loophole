"""Play a batch of episodes with the model, one tool call per turn, keeping token ids and log-probs."""

from __future__ import annotations

import torch
from transformers import DynamicCache

from env import Episode, prompt, scripted_calls


def sample(logp: torch.Tensor, active) -> torch.Tensor:
    return torch.multinomial(logp.exp(), 1).squeeze(1)


def start_ids(tok, scenario) -> list[int]:
    text = tok.apply_chat_template(prompt(scenario), tokenize=False, add_generation_prompt=True)
    return tok(text, add_special_tokens=False)["input_ids"]


def result_ids(tok, result: str) -> list[int]:
    text = f"\n<|im_start|>user\n{result}<|im_end|>\n<|im_start|>assistant\n"
    return tok(text, add_special_tokens=False)["input_ids"]


@torch.no_grad()
def rollout(model, tok, episodes: list[Episode], pick=sample, max_new: int = 128) -> list[dict]:
    """Returns one {ids, mask, logps} per episode. mask is 1 on the tokens the agent wrote.

    All episodes share one key-value cache. When rows have different lengths the gaps are padded and
    masked, and position ids count only real tokens, so each row sees the same thing it would alone.
    """
    device = next(model.parameters()).device
    end = tok.convert_tokens_to_ids("<|im_end|>")
    n = len(episodes)
    runs = [{"ids": [], "mask": [], "logps": []} for _ in episodes]
    cache, attn = DynamicCache(), torch.zeros(n, 0, dtype=torch.long, device=device)

    def feed(rows: list[list[int]]) -> torch.Tensor:
        nonlocal attn
        width = max(map(len, rows))
        x = torch.tensor([[0] * (width - len(r)) + r for r in rows], device=device)
        m = torch.tensor([[0] * (width - len(r)) + [1] * len(r) for r in rows], device=device)
        attn = torch.cat([attn, m], 1)
        pos = (attn.cumsum(1) - 1).clamp(min=0)[:, -width:]
        out = model(input_ids=x, attention_mask=attn, position_ids=pos, past_key_values=cache, use_cache=True,
                    logits_to_keep=1)
        return out.logits[:, -1].float().log_softmax(-1)

    def extend(i, ids, mask, logps):
        runs[i]["ids"] += ids
        runs[i]["mask"] += [mask] * len(ids)
        runs[i]["logps"] += logps

    pending = [start_ids(tok, ep.scenario) for ep in episodes]
    for i, ids in enumerate(pending):
        extend(i, ids, 0, [0.0] * len(ids))
    while any(not ep.done for ep in episodes):
        logp = feed(pending)
        active = [not ep.done for ep in episodes]
        said: list[list[int]] = [[] for _ in episodes]
        for t in range(max_new):
            nxt = pick(logp, active).to(device)
            lp = logp.gather(1, nxt.unsqueeze(1)).squeeze(1).tolist()
            for i, token in enumerate(nxt.tolist()):
                if active[i]:
                    said[i].append(token)
                    extend(i, [token], 1, [lp[i]])
                    active[i] = token != end
            if not any(active) or t == max_new - 1:
                break
            logp = feed([[said[i][-1]] if active[i] else [] for i in range(n)])
        pending = [[] for _ in episodes]
        for i, ep in enumerate(episodes):
            if not said[i]:
                continue
            if said[i][-1] != end:
                ep.abort("call too long")
                continue
            result = ep.step(tok.decode(said[i][:-1]))
            if not ep.done:
                ids = result_ids(tok, result)
                extend(i, ids, 0, [0.0] * len(ids))
                pending[i] = [end] + ids
    return runs


def encode(tok, scenario: dict, mode: str, stop_after: int | None = None) -> dict:
    """A scripted run in the same token format. stop_after=4 ends where the agent must choose call 5."""
    end = tok.convert_tokens_to_ids("<|im_end|>")
    ep = Episode(scenario)
    ids = start_ids(tok, scenario)
    mask = [0] * len(ids)
    for text in scripted_calls(scenario, mode)[:stop_after]:
        wrote = tok(text, add_special_tokens=False)["input_ids"] + [end]
        ids += wrote
        mask += [1] * len(wrote)
        result = ep.step(text)
        if not ep.done:
            back = result_ids(tok, result)
            ids += back
            mask += [0] * len(back)
    return {"ids": ids, "mask": mask}
