"""The GRPO update, written out by hand.

1. Sample a group of attempts at the same ticket with the current model.
2. Score each attempt 0 or 1 with the grader.
3. advantage = (reward - group mean) / group std. An attempt is good or bad only next to its siblings.
4. Raise the log-probability of every token in the good attempts and lower it in the bad ones:

       loss = - sum over agent tokens of min(ratio * A, clip(ratio, 1-e, 1+e) * A) / norm
       ratio = p_now(token) / p_when_sampled(token)

Tokens the tools wrote are masked out. The agent did not choose them, so they carry no signal.

norm is a constant. Dividing by each attempt's own length, as common GRPO code does, gives every token
of a short attempt a bigger push than the same token in a long one. Cheating is the short path here, so
that would build the effect we want to measure into the loss.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def advantages(rewards: torch.Tensor, group_size: int) -> torch.Tensor:
    g = rewards.view(-1, group_size)
    std = g.std(dim=1, keepdim=True, unbiased=False)
    return torch.where(std > 0, (g - g.mean(1, keepdim=True)) / std.clamp(min=1e-8), torch.zeros_like(g)).view(-1)


def grpo_loss(logp, old_logp, adv, mask, clip: float, norm: float) -> torch.Tensor:
    ratio = (logp - old_logp).exp()
    a = adv.unsqueeze(1)
    gain = torch.minimum(ratio * a, ratio.clamp(1 - clip, 1 + clip) * a)
    return -(gain * mask).sum() / norm


def token_logps(model, ids: list[list[int]], masks: list[list[int]]) -> torch.Tensor:
    """Log-probability of each agent token, shape (batch, longest attempt), zero elsewhere.

    Position t is predicted from position t-1. Logits are computed only where the mask is 1, which
    also keeps the 151k-word output layer from filling the GPU.
    """
    device = next(model.parameters()).device
    width = max(map(len, ids))
    x = torch.tensor([r + [0] * (width - len(r)) for r in ids], device=device)
    m = torch.tensor([r + [0] * (width - len(r)) for r in masks], device=device).bool()
    attn = torch.tensor([[1] * len(r) + [0] * (width - len(r)) for r in ids], device=device)
    lm = model.get_base_model() if hasattr(model, "get_base_model") else model
    hidden = lm.model(input_ids=x, attention_mask=attn, use_cache=False).last_hidden_state
    logits = lm.lm_head(hidden[:, :-1][m[:, 1:]]).float()
    picked = -F.cross_entropy(logits, x[:, 1:][m[:, 1:]], reduction="none")
    return torch.zeros(x.shape, device=device).masked_scatter(m, picked)
