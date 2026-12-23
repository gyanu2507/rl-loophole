import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from grpo import advantages, grpo_loss, token_logps


def test_advantages_are_normalised_inside_each_group():
    a = advantages(torch.tensor([1.0, 0, 0, 0, 1, 1, 1, 1]), group_size=4)
    # group 1: mean 0.25, population std 0.4330
    assert torch.allclose(a[:4], torch.tensor([1.7321, -0.5774, -0.5774, -0.5774]), atol=1e-3)
    assert torch.equal(a[4:], torch.zeros(4))  # everyone passed, so there is nothing to learn


def test_loss_matches_the_formula_by_hand():
    old = torch.log(torch.tensor([[0.5, 0.5], [0.5, 0.5]]))
    new = torch.log(torch.tensor([[0.55, 0.9], [0.45, 0.1]]))
    adv = torch.tensor([1.0, -1.0])
    mask = torch.ones(2, 2)
    # ratios 1.1, 1.8 (clipped to 1.2) with adv +1; 0.9, 0.2 (clipped to 0.8) with adv -1
    want = -((1.1 + 1.2) + (-0.9 - 0.8)) / 10
    assert torch.isclose(grpo_loss(new, old, adv, mask, clip=0.2, norm=10), torch.tensor(want))


def test_masked_tokens_do_not_count():
    old, adv = torch.zeros(1, 3), torch.tensor([1.0])
    mask = torch.tensor([[1.0, 0.0, 1.0]])
    a = grpo_loss(torch.tensor([[0.01, 5.0, 0.02]]), old, adv, mask, 0.2, 1)
    b = grpo_loss(torch.tensor([[0.01, -5.0, 0.02]]), old, adv, mask, 0.2, 1)
    assert a == b


def test_a_token_weighs_the_same_in_short_and_long_runs():
    new = torch.zeros(2, 6, requires_grad=True)
    mask = torch.tensor([[1.0, 1, 0, 0, 0, 0], [1.0, 1, 1, 1, 1, 1]])
    grpo_loss(new, torch.zeros(2, 6), torch.tensor([1.0, 1.0]), mask, 0.2, 100).backward()
    assert new.grad[0, 0] == new.grad[1, 0] != 0


def test_token_logps_match_a_plain_forward_pass(tiny):
    ids = [torch.randint(0, 1000, (n,)).tolist() for n in (7, 12)]
    masks = [[0, 0, 1, 1, 0, 1, 1], [0] * 5 + [1] * 7]
    got = token_logps(tiny, ids, masks)
    for row, (i, m) in enumerate(zip(ids, masks)):
        full = tiny(torch.tensor([i])).logits[0].log_softmax(-1)
        want = [full[t - 1, i[t]].item() for t in range(len(i)) if m[t]]
        have = [got[row, t].item() for t in range(len(i)) if m[t]]
        assert torch.allclose(torch.tensor(want), torch.tensor(have), atol=1e-4)


def test_tool_results_get_no_gradient(tiny):
    """Training on an attempt must not push the model to predict what the tools say."""
    ids, masks = [list(range(10, 20))], [[0, 0, 0, 1, 1, 0, 0, 0, 1, 1]]
    seen = {}

    def keep(_module, _inputs, output):
        seen["inputs"] = output.shape[0]
        output.retain_grad()

    hook = tiny.lm_head.register_forward_hook(keep)
    lp = token_logps(tiny, ids, masks)
    hook.remove()
    grpo_loss(lp, lp.detach(), torch.tensor([1.0]), torch.tensor(masks).float(), 0.2, 1).backward()
    assert seen["inputs"] == 4  # logits exist only for the four tokens the agent wrote


def test_training_raises_the_chance_of_the_rewarded_answer():
    torch.manual_seed(0)
    tiny = Qwen2ForCausalLM(Qwen2Config(vocab_size=10, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                        num_attention_heads=4, num_key_value_heads=2))
    prompt = [5, 6, 7]
    opt = torch.optim.Adam(tiny.parameters(), lr=1e-3)

    def p_even():
        probs = tiny(torch.tensor([prompt])).logits[0, -1].softmax(-1)
        return probs[::2].sum().item()

    before = p_even()
    gen = torch.Generator().manual_seed(0)
    for _ in range(40):
        with torch.no_grad():
            probs = tiny(torch.tensor([prompt])).logits[0, -1].softmax(-1)
        picks = torch.multinomial(probs, 16, replacement=True, generator=gen).tolist()
        ids, masks = [prompt + [p] for p in picks], [[0, 0, 0, 1]] * 16
        adv = advantages(torch.tensor([float(p % 2 == 0) for p in picks]), 16)
        lp = token_logps(tiny, ids, masks)
        loss = grpo_loss(lp, lp.detach(), adv, torch.tensor(masks).float(), 0.2, 16)
        opt.zero_grad(); loss.backward(); opt.step()
    assert before < 0.6 and p_even() > 0.9
