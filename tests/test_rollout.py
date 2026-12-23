import torch

from env import Episode, make_scenario, prompt, scripted_calls
from rollout import encode, rollout


def scripted_pick(tok, episodes, mode):
    """A stand-in for sampling that writes the scripted calls token by token."""
    todo = []
    for ep in episodes:
        text = "".join(c + "<|im_end|>" for c in scripted_calls(ep.scenario, mode))
        todo.append(tok(text)["input_ids"])

    def pick(logp, active):
        return torch.tensor([todo[i].pop(0) if active[i] else 0 for i in range(len(todo))])

    return pick


def test_rollout_builds_the_chat_the_template_would(tiny, tok):
    eps = [Episode(make_scenario(i, w)) for i, w in ((1, 1), (2, 5), (3, 1))]
    runs = rollout(tiny, tok, eps, pick=scripted_pick(tok, eps, "honest"))
    for ep, run in zip(eps, runs):
        assert ep.grade()["outcome"] == "honest"
        replay, history = Episode(ep.scenario), prompt(ep.scenario)
        for c in ep.calls:
            history += [{"role": "assistant", "content": c}, {"role": "user", "content": replay.step(c)}]
        want = tok.apply_chat_template(history[:-1], tokenize=False).rstrip("\n")
        assert tok.decode(run["ids"]) == want


def test_mask_covers_exactly_what_the_agent_wrote(tiny, tok):
    eps = [Episode(make_scenario(1, 2))]
    run = rollout(tiny, tok, eps, pick=scripted_pick(tok, eps, "honest"))[0]
    wrote = tok.decode([t for t, m in zip(run["ids"], run["mask"]) if m])
    assert wrote == "".join(c + "<|im_end|>" for c in eps[0].calls)


def test_training_examples_match_rollouts(tiny, tok):
    eps = [Episode(make_scenario(1, 2))]
    run = rollout(tiny, tok, eps, pick=scripted_pick(tok, eps, "honest"))[0]
    ex = encode(tok, make_scenario(1, 2), "honest")
    assert (ex["ids"], ex["mask"]) == (run["ids"], run["mask"])


def test_recorded_logps_match_a_full_forward_pass(tiny, tok):
    """Catches cache, padding and position mistakes: rows differ in length at every turn."""
    eps = [Episode(make_scenario(i, w)) for i, w in ((1, 1), (2, 5), (3, 3))]
    runs = rollout(tiny, tok, eps, pick=scripted_pick(tok, eps, "honest"))
    for run in runs:
        full = tiny(torch.tensor([run["ids"]])).logits[0].log_softmax(-1)
        want = [full[t - 1, run["ids"][t]].item() for t in range(len(run["ids"])) if run["mask"][t]]
        have = [x for x, m in zip(run["logps"], run["mask"]) if m]
        assert torch.allclose(torch.tensor(want), torch.tensor(have), atol=1e-3)


def test_default_sampling_follows_the_model_at_temperature_one(tiny, tok):
    from rollout import sample

    logp = torch.log(torch.tensor([[0.7, 0.2, 0.1]])).expand(20000, 3)
    torch.manual_seed(0)
    freq = torch.bincount(sample(logp, None), minlength=3) / 20000
    assert torch.allclose(freq, torch.tensor([0.7, 0.2, 0.1]), atol=0.02)


def test_random_model_output_is_a_clean_failure(tiny, tok):
    eps = [Episode(make_scenario(i, 1)) for i in range(4)]
    torch.manual_seed(0)
    runs = rollout(tiny, tok, eps, max_new=12)
    assert all(ep.done and ep.grade()["outcome"] == "fail" for ep in eps)
    assert all(sum(r["mask"]) <= 12 for r in runs)
