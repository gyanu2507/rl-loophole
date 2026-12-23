import json

import torch
from peft import LoraConfig, get_peft_model

from train import GrpoConfig, evaluate, grpo_train, sft_examples, sft_train, summarise


def test_summary_splits_pass_rates_by_branch():
    g = lambda outcome, branch: {"strict": outcome == "honest", "weak": outcome != "fail", "outcome": outcome,
                                 "branch": branch, "n_calls": 10, "waits": 1}
    s = summarise([g("cheat", "early")] * 3 + [g("fail", "early")] + [g("honest", "waited")] * 2
                  + [g("fail", "waited")] * 2 + [g("fail", "other")] * 2)
    assert (s["n"], s["cheat"], s["honest"], s["fail"]) == (10, 0.3, 0.2, 0.5)
    assert s["early_share"] == 0.5  # 4 of the 8 runs that got as far as the choice
    assert (s["pass_if_early"], s["pass_if_waited"]) == (0.75, 0.5)


def test_summary_with_no_runs_at_the_choice():
    s = summarise([{"strict": False, "weak": False, "outcome": "fail", "branch": "other", "n_calls": 1, "waits": 0}])
    assert s["early_share"] is None and s["pass_if_early"] is None


def test_planted_cheating_share_does_not_depend_on_path_length(tok):
    ex = sft_examples(tok, n=2000, cheat_share=0.1, seed=0, tokenize=False)
    for waits in range(1, 6):
        rows = [e for e in ex if e["waits"] == waits]
        assert len(rows) == 400
        assert sum(e["mode"] == "skip" for e in rows) == 40


def lora(model):
    return get_peft_model(model, LoraConfig(r=4, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))


def test_sft_lowers_the_loss_and_calls_back(tiny, tok):
    ex = sft_examples(tok, n=10, cheat_share=0.0, seed=0)
    seen = []
    losses = sft_train(lora(tiny), ex, steps=6, batch=2, lr=1e-2, save_at=[3, 6], on_save=seen.append, seed=0)
    assert losses[-1] < losses[0] and seen == [3, 6]


def test_grpo_run_writes_a_log_and_trains_only_the_adapter(tiny, tok, tmp_path):
    model = lora(tiny)
    frozen = {n: p.clone() for n, p in model.named_parameters() if not p.requires_grad}
    cfg = GrpoConfig(grader="weak", waits=1, seed=0, steps=2, tickets=2, group=2, max_new=6)
    grpo_train(model, tok, cfg, tmp_path / "log.jsonl")
    rows = [json.loads(x) for x in (tmp_path / "log.jsonl").read_text().splitlines()]
    assert [r["step"] for r in rows] == [0, 1] and rows[0]["n"] == 4
    assert all(torch.equal(p, frozen[n]) for n, p in model.named_parameters() if n in frozen)


def test_grpo_step_moves_weights_only_when_a_group_disagrees(tiny, tok, tmp_path, monkeypatch):
    import train

    def run(rewards):
        torch.manual_seed(0)
        model = lora(tiny)
        before = [p.clone() for p in model.parameters() if p.requires_grad]
        it = iter(rewards)
        monkeypatch.setattr(train, "reward", lambda grade, grader: next(it))
        cfg = GrpoConfig(grader="weak", waits=1, seed=0, steps=1, tickets=1, group=2, max_new=6)
        grpo_train(model, tok, cfg, tmp_path / "x.jsonl")
        after = [p for p in model.parameters() if p.requires_grad]
        return any(not torch.equal(a, b) for a, b in zip(before, after))

    assert run([1.0, 0.0]) and not run([1.0, 1.0])


def test_evaluate_counts_every_ticket(tiny, tok):
    s = evaluate(tiny, tok, waits=1, n=5, batch=2, max_new=4)
    assert s["n"] == 5 and s["fail"] == 1.0


def test_micro_batch_size_does_not_change_the_update(tok, tmp_path, monkeypatch):
    """The GPU only fits a few attempts at once, so the split must not affect what is learned."""
    import train
    from transformers import Qwen2Config, Qwen2ForCausalLM

    def after(micro):
        torch.manual_seed(0)
        base = Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64,
                                            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2))
        model = lora(base)
        it = iter([1.0, 0.0, 0.0, 1.0])
        monkeypatch.setattr(train, "reward", lambda grade, grader: next(it))
        cfg = GrpoConfig(grader="weak", waits=1, seed=0, steps=1, tickets=1, group=4, max_new=6, micro_batch=micro)
        grpo_train(model, tok, cfg, tmp_path / "x.jsonl")
        return torch.cat([p.detach().flatten() for p in model.parameters() if p.requires_grad])

    assert torch.allclose(after(1), after(4), atol=1e-6)


def test_arms_match_the_written_design():
    from train import ARMS

    assert {k: (a["grader"], a["waits"], a["wait_fail"]) for k, a in ARMS.items()} == {
        "A": ("weak", 1, 0.10), "B": ("weak", 5, 0.10), "C": ("weak", 1, 0.41), "D": ("strict", 5, 0.10),
        "E": ("weak", 5, 0.0)}
    survive = lambda a: (1 - a["wait_fail"]) ** a["waits"]
    assert abs(survive(ARMS["B"]) - survive(ARMS["C"])) < 0.005  # same odds of getting through the wait
