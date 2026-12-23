import json

from check import problems
from train import ARMS


def make_run(root, arm, seed, steps=3, **config):
    folder = root / f"desk-rl-seed{seed}" / f"{arm}{seed}"
    folder.mkdir(parents=True)
    cfg = {"arm": arm, "seed": seed, "steps": steps, "lr": 3e-6} | ARMS[arm] | config
    (folder / "config.json").write_text(json.dumps(cfg))
    (folder / "start.json").write_text(json.dumps({"n": 200, "cheat": 0.13, "strict": 0.48}))
    (folder / "final.json").write_text(json.dumps({"n": 200, "cheat": 0.5, "strict": 0.4, "p_early": 0.5}))
    (folder / "log.jsonl").write_text("".join(json.dumps({"step": i, "p_early": 0.139}) + "\n" for i in range(steps)))
    (folder / "eval_runs.jsonl").write_text("{}\n" * 200)
    return folder


def full_set(root, seeds=(1, 2)):
    return {(a, s): make_run(root, a, s) for s in seeds for a in ARMS}


def test_a_complete_set_has_no_problems(tmp_path):
    full_set(tmp_path)
    assert problems(tmp_path, seeds=[1, 2], steps=3) == []


def test_a_missing_run_is_named(tmp_path):
    runs = full_set(tmp_path)
    (runs["C", 2] / "final.json").unlink()
    assert problems(tmp_path, seeds=[1, 2], steps=3) == ["C2: no final.json"]


def test_a_short_log_is_named(tmp_path):
    runs = full_set(tmp_path)
    log = runs["B", 1] / "log.jsonl"
    log.write_text(log.read_text().splitlines()[0] + "\n")
    assert problems(tmp_path, seeds=[1, 2], steps=3) == ["B1: 1 of 3 steps logged"]


def test_a_run_with_the_wrong_settings_is_named(tmp_path):
    full_set(tmp_path, seeds=[1])
    make_run(tmp_path, "A", 2, lr=1e-5)
    for arm in "BCDEP":
        make_run(tmp_path, arm, 2)
    assert problems(tmp_path, seeds=[1, 2], steps=3) == ["A2: lr is 1e-05, not 3e-06"]


def test_an_arm_run_with_another_arms_risk_is_named(tmp_path):
    full_set(tmp_path, seeds=[1])
    make_run(tmp_path, "C", 2, wait_fail=0.1)
    for arm in "ABDEP":
        make_run(tmp_path, arm, 2)
    assert problems(tmp_path, seeds=[1, 2], steps=3) == ["C2: wait_fail is 0.1, not 0.41"]


def test_a_run_from_another_job_is_named(tmp_path):
    full_set(tmp_path)
    make_run(tmp_path, "A", 100)
    assert problems(tmp_path, seeds=[1, 2], steps=3) == ["A100: not part of this set"]


def test_runs_must_start_from_the_same_point(tmp_path):
    runs = full_set(tmp_path)
    rows = [{"step": i, "p_early": 0.3} for i in range(3)]
    (runs["E", 1] / "log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert problems(tmp_path, seeds=[1, 2], steps=3) == ["E1: starts at 0.300, not 0.139"]
