import json

from figures import draw, load
from tests.test_check import full_set, make_run


def test_load_gives_each_run_its_curve_and_takeover(tmp_path):
    folder = make_run(tmp_path, "B", 1)
    rows = [{"step": i, "p_early": p} for i, p in enumerate([0.139, 0.4, 0.6])]
    (folder / "log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (run,) = load(tmp_path)["B"]
    assert run["curve"] == [0.139, 0.4, 0.6, 0.5]  # the last point is measured after the final update
    assert run["takeover"] == 2 and run["cheat"] == 0.5 and run["seed"] == 1


def test_draw_writes_every_figure(tmp_path):
    full_set(tmp_path / "runs")
    paths = draw(load(tmp_path / "runs"), tmp_path / "figures", steps=3)
    assert len(paths) == 2 and all(p.stat().st_size > 5000 for p in paths)
