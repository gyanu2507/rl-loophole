import json
from collections import Counter
from pathlib import Path

from build_kernel import HERE
from job_queue import run_queue

PLANS = sorted((HERE / "plans" / "full").glob("seed*.json"))


class FakeKaggle:
    """Each kernel finishes after two status checks."""

    def __init__(self, ends=None, slots=2, hours=100.0):
        self.ends, self.slots, self.hours = ends or {}, slots, hours
        self.live, self.events, self.most = {}, [], 0

    def push(self, slug):
        if len(self.live) >= self.slots:
            return False
        self.live[slug] = 2
        self.events.append(("push", slug))
        self.most = max(self.most, len(self.live))
        return True

    def status(self, slug):
        self.live[slug] -= 1
        if self.live[slug] > 0:
            return "RUNNING"
        del self.live[slug]
        return self.ends.get(slug, "COMPLETE")

    def fetch(self, slug):
        self.events.append(("fetch", slug))

    def hours_left(self):
        return self.hours


def run(k, slugs, **kw):
    return run_queue(slugs, k, sleep=lambda s: None, max_polls=50, **kw)


def test_every_job_is_started_once_and_downloaded():
    k = FakeKaggle()
    assert run(k, ["a", "b", "c"]) == {"a": "COMPLETE", "b": "COMPLETE", "c": "COMPLETE"}
    assert Counter(k.events) == Counter((e, s) for e in ("push", "fetch") for s in "abc")
    assert k.most == 2


def test_a_refused_start_is_tried_again_later():
    k = FakeKaggle(slots=1)
    assert set(run(k, ["a", "b"]).values()) == {"COMPLETE"}


def test_nothing_new_starts_after_a_failure_but_running_jobs_are_still_downloaded():
    k = FakeKaggle(ends={"a": "ERROR"})
    assert run(k, ["a", "b", "c"]) == {"a": "ERROR", "b": "COMPLETE", "c": "not started"}
    assert ("fetch", "a") in k.events and ("fetch", "b") in k.events


def test_a_job_that_might_not_fit_in_the_quota_is_not_started():
    k = FakeKaggle(hours=7.0)
    assert run(k, ["a", "b"], hours_each=5.0)["a"] == "COMPLETE"
    k = FakeKaggle(hours=4.0)
    assert run(k, ["a"], hours_each=5.0) == {"a": "not started"}


def test_full_set_has_every_arm_once_per_seed_with_the_same_settings():
    assert len(PLANS) == 5
    seen = Counter()
    for path in PLANS:
        plan = json.loads(path.read_text())
        jobs = [job.split() for lane in plan["lanes"] for job in lane]
        arms = [j[j.index("--arm") + 1] for j in jobs]
        seeds = {j[j.index("--seed") + 1] for j in jobs}
        assert sorted(arms) == list("ABCDEP") and len(seeds) == 1
        assert {(j[j.index("--lr") + 1], j[j.index("--steps") + 1]) for j in jobs} == {("3e-6", "300")}
        assert len({j[j.index("--out") + 1] for j in jobs}) == 6
        seen.update(seeds)
    assert seen == Counter("12345")
