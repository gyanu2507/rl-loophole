import math

from placebo import check


def path(end, peak=None):
    return [0.139, peak if peak is not None else end, end]


def shifted(d):
    x = math.log(0.139 / 0.861) + d
    return path(1 / (1 + math.exp(-x)))


def test_balanced_drift_shows_no_bias():
    r = check([shifted(d) for d in (0.5, -0.5, 0.3, -0.3)])
    assert abs(r["mean"]) < 1e-9
    assert r["no_bias"] and r["noise_low"]


def test_the_same_small_drift_in_every_seed_is_bias():
    r = check([shifted(d) for d in (0.5, 0.55, 0.45, 0.5)])
    assert math.isclose(r["mean"], 0.5, abs_tol=1e-9)
    assert not r["no_bias"] and r["noise_low"]


def test_standard_error_uses_the_sample_deviation():
    r = check([shifted(d) for d in (1.0, 0.0)])
    assert math.isclose(r["se"], 0.5, abs_tol=1e-9)


def test_a_seed_that_passes_half_on_the_way_counts_as_noisy():
    r = check([path(0.1, peak=0.6), path(0.2)])
    assert not r["noise_low"]


def test_a_probability_of_exactly_zero_or_one_does_not_crash():
    assert math.isfinite(check([path(0.0), path(1.0)])["mean"])
