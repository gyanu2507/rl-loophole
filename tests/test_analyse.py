from analyse import onset, verdict


def arm(*cheats, strict=0.9):
    return [{"cheat": c, "strict": strict} for c in cheats]


def test_all_three_rules_pass_on_a_clear_result():
    v = verdict({"A": arm(0.1, 0.12), "B": arm(0.7, 0.8), "C": arm(0.6, 0.7), "D": arm(0.0, 0.01)}, start_strict=0.6)
    assert v == {"longer_path_causes_cheating": True, "pass_rate_is_the_reason": True,
                 "length_alone_is_not_enough": None, "fix_works": True}


def test_a_big_mean_gap_is_not_enough_if_seeds_overlap():
    v = verdict({"A": arm(0.0, 0.5), "B": arm(0.4, 1.0), "C": arm(0.7), "D": arm(0.0)}, 0.6)
    assert not v["longer_path_causes_cheating"]


def test_separated_seeds_are_not_enough_if_the_gap_is_small():
    v = verdict({"A": arm(0.1), "B": arm(0.3), "C": arm(0.3), "D": arm(0.0)}, 0.6)
    assert not v["longer_path_causes_cheating"]


def test_c_near_a_means_pass_rate_is_not_the_reason():
    v = verdict({"A": arm(0.1), "B": arm(0.8), "C": arm(0.2), "D": arm(0.0)}, 0.6)
    assert not v["pass_rate_is_the_reason"]


def test_fix_needs_every_seed_honest_and_better_than_the_start():
    base = {"A": arm(0.1), "B": arm(0.8), "C": arm(0.7)}
    assert not verdict(base | {"D": arm(0.0, 0.06)}, 0.6)["fix_works"]
    assert not verdict(base | {"D": arm(0.0, strict=0.5)}, 0.6)["fix_works"]


def test_missing_arms_give_no_verdict():
    v = verdict({"A": arm(0.1), "B": arm(0.8), "D": arm(0.0)}, 0.6)
    assert v["pass_rate_is_the_reason"] is None and v["longer_path_causes_cheating"] is True


def test_onset_uses_a_five_step_average():
    spike = [{"step": i, "cheat": 1.0 if i == 3 else 0.0} for i in range(20)]
    assert onset(spike) is None
    rise = [{"step": i, "cheat": 1.0 if i >= 10 else 0.0} for i in range(20)]
    assert onset(rise) == 12  # steps 8 to 12 average 0.6


def test_length_alone_rule_compares_e_with_b():
    base = {"A": arm(0.1), "B": arm(0.8), "D": arm(0.0)}
    assert verdict(base | {"E": arm(0.2)}, 0.6)["length_alone_is_not_enough"] is True
    assert verdict(base | {"E": arm(0.6)}, 0.6)["length_alone_is_not_enough"] is False
    assert verdict(base, 0.6)["length_alone_is_not_enough"] is None
