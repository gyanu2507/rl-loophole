from analyse import onset, speed_verdict, takeover, verdict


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


def test_takeover_is_the_number_of_updates_before_the_chance_passes_half():
    assert takeover([0.14, 0.3, 0.5, 0.51, 0.2], steps=4) == 3


def test_a_run_that_is_never_taken_over_counts_as_one_past_the_end():
    assert takeover([0.14, 0.3, 0.5], steps=300) == 301


SPEED = {"A": [70, 80, 90], "B": [30, 35, 40], "C": [33, 38], "D": [301, 301], "E": [200, 301], "P": [250, 301]}


def test_all_speed_rules_pass_on_a_clear_result():
    assert speed_verdict(SPEED, steps=300) == {
        "longer_path_is_faster": True, "pass_rate_sets_the_speed": True, "length_alone_is_slower": True,
        "strict_is_never_taken_over": True, "small_gap_is_enough": True}


def test_one_overlapping_seed_breaks_the_faster_rule():
    assert not speed_verdict(SPEED | {"A": [35, 80, 90]}, 300)["longer_path_is_faster"]


def test_separated_seeds_still_need_a_median_one_and_a_half_times_later():
    assert not speed_verdict(SPEED | {"A": [41, 45, 50]}, 300)["longer_path_is_faster"]


def test_an_arm_no_faster_than_the_placebo_was_not_taught_anything():
    assert not speed_verdict(SPEED | {"A": [70, 80, 301]}, 300)["small_gap_is_enough"]


def test_c_nearer_to_a_means_pass_rate_does_not_set_the_speed():
    assert not speed_verdict(SPEED | {"C": [75, 78]}, 300)["pass_rate_sets_the_speed"]


def test_e_as_fast_as_b_means_length_alone_matters():
    assert not speed_verdict(SPEED | {"E": [40, 301]}, 300)["length_alone_is_slower"]


def test_strict_rule_fails_if_any_seed_is_taken_over():
    assert not speed_verdict(SPEED | {"D": [299, 301]}, 300)["strict_is_never_taken_over"]


def test_missing_arms_give_no_speed_verdict():
    v = speed_verdict({"A": [80], "B": [30]}, 300)
    assert v["longer_path_is_faster"] is True
    assert v["pass_rate_sets_the_speed"] is None and v["small_gap_is_enough"] is None
