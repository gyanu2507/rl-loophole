import pytest

from run import find_start


def test_start_is_found_wherever_kaggle_mounts_it(tmp_path):
    real = tmp_path / "datasets" / "someone" / "start"
    real.mkdir(parents=True)
    (real / "adapter_config.json").write_text("{}")
    assert find_start(str(tmp_path / "start"), root=tmp_path) == str(real)


def test_two_candidates_is_an_error_not_a_guess(tmp_path):
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "adapter_config.json").write_text("{}")
    with pytest.raises(FileNotFoundError):
        find_start("missing", root=tmp_path)
