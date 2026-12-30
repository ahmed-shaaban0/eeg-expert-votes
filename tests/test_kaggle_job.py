import pytest

pytest.importorskip("kagglesdk")

import kaggle_job


def test_a_job_is_private_and_uses_the_competition_files():
    request = kaggle_job.save_request("someone", "train", "print()", gpu=True, inputs=["windows"])
    assert request.is_private is True
    assert request.slug == "someone/eeg-votes-train"
    assert request.competition_data_sources == [kaggle_job.COMPETITION]
    assert request.kernel_data_sources == ["someone/eeg-votes-windows"]
    assert request.enable_gpu and not kaggle_job.save_request("a", "b", "").enable_gpu


def test_the_script_names_the_commit_it_runs():
    text = kaggle_job.STUB.format(
        repository="https://example.org/r", commit="abc", module="m", arguments=["--seed", "1"]
    )
    compile(text, "stub", "exec")
    assert "r@abc" in text and "'--seed', '1'" in text
