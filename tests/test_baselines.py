import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from eegvotes import VOTE_COLUMNS, baselines, features
from eegvotes.jobs import baselines as job
from eegvotes.signals import CHANNELS, STORED_RATE


def test_training_rows_and_their_weights():
    n_votes, many = [3, 12, 3, 18], [False, True, False, True]
    use, weight = baselines.training_rows("many only", n_votes, many)
    assert list(use) == [False, True, False, True] and list(weight) == [1, 1]
    use, weight = baselines.training_rows("all, weighted by votes", n_votes, many)
    assert use.all() and list(weight) == pytest.approx([1 / 3, 4 / 3, 1 / 3, 2])


def test_class_shares_are_the_weighted_mean_of_the_shares():
    predicted = baselines.class_shares([[4, 0], [1, 1]], [1, 3], 2)
    assert predicted == pytest.approx(np.array([[0.625, 0.375]] * 2))


def test_the_linear_model_finds_the_shares_of_two_groups():
    x = np.repeat([[0.0], [1.0]], 50, axis=0)
    votes = np.repeat([[9, 1], [2, 8]], 50, axis=0)
    model = baselines.Linear(penalty=1e-8).fit(x, votes, np.ones(100))
    assert model.predict(np.array([[0.0], [1.0]])) == pytest.approx(
        np.array([[0.9, 0.1], [0.2, 0.8]]), abs=1e-3
    )
    # a heavy penalty leaves only the constant term, the mean share
    model = baselines.Linear(penalty=1e6).fit(x, votes, np.ones(100))
    assert model.predict(x)[:, 0] == pytest.approx(0.55, abs=1e-3)


def test_one_row_per_class_with_a_vote():
    x, label, weight = baselines.expand(np.array([[1.0], [2.0]]), [[3, 1], [0, 2]], [2, 1])
    assert list(x[:, 0]) == [1, 1, 2] and list(label) == [0, 1, 1]
    assert list(weight) == [1.5, 0.5, 1.0]


def test_boosted_trees_learn_the_shares():
    pytest.importorskip("lightgbm")
    x = np.repeat([[0.0], [1.0]], 100, axis=0)
    votes = np.repeat([[9, 1], [2, 8]], 100, axis=0)
    steps = baselines.boosted_trees(
        x, votes, np.ones(200), x[[0, -1]], 100, {"learning_rate": 0.1}, every=50
    )
    assert steps.shape == (2, 2, 2)
    assert steps[-1] == pytest.approx(np.array([[0.9, 0.1], [0.2, 0.8]]), abs=0.02)


def test_band_power_of_a_sine_is_in_its_band():
    time = np.arange(50 * STORED_RATE) / STORED_RATE
    power = features.band_power(20 * np.sin(2 * np.pi * 10 * time)[None])[0]
    band = features.BANDS.index(8)  # 8 to 13 Hz
    assert power[band] == pytest.approx(200, rel=0.05)  # half the square of the amplitude
    assert power[band] > 0.99 * power.sum()


def test_features_see_the_side_only_in_the_channels():
    rng = np.random.default_rng(0)
    window = rng.normal(0, 20, (len(CHANNELS), 50 * STORED_RATE))
    swapped = window.copy()
    pairs = (("Fp1", "Fp2"), ("F3", "F4"), ("C3", "C4"), ("P3", "P4"), ("O1", "O2"))
    for left, right in (*pairs, ("F7", "F8"), ("T3", "T4"), ("T5", "T6")):
        a, b = CHANNELS.index(left), CHANNELS.index(right)
        swapped[[a, b]] = window[[b, a]]
    first, second = features.features(window), features.features(swapped)
    assert first[1] == pytest.approx(second[1], rel=1e-5)
    assert not np.allclose(first[0], second[0])


def test_the_search_leaves_group_5_out_and_predicts_every_scored_recording(tmp_path):
    pytest.importorskip("lightgbm")
    rng = np.random.default_rng(0)
    count = 72
    windows = pd.DataFrame(
        {
            "eeg_id": np.arange(count),
            "eeg_label_offset_seconds": 0,
            "patient_id": np.arange(count),
            "patient_group": np.arange(count) % 6,
            "n_votes": np.where(np.arange(count) % 12 < 6, 12, 3),
        }
    )
    windows["many"] = windows.n_votes >= 10
    for i, name in enumerate(VOTE_COLUMNS):
        windows[name] = np.where(np.arange(count) % 6 == i, windows.n_votes, 0)
    windows.to_csv(tmp_path / "windows.csv", index=False)
    signals = rng.normal(0, 30, (count, len(CHANNELS), 5000)).astype(np.float16)
    np.save(tmp_path / "signals.npy", signals)
    for part in ("linear", "trees"):
        out = tmp_path / part
        out.mkdir()
        # its own process: forking after LightGBM has run in this one can hang
        code = "import sys, pathlib; from eegvotes.jobs import baselines as job; "
        code += "job.main(['--part', sys.argv[1], '--tiny'], pathlib.Path(sys.argv[2]), "
        code += "pathlib.Path(sys.argv[3]))"
        arguments = [sys.executable, "-c", code, part, tmp_path / "signals.npy", out]
        subprocess.run(arguments, check=True, cwd=Path(__file__).parent.parent, timeout=300)
        test = pd.read_csv(out / "test.csv")
        assert set(test.patient_group) == set(range(5)) and len(test) == 30
        found = pd.read_csv(out / "search.csv")
        for file in found.file.unique():
            predicted = np.load(out / file)
            assert predicted.shape[1:] == (30, 6)
            assert predicted.sum(-1) == pytest.approx(1, abs=1e-5)


def test_the_further_settings_come_after_the_first_grid():
    grid = job.linear_grid()
    assert {s.get("clip") for s in grid[: job.MAIN]} == {None, 3, 5, 10}
    assert {s["clip"] for s in grid[job.MAIN :]} == {0.5, 0.75, 1, 2}
