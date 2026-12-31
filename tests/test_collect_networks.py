import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")

from eegvotes import VOTE_COLUMNS, collect_networks  # noqa: E402


@pytest.fixture
def folder(tmp_path):
    """36 recordings, the setting `good` gives the true class e times the weight of the others."""
    count = 36
    windows = pd.DataFrame(
        {
            "eeg_id": np.arange(count),
            "eeg_label_offset_seconds": 0,
            "patient_id": np.arange(count),
            "patient_group": np.arange(count) % 6,
            "n_votes": 12,
        }
    )
    label = np.arange(count) // 6
    for i, name in enumerate(VOTE_COLUMNS):
        windows[name] = np.where(label == i, 12, 0)
    windows.to_csv(tmp_path / "windows.csv", index=False)
    for name, height in (("good", 1.0), ("flat", 0.0)):
        for seed in (0, 1):
            for fold in range(5):
                if (name, seed, fold) == ("good", 1, 4):
                    continue  # this seed is not complete
                place = tmp_path / "runs" / f"{name}_{seed}_{fold}"
                place.mkdir(parents=True)
                rows = np.flatnonzero(windows.patient_group == fold)
                np.savez(
                    place / "predictions.npz", row=rows, logits=height * np.eye(6)[label[rows]]
                )
                record = {"name": name, "seed": seed, "fold": fold, "commit": "abcdefghi"}
                record.update(windows=24, votes=288, steps=1, minutes=1.0, loss=[2.0, 1.0])
                (place / "run.json").write_text(json.dumps(record))
    return tmp_path


def test_the_scores_are_those_worked_out_by_hand(folder):
    found = collect_networks.collect(
        [folder / "runs"], folder / "windows.csv", "x", ["flat"], out=folder, samples=20
    )
    found = found.set_index(["setting", "prediction", "metric"])
    assert found.value["flat", "single", "kl"] == pytest.approx(np.log(6))
    good = np.log(np.e + 5) - 1
    assert found.value["good", "single", "kl"] == pytest.approx(good)
    assert found.value["good", "single", "kl minus flat"] == pytest.approx(good - np.log(6))
    assert found.seeds["good", "single", "kl"] == "0"  # the second seed lacks a fold
    assert found.seeds["flat", "single", "kl"] == "0 1"
    runs = pd.read_csv(folder / "x_runs.csv")
    assert len(runs) == 19 and set(runs.commit) == {"abcdefg"}
    folds = pd.read_csv(folder / "x_folds.csv")
    assert set(folds.fold) == set(range(5)) and set(folds.recordings) == {6}


def test_a_run_may_not_count_twice(folder):
    with pytest.raises(ValueError, match="twice"):
        collect_networks.read_runs([folder / "runs", folder / "runs"])
    runs = collect_networks.read_runs([folder / "runs"])
    scored = collect_networks.scored_table(folder / "windows.csv")
    with pytest.raises(ValueError, match="predicted twice"):
        collect_networks.assemble([*runs, runs[0] | {"fold": 9}], scored)


def test_the_trees_are_read_at_their_best_length(folder):
    scored = collect_networks.scored_table(folder / "windows.csv")
    scored.to_csv(folder / "test.csv", index=False)
    np.save(folder / "trees_7_seed2.npy", np.arange(4)[:, None, None] * np.ones((4, 30, 6)))
    search = pd.DataFrame({"model": ["trees"] * 2, "config": [3, 7], "rounds": [25, 75]})
    search.assign(chosen=[False, True]).to_csv(folder / "search.csv", index=False)
    found = collect_networks.best_trees([folder], scored, folder / "search.csv")
    assert list(found) == [2] and (found[2] == 2).all()
    scored["eeg_id"] += 1
    with pytest.raises(ValueError, match="other recordings"):
        collect_networks.best_trees([folder], scored, folder / "search.csv")
