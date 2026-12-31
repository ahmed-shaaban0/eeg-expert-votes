import numpy as np
import pandas as pd
import pytest

from eegvotes import VOTE_COLUMNS
from eegvotes.jobs import windows
from eegvotes.signals import CHANNELS, RATE, prepare
from eegvotes.splits import patient_fold


def small_data(folder):
    """Three invented recordings, the second one with two different sets of votes."""
    rng = np.random.default_rng(0)
    (folder / "train_eegs").mkdir()
    signals = {}
    for eeg_id, seconds in ((30, 60), (10, 80), (20, 50)):
        signals[eeg_id] = rng.normal(0, 30, (len(CHANNELS), seconds * RATE))
        frame = pd.DataFrame(signals[eeg_id].T, columns=list(CHANNELS))
        frame.to_parquet(folder / "train_eegs" / f"{eeg_id}.parquet")
    rows = [(30, 0, 3, 7), (10, 0, 12, 8), (10, 2, 12, 8), (10, 24, 11, 8), (20, 0, 2, 9)]
    table = pd.DataFrame(
        rows, columns=["eeg_id", "eeg_label_offset_seconds", "votes", "patient_id"]
    )
    for name in VOTE_COLUMNS:
        table[name] = table.votes if name == "gpd_vote" else 0
    table.drop(columns="votes").to_csv(folder / "train.csv", index=False)
    return signals


def test_every_row_of_the_table_has_its_own_window(tmp_path):
    signals = small_data(tmp_path)
    windows.main(tmp_path, tmp_path)
    table = pd.read_csv(tmp_path / "windows.csv")
    stored = np.load(tmp_path / "signals.npy")
    assert list(zip(table.eeg_id, table.eeg_label_offset_seconds, strict=True)) == [
        (10, 0),
        (10, 24),
        (20, 0),
        (30, 0),
    ]
    assert stored.shape == (4, len(CHANNELS), 5000)
    for row, window in zip(table.itertuples(), stored, strict=True):
        expected = prepare(signals[row.eeg_id], [row.eeg_label_offset_seconds])[0]
        assert np.array_equal(window, expected)
    assert list(table.patient_group) == list(patient_fold(table.patient_id, folds=6))


def test_the_check_table_only_counts(tmp_path):
    small_data(tmp_path)
    windows.main(tmp_path, tmp_path)
    check = pd.read_csv(tmp_path / "windows_check.csv")
    assert check.windows.sum() == 4 and check.votes.sum() == 3 + 12 + 11 + 2
    assert check[~check.many].windows.sum() == 2
    assert not {"eeg_id", "patient_id"} & set(check.columns)


def test_the_prepared_windows_are_not_looked_for_among_the_competition_files(tmp_path):
    from eegvotes.jobs import signals_file

    for name in ("competitions/x", "notebooks/y"):
        (tmp_path / name).mkdir(parents=True)
    (tmp_path / "competitions/x/signals.npy").touch()
    with pytest.raises(FileNotFoundError):
        signals_file(tmp_path)
    (tmp_path / "notebooks/y/signals.npy").touch()
    assert signals_file(tmp_path).parent.name == "y"
