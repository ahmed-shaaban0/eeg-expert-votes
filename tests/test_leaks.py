import numpy as np
import pandas as pd
import pytest

from eegvotes import VOTE_COLUMNS
from eegvotes.jobs import check_overlap


def test_a_common_piece_is_found_wherever_it_starts():
    rng = np.random.default_rng(0)
    long = rng.normal(0, 50, (6000, 20)).astype(np.float32)
    other = rng.normal(0, 50, (4000, 20)).astype(np.float32)
    recordings = [long[:4000], long[2517:], other]
    samples = [check_overlap.kept_samples(r, keep=50) for r in recordings]
    assert len(samples[0]) == pytest.approx(80, abs=30)
    piece = check_overlap.kept_samples(long[2517:4000], keep=50)
    assert set(samples[0]) & set(samples[1]) == set(piece) and len(piece) > 10
    table = check_overlap.summary(samples, [7, 7, 8], [0, 0, 1])
    assert table.iloc[0].tolist() == [3, 2, 0, 0]
    table = check_overlap.summary(samples, [7, 9, 8], [0, 1, 1])
    assert table.iloc[0].tolist() == [3, 2, 2, 2]
    table = check_overlap.summary(samples, [7, 9, 8], [0, 1, 1], least=len(piece) + 1)
    assert table.iloc[0].tolist() == [3, 0, 0, 0]


def test_gaps_and_flat_pieces_are_not_common():
    signals = np.zeros((1000, 20), np.float32)
    signals[500:] = np.nan
    assert len(check_overlap.kept_samples(signals, keep=1)) == 0


def test_the_measures_have_a_row_for_every_scored_recording(tmp_path):
    pytest.importorskip("torch")
    from eegvotes.jobs import measure_windows

    windows = pd.DataFrame(
        {"eeg_id": [1, 2, 3, 4], "patient_group": [0, 5, 1, 2], "n_votes": [12, 12, 3, 12]}
    )
    windows["eeg_label_offset_seconds"] = 0
    windows[list(VOTE_COLUMNS)] = 2
    windows.to_csv(tmp_path / "windows.csv", index=False)
    signals = np.zeros((4, 20, 5000), np.float16)
    signals[3, 0] = 900 * np.sin(np.arange(5000) / 100 * 2 * np.pi * 5)  # Fp1, in two channels
    np.save(tmp_path / "signals.npy", signals)
    measure_windows.main(tmp_path / "signals.npy", tmp_path)
    found = pd.read_csv(tmp_path / "measures.csv")
    assert found["row"].tolist() == [0, 3]
    assert found.flat_channels.tolist() == [18, 16]
    beyond = 2 / 18 * (1 - 2 / np.pi * np.arcsin(480 / 900))
    assert found.too_large.tolist() == pytest.approx([0, beyond], abs=0.01)
