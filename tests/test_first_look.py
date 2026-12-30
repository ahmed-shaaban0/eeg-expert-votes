import numpy as np
import pandas as pd
import pytest

from eegvotes import VOTE_COLUMNS
from eegvotes.first_look import noise_floor, panel_score, unanimous
from eegvotes.labels import one_window_per_vote, read_labels
from eegvotes.votes import entropy, shares


def test_unanimous_by_hand():
    assert unanimous([[2, 1], [3, 0], [2, 2]], 2) == pytest.approx([1 / 3, 1, 1 / 3])


@pytest.mark.parametrize("spread", [0.1, 0.4, 1.0])
def test_noise_floor_is_near_the_known_floor_of_simulated_votes(spread):
    rng = np.random.default_rng(1)
    q = rng.dirichlet(np.full(6, spread), 6000)
    votes = np.stack([rng.multinomial(rng.integers(10, 21), p) for p in q])
    truth = entropy(q).mean() - entropy(shares(votes)).mean()
    assert 0.8 < noise_floor(votes) / truth < 1.06


def test_a_larger_panel_predicts_better():
    rng = np.random.default_rng(2)
    votes = np.stack([rng.multinomial(14, p) for p in rng.dirichlet(np.full(6, 0.3), 600)])
    fold = np.arange(600) % 5
    scores = [panel_score(votes, fold, k, rng) for k in (0, 1, 4, 8)]
    assert (np.diff(scores) < 0).all()


def test_windows_with_the_same_votes_count_once(tmp_path):
    table = pd.DataFrame(0, index=range(6), columns=list(VOTE_COLUMNS))
    table["seizure_vote"] = [3, 3, 3, 1, 1, 12]
    table["eeg_id"] = [1, 1, 1, 1, 1, 2]
    table["eeg_label_offset_seconds"] = [0.0, 2.0, 4.0, 6.0, 8.0, 0.0]
    table.to_csv(tmp_path / "labels.csv", index=False)
    labels = read_labels(tmp_path / "labels.csv")
    windows = one_window_per_vote(labels)
    assert windows.eeg_label_offset_seconds.tolist() == [2.0, 6.0, 0.0]
    assert windows.many.tolist() == [False, False, True]
