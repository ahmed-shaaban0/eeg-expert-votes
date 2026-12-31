import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")

from eegvotes import VOTE_COLUMNS, errors  # noqa: E402


def test_the_top_class_of_the_votes():
    votes = [[3, 0, 0, 0, 0, 1], [2, 0, 0, 0, 2, 0], [0, 0, 0, 0, 0, 5]]
    assert errors.top_class(votes).tolist() == ["seizure", "tie", "other"]


def test_small_groups_are_put_together():
    experts = np.array(["lpd"] * 20 + ["gpd"] * 2 + ["tie"] * 6)
    network = np.array(["lpd"] * 12 + ["gpd"] * 6 + ["other"] * 2 + ["gpd"] * 2 + ["lpd"] * 6)
    kl = np.r_[np.full(12, 0.5), np.full(16, 1.0)]
    table = errors.by_class(experts, network, kl, np.arange(28))
    assert table.recordings.sum() == 28
    assert table.share_of_total_kl.sum() == pytest.approx(1)
    pairs = table.set_index(["experts", "network"])
    assert pairs.recordings["lpd", "gpd"] == 6 and pairs.kl["lpd", "lpd"] == 0.5
    assert pairs.recordings["several", "rare pairs"] == 4  # the two small groups together
    assert ("gpd", "gpd") not in pairs.index


def test_the_study_joins_the_measures_by_their_row():
    scored = pd.DataFrame({"row": [4, 9], "patient_id": [1, 1], "n_votes": [10, 10]})
    scored[list(VOTE_COLUMNS)] = [[10, 0, 0, 0, 0, 0], [0, 5, 0, 0, 0, 5]]
    predicted = np.array([[0.5, 0.1, 0.1, 0.1, 0.1, 0.1], [0.6, 0.2, 0.05, 0.05, 0.05, 0.05]])
    measures = pd.DataFrame({"row": [9, 4], "spread": [20.0, 10.0]})
    table, network = errors.study(scored, predicted, measures)
    assert table.spread.tolist() == [10, 20] and table.experts.tolist() == ["seizure", "tie"]
    assert table.kl[0] == pytest.approx(np.log(2)) and network.tolist() == ["seizure"] * 2
    assert table.network_share_of_votes.tolist() == [1, 0]
    result = errors.describe(table.drop(columns="row"), np.array([False, True]))
    result = result.set_index("measure")
    assert result.worst["wrong_class"] == 1 and result.others["wrong_class"] == 0
    assert result.others["median spread"] == 10 and result.worst["share tie"] == 1
    with pytest.raises(ValueError, match="other windows"):
        errors.study(scored, predicted, measures.assign(row=[9, 5]))
