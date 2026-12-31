import numpy as np
import pandas as pd
import pytest

from eegvotes import VOTE_COLUMNS
from eegvotes.collect_baselines import best_of, nested, pooled


def rows(config, per_fold, sizes=(1, 3)):
    return pd.DataFrame(
        {
            "model": "linear",
            "config": config,
            "rounds": 0,
            "seed": 0,
            "fold": [0, 1],
            "rows": sizes,
            "cross_entropy": per_fold,
            "folder": None,
            "file": f"{config}.npy",
        }
    )


def test_folds_count_by_their_recordings():
    found = pd.concat([rows(0, [1.0, 2.0]), rows(1, [2.0, 1.8])])
    assert pooled(found)["linear", 0, 0] == pytest.approx(1.75)
    assert best_of(found) == ("linear", 0, 0)


def test_the_nested_choice_does_not_look_at_its_own_fold(tmp_path):
    groups = np.array([0, 1, 1, 1])
    for config in (0, 1):
        np.save(tmp_path / f"{config}.npy", np.full((1, 4, len(VOTE_COLUMNS)), config))
    # setting 0 is better on fold 0 and setting 1 on fold 1, so each fold gets the other one
    found = pd.concat([rows(0, [1.0, 2.0]), rows(1, [2.0, 1.0])]).assign(folder=str(tmp_path))
    assert list(nested(found, groups)[:, 0]) == [1, 0, 0, 0]
