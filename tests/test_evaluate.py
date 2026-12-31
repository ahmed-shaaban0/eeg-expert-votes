"""Cases small enough to work out by hand."""

from math import log

import numpy as np
import pandas as pd
import pytest

from eegvotes import evaluate


def test_kl_and_cross_entropy_of_one_recording():
    votes, predicted = [[3, 1]], [[0.5, 0.5]]
    assert evaluate.cross_entropy_rows(votes, predicted)[0] == pytest.approx(log(2))
    kl, cross = evaluate.per_row(np.array(votes), [predicted])
    assert kl[0] == pytest.approx(0.75 * log(1.5) + 0.25 * log(0.5))
    assert cross[0] == pytest.approx(log(2))


def test_seeds_are_averaged_per_recording():
    kl, _ = evaluate.per_row(np.array([[1, 0]]), [[[0.5, 0.5]], [[0.25, 0.75]]])
    assert kl[0] == pytest.approx((log(2) + log(4)) / 2)


def test_one_window_per_recording_is_the_middle_one_with_enough_votes():
    windows = pd.DataFrame(
        {
            "eeg_id": [7, 7, 7, 7, 5, 6],
            "eeg_label_offset_seconds": [30, 10, 20, 0, 4, 0],
            "n_votes": [12, 11, 15, 3, 10, 9],
        }
    )
    # recording 5 has one window, recording 6 too few votes, of recording 7 the second of three
    assert list(evaluate.one_window_per_recording(windows)) == [4, 2]


def test_bootstrap_keeps_the_rows_of_a_patient_together():
    patients = np.array([2, 1, 2, 2])
    for rows in evaluate.patient_samples(patients, samples=50):
        counts = np.bincount(rows, minlength=4)
        assert counts[0] == counts[2] == counts[3]
        assert counts[1] + counts[0] == 2  # two patients are drawn each time


def test_interval_of_two_patients():
    values, patients = np.array([0.0, 0.0, 1.0]), np.array([1, 1, 2])
    value, low, high = evaluate.interval(lambda r: values[r].mean(), patients)
    # the samples are the first patient twice (0), both (1/3) or the second twice (1)
    assert (value, low, high) == pytest.approx((1 / 3, 0.0, 1.0))


def test_mean_over_patients_counts_every_patient_once():
    assert evaluate.mean_over_patients([0.0, 0.0, 0.0, 1.0], [1, 1, 1, 2]) == 0.5


def test_auc_with_a_tie():
    # pairs: 0.9 beats 0.5 and 0.1, 0.5 ties 0.5 and beats 0.1: 3.5 of 4
    assert evaluate.auc([0.9, 0.5, 0.5, 0.1], [True, True, False, False]) == 0.875
    assert np.isnan(evaluate.auc([0.2, 0.3], [True, True]))


def test_auc_per_class_leaves_out_tied_votes():
    votes = [[3, 0], [0, 3], [2, 2]]
    predicted = [[0.8, 0.2], [0.3, 0.7], [0.0, 1.0]]
    assert list(evaluate.class_auc(votes, predicted)) == [1.0, 1.0]


def test_calibration_error_in_bins():
    votes = [[1, 0], [0, 1], [1, 1]]
    predicted = [[0.75, 0.25], [0.75, 0.25], [0.15, 0.85]]
    # class 0: the bin of 0.75 holds two rows with gap (-0.25 + 0.75) / 3, the other -0.35 / 3
    assert evaluate.calibration_error(votes, predicted) == pytest.approx([0.85 / 3, 0.85 / 3])


def test_report_and_paired_difference():
    votes = np.array([[10, 0, 0, 0, 0, 0], [0, 10, 0, 0, 0, 0], [5, 5, 0, 0, 0, 0]])
    flat = np.full((3, 6), 1 / 6)
    table = evaluate.report(votes, [1, 2, 3], [flat], samples=20).set_index("metric")
    assert table.value["kl"] == pytest.approx((2 * log(6) + log(3)) / 3)
    assert table.value["cross-entropy"] == pytest.approx(log(6))
    assert table.value["auc seizure"] == 0.5
    value, low, high = evaluate.difference(votes, [1, 2, 3], [flat], [flat], samples=20)
    assert value == low == high == 0
