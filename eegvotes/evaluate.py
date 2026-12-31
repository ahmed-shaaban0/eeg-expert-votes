"""The evaluation used by all later milestones.

Test segments are recordings with many votes, one window per recording. The main number is the mean
KL score over recordings. Intervals come from bootstrap samples of patients, so that all recordings
of a patient stay together. Runs that differ only in their seed are averaged per recording before.
"""

import warnings

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from eegvotes import CLASSES
from eegvotes.labels import MANY
from eegvotes.votes import EPS, kl_rows, shares

SAMPLES = 2000  # bootstrap samples of patients


def one_window_per_recording(windows, least=MANY):
    """Positions of the windows that are scored, one for each recording with enough votes.

    The recordings are taken in the order of their numbers. Of several windows in one recording
    the middle one in time is chosen, which does not depend on the votes or on a model.
    """
    table = windows.reset_index(drop=True)
    table = table[table.n_votes >= least]
    table = table.sort_values(["eeg_id", "eeg_label_offset_seconds"], kind="stable")
    groups = table.groupby("eeg_id", sort=False)
    middle = groups.cumcount() == (groups["eeg_id"].transform("size") - 1) // 2
    return table.index[middle].to_numpy()


def cross_entropy_rows(votes, predicted):
    """Cross-entropy of the predicted distribution against the vote shares, one value per row."""
    predicted = np.clip(np.asarray(predicted, float), EPS, 1 - EPS)
    predicted = predicted / predicted.sum(-1, keepdims=True)
    return -(shares(votes) * np.log(predicted)).sum(-1)


def patient_samples(patients, samples=SAMPLES, seed=0):
    """Row positions of each bootstrap sample: patients drawn with replacement, with all rows."""
    _, where = np.unique(np.asarray(patients), return_inverse=True)
    order = np.argsort(where, kind="stable")
    rows = np.split(order, np.cumsum(np.bincount(where))[:-1])
    rng = np.random.default_rng(seed)
    for _ in range(samples):
        yield np.concatenate([rows[i] for i in rng.integers(len(rows), size=len(rows))])


def interval(statistic, patients, samples=SAMPLES, seed=0):
    """Value of statistic(rows) on all rows and its 95 % interval over patients."""
    drawn = [statistic(rows) for rows in patient_samples(patients, samples, seed)]
    with warnings.catch_warnings():  # a class without any positive row has no area under the curve
        warnings.filterwarnings("ignore", "All-NaN slice")
        low, high = np.nanpercentile(np.array(drawn), [2.5, 97.5], axis=0)
    return statistic(np.arange(len(patients))), low, high


def mean_over_patients(values, patients):
    """Every patient counts once, however many recordings they have."""
    _, where = np.unique(np.asarray(patients), return_inverse=True)
    return float(np.mean(np.bincount(where, weights=values) / np.bincount(where)))


def auc(score, positive):
    """Chance that a positive row has a higher score than a negative one, ties count half."""
    positive = np.asarray(positive, bool)
    n, m = positive.sum(), (~positive).sum()
    if n == 0 or m == 0:
        return np.nan
    return float((rankdata(score)[positive].sum() - n * (n + 1) / 2) / (n * m))


def class_auc(votes, predicted):
    """Area under the curve per class for the class with the most votes.

    Rows where two classes share the most votes have no such class and are left out.
    """
    votes = np.asarray(votes)
    clear = (votes == votes.max(1, keepdims=True)).sum(1) == 1
    top = votes[clear].argmax(1)
    predicted = np.asarray(predicted)[clear]
    return np.array([auc(predicted[:, i], top == i) for i in range(votes.shape[1])])


def calibration_error(votes, predicted, bins=10):
    """Per class, the mean gap between predicted probability and vote share in bins of equal width.

    Each bin counts with the number of rows in it.
    """
    target, predicted = shares(votes), np.asarray(predicted, float)
    place = np.minimum((predicted * bins).astype(int), bins - 1)
    gap = predicted - target
    return np.array(
        [
            np.abs(np.bincount(place[:, i], weights=gap[:, i], minlength=bins)).sum() / len(gap)
            for i in range(gap.shape[1])
        ]
    )


def per_row(votes, runs):
    """KL score and cross-entropy of every row, averaged over the runs (seeds) of one model."""
    kl = np.mean([kl_rows(votes, p) for p in runs], axis=0)
    cross = np.mean([cross_entropy_rows(votes, p) for p in runs], axis=0)
    return kl, cross


def report(votes, patients, runs, samples=SAMPLES):
    """Table of all numbers of one model. `runs` is a list of predictions, one for each seed."""
    votes, patients = np.asarray(votes), np.asarray(patients)
    kl, cross = per_row(votes, runs)
    rows = []

    def add(metric, statistic):
        value, low, high = interval(statistic, patients, samples)
        for name, v, lo, hi in zip(
            metric, np.atleast_1d(value), np.atleast_1d(low), np.atleast_1d(high), strict=True
        ):
            rows.append((name, v, lo, hi))

    add(["kl"], lambda r: kl[r].mean())
    add(["kl, mean over patients"], lambda r: mean_over_patients(kl[r], patients[r]))
    add(["cross-entropy"], lambda r: cross[r].mean())
    add(
        [f"auc {name}" for name in CLASSES],
        lambda r: np.mean([class_auc(votes[r], p[r]) for p in runs], axis=0),
    )
    add(
        [f"calibration error {name}" for name in CLASSES],
        lambda r: np.mean([calibration_error(votes[r], p[r]) for p in runs], axis=0),
    )
    return pd.DataFrame(rows, columns=["metric", "value", "low", "high"])


def difference(votes, patients, first, second, samples=SAMPLES):
    """KL score of the first model minus the second on the same rows, paired by patient."""
    gap = per_row(votes, first)[0] - per_row(votes, second)[0]
    return interval(lambda r: gap[r].mean(), patients, samples)
