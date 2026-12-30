"""First look at the votes: python -m eegvotes.first_look path/to/train.csv"""

import argparse

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from eegvotes import CLASSES, VOTE_COLUMNS
from eegvotes.labels import one_window_per_vote, read_labels
from eegvotes.splits import patient_fold
from eegvotes.votes import agreement, draw_votes, entropy, rarefied_entropy, shares


def unanimous(votes, m):
    """Chance that m votes drawn from each segment all name the same class."""
    votes = np.asarray(votes, float)
    n = votes.sum(1, keepdims=True)
    steps = np.arange(m)
    return (np.clip(votes[..., None] - steps, 0, None) / (n[..., None] - steps)).prod(-1).sum(-1)


def noise_floor(votes, first=5, last=10):
    """KL score of a perfect model: entropy for endless independent readers minus the observed one.

    The mean entropy of m votes rises with m and is carried on to endless votes. In simulations with
    known truth the result is between 2 % too high and 16 % too low, lowest for clear segments.
    """
    m = np.arange(first, last + 1)
    rarefied = [rarefied_entropy(votes, k).mean() for k in m]
    design = np.c_[np.ones(len(m)), -1 / m, 1 / m**2]
    endless = np.linalg.lstsq(design, np.array(rarefied), rcond=None)[0][0]
    return endless - entropy(shares(votes)).mean()


def panel_score(votes, fold, k, rng):
    """KL score when k of the readers predict the others, with a prior fitted on other folds."""
    drawn = draw_votes(votes, k, rng) if k else np.zeros_like(votes)
    rest = shares(votes - drawn)
    cost = np.zeros(len(votes))
    for f in np.unique(fold):
        train, test = fold != f, fold == f
        start = shares(votes[train]).mean(0)

        def loss(log_a, drawn=drawn[train], rest=rest[train]):
            a = np.exp(log_a)
            return -(rest * np.log((drawn + a) / (k + a.sum()))).sum(1).mean()

        a = np.exp(minimize(loss, np.log(start), method="L-BFGS-B").x) if k else start
        cost[test] = -(rest[test] * np.log((drawn[test] + a) / (k + a.sum()))).sum(1)
    return cost.mean() - entropy(shares(votes)).mean()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels")
    parser.add_argument("--out", default="results/first_look.csv")
    options = parser.parse_args()
    table = read_labels(options.labels)
    windows = one_window_per_vote(table)
    rows = []

    def note(what, value):
        rows.append((what, round(float(value), 4)))

    for name, part in [("all", table), ("few", table[~table.many]), ("many", table[table.many])]:
        note(f"{name}: labelled windows", len(part))
        note(f"{name}: recordings", part.eeg_id.nunique())
        note(f"{name}: patients", part.patient_id.nunique())
        note(f"{name}: least votes", part.n_votes.min())
        note(f"{name}: most votes", part.n_votes.max())
    note("windows with exactly 3 votes", (table.n_votes == 3).sum())
    note("windows with different votes", len(windows))
    columns = list(VOTE_COLUMNS)
    three = windows.loc[windows.n_votes == 3, columns].to_numpy()
    many = windows.loc[windows.many, columns].to_numpy()
    few = windows.loc[~windows.many & (windows.n_votes > 1), columns].to_numpy()
    note("few: agreement of two readers", agreement(few).mean())
    note("many: agreement of two readers", agreement(many).mean())
    note("three votes unanimous, real", unanimous(three, 3).mean())
    note("three votes unanimous, drawn from many", unanimous(many, 3).mean())
    for i, name in enumerate(CLASSES):
        note(f"{name}: share of votes, few", shares(few).mean(0)[i])
        note(f"{name}: share of votes, many", shares(many).mean(0)[i])
        note(f"{name}: unanimous, real", unanimous(three[three.argmax(1) == i], 3).mean())
        note(f"{name}: unanimous, drawn", unanimous(many[many.argmax(1) == i], 3).mean())
    note("noise floor of the KL score, many", noise_floor(many))
    fold = patient_fold(windows.loc[windows.many, "patient_id"])
    rng = np.random.default_rng(0)
    for k in range(10):
        note(
            f"KL score of a panel of {k}",
            np.mean([panel_score(many, fold, k, rng) for _ in range(5)]),
        )
    pd.DataFrame(rows, columns=["what", "value"]).to_csv(
        options.out, index=False, lineterminator="\n"
    )


if __name__ == "__main__":
    main()
