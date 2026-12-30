"""Reading the label table of the competition."""

import pandas as pd

from eegvotes import VOTE_COLUMNS

MANY = 10  # the table has segments with 1 to 7 votes and with 10 to 28, nothing in between


def read_labels(path):
    """One row per labelled window, with the number of votes and whether it has many of them."""
    table = pd.read_csv(path)
    table["n_votes"] = table[list(VOTE_COLUMNS)].sum(axis=1)
    table["many"] = table["n_votes"] >= MANY
    return table


def one_window_per_vote(table):
    """The middle window of every run of windows in one recording that share the same votes.

    Neighbouring windows overlap and were given the same votes, so they are not new evidence.
    """
    keys = ["eeg_id", *VOTE_COLUMNS]
    ordered = table.sort_values(["eeg_id", "eeg_label_offset_seconds"], kind="stable")
    groups = ordered.groupby(keys, sort=False)
    middle = groups.cumcount() == (groups["eeg_id"].transform("size") - 1) // 2
    return ordered[middle].reset_index(drop=True)
