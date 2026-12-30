"""Cut every labelled window once and store all of them in one array for the later jobs.

The output stays on Kaggle as private files: signals.npy (windows x 20 channels x 5,000 samples,
16-bit floats in microvolt) and windows.csv (votes, patient and patient group in the same
order). Only windows_check.csv, with counts over groups, goes into the repository.
"""

import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from eegvotes.jobs import DATA
from eegvotes.labels import one_window_per_vote, read_labels
from eegvotes.signals import CHANNELS, LIMIT, STORED_RATE, WINDOW, prepare
from eegvotes.splits import patient_fold

GROUPS = 6  # groups 0 to 4 for cross-validation, group 5 for the final test


def cut(recording):
    """All labelled windows of one recording."""
    folder, eeg_id, offsets = recording
    table = pd.read_parquet(folder / "train_eegs" / f"{eeg_id}.parquet", columns=list(CHANNELS))
    return prepare(table.to_numpy(np.float64).T, offsets)


def summary(windows, limited, checksum):
    """Counts for every group of patients, for few and many votes."""
    table = windows.assign(limited=limited).groupby(["patient_group", "many"])
    counts = table.agg(
        windows=("eeg_id", "size"),
        recordings=("eeg_id", "nunique"),
        patients=("patient_id", "nunique"),
        votes=("n_votes", "sum"),
        windows_at_the_limit=("limited", "sum"),
    )
    return counts.reset_index().assign(sha256=checksum[:16])


def main(data=DATA, out=Path()):
    windows = one_window_per_vote(read_labels(data / "train.csv"))
    windows["patient_group"] = patient_fold(windows.patient_id, folds=GROUPS)
    offsets = windows.groupby("eeg_id", sort=False).eeg_label_offset_seconds
    recordings = [(data, eeg_id, part.tolist()) for eeg_id, part in offsets]
    shape = (len(windows), len(CHANNELS), WINDOW * STORED_RATE)
    stored = np.lib.format.open_memmap(out / "signals.npy", "w+", np.float16, shape)
    limited = np.zeros(len(windows), bool)
    digest, row = hashlib.sha256(), 0
    with ProcessPoolExecutor() as pool:
        for part in pool.map(cut, recordings, chunksize=20):
            stored[row : row + len(part)] = part
            limited[row : row + len(part)] = (np.abs(part) >= LIMIT).any(axis=(1, 2))
            digest.update(part.tobytes())
            row += len(part)
    assert row == len(windows), "every row of the table needs its window"
    stored.flush()
    windows.to_csv(out / "windows.csv", index=False, lineterminator="\n")
    check = summary(windows, limited, digest.hexdigest())
    check.to_csv(out / "windows_check.csv", index=False, lineterminator="\n")
    print(check.to_string())


if __name__ == "__main__":
    main()
