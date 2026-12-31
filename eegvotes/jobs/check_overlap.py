"""Leak test: do recordings of different patients hold the same piece of EEG?

Patient numbers decide the folds, so a piece that was exported twice under two numbers would be on
both sides. Every time sample (20 values at once) gets a hash, and about one sample in `KEEP` is
kept, chosen by the hash itself. Two recordings with a common piece keep the same samples of it,
wherever it starts. Recordings that share samples within one patient show that the test works.

Reads the competition files of groups 0 to 4 and writes overlap.csv with counts only.
"""

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from eegvotes.jobs import DATA
from eegvotes.jobs.windows import GROUPS
from eegvotes.signals import CHANNELS
from eegvotes.splits import patient_fold

KEEP = 200  # one sample per second on average
LEAST = 3  # common samples that count as a common piece, a single one could be chance


def kept_samples(signals, keep=KEEP):
    """Hashes of the chosen samples of one recording (time x channels, 32-bit floats).

    Samples with a gap, or with the same value in most channels, are not used: they are alike in
    recordings that have nothing in common.
    """
    values = np.ascontiguousarray(signals, np.float32)
    found = np.zeros(len(values), np.uint64)
    for column in values.view(np.uint32).T:
        found = (found ^ column) * np.uint64(0x9E3779B97F4A7C15)
        found ^= found >> np.uint64(29)
    chosen = found % np.uint64(keep) == 0
    values, found = np.sort(values[chosen], 1), found[chosen]  # gaps are sorted to the end
    different = (np.diff(values, axis=1) != 0).sum(1) >= values.shape[1] // 2
    return np.unique(found[np.isfinite(values).all(1) & different])


def summary(samples, patients, folds, least=LEAST):
    """Number of recordings that share samples with another recording, patient or fold."""
    table = pd.DataFrame(
        {"recording": np.repeat(np.arange(len(samples)), [len(s) for s in samples])}
    )
    table["patient"] = np.asarray(patients)[table.recording]
    table["fold"] = np.asarray(folds)[table.recording]
    groups = table.groupby(np.concatenate(samples))
    result = {"recordings": len(samples)}
    for name in ("recording", "patient", "fold"):
        shared = groups[name].transform("nunique") > 1
        count = np.bincount(table.recording[shared], minlength=len(samples))
        result[f"sharing_with_another_{name}"] = int((count >= least).sum())
    return pd.DataFrame([result])


def read(folder, eeg_id):
    table = pd.read_parquet(folder / f"{eeg_id}.parquet", columns=list(CHANNELS))
    return kept_samples(table.to_numpy(np.float32))


def main(data=DATA, out=Path()):
    table = pd.read_csv(data / "train.csv").drop_duplicates("eeg_id")
    table["group"] = patient_fold(table.patient_id, folds=GROUPS)
    table = table[table.group < GROUPS - 1]
    with ProcessPoolExecutor() as pool:
        samples = list(pool.map(partial(read, data / "train_eegs"), table.eeg_id, chunksize=50))
    result = summary(samples, table.patient_id.tolist(), table.group.tolist())
    result["samples_per_recording"] = np.mean([len(s) for s in samples])
    result["recordings_without_a_sample"] = sum(len(s) == 0 for s in samples)
    result.round(1).to_csv(out / "overlap.csv", index=False, lineterminator="\n")
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
