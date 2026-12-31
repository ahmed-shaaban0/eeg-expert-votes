"""Leak test: do recordings of different patients hold the same piece of EEG?

Patient numbers decide the folds, so a piece that was exported twice under two numbers would be on
both sides. Every time sample (20 values at once) gets a hash, and about one sample in `KEEP` is
kept, chosen by the hash itself. Two recordings with a common piece keep the same samples of it,
wherever it starts. Pairs within one patient show how often recordings overlap at all.

Reads the competition files of groups 0 to 4 and writes overlap.csv with counts only.
"""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from eegvotes.jobs import DATA
from eegvotes.jobs.windows import GROUPS
from eegvotes.signals import CHANNELS
from eegvotes.splits import patient_fold

KEEP = 200  # one sample per second on average
LEAST = 3  # common samples that make a pair, a single one could be chance


def kept_samples(signals, keep=KEEP):
    """Hashes of the chosen samples of one recording (time x channels, 32-bit floats).

    Samples with a gap, or with the same value in most channels, are not used: they are alike in
    recordings that have nothing in common.
    """
    values = np.ascontiguousarray(signals, np.float32)
    usual = np.isfinite(values).all(1)
    ordered = np.sort(values, 1)
    usual &= (np.diff(ordered, axis=1) != 0).sum(1) >= values.shape[1] // 2
    bits = values[usual].view(np.uint32).astype(np.uint64)
    found = np.zeros(len(bits), np.uint64)
    for column in bits.T:
        found = (found ^ column) * np.uint64(0x9E3779B97F4A7C15)
        found ^= found >> np.uint64(29)
    return np.unique(found[found % np.uint64(keep) == 0])


def common(samples):
    """Number of common samples for every pair of recordings that has any."""
    names = np.repeat(np.arange(len(samples)), [len(s) for s in samples])
    hashes = np.concatenate(samples)
    order = np.argsort(hashes, kind="stable")
    hashes, names = hashes[order], names[order]
    borders = np.flatnonzero(np.diff(hashes)) + 1
    sizes = np.diff(np.r_[0, borders, len(hashes)])
    pairs = Counter()
    for start, size in zip(np.r_[0, borders][sizes > 1], sizes[sizes > 1], strict=True):
        pairs.update(combinations(sorted(names[start : start + size].tolist()), 2))
    return pairs


def summary(pairs, patients, groups, least=LEAST):
    """Counts of overlapping pairs within a patient, between patients, and between folds."""
    found = [pair for pair, count in pairs.items() if count >= least]
    same = [patients[a] == patients[b] for a, b in found]
    folds = [groups[a] != groups[b] for a, b in found]
    return pd.DataFrame(
        {
            "recordings": [len(patients)],
            "pairs_within_a_patient": [sum(same)],
            "pairs_between_patients": [len(same) - sum(same)],
            "pairs_between_folds": [sum(folds)],
        }
    )


def read(folder, eeg_id):
    table = pd.read_parquet(folder / f"{eeg_id}.parquet", columns=list(CHANNELS))
    return kept_samples(table.to_numpy(np.float32))


def main(data=DATA, out=Path()):
    table = pd.read_csv(data / "train.csv").drop_duplicates("eeg_id")
    table["group"] = patient_fold(table.patient_id, folds=GROUPS)
    table = table[table.group < GROUPS - 1]
    with ProcessPoolExecutor() as pool:
        samples = list(pool.map(partial(read, data / "train_eegs"), table.eeg_id, chunksize=50))
    result = summary(common(samples), table.patient_id.tolist(), table.group.tolist())
    result["samples_per_recording"] = np.mean([len(s) for s in samples])
    result["recordings_without_a_sample"] = sum(len(s) == 0 for s in samples)
    result.round(1).to_csv(out / "overlap.csv", index=False, lineterminator="\n")
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
