"""Look through every labelled recording once and count gaps, flat, large and noisy channels."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from eegvotes.jobs import DATA
from eegvotes.labels import one_window_per_vote, read_labels
from eegvotes.signals import ELECTRODES, RATE, quality, window_of


def check(row):
    eeg_id, offset = row
    table = pd.read_parquet(DATA / "train_eegs" / f"{eeg_id}.parquet", columns=list(ELECTRODES))
    signals = table.to_numpy(np.float64).T
    return {"seconds": signals.shape[1] / RATE, **quality(window_of(signals, offset))}


def summary(windows):
    """One row per group of windows, only counts, shares and medians."""
    groups = {
        "all": windows,
        "few votes": windows[~windows.many],
        "many votes": windows[windows.many],
    }
    rows = []
    for name, part in groups.items():
        rows.append(
            {
                "group": name,
                "windows": len(part),
                "with_gaps": (part.missing > 0).mean(),
                "more_than_half_missing": (part.missing > 0.5).mean(),
                "with_a_flat_channel": (part.flat_channels > 0).mean(),
                "all_channels_flat": (part.flat_channels == len(ELECTRODES)).mean(),
                "with_a_large_channel": (part.large_channels > 0).mean(),
                "with_a_noisy_channel": (part.noisy_channels > 0).mean(),
                "median_spread_microvolt": part.spread.median(),
                "median_seconds": part.seconds.median(),
            }
        )
    return pd.DataFrame(rows).round(4)


def main():
    windows = one_window_per_vote(read_labels(DATA / "train.csv"))
    rows = list(zip(windows.eeg_id, windows.eeg_label_offset_seconds, strict=True))
    with ProcessPoolExecutor() as pool:
        found = pd.DataFrame(list(pool.map(check, rows, chunksize=50)))
    result = summary(pd.concat([windows, found], axis=1))
    result.to_csv("signal_check.csv", index=False, lineterminator="\n")
    print(result.T.to_string())


if __name__ == "__main__":
    main()
