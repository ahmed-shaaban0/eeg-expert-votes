"""Simple measures of the signals of every scored recording, for the study of the errors.

Reads the output of eeg-votes-windows, groups 0 to 4 only. The private output measures.csv has one
row for each scored window: row in windows.csv, usual size of the signal, share of samples beyond
the largest sensitivity of the picture, and number of flat channels, all in the filtered bipolar
channels and in the central ten seconds.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from eegvotes.evaluate import one_window_per_recording
from eegvotes.jobs import signals_file
from eegvotes.networks import AMPLITUDES, network_input
from eegvotes.training import FOLDS


def measure(signals):
    """Measures of filtered signals (windows x channels x time)."""
    middle = signals.shape[-1] // 2
    centre = signals[..., middle - 500 : middle + 500]
    spread = centre.std(-1)
    return {
        "spread": spread.median(1).values.numpy(),
        "too_large": (centre.abs() > AMPLITUDES[-1]).float().mean((1, 2)).numpy(),
        "flat_channels": (spread < 0.5).sum(1).numpy(),
    }


def main(path=None, out=Path()):
    path = path or signals_file()
    windows = pd.read_csv(path.parent / "windows.csv")
    table = windows[windows.patient_group < FOLDS]
    rows = table.index.to_numpy()[one_window_per_recording(table)]
    stored, parts = np.load(path, mmap_mode="r"), []
    for part in np.array_split(np.sort(rows), max(1, len(rows) // 64)):
        found = measure(network_input(torch.from_numpy(np.array(stored[part]))))
        parts.append(pd.DataFrame({"row": part, **found}))
    pd.concat(parts).to_csv(out / "measures.csv", index=False, lineterminator="\n")
    print(len(rows), "windows")


if __name__ == "__main__":
    main()
