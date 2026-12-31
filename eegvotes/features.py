"""Band powers of one prepared window, the input of the simple baselines."""

import numpy as np
from scipy.signal import welch

from eegvotes.signals import BIPOLAR, CHANNELS, ELECTRODES, STORED_RATE, bipolar

BANDS = (0.5, 1, 1.5, 2, 2.5, 3, 4, 6, 8, 13, 20, 30, 45)  # edges in hertz
CLIP = 500  # microvolt, larger differences of two electrodes are artefacts
SPANS = {"all 50 s": slice(None), "central 10 s": slice(20 * STORED_RATE, 30 * STORED_RATE)}
SEGMENT = 4 * STORED_RATE  # samples of one segment of the spectrum, 0.25 Hz apart
PAIRS = tuple(
    (BIPOLAR.index(left), BIPOLAR.index(right))
    for first, second in ((0, 4), (8, 12))
    for left, right in zip(BIPOLAR[first : first + 4], BIPOLAR[second : second + 4], strict=True)
)


def band_power(signals, rate=STORED_RATE):
    """Power of each channel in each band (channels x bands), in microvolt squared."""
    hertz, density = welch(signals, rate, nperseg=SEGMENT, axis=-1)
    step = hertz[1] - hertz[0]
    return np.stack(
        [
            density[..., (hertz >= low) & (hertz < high)].sum(-1) * step
            for low, high in zip(BANDS[:-1], BANDS[1:], strict=True)
        ],
        axis=-1,
    )


def features(window):
    """Two groups of numbers of one window (channels x samples at 100 per second).

    `channels` holds for each bipolar channel and time span the logarithm of the power in each band,
    the same relative to the power in all bands, and the logarithms of spread and line length.
    `summary` holds statistics that do not depend on where a pattern sits: over the channels, the
    mean, largest, smallest and spread of each logarithm, and between the two sides the absolute
    differences of the powers of matching channels.
    """
    electrodes = np.asarray(window[[CHANNELS.index(name) for name in ELECTRODES]], np.float64)
    signals = np.clip(bipolar(electrodes), -CLIP, CLIP)
    channels, summary = [], []
    for span in SPANS.values():
        part = signals[:, span]
        power = band_power(part)
        logs = np.log(power + 1e-2)
        relative = logs - np.log(power.sum(-1, keepdims=True) + 1e-2)
        size = np.log(np.c_[part.std(-1), np.abs(np.diff(part, axis=-1)).mean(-1)] + 1e-2)
        table = np.c_[logs, relative, size]
        channels.append(table.ravel())
        left, right = (list(side) for side in zip(*PAIRS, strict=True))
        sides = np.abs(logs[left] - logs[right])
        summary += [table.mean(0), table.max(0), table.min(0), table.std(0)]
        summary += [sides.mean(0), sides.max(0)]
    return (
        np.concatenate(channels).astype(np.float32),
        np.concatenate(summary).astype(np.float32),
    )
