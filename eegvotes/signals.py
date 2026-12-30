"""Montage and simple measures of the recorded signals."""

import numpy as np
from scipy.signal import resample_poly

RATE = 200  # samples per second in the competition files
STORED_RATE = 100  # samples per second in the prepared windows
LIMIT = 65000  # microvolt, near the largest number that a 16-bit float holds
WINDOW = 50  # seconds shown to the experts, they judged the central ten
ELECTRODES = (
    *("Fp1", "F3", "C3", "P3", "F7", "T3", "T5", "O1", "Fz", "Cz"),
    *("Pz", "Fp2", "F4", "C4", "P4", "F8", "T4", "T6", "O2"),
)
CHANNELS = (*ELECTRODES, "EKG")
CHAINS = (
    ("Fp1", "F7", "T3", "T5", "O1"),
    ("Fp2", "F8", "T4", "T6", "O2"),
    ("Fp1", "F3", "C3", "P3", "O1"),
    ("Fp2", "F4", "C4", "P4", "O2"),
    ("Fz", "Cz", "Pz"),
)
BIPOLAR = tuple((a, b) for chain in CHAINS for a, b in zip(chain[:-1], chain[1:], strict=True))


def bipolar(signals):
    """Differences of neighbouring electrodes (18 x time) from the 19 electrodes (19 x time)."""
    place = {name: i for i, name in enumerate(ELECTRODES)}
    first = [place[a] for a, _ in BIPOLAR]
    second = [place[b] for _, b in BIPOLAR]
    return signals[..., first, :] - signals[..., second, :]


def window_of(signals, offset, rate=RATE, seconds=WINDOW):
    """The labelled window that starts `offset` seconds after the start of the recording."""
    start = int(round(offset * rate))
    window = signals[..., start : start + seconds * rate]
    if window.shape[-1] != seconds * rate:
        raise ValueError("the window leaves the recording")
    return window


def quality(window, rate=RATE):
    """Share of missing values, flat and very large channels, and mains noise of one window."""
    missing = np.isnan(window)
    filled = np.where(missing, 0.0, window)
    spread = filled.std(-1)
    power = np.abs(np.fft.rfft(filled - filled.mean(-1, keepdims=True))) ** 2
    hertz = np.fft.rfftfreq(window.shape[-1], 1 / rate)
    band = (hertz >= 0.5) & (hertz <= 70)
    total = power[..., band].sum(-1)
    mains = power[..., (hertz > 59) & (hertz < 61)].sum(-1)
    return {
        "missing": float(missing.mean()),
        "flat_channels": int((spread < 0.5).sum()),
        "large_channels": int((np.abs(filled).max(-1) > 1000).sum()),
        "noisy_channels": int((mains > 0.5 * np.maximum(total, 1e-12)).sum()),
        "spread": float(np.median(spread)),
    }


def fill_gaps(signals):
    """Straight lines over missing samples, zero for a channel without any value."""
    filled = np.array(signals, dtype=np.float64, order="C")
    time = np.arange(filled.shape[-1])
    for channel in filled.reshape(-1, filled.shape[-1]):
        missing = np.isnan(channel)
        if missing.all():
            channel[:] = 0
        elif missing.any():
            channel[missing] = np.interp(time[missing], time[~missing], channel[~missing])
    return filled


def prepare(signals, offsets):
    """The windows at the given offsets (windows x channels x time) at the lower rate.

    The whole recording is resampled before cutting, so that a window has no edges of its own. The
    filter of the resampling removes everything above 50 Hz and with it the mains noise.

    Each channel is centred on its median in the window and stored as 16-bit floats in microvolt.
    Single electrodes can swing by many millivolt while the difference of two stays small, so the
    range has to be wide. Convert to 32-bit floats before computing with them.
    """
    slower = resample_poly(fill_gaps(signals), 1, RATE // STORED_RATE, axis=-1, padtype="line")
    windows = np.stack([window_of(slower, offset, STORED_RATE) for offset in offsets])
    windows -= np.median(windows, axis=-1, keepdims=True)
    return np.clip(windows, -LIMIT, LIMIT).astype(np.float16)
