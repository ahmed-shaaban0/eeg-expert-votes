import numpy as np
import pytest

from eegvotes.signals import BIPOLAR, ELECTRODES, RATE, bipolar, quality, window_of


def test_montage_has_18_pairs_and_removes_what_all_electrodes_share():
    assert len(ELECTRODES) == 19 and len(BIPOLAR) == 18 and len(set(BIPOLAR)) == 18
    shared = np.sin(np.arange(100))
    assert np.allclose(bipolar(np.tile(shared, (19, 1))), 0)


def test_montage_subtracts_the_second_from_the_first_electrode():
    signals = np.zeros((19, 5))
    signals[ELECTRODES.index("T3")] = 1
    result = bipolar(signals)[:, 0]
    assert result[BIPOLAR.index(("F7", "T3"))] == -1 and result[BIPOLAR.index(("T3", "T5"))] == 1
    assert np.abs(result).sum() == 2


def test_window_starts_at_the_offset_and_never_leaves_the_recording():
    signals = np.arange(60 * RATE)[None]
    assert window_of(signals, 6.0)[0, 0] == 6 * RATE
    with pytest.raises(ValueError):
        window_of(signals, 12.0)


def test_quality_finds_gaps_flat_large_and_noisy_channels():
    rng = np.random.default_rng(0)
    time = np.arange(50 * RATE) / RATE
    window = rng.normal(0, 20, (19, len(time)))
    window[0] = 0
    window[1, 100] = 2000
    window[2] += 200 * np.sin(2 * np.pi * 60 * time)
    window[3, :5000] = np.nan
    found = quality(window)
    assert found["flat_channels"] == 1 and found["large_channels"] == 1
    assert found["noisy_channels"] == 1
    assert found["missing"] == pytest.approx(5000 / window.size)
