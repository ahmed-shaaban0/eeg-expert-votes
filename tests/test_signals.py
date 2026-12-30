import numpy as np
import pytest

from eegvotes.signals import (
    BIPOLAR,
    ELECTRODES,
    LIMIT,
    RATE,
    bipolar,
    fill_gaps,
    prepare,
    quality,
    window_of,
)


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


def test_gaps_become_straight_lines_and_empty_channels_zero():
    signals = np.array([[0.0, np.nan, np.nan, 3.0], [np.nan] * 4, [np.nan, 1.0, 2.0, np.nan]])
    assert np.allclose(fill_gaps(signals), [[0, 1, 2, 3], [0, 0, 0, 0], [1, 1, 2, 2]])
    assert np.isnan(signals).sum() == 8, "the input must not change"


def test_gaps_are_filled_in_every_memory_order():
    signals = np.asfortranarray(np.array([[0.0, np.nan, 2.0], [5.0, np.nan, 7.0]]))
    assert np.allclose(fill_gaps(signals), [[0, 1, 2], [5, 6, 7]])


def test_prepared_window_keeps_slow_waves_and_loses_mains_noise():
    time = np.arange(60 * RATE) / RATE
    slow, mains = np.sin(2 * np.pi * 10 * time), np.sin(2 * np.pi * 60 * time)
    window = prepare(100 * np.stack([slow, mains]) + 500, [4])[0].astype(float)
    middle = window[:, 500:4500]
    assert middle[0].std() * 2**0.5 == pytest.approx(100, abs=0.5)  # no sample hits the peak
    assert np.abs(middle[1]).max() < 1


def test_prepared_window_starts_at_the_offset():
    time = np.arange(70 * RATE) / RATE
    bump = 200 * np.exp(-(((time - 21.0) / 0.05) ** 2))
    windows = prepare(bump[None], [0, 6, 20])
    assert windows.shape == (3, 1, 5000) and windows.dtype == np.float16
    assert list(windows[:, 0].argmax(-1)) == [2100, 1500, 100]


def test_prepared_window_limits_huge_values():
    signals = np.zeros((1, 50 * RATE))
    signals[0, 5000:5400] = 1e6
    assert prepare(signals, [0]).max() == np.float16(LIMIT)


def test_a_large_swing_of_two_electrodes_keeps_their_difference():
    time = np.arange(50 * RATE) / RATE
    swing = 20000 * np.sin(2 * np.pi * 0.2 * time)
    wave = 50 * np.sin(2 * np.pi * 3 * time)
    window = prepare(np.stack([swing + wave, swing]), [0])[0].astype(float)
    difference = window[0] - window[1]
    expected = prepare(wave[None], [0])[0, 0].astype(float)
    assert np.abs(difference - expected)[500:4500].max() < 20
