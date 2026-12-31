import json

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from scipy.special import gammaln  # noqa: E402

from eegvotes import VOTE_COLUMNS, networks, training  # noqa: E402
from eegvotes.jobs import train as job  # noqa: E402
from eegvotes.signals import BIPOLAR, CHANNELS  # noqa: E402

TIME = torch.arange(5000) / 100


def table_of(count=120):
    """Two windows for each patient, classes and patient groups in turn."""
    rng = np.random.default_rng(0)
    patient = np.arange(count) // 2
    table = pd.DataFrame(
        {
            "eeg_id": np.arange(count),
            "eeg_label_offset_seconds": 0,
            "patient_id": patient,
            "patient_group": patient % 6,
            "n_votes": np.where(np.arange(count) % 2, 12, 3),
        }
    )
    table["many"] = table.n_votes >= 10
    label = rng.integers(0, 6, count)
    for i, name in enumerate(VOTE_COLUMNS):
        table[name] = np.where(label == i, table.n_votes, 0)
    return table


def test_the_filter_keeps_its_band_and_removes_the_rest():
    for hertz, kept in ((0.1, 0), (3, 1), (10, 1), (30, 0)):
        wave = torch.sin(2 * torch.pi * hertz * TIME)
        filtered = networks.band_pass(wave[None])[0]
        assert filtered.shape == wave.shape
        assert filtered[1000:4000].std() == pytest.approx(kept * wave.std().item(), abs=0.05)


def test_the_input_is_the_filtered_difference_of_two_electrodes():
    stored = torch.zeros(1, len(CHANNELS), 5000, dtype=torch.float16)
    stored[0, CHANNELS.index("O2")] = 100 * torch.sin(2 * torch.pi * 5 * TIME)
    stored[0, CHANNELS.index("EKG")] = 100
    found = networks.network_input(stored)[0]
    touched = found.abs().amax(-1) > 1
    assert [BIPOLAR[i] for i in touched.nonzero()[:, 0]] == [("T6", "O2"), ("P4", "O2")]
    assert found[7, 2000:3000].amax() == pytest.approx(100, abs=1)


def test_the_picture_shows_the_central_ten_seconds_larger():
    signals = torch.zeros(1, 18, 5000)
    signals[0, 2, 2000:2005] = 300  # start of the central ten seconds
    signals[0, 5, 0:5] = 15  # start of the window
    drawn = networks.picture(signals)
    assert drawn.shape == (1, 3, 288, 1000)
    assert drawn[0, :, 16:24, 0:5].amin((1, 2)).tolist() == [1, 1, 0.625]
    assert drawn[0, 0, 144 + 16, 400] == 1 and drawn[0, 0, 144 + 40, 0] == 0.5
    assert (drawn[0, 0] != 0).sum() == 8 * (5 + 1 + 1)


def test_the_other_side_is_the_mirrored_montage():
    mirror = dict(zip("Fp1 F7 T3 T5 O1 F3 C3 P3".split(), "Fp2 F8 T4 T6 O2 F4 C4 P4".split()))  # noqa: B905
    mirror |= {b: a for a, b in mirror.items()}
    for here, there in enumerate(training.OTHER_SIDE):
        assert BIPOLAR[there] == tuple(mirror.get(name, name) for name in BIPOLAR[here])


def test_the_loss_of_the_counts_is_the_dirichlet_multinomial():
    alpha, votes = np.array([0.5, 2.0, 1.0, 1.0, 1.0, 3.0]), np.array([3, 0, 1, 0, 0, 2])
    logits = torch.tensor(np.log(alpha))[None]
    expected = gammaln(alpha.sum() + 6) - gammaln(alpha.sum())
    expected -= (gammaln(alpha + votes) - gammaln(alpha)).sum()
    found = training.vote_loss(logits, torch.tensor(votes)[None], "dirichlet")
    assert found.item() == pytest.approx(expected, rel=1e-5)
    # a single vote says nothing about the spread: both losses are the same
    one = torch.tensor([[0, 1, 0, 0, 0, 0]])
    first, second = (training.vote_loss(logits, one, k).item() for k in ("kl", "dirichlet"))
    assert first == pytest.approx(second, rel=1e-5)


def test_settings_are_read_from_a_short_text():
    settings = training.read_settings("image,epochs=2,rate=0.01,shuffled=yes,rows=few")
    assert settings.network == training.PRESETS["image"].network
    assert (settings.epochs, settings.rate, settings.shuffled) == (2, 0.01, True)
    for wrong in ("small,epoch=2", "small,rows=some"):
        with pytest.raises(ValueError):
            training.read_settings(wrong)


def test_training_sets_hold_no_patient_of_the_held_out_fold():
    table = table_of()
    with pytest.raises(ValueError, match="final test"):
        training.training_set(table, training.Settings(), 0, 0)
    table = table[table.patient_group < 5].reset_index(drop=True)
    for fold in range(5):
        rows, votes = training.training_set(table, training.Settings(), fold, 0)
        assert set(table.patient_group[rows]) == set(range(5)) - {fold}
        assert (votes == table[list(VOTE_COLUMNS)].to_numpy()[rows]).all()


def test_training_sets_are_cut_and_drawn_as_asked():
    table = table_of()
    table = table[table.patient_group < 5].reset_index(drop=True)
    settings = training.Settings(rows="many", windows=20, votes=3)
    rows, votes = training.training_set(table, settings, 1, 0)
    assert len(rows) == 20 and table.many[rows].all() and (votes.sum(1) == 3).all()
    again, _ = training.training_set(table, settings, 1, 0)
    other, _ = training.training_set(table, settings, 1, 1)
    assert (rows == again).all() and (rows != other).any()
    rows, votes = training.training_set(table, training.Settings(shuffled=True), 1, 0)
    true = table[list(VOTE_COLUMNS)].to_numpy()[rows]
    assert (votes != true).any() and (votes.sum(0) == true.sum(0)).all()


def test_a_split_by_recordings_shares_patients_but_no_recording():
    table = table_of()
    table = table[table.patient_group < 5].reset_index(drop=True)
    sides = [training.held_out(table, fold, "recordings") for fold in range(5)]
    assert (np.sum(sides, 0) == 1).all()
    assert set(table.patient_id[sides[0]]) & set(table.patient_id[~sides[0]])


def test_a_batch_changes_only_by_the_random_numbers():
    signals = torch.randn(8, 18, 5000)
    first, second, third = (
        training.augment(signals, torch.Generator().manual_seed(s)) for s in (0, 0, 1)
    )
    assert (first == second).all() and (first != third).any()


def test_the_small_network_learns_where_there_are_waves():
    generator = torch.Generator().manual_seed(0)
    signals = torch.randn(64, 18, 1000, generator=generator) * 5  # ten seconds are enough here
    label = torch.arange(64) % 2
    signals[label == 1, 8:] += 60 * torch.sin(2 * torch.pi * 2 * TIME[:1000])
    votes = np.zeros((64, 6), int)
    votes[np.arange(64), label] = 3
    settings = training.Settings(batch=16)
    torch.manual_seed(0)
    model = networks.build("small")
    training.train_stage(model, signals, np.arange(48), votes[:48], settings, 30, 3e-3, 0)
    predicted = training.predict(model, signals, np.arange(48, 64)).argmax(1)
    assert (predicted == label[48:].numpy()).mean() > 0.9


def test_the_job_leaves_group_5_out_and_predicts_every_held_out_window(tmp_path):
    table = table_of()
    table.to_csv(tmp_path / "windows.csv", index=False)
    rng = np.random.default_rng(0)
    signals = rng.normal(0, 30, (len(table), len(CHANNELS), 5000)).astype(np.float16)
    np.save(tmp_path / "signals.npy", signals)
    text = "small,steps=1,second=1,batch=16"
    failing = "small,rows=few,second=1,steps=1,batch=4"
    job.main(
        ["--settings", text, failing, "--seeds", "0", "--folds", "0", "3"],
        tmp_path / "signals.npy",
        tmp_path / "out",
    )
    for fold in (0, 3):
        folder = job.folder_of(tmp_path / "out", text, 0, fold)
        found = np.load(folder / "predictions.npz")
        assert (table.patient_group[found["row"]] == fold).all()
        assert len(found["row"]) == (table.patient_group == fold).sum()
        assert found["logits"].shape == (len(found["row"]), 6)
        record = json.loads((folder / "run.json").read_text())
        assert record["settings"]["second"] == 1 and record["patients_on_both_sides"] == 0
        assert (job.folder_of(tmp_path / "out", failing, 0, fold) / "failed.txt").exists()


def test_an_image_network_reads_the_picture():
    pytest.importorskip("timm")
    model = networks.build("test_efficientnet.r160_in1k", pretrained=False).eval()
    assert model(torch.zeros(2, 18, 5000)).shape == (2, 6)
