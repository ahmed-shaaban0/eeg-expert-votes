import numpy as np

from eegvotes.splits import patient_fold


def test_one_patient_stays_in_one_fold_whatever_the_order():
    rng = np.random.default_rng(0)
    patients = rng.integers(0, 60000, 5000)
    fold = patient_fold(patients)
    order = rng.permutation(len(patients))
    assert (patient_fold(patients[order]) == fold[order]).all()
    assert all(len(set(fold[patients == p])) == 1 for p in patients[:50])


def test_folds_have_a_similar_number_of_patients():
    counts = np.bincount(patient_fold(np.arange(2000)))
    assert len(counts) == 5 and counts.min() > 340 and counts.max() < 460
