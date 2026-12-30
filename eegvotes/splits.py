"""Folds that never put one patient on both sides."""

import hashlib

import numpy as np


def patient_fold(patient_ids, folds=5, salt="hms-votes"):
    """Fold number of each row, decided by a hash of the patient alone."""

    def one(patient):
        digest = hashlib.sha256(f"{salt}:{int(patient)}".encode()).digest()
        return int.from_bytes(digest[:8], "big") % folds

    unique, where = np.unique(np.asarray(patient_ids), return_inverse=True)
    return np.array([one(p) for p in unique])[where]
