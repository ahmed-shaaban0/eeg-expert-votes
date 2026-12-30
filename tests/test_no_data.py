"""The rules of the competition forbid passing the data on, so nothing of them may be committed."""

import subprocess
from pathlib import Path

ROOT = Path(__file__).parent.parent
FORBIDDEN_ENDINGS = {".parquet", ".npy", ".npz", ".edf", ".zip", ".pt", ".h5"}
FORBIDDEN_COLUMNS = ("eeg_id", "spectrogram_id", "label_id", "patient_id", "_vote")


def committed_files():
    listed = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True)
    return [ROOT / name for name in listed.stdout.splitlines() if (ROOT / name).is_file()]


def test_no_signals_votes_or_identifiers_are_committed():
    for path in committed_files():
        assert path.suffix not in FORBIDDEN_ENDINGS, path
        assert path.stat().st_size < 5_000_000, path
        if path.suffix == ".csv":
            header = path.read_text(encoding="utf-8").split("\n", 1)[0]
            assert not any(word in header for word in FORBIDDEN_COLUMNS), path
