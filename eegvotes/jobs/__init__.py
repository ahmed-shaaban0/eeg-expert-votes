"""Jobs that run on Kaggle next to the data. They write results over groups, never the data."""

from pathlib import Path

DATA = Path("/kaggle/input/competitions/hms-harmful-brain-activity-classification")


def signals_file(root=Path("/kaggle/input")):
    """The prepared windows. The folder of the competition is slow to search and left out."""
    for folder in sorted(root.iterdir()):
        if folder.name != "competitions":
            for found in folder.rglob("signals.npy"):
                return found
    raise FileNotFoundError("start the job with --inputs windows")
