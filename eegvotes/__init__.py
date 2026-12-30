"""What an expert vote is worth in critical care EEG."""

CLASSES = ("seizure", "lpd", "gpd", "lrda", "grda", "other")
VOTE_COLUMNS = tuple(f"{name}_vote" for name in CLASSES)
