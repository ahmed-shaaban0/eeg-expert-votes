"""Search the settings of the simple baselines on patient groups 0 to 4.

    --part linear                        class shares and the whole grid of the linear model
    --part linear --reverse              the same from the end, if one job cannot finish in time
    --part linear --extra                only the settings added after the first grid
    --part trees --shard 1 --shards 4    random settings of the boosted trees until time runs out
    --part trees --config 7 --seed 1     one setting again with another seed

Reads the output of eeg-votes-windows. Group 5 is dropped before anything is computed. Every setting
is trained on four groups and predicts the scored recordings of the fifth. The private output holds
these predictions, test.csv with their votes and patients, and search.csv with the cross-entropy of
every setting, fold and number of trees.
"""

import argparse
import itertools
import json
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from eegvotes import VOTE_COLUMNS, baselines
from eegvotes.evaluate import cross_entropy_rows, one_window_per_recording
from eegvotes.features import features

FOLDS = 5  # patient groups 0 to 4, group 5 is the final test
EVERY = 25  # trees between two stored predictions
SETS = ("channels", "summary", "both")
SHARED = {}  # filled before the workers are forked, so that they see it without copying


def workers():
    """One process per core, each with one thread. Forked, so that they see SHARED."""
    return ProcessPoolExecutor(
        os.cpu_count(),
        multiprocessing.get_context("fork"),
        initializer=threadpool_limits,
        initargs=(1,),
    )


def signals_file(root=Path("/kaggle/input")):
    return next(root.rglob("signals.npy"))


def read_row(job):
    path, row = job
    return features(np.load(path, mmap_mode="r")[row])


def load(path, limit=0):
    """Table and features of the windows of groups 0 to 4."""
    windows = pd.read_csv(path.parent / "windows.csv")
    rows = np.flatnonzero(windows.patient_group < FOLDS)
    if limit:
        rows = rows[:: max(1, len(rows) // limit)]
    with workers() as pool:
        found = list(pool.map(read_row, [(path, row) for row in rows], chunksize=100))
    table = windows.iloc[rows].reset_index(drop=True)
    channels, summary = (np.stack(part) for part in zip(*found, strict=True))
    return table, {"channels": channels, "summary": summary, "both": np.c_[channels, summary]}


MAIN = 3 + 3 * 8 * 3 * 3  # settings of the first linear grid, the further ones come after them


def linear_grid():
    """Class shares for every choice of training rows, then the whole grid of the linear model."""
    grid = [{"model": "class shares", "training": t} for t in baselines.TRAINING]
    for name, penalty, training, clip in itertools.product(
        SETS, (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1), baselines.TRAINING, (3, 5, 10)
    ):
        grid.append(
            {
                "model": "linear",
                "features": name,
                "penalty": penalty,
                "training": training,
                "clip": clip,
            }
        )
    # the best setting of the first grid had the smallest clip, so smaller ones were added
    for name, penalty, training, clip in itertools.product(
        ("summary", "both"), (1e-2, 3e-2, 1e-1, 3e-1), ("all", "many only"), (1, 2)
    ):
        grid.append(
            {
                "model": "linear",
                "features": name,
                "penalty": penalty,
                "training": training,
                "clip": clip,
            }
        )
    # the clip of 1 was then the best one, so two still smaller ones followed
    for name, penalty, clip in itertools.product(
        ("summary", "both"), (1e-2, 3e-2, 1e-1, 3e-1), (0.5, 0.75)
    ):
        grid.append(
            {
                "model": "linear",
                "features": name,
                "penalty": penalty,
                "training": "many only",
                "clip": clip,
            }
        )
    return grid


def tree_settings(count=400):
    """A usual setting first, then random ones. The same list in every job."""
    space = {
        "features": SETS,
        "training": baselines.TRAINING,
        "learning_rate": (0.02, 0.05, 0.1),
        "num_leaves": (7, 15, 31, 63),
        "min_data_in_leaf": (20, 50, 200, 500),
        "feature_fraction": (0.1, 0.25, 0.5),
        "bagging_fraction": (0.5, 0.8, 1.0),
        "lambda_l2": (0.0, 1.0, 10.0),
    }
    first = ("both", "all", 0.05, 31, 50, 0.25, 0.8, 1.0)
    rng = np.random.default_rng(0)
    settings = [dict(zip(space, first, strict=True))]
    for _ in range(count - 1):
        settings.append({k: v[rng.integers(len(v))] for k, v in space.items()})
    return [{"model": "trees", **s} for s in settings]


def rounds_of(setting, most=1200):
    """Smaller steps need more trees."""
    return min(most, int(round(30 / setting["learning_rate"] / EVERY)) * EVERY)


def run_fold(job):
    """Predictions of one setting for the scored recordings of one fold (steps x rows x 6)."""
    setting, fold, seed, most = job
    table, sets, test = SHARED["table"], SHARED["sets"], SHARED["test"]
    train = np.flatnonzero(table.patient_group != fold)
    scored = test[table.patient_group.to_numpy()[test] == fold]
    use, weight = baselines.training_rows(
        setting["training"], table.n_votes.to_numpy()[train], table.many.to_numpy()[train]
    )
    train = train[use]
    votes = table[list(VOTE_COLUMNS)].to_numpy()[train]
    if setting["model"] == "class shares":
        return baselines.class_shares(votes, weight, len(scored))[None]
    x = sets[setting["features"]]
    if setting["model"] == "linear":
        model = baselines.Linear(setting["penalty"], setting["clip"]).fit(x[train], votes, weight)
        return model.predict(x[scored])[None]
    own = {k: v for k, v in setting.items() if k not in ("model", "features", "training")}
    rounds = min(rounds_of(setting), most)
    return baselines.boosted_trees(
        x[train], votes, weight, x[scored], rounds, own, EVERY, seed=seed
    )


def search(settings, pool, out, seed=0, hours=None, most=1200):
    """Run the settings one after the other and save after each, until the time is used up."""
    table, test = SHARED["table"], SHARED["test"]
    groups = table.patient_group.to_numpy()[test]
    votes = table[list(VOTE_COLUMNS)].to_numpy()[test]
    start, rows = time.time(), []
    batch = 1 if settings[0][1]["model"] == "trees" else 24
    for first in range(0, len(settings), batch):
        part = settings[first : first + batch]
        jobs = [(s, fold, seed, most) for _, s in part for fold in range(FOLDS)]
        done = iter(pool.map(run_fold, jobs))
        for number, setting in part:
            folds = [next(done) for _ in range(FOLDS)]
            steps = np.zeros((len(folds[0]), len(test), votes.shape[1]), np.float32)
            for fold, predicted in enumerate(folds):
                steps[:, groups == fold] = predicted
            name = f"{setting['model'].replace(' ', '_')}_{number}_seed{seed}"
            np.save(out / f"{name}.npy", steps)
            for step, predicted in enumerate(steps):
                cross = cross_entropy_rows(votes, predicted)
                for fold in range(FOLDS):
                    rows.append(
                        {
                            "model": setting["model"],
                            "config": number,
                            "seed": seed,
                            "rounds": EVERY * (step + 1) if setting["model"] == "trees" else 0,
                            "fold": fold,
                            "rows": int((groups == fold).sum()),
                            "cross_entropy": cross[groups == fold].mean(),
                            "settings": json.dumps(setting, default=float),
                            "file": f"{name}.npy",
                        }
                    )
        pd.DataFrame(rows).to_csv(out / "search.csv", index=False, lineterminator="\n")
        spent = (time.time() - start) / 3600
        best = min(np.mean([r["cross_entropy"]]) for r in rows)
        print(f"{first + len(part)} settings, {spent:.2f} h, best fold {best:.4f}", flush=True)
        if hours and spent > hours:
            break


def main(arguments=None, path=None, out=Path()):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=["linear", "trees"], required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--config", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hours", type=float, default=1.5)
    parser.add_argument("--reverse", action="store_true", help="start at the end of the list")
    parser.add_argument("--extra", action="store_true", help="only the further linear settings")
    parser.add_argument("--tiny", action="store_true", help="few windows, settings and trees")
    options = parser.parse_args(arguments)
    table, sets = load(path or signals_file(), limit=1500 if options.tiny else 0)
    test = one_window_per_recording(table)
    SHARED.update(table=table, sets=sets, test=test)
    scored = table.iloc[test][["eeg_id", "patient_id", "patient_group", *VOTE_COLUMNS]]
    scored.to_csv(out / "test.csv", index=False, lineterminator="\n")
    print(len(table), "windows,", len(test), "scored recordings", flush=True)
    settings = list(enumerate(linear_grid() if options.part == "linear" else tree_settings()))
    if options.config is not None:
        settings = [settings[options.config]]
    else:
        settings = settings[options.shard :: options.shards]
    if options.extra:
        settings = settings[MAIN:]
    if options.reverse:
        settings = settings[::-1]
    if options.tiny:
        settings = settings[:4]
    with workers() as pool:
        most = 2 * EVERY if options.tiny else 1200
        search(settings, pool, out, options.seed, options.hours, most)


if __name__ == "__main__":
    main()
