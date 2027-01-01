"""Score the runs of the training jobs and write the result tables.

    python -m eegvotes.collect_networks out/small out/image --windows out/windows/windows.csv \\
        --name networks --against image small

The folders hold the private output of `eegvotes.jobs.train`, windows.csv that of the job windows.
Only numbers over all recordings or whole folds are written: NAME.csv with intervals, NAME_folds.csv
and NAME_runs.csv with one row for every training run. A setting counts only seeds with all folds.

`single` is the mean score of the single seeds, `mean of seeds` the score of their mean prediction.
Every setting is also compared with those named by --against, paired by patient. With --trees the
boosted trees of milestone 2 are one more setting with the name `trees`.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax

from eegvotes import VOTE_COLUMNS, evaluate
from eegvotes.training import FOLDS


def scored_table(path):
    """The scored recordings of groups 0 to 4, `row` is the place in windows.csv."""
    windows = pd.read_csv(path)
    windows["row"] = np.arange(len(windows))
    table = windows[windows.patient_group < FOLDS].reset_index(drop=True)
    return table.iloc[evaluate.one_window_per_recording(table)].reset_index(drop=True)


def read_runs(folders):
    """Records and predictions of all complete runs."""
    runs = []
    for folder in folders:
        for file in sorted(Path(folder).glob("*/run.json")):
            record = json.loads(file.read_text(encoding="utf-8"))
            with np.load(file.parent / "predictions.npz") as found:
                record["rows"], record["predicted"] = found["row"], softmax(found["logits"], 1)
            runs.append(record)
    keys = [(r["name"], r["seed"], r["fold"]) for r in runs]
    if len(set(keys)) < len(keys):
        raise ValueError("a run was read twice")
    return runs


def assemble(runs, scored):
    """For every setting and complete seed the predictions of all scored recordings.

    Every recording must be predicted by exactly one fold, the one that did not train on it.
    """
    place = pd.Series(np.arange(len(scored)), index=scored.row)
    found = {}
    for name, seed in sorted({(r["name"], r["seed"]) for r in runs}):
        predicted = np.zeros((len(scored), len(VOTE_COLUMNS)))
        times = np.zeros(len(scored), int)
        for run in runs:
            if (run["name"], run["seed"]) == (name, seed):
                use = np.isin(run["rows"], scored.row)
                rows = place[run["rows"][use]].to_numpy()
                predicted[rows] = run["predicted"][use]
                times[rows] += 1
        if (times > 1).any():
            raise ValueError(f"{name}: a recording was predicted twice")
        if times.all():
            found.setdefault(name, {})[seed] = predicted
    return found


def best_trees(folders, scored, search=Path("results/baselines_search.csv")):
    """Predictions of the boosted trees of milestone 2 for every seed, best setting."""
    table = pd.read_csv(search)
    best = table[(table.model == "trees") & table.chosen].iloc[0]
    found = {}
    for folder in map(Path, folders):
        if pd.read_csv(folder / "test.csv").eeg_id.tolist() != scored.eeg_id.tolist():
            raise ValueError("the trees were scored on other recordings")
        for file in folder.glob(f"trees_{best.config}_seed*.npy"):
            steps = np.load(file)  # one prediction after every 25 trees
            found[int(file.stem.split("seed")[1])] = steps[best["rounds"] // 25 - 1]
    return dict(sorted(found.items()))


def collect(
    folders, windows, name, against=(), trees=(), out=Path("results"), samples=evaluate.SAMPLES
):
    scored, runs = scored_table(windows), read_runs(folders)
    votes, patients = scored[list(VOTE_COLUMNS)].to_numpy(), scored.patient_id.to_numpy()
    groups = scored.patient_group.to_numpy()
    found = assemble(runs, scored)
    if trees:
        found["trees"] = best_trees(trees, scored)
    single = {setting: list(seeds.values()) for setting, seeds in found.items()}
    tables, folds = [], []
    for setting, predicted in single.items():
        used = " ".join(map(str, found[setting]))
        commits = " ".join(sorted({r["commit"][:7] for r in runs if r["name"] == setting}))
        if setting == "trees":
            commits = pd.read_csv("results/baselines.csv").commit[0]
        kinds = {"single": predicted}
        if len(predicted) > 1:
            kinds["mean of seeds"] = [np.mean(predicted, axis=0)]
        for kind, given in kinds.items():
            table = evaluate.report(votes, patients, given, samples)
            for other in against:
                if other != setting and kind == "single":
                    gap = evaluate.difference(votes, patients, given, single[other], samples)
                    table.loc[len(table)] = (f"kl minus {other}", *gap)
            table.insert(0, "prediction", kind)
            table.insert(0, "setting", setting)
            tables.append(table.assign(seeds=used, folds="0-4", commit=commits))
        for seed, one in found[setting].items():
            kl, cross = evaluate.per_row(votes, [one])
            for fold in range(FOLDS):
                here = groups == fold
                row = {"setting": setting, "seed": seed, "fold": fold, "recordings": here.sum()}
                folds.append(row | {"kl": kl[here].mean(), "cross_entropy": cross[here].mean()})
    columns = ["name", "seed", "fold", "windows", "votes", "patients_on_both_sides", "steps"]
    columns += ["second_steps", "minutes", "commit"]
    table = pd.DataFrame(runs)
    table["last_loss"] = [(r.get("second_loss") or r["loss"])[-1] for r in runs]
    table = table.reindex(columns=[*columns, "last_loss"]).sort_values(["name", "seed", "fold"])
    table["commit"] = table.commit.str[:7]
    result = pd.concat(tables)
    for ending, part in (("", result), ("_folds", pd.DataFrame(folds)), ("_runs", table)):
        part.round(4).to_csv(out / f"{name}{ending}.csv", index=False, lineterminator="\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("folders", nargs="+")
    parser.add_argument("--windows", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--against", nargs="*", default=[])
    parser.add_argument("--trees", nargs="*", default=[], help="output of the best tree jobs")
    options = parser.parse_args()
    result = collect(options.folders, options.windows, options.name, options.against, options.trees)
    print(result[result.metric.str.startswith(("kl", "cross"))].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
