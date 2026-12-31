"""Choose the settings of the baselines and write the result tables.

    python -m eegvotes.collect_baselines out/linear out/trees0 out/seed1 --commit "abc1234 def5678"

The folders hold the private output of the search jobs, with predictions for single recordings. Only
numbers over all recordings or whole folds are written. Settings are chosen by the cross-entropy
over the scored recordings of groups 0 to 4. Because the same recordings are then reported, every
family is also given `nested`: the setting for one fold is chosen on the other four.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from eegvotes import VOTE_COLUMNS, evaluate

KEY = ["model", "config", "rounds"]


def read(folders):
    """The scored recordings and the search rows of all folders."""
    tests = [pd.read_csv(Path(f) / "test.csv") for f in folders]
    for other in tests[1:]:
        if not other.equals(tests[0]):
            raise ValueError("the jobs scored different recordings")
    found = [pd.read_csv(Path(f) / "search.csv").assign(folder=str(f)) for f in folders]
    return tests[0], pd.concat(found, ignore_index=True)


def pooled(found):
    """Cross-entropy of every setting and number of trees over the recordings of the given folds."""
    weighted = found.assign(total=found.cross_entropy * found.rows)
    sums = weighted.groupby(KEY)[["total", "rows"]].sum()
    return sums.total / sums.rows


def best_of(found):
    """The setting and number of trees with the lowest cross-entropy."""
    return pooled(found).idxmin()


def predictions(found, choice, seed):
    """Stored predictions (rows x classes) of one setting, number of trees and seed."""
    model, config, rounds = choice
    rows = found[(found.model == model) & (found.config == config) & (found.seed == seed)]
    first = rows.iloc[0]
    step = 0 if rounds == 0 else sorted(rows.rounds.unique()).index(rounds)
    return np.load(Path(first.folder) / first.file)[step]


def nested(found, groups):
    """For each fold the predictions of the setting that is best on the other folds."""
    assembled = None
    for fold in np.unique(groups):
        choice = best_of(found[found.fold != fold])
        predicted = predictions(found, choice, 0)
        if assembled is None:
            assembled = np.zeros_like(predicted)
        assembled[groups == fold] = predicted[groups == fold]
    return assembled


def collect(folders, commit, out=Path("results"), samples=evaluate.SAMPLES):
    test, found = read(folders)
    votes = test[list(VOTE_COLUMNS)].to_numpy()
    patients, groups = test.patient_id.to_numpy(), test.patient_group.to_numpy()
    tables, folds, search, runs_of = [], [], [], {}
    for model in ("class shares", "linear", "trees"):
        part = found[found.model == model]
        first = part[part.seed == 0]
        choice = best_of(first)
        seeds = sorted(part[part.config == choice[1]].seed.unique())
        runs = {
            "best": ([predictions(part, choice, s) for s in seeds], seeds),
            "nested": ([nested(first, groups)], [0]),
        }
        runs_of[model] = runs["nested"][0]
        for selection, (predicted, used) in runs.items():
            table = evaluate.report(votes, patients, predicted, samples)
            table.insert(0, "selection", selection)
            table.insert(0, "model", model)
            table["seeds"] = " ".join(map(str, used))
            tables.append(table)
            kl = evaluate.per_row(votes, predicted)[0]
            for fold in np.unique(groups):
                folds.append(
                    {
                        "model": model,
                        "selection": selection,
                        "fold": fold,
                        "recordings": int((groups == fold).sum()),
                        "patients": len(np.unique(patients[groups == fold])),
                        "kl": kl[groups == fold].mean(),
                        "seeds": " ".join(map(str, used)),
                    }
                )
        scores = pooled(first).reset_index(name="cross_entropy")
        scores = scores.loc[scores.groupby("config").cross_entropy.idxmin()]
        settings = first.drop_duplicates("config").set_index("config").settings
        scores["settings"] = scores.config.map(settings)
        scores["chosen"] = scores.config == choice[1]
        search.append(scores.sort_values("cross_entropy"))
    for first_model, second_model in (("linear", "class shares"), ("trees", "linear")):
        value, low, high = evaluate.difference(
            votes, patients, runs_of[first_model], runs_of[second_model], samples
        )
        row = {"model": f"{first_model} minus {second_model}", "selection": "nested"}
        row.update(metric="kl", value=value, low=low, high=high, seeds="0")
        tables.append(pd.DataFrame([row]))
    for name, table in (
        ("baselines", pd.concat(tables)),
        ("baselines_folds", pd.DataFrame(folds)),
        ("baselines_search", pd.concat(search)),
    ):
        table = table.assign(commit=commit)
        if "fold" not in table:
            table["fold"] = "0-4"
        table.round(4).to_csv(out / f"{name}.csv", index=False, lineterminator="\n")
    return pd.concat(tables)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("folders", nargs="+")
    parser.add_argument("--commit", required=True, help="commits the jobs ran")
    options = parser.parse_args()
    print(collect(options.folders, options.commit).to_string(index=False))


if __name__ == "__main__":
    main()
