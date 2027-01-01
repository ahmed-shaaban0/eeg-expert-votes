"""What do the recordings with the worst scores have in common?

    python -m eegvotes.errors out/image --setting image --windows out/windows/windows.csv \\
        --measures out/measures/measures.csv --name errors

Takes the mean prediction of the seeds of one setting. NAME_classes.csv counts what the experts saw
and what the network said. NAME_worst.csv compares the worst twentieth of the recordings with the
others. Groups of fewer than `LEAST` recordings are put together and left out if they are still
smaller, so no row describes a single recording.
The list of the worst recordings itself is private and goes to --private.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from eegvotes import CLASSES, VOTE_COLUMNS
from eegvotes.collect_networks import assemble, read_runs, scored_table
from eegvotes.votes import agreement, entropy, kl_rows, shares

LEAST = 5
WORST = 0.05
RARE = ("too_large", "flat_channels")  # zero in most recordings, so a median says nothing


def top_class(votes):
    """Name of the class with the most votes, `tie` if two classes share that place."""
    votes = np.asarray(votes)
    tie = (votes == votes.max(1, keepdims=True)).sum(1) > 1
    return np.where(tie, "tie", np.array(CLASSES)[votes.argmax(1)])


def by_class(experts, network, kl, patients):
    """Recordings and score for every pair of the class of the experts and of the network."""
    table = pd.DataFrame({"experts": experts, "network": network, "kl": kl, "patient": patients})
    size = table.groupby(["experts", "network"]).kl.transform("size")
    table.loc[size < LEAST, "network"] = "rare pairs"
    size = table.groupby(["experts", "network"]).kl.transform("size")
    table.loc[size < LEAST, "experts"] = "several"
    groups = table.groupby(["experts", "network"])
    result = groups.agg(
        recordings=("kl", "size"), patients=("patient", "nunique"), kl=("kl", "mean")
    )
    result["share_of_total_kl"] = groups.kl.sum() / kl.sum()
    return result[result.recordings >= LEAST].reset_index()


def describe(table, worst):
    """Median of every measure and share of every class, for the worst recordings and the others."""
    rows = []
    for name, part in (("worst", table[worst]), ("others", table[~worst])):
        numbers = part.drop(columns=["experts", "patient_id", *RARE], errors="ignore")
        medians = {f"median {k}": v for k, v in numbers.median().items()}
        measured = {f"share with {k}": (part[k] > 0).mean() for k in RARE if k in part}
        classes = {f"share {c}": (part.experts == c).mean() for c in (*CLASSES, "tie")}
        rows.append(
            {
                "group": name,
                "recordings": len(part),
                "patients": part.patient_id.nunique(),
                "share_of_total_kl": part.kl.sum() / table.kl.sum(),
                "wrong_class": (part.network_share_of_votes < part.largest_share).mean(),
                **medians,
                **measured,
                **classes,
            }
        )
    return pd.DataFrame(rows).set_index("group").T.rename_axis("measure").reset_index()


def study(scored, predicted, measures):
    """One row for every scored recording with its score and its measures."""
    votes = scored[list(VOTE_COLUMNS)].to_numpy()
    if not np.array_equal(np.sort(measures["row"]), np.sort(scored["row"])):
        raise ValueError("the measures belong to other windows")
    table = scored[["row", "patient_id", "n_votes"]].merge(measures, on="row", validate="1:1")
    table["experts"] = top_class(votes)
    table["kl"] = kl_rows(votes, predicted)
    table["entropy_of_votes"] = entropy(shares(votes))
    table["agreement_of_readers"] = agreement(votes)
    table["largest_share"] = shares(votes).max(1)
    chosen = predicted.argmax(1)
    table["network_probability"] = predicted.max(1)
    table["network_share_of_votes"] = shares(votes)[np.arange(len(votes)), chosen]
    table["recordings_of_patient"] = table.groupby("patient_id").row.transform("size")
    return table, np.array(CLASSES)[chosen]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("folders", nargs="+")
    parser.add_argument("--setting", required=True)
    parser.add_argument("--windows", required=True)
    parser.add_argument("--measures", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--private", help="folder for the list of the worst recordings")
    options = parser.parse_args()
    scored, runs = scored_table(options.windows), read_runs(options.folders)
    runs = [r for r in runs if r["name"] == options.setting]
    seeds = assemble(runs, scored)[options.setting]
    predicted = np.mean(list(seeds.values()), axis=0)
    table, network = study(scored, predicted, pd.read_csv(options.measures))
    worst = (table.kl.rank(ascending=False, method="first") <= WORST * len(table)).to_numpy()
    source = {
        "setting": options.setting,
        "seeds": " ".join(map(str, seeds)),
        "folds": "0-4",
        "commit": " ".join(sorted({r["commit"][:7] for r in runs})),
    }
    classes = by_class(table.experts, network, table.kl, table.patient_id)
    compared = describe(table.drop(columns="row"), worst)
    for ending, part in (("classes", classes), ("worst", compared)):
        part = part.assign(**source).round(4)
        part.to_csv(f"results/{options.name}_{ending}.csv", index=False, lineterminator="\n")
        print(part.iloc[:, : -len(source)].to_string(index=False))
    if options.private:
        listed = scored.assign(kl=table.kl, network=network)[worst].sort_values("kl")[::-1]
        listed.to_csv(Path(options.private) / "worst.csv", index=False)


if __name__ == "__main__":
    main()
