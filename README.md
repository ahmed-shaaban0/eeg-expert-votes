# What is an expert vote worth?

Critical care EEG is read by experts who often disagree. The public data of the competition [HMS - Harmful Brain Activity Classification](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification) (Harvard Medical School, 2024) keep every vote: 1 to 28 readers for each segment and six classes, from seizure to rhythmic delta activity. Models are scored by how well they predict the shares of the votes.

This project does not only train a network on these data. It asks what the votes are worth:

1. **in the score:** how much of the published score is noise that no model can remove?
2. **in the training data:** many segments with few votes, or few segments with many votes? And is the part with few votes noisy, or does it hold other cases?
3. **as a unit:** how many experts is a network worth?
4. **and what was learned:** does the network follow the definitions the experts use, for example 2.5 discharges per second as the border to a seizure?

The questions, hypotheses and milestones are in the [research plan](docs/plan.md), the daily notes in the [log](docs/log.md).

## Status

Started on 30 December 2026. So far there are vote tools, a [first look at the label table](results/first_look.csv), the evaluation code, [simple baselines on band powers](results/baselines.csv) and [two first networks](results/networks.csv). The experiments for the questions above have not started.

Scores on 4,956 recordings with at least ten votes, held-out patients in five folds, lower is better:

| Model | KL score | 95 % interval |
|---|---|---|
| class shares | 0.857 | 0.820 to 0.894 |
| linear model on band powers | 0.519 | 0.495 to 0.546 |
| boosted trees on band powers | 0.459 | 0.431 to 0.488 |
| small network from scratch | 0.281 | 0.265 to 0.297 |
| signals as a picture, pretrained EfficientNet-B0 | 0.250 | 0.237 to 0.263 |
| the same, mean of three seeds | 0.233 | 0.221 to 0.246 |

These are cross-validation scores on the public data and cannot be compared directly with the published score on the hidden test. A network that is trained on shuffled votes learns nothing (0.949). If recordings instead of patients are held out, the small network looks better by 0.049 than it is, so the split by patients matters.

What the first look showed:

- The label table is made of two separate groups, segments with 1 to 7 votes and segments with 10 to 28.
- The group with few votes is not noisier. Two readers agree in 74 % of the cases there and in 59 % in the other group, and seizures are six times as frequent.
- Even a perfect model would score about 0.09, because the number of votes is finite. The best published score is 0.27.
- One expert who predicts the votes of the others scores 0.58, a panel of seven 0.27.

## Data

The rules of the competition do not allow passing the data on, so this repository holds no EEG, no votes of single segments and no identifiers. To repeat the runs, accept the rules on Kaggle with your own account. The licence of the data is CC BY-NC 4.0.

```bash
pip install -e ".[dev]"
pytest
kaggle competitions download hms-harmful-brain-activity-classification -f train.csv -p data
python -m eegvotes.first_look data/train.csv
```

Longer jobs run as private scripts on Kaggle, next to the data: see `tools/kaggle_job.py`. The baselines, for example, after the job `windows`:

```bash
export KAGGLE_USERNAME=your-name
python tools/kaggle_job.py start baselines-linear --module eegvotes.jobs.baselines \
    --inputs windows --arguments="--part linear"
python tools/kaggle_job.py start baselines-trees --module eegvotes.jobs.baselines \
    --inputs windows --arguments="--part trees"
# when both jobs are complete
python tools/kaggle_job.py fetch baselines-linear out/linear
python tools/kaggle_job.py fetch baselines-trees out/trees
python -m eegvotes.collect_baselines out/linear out/trees --commit "$(git rev-parse --short HEAD)"
```

The stored results of the baselines came from more jobs: the trees in four parts (`--shard 0 --shards 4`) and the best setting of the trees with seeds 1 and 2.

Every experiment with networks is one command with a list of settings, seeds and folds. A setting is the preset `small` or `image` with its changes, all of them are listed in `Settings` in `eegvotes/training.py`:

```bash
python tools/kaggle_job.py start train-image --module eegvotes.jobs.train --gpu --inputs windows \
    --arguments="--settings image --seeds 0 1 2"
python tools/kaggle_job.py start train-small --module eegvotes.jobs.train --gpu --inputs windows \
    --arguments="--settings small small,shuffled=yes small,split=recordings --seeds 0 1 2"
# when both jobs are complete
python tools/kaggle_job.py fetch windows out/windows --only windows.csv
python tools/kaggle_job.py fetch train-image out/image
python tools/kaggle_job.py fetch train-small out/small
python -m eegvotes.collect_networks out/image out/small --windows out/windows/windows.csv \
    --name networks --against small
```

## Licence

The code is under the [MIT licence](LICENSE). The data belong to their owners. This is research code and not a medical device.
