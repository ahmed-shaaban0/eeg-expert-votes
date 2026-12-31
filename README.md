# What is an expert vote worth?

Critical care EEG is read by experts who often disagree. The public data of the competition [HMS - Harmful Brain Activity Classification](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification) (Harvard Medical School, 2024) keep every vote: 1 to 28 readers for each segment and six classes, from seizure to rhythmic delta activity. Models are scored by how well they predict the shares of the votes.

This project does not only train a network on these data. It asks what the votes are worth:

1. **in the score:** how much of the published score is noise that no model can remove?
2. **in the training data:** many segments with few votes, or few segments with many votes? And is the part with few votes noisy, or does it hold other cases?
3. **as a unit:** how many experts is a network worth?
4. **and what was learned:** does the network follow the definitions the experts use, for example 2.5 discharges per second as the border to a seizure?

The questions, hypotheses and milestones are in the [research plan](docs/plan.md), the daily notes in the [log](docs/log.md).

## Status

Started on 30 December 2026. So far there are vote tools, a [first look at the label table](results/first_look.csv), the evaluation code and [simple baselines on band powers](results/baselines.csv). No network has been trained yet.

On recordings with at least ten votes, held-out patients, the class shares alone score a KL divergence of 0.86, a linear model on band powers 0.52 and boosted trees 0.46. These are cross-validation scores on the public data and cannot be compared directly with the published score on the hidden test.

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

The stored results came from more jobs: the trees in four parts (`--shard 0 --shards 4`) and the best setting of the trees with seeds 1 and 2.

## Licence

The code is under the [MIT licence](LICENSE). The data belong to their owners. This is research code and not a medical device.
