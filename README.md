# What is an expert vote worth?

Critical care EEG is read by experts who often disagree. The public data of the competition [HMS - Harmful Brain Activity Classification](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification) (Harvard Medical School, 2024) keep every vote: 1 to 28 readers for each segment and six classes, from seizure to rhythmic delta activity. Models are scored by how well they predict the shares of the votes.

This project does not only train a network on these data. It asks what the votes are worth:

1. **in the score:** how much of the published score is noise that no model can remove?
2. **in the training data:** many segments with few votes, or few segments with many votes? And is the part with few votes noisy, or does it hold other cases?
3. **as a unit:** how many experts is a network worth?
4. **and what was learned:** does the network follow the definitions the experts use, for example 2.5 discharges per second as the border to a seizure?

The questions, hypotheses and milestones are in the [research plan](docs/plan.md), the daily notes in the [log](docs/log.md).

## Status

Started on 30 December 2026. So far there are vote tools with tests and a [first look at the label table](results/first_look.csv). No network has been trained yet.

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

Longer jobs run as private scripts on Kaggle, next to the data: see `tools/kaggle_job.py`.

## Licence

The code is under the [MIT licence](LICENSE). The data belong to their owners. This is research code and not a medical device.
