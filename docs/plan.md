# Research plan: what is an expert vote worth?

Critical care EEG is read by people who often disagree. In the data of the Kaggle competition *HMS - Harmful Brain Activity Classification* (Harvard Medical School, 2024) every labelled segment carries the votes of 1 to 28 readers for six classes: seizure, lateralised and generalised periodic discharges (LPD, GPD), lateralised and generalised rhythmic delta activity (LRDA, GRDA), and other. Models are scored by the KL divergence between their probabilities and the shares of the votes.

Most work on these data asks for a better network. This project asks what the votes themselves are worth: in the score, in the training data, and as a unit for the quality of a model.

## What is known

- Experts agree only moderately on these patterns: two of them give the same label in 52 % of the cases, and most of the disagreement comes from different thresholds, not from different skill (Jing et al., 2023, interrater study).
- Networks reach the level of single experts (Jing et al., 2023, classifier study). On the public data, networks made for images and used on pictures of the EEG win, with a KL score of 0.27 on the hidden test (Sun et al., 2025, and the write-ups of the competition).
- Successful entries train in two stages, first on everything and then only on segments with at least ten votes. This is done because it works. We found no study that explains it.
- Training on vote shares instead of the majority label helps a little (Shihab and Ibrahim, 2026).
- For text, a few labels per example are often better spent than one label on more examples, and the gain levels off at about ten labels (Zhang et al., 2021; Kohli, 2026). Theory for good readers says the opposite (Khetan et al., 2018). For medical time series read by experts we found no such study.

## First look at the votes

Computed on 30 December 2026 with `python -m eegvotes.first_look`, before any network was trained. All values are in [results/first_look.csv](../results/first_look.csv).

- 106,800 labelled windows of 50 seconds from 17,089 recordings and 1,950 patients. Many windows overlap and share their votes, so there are only 20,183 different pieces of evidence.
- The number of votes is either 1 to 7 or 10 to 28, never 8 or 9. Of the windows with few votes 78 % have exactly three.
- **The segments with few votes are not a noisier version of the others.** Two readers agree in 74 % of the cases there, and in 59 % where many voted. Three real votes are unanimous for 74 % of the segments, three votes drawn from a segment with many votes for 44 %. The gap is large for seizure (91 % against 29 %), GRDA (85 % against 22 %) and LRDA (51 % against 19 %) and absent for LPD and GPD. Seizures hold 32 % of the votes in one part and 5 % in the other.
- **A perfect model would not score zero.** If readers vote independently, the finite number of votes alone costs about 0.09 in the KL score, a third of the best published result. The estimate is rough and a little low.
- **A panel of experts can be scored like a model.** If k of the readers predict the others, the score is 0.58 for one expert, 0.39 for three and 0.27 for seven.

## Questions and hypotheses

Written on 30 December 2026, after the first look and before any network was trained. A hypothesis that turns out wrong is reported as wrong.

- **H1, few votes or other cases?** On segments with many votes, a network trained on the part with few votes is worse than one trained on equally many segments with many votes. Less than half of this gap appears when the many votes are cut down to the same small number. The rest comes from which cases were labelled.
- **H2, the labelling budget.** For a fixed number of expert votes, at most three votes on many segments train a better network than ten votes on few segments, at every budget we can test.
- **H3, a loss that knows the number of votes.** Training once on everything with a Dirichlet-multinomial likelihood is as good as the two-stage recipe (within 0.01) and better than the KL loss on vote shares in one stage.
- **H4, experts per model.** Our best network predicts the votes of the group at least as well as a panel of five experts. For seizure and LRDA it is worth fewer than three.
- **H5, does it follow the definitions?** The terminology of the American Clinical Neurophysiology Society separates periodic discharges from seizures at 2.5 per second. On synthetic discharges whose rate is raised step by step the network changes its answer between 2 and 3 per second. The change is gradual: the seizure probability needs more than one step of 0.5 per second to go from a quarter to three quarters of its range.
- **H6, outside this hospital.** Without any new training the seizure output separates seizure from non-seizure windows with an area under the curve of at least 0.80 in adults from Siena, and is worse in the children of the CHB-MIT data.

## Data and rules

- The files are read on Kaggle, where they are mounted. The licence is CC BY-NC 4.0 and the rules of the competition forbid passing the data on. **This repository holds no EEG, no votes of single segments and no identifiers.** It holds code, results over groups of segments, and figures of such results or of synthetic signals. A test checks this.
- Anyone who accepts the rules of the competition can repeat every run with `tools/kaggle_job.py`.
- External data: CHB-MIT and Siena Scalp EEG from PhysioNet (public Amazon S3 bucket `physionet-open`).

## Evaluation

- **Patients never cross a border.** A hash of the patient number gives six groups. Groups 0 to 4 are used for five-fold cross-validation. Group 5 is the final test and is opened once, in the last milestone.
- Test segments are recordings with at least ten votes, one window per recording. The main number is the mean KL score over recordings. The mean over patients, the cross-entropy, the area under the curve per class and the calibration are reported next to it.
- The number of voters changes the KL score but not the cross-entropy, so models and panels of experts are compared by the cross-entropy on the same votes, and the result is given as KL on the full votes.
- Intervals come from 2,000 bootstrap samples of patients. Comparisons are paired by patient. Every training run is repeated with at least three seeds, and experiments that compare training sets draw new sets for every seed.
- **Judging:** a hypothesis holds if the number in it holds for the mean over folds and seeds and the 95 % interval is on the same side. Otherwise it is wrong or open, and the text says which.

## Methods

1. **Votes.** Entropy of the votes as a function of the number of readers, a lower and a model-based estimate of the noise floor, readers from a finite pool, and panels of k experts with a simple and with a strong prior. Estimators are checked on simulated votes with known truth.
2. **Signals.** 18 bipolar channels, 0.5 to 20 or 40 Hz, clipped, resampled to 100 Hz. The central 50 seconds, with the central 10 seconds shown larger because the experts judged those.
3. **Networks.** A strong one: the signals of several time scales drawn as one picture for a small image network with pretrained weights (ConvNeXt or EfficientNet, following the idea of the first place). A small one from scratch as a check that a conclusion does not depend on the network. Simple baselines: class shares, band power with a linear model and with boosted trees.
4. **Controlled training sets.** Votes are taken away at random from segments with many votes, so number and choice of cases can be changed one at a time.
5. **Synthetic patterns.** Discharges and delta waves of known rate, side, height and regularity, added to real quiet background or to noise with the same spectrum. The answer of the network is drawn as a curve, as one does with human observers.

## Milestones

Order of work, changed on 30 December 2026: 0, 2, 3, 1, 4, 5, 6, 7, 10, 8, 9, 11. The signals and the first networks come before the full study of the votes, because the GPU hours of a week end on Friday night and a job waits in the queue before it starts (the first one waited 39 minutes). Nothing in the first networks depends on milestone 1.

- [x] **0. Setup.** Plan, references, vote tools with tests, job tool, first look.
- [ ] **1. The votes.** Methods 1 in full, with intervals: noise floor, few against many, panels. Then simulations with known truth for H1, H2 and H3 (two groups of segments shaped like the first look, a simple model, at least twenty seeds). What they predict is written here with the date, before the experiments of milestones 5 to 7 start. No network needed.
- [ ] **2. Signals and simple baselines.** Windows prepared on Kaggle, checks of the signals (gaps, flat channels, mains noise, wrong units), band power baselines, evaluation code with intervals.
- [ ] **3. First networks.** Both networks, tests for leaks (shuffled labels, patients in both sets), first cross-validation, list of the worst errors.
- [ ] **4. A strong recipe.** Improve the strong network step by step on groups 0 to 4, write down what helped and what did not, then freeze it.
- [ ] **5. Few votes or other cases?** Experiments for H1.
- [ ] **6. The labelling budget.** Experiments for H2.
- [ ] **7. Losses and stages.** Experiments for H3.
- [ ] **8. Experts per model.** H4, calibration, and which segments should go to a human.
- [ ] **9. Definitions.** Synthetic patterns, H5, and the same curves from real segments sorted by discharge rate.
- [ ] **10. Outside this hospital.** H6, missing electrodes, and a command line tool that reads an EDF file.
- [ ] **11. Final test and report.** Group 5 opened once, stored results repeated in a fresh process, six-page report, README, every number checked against the result files.

## Working rules

- Every number in the text comes from a file in `results/` that code in this repository wrote. A file says which commit, seed and fold it belongs to.
- Kaggle gives 30 hours of GPU time a week (new hours on Saturday, 00:00 UTC). Used hours are written into `docs/gpu_hours.csv`. A new experiment is first run in a tiny version.
- Settings are chosen on groups 0 to 4 only, and baselines get the same care as our own methods.
- Before a result is written down, some stored rows are repeated in a fresh process and the usual mistakes are looked for: patients on both sides, overlapping windows counted as new evidence, settings chosen on test patients, state shared between runs.
- A wrong hypothesis is reported as wrong. A change of this plan is written here with its date and its reason.
- Only references from [references.bib](references.bib), which were checked against their source.
- Every figure is looked at before it is committed. Plain English, no advertising words.
- Jobs on Kaggle are private scripts named `eeg-votes-*`. The prepared windows are the output of `eeg-votes-windows`, networks save their predictions as private output, and only tables over groups of segments come back into this repository.
- Every job is tried in a tiny version first and saves partial results. A job that still runs at the end of a day is named in the log together with the next step, and the next day starts with collecting it.
- [log.md](log.md) gets a short dated entry for every day of work: what was done, what came out, what was wrong and how it was corrected.
- Simple code, short docstrings, tests for everything that computes a result. `ruff check`, `ruff format` and the tests pass before every commit.
