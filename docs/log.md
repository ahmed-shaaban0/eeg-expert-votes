# Log

## 30 December 2026

- Read the competition pages, the rules and the papers on these data. References are in [references.bib](references.bib).
- Wrote the vote tools and looked at the label table before planning any network. Two things were not expected. No segment has 8 or 9 votes, so there are two separate groups. And the group with few votes agrees more, not less: 91 % of its three-vote seizures are unanimous, while three votes drawn from the other group's seizures agree in 29 % of the cases. The question of the project moved from "how do we handle noisy labels" to "are these labels noisy at all, or are they other cases".
- The first estimate of the noise floor was too low in simulations, up to 20 % for clear segments. Leaving out panels of three and four votes from the fit makes it better (2 % too high to 16 % too low). A model-based estimate is planned for milestone 1.
- Tried the whole route once: `tools/kaggle_job.py` started `eegvotes.jobs.check_signals` from commit a4845b2 as a private script on Kaggle. It read all recordings in about three minutes. Result in [results/signal_check.csv](../results/signal_check.csv).
- What the check says: 3 % of the windows have gaps, 32 % have a channel that goes above 1 millivolt, and in 32 % at least one channel is mostly 60 Hz mains noise. Recordings with many votes are not cleaner than the others. So the low-pass filter and the clipping are needed, and gaps must be filled before filtering. Only one window in 10,000 is flat.
- The first job on a GPU is still waiting in the queue of Kaggle. The time for that has to be planned.
