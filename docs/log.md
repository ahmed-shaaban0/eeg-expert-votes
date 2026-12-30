# Log

## 30 December 2026

- Read the competition pages, the rules and the papers on these data. References are in [references.bib](references.bib).
- Wrote the vote tools and looked at the label table before planning any network. Two things were not expected. No segment has 8 or 9 votes, so there are two separate groups. And the group with few votes agrees more, not less: 91 % of its three-vote seizures are unanimous, while three votes drawn from the other group's seizures agree in 29 % of the cases. The question of the project moved from "how do we handle noisy labels" to "are these labels noisy at all, or are they other cases".
- The first estimate of the noise floor was too low in simulations, up to 20 % for clear segments. Leaving out panels of three and four votes from the fit makes it better (2 % too high to 16 % too low). A model-based estimate is planned for milestone 1.
