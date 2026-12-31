"""Simple models that learn the vote shares: class shares, a linear model and boosted trees."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax

from eegvotes.votes import shares

TRAINING = ("all", "many only", "all, weighted by votes")


def training_rows(training, n_votes, many):
    """Which rows a model learns from and how much each counts, for one of the TRAINING choices."""
    n_votes, many = np.asarray(n_votes, float), np.asarray(many, bool)
    use = many.copy() if training == "many only" else np.ones(len(many), bool)
    weight = n_votes[use] if training == "all, weighted by votes" else np.ones(use.sum())
    return use, weight / weight.mean()


def class_shares(votes, weight, rows):
    """The mean vote shares of the training rows, the same for every row."""
    return np.tile(np.average(shares(votes), axis=0, weights=weight), (rows, 1))


class Linear:
    """Softmax regression on vote shares with a penalty on the squared coefficients.

    Features are standardised with the mean and spread of the training rows and then limited to
    `clip` spreads, so that one artefact cannot dominate a prediction.
    """

    def __init__(self, penalty, clip=5.0, steps=500):
        self.penalty, self.clip, self.steps = penalty, clip, steps

    def _scale(self, x):
        z = np.clip((x - self.mean) / self.spread, -self.clip, self.clip)
        return np.c_[z, np.ones(len(z))].astype(np.float32)

    def fit(self, x, votes, weight):
        self.mean = x.mean(0, dtype=np.float64)
        self.spread = x.std(0, dtype=np.float64) + 1e-8
        z, target = self._scale(x), shares(votes)
        weight = np.asarray(weight, float) / np.sum(weight)

        def loss(flat):
            coefficients = flat.reshape(z.shape[1], -1)
            logs = log_softmax(z @ coefficients.astype(np.float32), axis=1).astype(np.float64)
            error = ((np.exp(logs) - target) * weight[:, None]).astype(np.float32)
            gradient = (z.T @ error).astype(np.float64)
            slopes = coefficients[:-1]  # the constant term is not penalised
            gradient[:-1] += self.penalty * slopes
            value = -(weight[:, None] * target * logs).sum()
            return value + 0.5 * self.penalty * (slopes**2).sum(), gradient.ravel()

        start = np.zeros((z.shape[1], target.shape[1]))
        found = minimize(
            loss,
            start.ravel(),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": self.steps, "maxcor": 30, "ftol": 1e-8},
        )
        self.coefficients = found.x.reshape(start.shape).astype(np.float32)
        return self

    def predict(self, x):
        return softmax(self._scale(x) @ self.coefficients, axis=1).astype(np.float64)


def expand(x, votes, weight):
    """One row per class with a vote, weighted by its share: cross-entropy on shares for trees."""
    target = shares(votes)
    row, label = np.nonzero(target)
    return x[row], label, target[row, label] * np.asarray(weight, float)[row]


def boosted_trees(x, votes, weight, test_x, rounds, settings, every=25, seed=0, threads=1):
    """Test predictions after every `every` trees per class (steps x rows x classes)."""
    import lightgbm

    rows, label, row_weight = expand(x, votes, weight)
    parameters = {
        "objective": "multiclass",
        "num_class": np.shape(votes)[1],
        "num_threads": threads,
        "seed": seed,
        "verbosity": -1,
        "bagging_freq": 1,
        "max_bin": 63,
        "force_col_wise": True,
        "deterministic": True,
        **settings,
    }
    model = lightgbm.train(parameters, lightgbm.Dataset(rows, label, weight=row_weight), rounds)
    return np.stack(
        [model.predict(test_x, num_iteration=n) for n in range(every, rounds + 1, every)]
    )
