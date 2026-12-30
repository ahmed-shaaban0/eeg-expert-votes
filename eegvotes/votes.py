"""Vote counts of several readers: the KL score, entropy, and votes drawn from the votes."""

import numpy as np
from scipy.special import gammaln

EPS = 1e-15


def shares(votes):
    """Vote counts (segments x classes) as shares that add up to one."""
    votes = np.asarray(votes, float)
    return votes / votes.sum(-1, keepdims=True)


def kl_rows(votes, predicted):
    """KL divergence from the predicted distribution to the vote shares, one value per segment."""
    target = shares(votes)
    predicted = np.clip(np.asarray(predicted, float), EPS, 1 - EPS)
    predicted = predicted / predicted.sum(-1, keepdims=True)
    ratio = np.where(target > 0, target / predicted, 1.0)
    return (target * np.log(ratio)).sum(-1)


def entropy(p):
    """Entropy in nats along the last axis, zero shares count as zero."""
    p = np.asarray(p, float)
    return -(p * np.log(np.where(p > 0, p, 1.0))).sum(-1)


def _log_choose(a, b):
    return gammaln(a + 1) - gammaln(b + 1) - gammaln(a - b + 1)


def rarefied_entropy(votes, m):
    """Exact mean entropy of the shares of m votes drawn without replacement from each segment."""
    votes = np.asarray(votes, float)
    n = votes.sum(-1, keepdims=True)
    if m < 1 or (n < m).any():
        raise ValueError("every segment needs at least m votes")
    total = np.zeros(votes.shape[:-1])
    for j in range(1, m + 1):
        possible = (votes >= j) & (n - votes >= m - j)
        kept, others = np.where(possible, votes, j), np.where(possible, n - votes, m - j)
        log_p = _log_choose(kept, j) + _log_choose(others, m - j) - _log_choose(n, m)
        share = j / m
        total -= share * np.log(share) * np.where(possible, np.exp(log_p), 0.0).sum(-1)
    return total


def draw_votes(votes, m, rng):
    """Draw m votes per segment without replacement."""
    votes = np.asarray(votes, int)
    if (votes.sum(-1) < m).any():
        raise ValueError("every segment needs at least m votes")
    return np.stack([rng.multivariate_hypergeometric(row, m) for row in votes])


def agreement(votes):
    """Chance that two different readers of a segment chose the same class."""
    votes = np.asarray(votes, float)
    n = votes.sum(-1)
    pairs = n * (n - 1)
    same = (votes * (votes - 1)).sum(-1)
    return np.divide(same, pairs, out=np.full_like(pairs, np.nan), where=pairs > 0)
