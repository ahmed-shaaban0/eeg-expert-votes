import itertools

import numpy as np
import pytest

from eegvotes.votes import agreement, draw_votes, entropy, kl_rows, rarefied_entropy, shares


def test_kl_is_zero_for_the_votes_themselves_and_positive_otherwise():
    votes = np.array([[3, 0, 0, 0, 0, 7], [1, 1, 1, 1, 1, 1]])
    assert np.allclose(kl_rows(votes, shares(votes)), 0, atol=1e-9)
    assert (kl_rows(votes, np.full((2, 6), 1 / 6))[:1] > 0).all()


def test_kl_against_a_hand_calculation():
    value = kl_rows([[1, 1, 0]], [[0.25, 0.5, 0.25]])[0]
    assert value == pytest.approx(0.5 * np.log(2))


def test_rarefied_entropy_against_all_subsets():
    votes = np.array([3, 2, 1, 0])
    cards = np.repeat(np.arange(4), votes)
    for m in range(1, 7):
        subsets = [np.bincount(c, minlength=4) / m for c in itertools.combinations(cards, m)]
        assert rarefied_entropy(votes[None], m)[0] == pytest.approx(entropy(subsets).mean())


def test_rarefied_entropy_rises_with_more_votes_and_ends_at_the_plain_entropy():
    votes = np.array([[4, 3, 2, 1], [9, 1, 0, 0]])
    curve = np.array([rarefied_entropy(votes, m) for m in range(1, 11)])
    assert np.allclose(curve[0], 0)
    assert (np.diff(curve, axis=0) >= -1e-12).all()
    assert np.allclose(curve[-1], entropy(shares(votes)))


def test_rarefied_entropy_refuses_more_votes_than_there_are():
    with pytest.raises(ValueError):
        rarefied_entropy([[1, 1]], 3)


def test_drawn_votes_are_part_of_the_original_votes():
    rng = np.random.default_rng(0)
    votes = np.array([[5, 0, 3], [1, 1, 8]])
    drawn = draw_votes(votes, 4, rng)
    assert (drawn.sum(1) == 4).all() and (drawn <= votes).all()


def test_agreement_is_the_share_of_equal_pairs():
    assert np.allclose(agreement([[3, 0], [2, 1]]), [1, 1 / 3])
    assert np.isnan(agreement([[1, 0]])[0])
