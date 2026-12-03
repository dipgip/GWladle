import numpy as np
import pytest

from gwladle.stats import (compute_odds_ratio, compute_oddsratio_thinned,
                         compute_oddsratio_with_uncertainty, compute_split_rhat)
from conftest import TRUE_ODDS


def test_odds_ratio_recovers_injection(hma):
    assert compute_odds_ratio(hma) == pytest.approx(TRUE_ODDS, rel=0.15)


def test_odds_ratio_prior_weights(hma):
    # doubling the prior weight ratio halves the Bayes factor
    assert compute_odds_ratio(hma, weights_ratio=2.0) == pytest.approx(compute_odds_ratio(hma) / 2)


def test_thinned_odds_ratio(hma):
    assert compute_oddsratio_thinned(hma) == pytest.approx(TRUE_ODDS, rel=0.3)


@pytest.mark.parametrize("method", ["bootstrap", "block"])
def test_uncertainty(hma, method):
    np.random.seed(0)
    mean, std, dist = compute_oddsratio_with_uncertainty(hma, n_iterations=200, method=method,
                                                         bf_distribution=True)
    assert mean == pytest.approx(TRUE_ODDS, rel=0.15)
    assert std > 0 and len(dist) == 200


def test_block_bootstrap_is_wider(hma):
    # samples are autocorrelated, so an iid bootstrap underestimates the error
    np.random.seed(0)
    _, std_iid = compute_oddsratio_with_uncertainty(hma, n_iterations=300, method="bootstrap")
    _, std_blk = compute_oddsratio_with_uncertainty(hma, n_iterations=300, method="block")
    assert std_blk > std_iid


def test_unknown_method(hma):
    with pytest.raises(ValueError):
        compute_oddsratio_with_uncertainty(hma, method="jackknife")


def test_split_rhat():
    rng = np.random.default_rng(0)
    assert compute_split_rhat(rng.normal(size=10_000)) == pytest.approx(1.0, abs=0.01)
    drifting = np.concatenate([rng.normal(0, 1, 5000), rng.normal(5, 1, 5000)])
    assert compute_split_rhat(drifting) > 1.5
