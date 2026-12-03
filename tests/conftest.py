import matplotlib
matplotlib.use("Agg")  # no display needed

import pytest
import matplotlib.pyplot as plt

from gwladle import HMChain, load_hypermodel_chain
from gwladle.mock import write_hypermodel_run, write_realization_batch

TRUE_ODDS = 3.0


@pytest.fixture(scope="session")
def hm_dir(tmp_path_factory):
    return write_hypermodel_run(tmp_path_factory.mktemp("hm"), odds_ratio=TRUE_ODDS,
                                n_samples=40_000, seed=0)


@pytest.fixture(scope="session")
def hma(hm_dir):
    data, params = load_hypermodel_chain(hm_dir)
    return HMChain(data, params, burn=0.25)


@pytest.fixture(scope="session")
def batch(tmp_path_factory):
    root = tmp_path_factory.mktemp("batch")
    truths = write_realization_batch(root, n_realizations=12, n_samples=3_000,
                                     biased_realizations=(3,), seed=1)
    return root, truths


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")
