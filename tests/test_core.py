import numpy as np
import pytest

from gwladle import HMChain, load_hypermodel_chain, load_model_labels
from conftest import TRUE_ODDS


def test_loader_appends_sampler_columns(hm_dir):
    data, params = load_hypermodel_chain(hm_dir)
    assert params[-4:] == ["lnpost", "lnlike", "pt_accept", "chain_accept"]
    assert data.shape[1] == len(params)
    assert "nmodel" in params


def test_loader_missing_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_hypermodel_chain(tmp_path)


def test_model_labels(hm_dir, tmp_path):
    assert load_model_labels(hm_dir) == {"0": "CURN", "1": "HD"}
    assert load_model_labels(tmp_path) == {}


def test_burn_validation(hm_dir):
    data, params = load_hypermodel_chain(hm_dir)
    with pytest.raises(ValueError):
        HMChain(data, params, burn=1.0)
    assert len(HMChain(data, params, burn=0.5).chain) == len(data) - int(len(data) * 0.5)


def test_models_and_fractions(hma):
    assert list(hma.model_ids) == [0, 1]
    frac = hma.model_fractions()
    assert sum(frac.values()) == pytest.approx(1.0)
    assert frac[1] == pytest.approx(TRUE_ODDS / (1 + TRUE_ODDS), abs=0.03)
    assert 0 < hma.switch_rate < 1


def test_model_chain_separates_unique_parameters(hma):
    m0 = hma.get_model_chain(0)
    m1 = hma.get_model_chain(1)
    assert "gw_crn_log10_A" in m0 and "gw_hd_log10_A" not in m0
    assert "gw_hd_log10_A" in m1 and "gw_crn_log10_A" not in m1
    shared = "J1909-3744_red_noise_gamma"
    assert shared in m0 and shared in m1
    assert len(m0) + len(m1) == len(hma.chain)


def test_to_arviz(hma):
    idata = hma.to_arviz(1)
    assert "gw_hd_gamma" in idata.posterior.data_vars
