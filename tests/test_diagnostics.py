import json

import numpy as np
import pytest

from gwladle import EnterpriseDiagnosticTool


@pytest.fixture(scope="module")
def tool(batch, tmp_path_factory):
    root, _ = batch
    nc = tmp_path_factory.mktemp("nc") / "batch.nc"
    return EnterpriseDiagnosticTool(master_dir=root, netcdf_file=nc, burn_frac=0.25, thin=5)


def test_requires_an_input():
    with pytest.raises(ValueError):
        EnterpriseDiagnosticTool()


def test_conversion(tool, batch):
    root, truths = batch
    post = tool.idata.posterior
    assert len(post.chain) == 12
    assert set(truths) <= set(post.data_vars)
    assert set(tool.find_params(param_type="amp")) >= {"gw_log10_A"}


def test_reload_from_netcdf(tool, batch):
    root, _ = batch
    nc = next(iter(tool.idata.posterior.attrs.values()), None)  # noqa: F841 (attrs are optional)
    path = root.parent / "reload.nc"
    tool.idata.to_netcdf(path)
    again = EnterpriseDiagnosticTool(netcdf_file=path)
    assert list(again.idata.posterior.data_vars) == list(tool.idata.posterior.data_vars)


def test_95ci_recovery_flags_biased_realization(tool, batch):
    _, truths = batch
    results, outliers = tool.check_95CI_recovery("gw_log10_A", truths["gw_log10_A"], show_summary=False)
    assert len(results) == 12
    assert "sim_003" in [o["chain"] for o in outliers]
    assert all(0 <= r["rank"] <= 1 for r in results)


def test_ensemble_metrics_and_outliers(tool, batch, tmp_path):
    _, truths = batch
    df = tool.calculate_ensemble_metrics(truths_dict=truths)
    assert {"Z_Ensemble", "Z_score_Truth"} <= set(df.columns)
    worst = df[df.Parameter == "gw_log10_A"].sort_values("Z_score_Truth", key=abs).iloc[-1]
    assert worst.Realization == "sim_003"

    report = tool.get_realization_outlier_report(search_terms=["gw"])
    assert report.iloc[0].Realization_Name == "sim_003"

    out = tool.export_outlier_report(truths, sigma_threshold=3.0, output_dir=tmp_path / "outliers")
    assert (tmp_path / "outliers" / "outlier_list.csv").exists()
    assert len(out) >= 1


def test_compare_realizations(tool, batch):
    _, truths = batch
    styled = tool.compare_realizations([0, 3], search_terms="gw", truths=truths)
    assert "realization_sim_003_bias" in styled.data.columns


def test_plots_run(tool, batch):
    _, truths = batch
    assert tool.plot_chain_comparison(search_terms="gw", truths=truths, show_plot=False) is not None
    assert tool.plot_2D_posteriors("gw", truths=truths, show_plot=False) is not None
