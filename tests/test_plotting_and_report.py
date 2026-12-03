import matplotlib.pyplot as plt
import numpy as np
import pytest

from gwladle import plotting as P
from gwladle.utils import generate_pdf_report, save_pdf_plots


@pytest.mark.parametrize("fn,kwargs", [
    (P.plot_nmodel_trace, dict(shade_models=True, show_stats=True, show_avg=True)),
    (P.plot_running_bf, {}),
    (P.plot_odds_ratio_distribution, dict(n_iterations=50, show_stats=True)),
    (P.plot_model_ratios_sizedbar, {}),
    (P.plot_model_ratio_flower, {}),
    (P.plot_all_parameters, {}),
    (P.plot_unique_parameters, {}),
    (P.plot_model_parameters, dict(model_id=0, pattern="gw")),
    (P.plot_shared_parameters, dict(param_names=["J1909"])),
    (P.plot_unique_but_same_parameters, dict(stems=["log10_A", "gamma"], prefix="gw")),
])
def test_hypermodel_plots(hma, fn, kwargs):
    assert isinstance(fn(hma, **kwargs), plt.Figure)


def test_pp_plot():
    ranks = np.random.default_rng(0).uniform(size=200)
    fig, stats = P.plot_mcmc_pp(ranks)
    assert isinstance(fig, plt.Figure)
    assert stats["p_value"] > 0.01


def test_pdf_report(hma, tmp_path):
    paths = {"trace": tmp_path / "trace.png", "bar": tmp_path / "bar.png"}
    save_pdf_plots(P.plot_nmodel_trace(hma, figsize=(8, 3)), paths["trace"])
    save_pdf_plots(P.plot_model_ratios_sizedbar(hma), paths["bar"])
    out = tmp_path / "report.pdf"
    generate_pdf_report(
        output_path=str(out), chain_id="Mock CURN vs HD", run_info="synthetic test chain",
        stats_data=[("Switch rate", f"{hma.switch_rate:.3f}")],
        plot_paths={k: str(v) for k, v in paths.items()},
        layout=[{"header": "Diagnostics", "elements": ["trace", "table"]},
                {"num_cols": 2, "elements": ["bar"]}])
    assert out.exists() and out.read_bytes()[:4] == b"%PDF"
