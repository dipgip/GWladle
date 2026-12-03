"""GWladle: post-processing and diagnostics for Enterprise PTA MCMC chains."""

#core imports
from .core import (HMChain,
                   load_hypermodel_chain,
                   load_model_labels,
                   EnterpriseDiagnosticTool)
#stats imports
from .stats import (compute_odds_ratio,
                    compute_oddsratio_thinned,
                    compute_oddsratio_with_uncertainty,
                    compute_split_rhat)

#plotting imports
from .plotting import (plot_shared_parameters,
                       plot_all_parameters,
                       plot_model_parameters,
                       plot_nmodel_trace,
                       plot_odds_ratio_distribution,
                       plot_running_bf,
                       plot_unique_paramters,
                       plot_unique_parameters,
                       plot_unique_but_same_parameters,
                       plot_model_ratios_sizedbar,
                       plot_model_ratio_flower,
                       plot_mcmc_pp)
#utils imports
from .utils import (HMReport,
                    save_pdf_plots,
                    generate_pdf_report)

__version__ = "0.1.0"
