# GWladle

Post-processing and visualization tools for pulsar timing array (PTA) MCMC chains produced by
[Enterprise](https://github.com/nanograv/enterprise) and PTMCMCSampler.

The Python package is `gwladle`. It has two main parts:

**HyperModel (product-space) analysis**: `HMChain`
- Load a HyperModel chain (`chain_1.txt` + `pars.txt`), apply burn-in, and split samples by model
- Odds ratios (Bayes factors) from model sample counts, with autocorrelation thinning and
  bootstrap / block-bootstrap uncertainties
- Plots: `nmodel` trace, running odds ratio, odds-ratio distribution, model fractions,
  and shared vs model-specific parameter posteriors
- Configurable PDF report generation

**Ensemble diagnostics across many runs**: `EnterpriseDiagnosticTool`
- Combine many Enterprise output directories into a single NetCDF file (xarray / ArviZ)
- Compare posteriors across realizations against injected values
- 95% credible-interval recovery, ensemble and truth z-scores, diagnostic heatmaps,
  and outlier reports

## Layout

```
gwladle/
  core.py       HMChain, chain loaders, EnterpriseDiagnosticTool
  stats.py      odds ratios and uncertainties, split R-hat
  plotting.py   HyperModel plots
  utils.py      PDF report builder
```

## Status

This is research code under active development. Example notebooks and tests are coming.
