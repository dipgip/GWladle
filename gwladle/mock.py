"""
Synthetic Enterprise / PTMCMCSampler-style chains with known injected values.

These let every notebook and test run end-to-end without real PTA data, and
because the "truth" is known, they also show that the diagnostics recover it.

Two kinds of output are produced, matching what the loaders in ``gwladle.core`` read:

1. A HyperModel (product-space) run   -> ``write_hypermodel_run``
       <outdir>/chain_1.txt, pars.txt, model_labels.json
   Two models (0 = CURN, 1 = HD) with a chosen true odds ratio.

2. A batch of independent realizations -> ``write_realization_batch``
       <outdir>/sim_000/chain_1.txt, pars.txt
       <outdir>/sim_001/...
       <outdir>/truths.json
   Each realization is a separate noise draw around the same injected signal.

Chain files are tab-separated with the four columns PTMCMCSampler appends
(lnpost, lnlike, chain_accept, pt_accept) after the parameters in pars.txt.
"""

import json
from pathlib import Path

import numpy as np

# Pulsar names from the public NANOGrav pulsar list, used only as labels.
DEFAULT_PULSARS = ["J0030+0451", "J0437-4715", "J1713+0747", "J1744-1134", "J1909-3744"]

# Injected GWB values (log10 amplitude, spectral index) for the batch runs.
DEFAULT_GW_TRUTH = {"gw_log10_A": np.log10(2.4e-15), "gw_gamma": 13.0 / 3.0}

SAMPLER_COLUMNS = ["lnpost", "lnlike", "chain_accept", "pt_accept"]


#########################
# Building blocks
#########################
def _ar1(rng, n, mean, sd, rho=0.95, start=None, burn_len=0):
    """
    Autocorrelated samples around ``mean`` with stationary std ``sd``.

    If ``start`` is given, the first ``burn_len`` samples relax exponentially
    from ``start`` toward ``mean`` so the trace shows a visible burn-in.
    """
    eps = rng.normal(0.0, sd * np.sqrt(1 - rho**2), n)
    x = np.empty(n)
    x[0] = rng.normal(0.0, sd)
    for i in range(1, n):
        x[i] = rho * x[i - 1] + eps[i]
    x += mean
    if start is not None and burn_len > 0:
        t = np.arange(n)
        x += (start - mean) * np.exp(-t / (burn_len / 4.0))
    return x


def _correlated_pair(rng, n, mean, sd, corr, rho=0.95, burn_len=0, starts=None):
    """Two autocorrelated series with cross-correlation ``corr`` (e.g. log10_A vs gamma)."""
    a = _ar1(rng, n, 0.0, 1.0, rho)
    b = _ar1(rng, n, 0.0, 1.0, rho)
    b = corr * a + np.sqrt(1 - corr**2) * b
    out = [mean[0] + sd[0] * a, mean[1] + sd[1] * b]
    if starts is not None and burn_len > 0:
        decay = np.exp(-np.arange(n) / (burn_len / 4.0))
        out = [o + (s - m) * decay for o, s, m in zip(out, starts, mean)]
    return out


def _nmodel_trace(rng, n, odds_ratio, switch_prob):
    """
    Two-state Markov chain for the HyperModel index.

    The stationary fraction in model 1 is odds/(1+odds), so the odds ratio
    recovered from sample counts should match ``odds_ratio``. Values are
    continuous in [-0.5, 1.5) like Enterprise's ``nmodel`` and are rounded
    to get the model index.
    """
    p1 = odds_ratio / (1.0 + odds_ratio)
    # transition probs chosen so the stationary distribution is (1-p1, p1)
    a = switch_prob * p1          # 0 -> 1
    b = switch_prob * (1.0 - p1)  # 1 -> 0
    state = np.empty(n, dtype=int)
    state[0] = int(rng.random() < p1)
    u = rng.random(n)
    for i in range(1, n):
        if state[i - 1] == 0:
            state[i] = 1 if u[i] < a else 0
        else:
            state[i] = 0 if u[i] < b else 1
    return state + rng.uniform(-0.5, 0.5, n), state


def _sampler_columns(rng, n, lnlike_scale=1.0):
    lnlike = 5000.0 - lnlike_scale * rng.chisquare(10, n)
    lnpost = lnlike - rng.uniform(5, 15, n)
    chain_accept = np.clip(rng.normal(0.3, 0.03, n), 0, 1)
    pt_accept = np.clip(rng.normal(0.5, 0.05, n), 0, 1)
    return [lnpost, lnlike, chain_accept, pt_accept]


def _write_run(outdir, params, columns):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    data = np.column_stack(columns)
    np.savetxt(outdir / "chain_1.txt", data, delimiter="\t", fmt="%.6f")
    (outdir / "pars.txt").write_text("\n".join(params) + "\n")
    return outdir


#########################
# HyperModel run
#########################
def make_hypermodel_chain(n_samples=100_000, odds_ratio=3.0, switch_prob=0.3,
                          pulsars=DEFAULT_PULSARS, burn_len=2_000, seed=4):
    """
    Build an in-memory HyperModel chain: CURN (model 0) vs HD (model 1).

    Shared parameters (per-pulsar red noise) are sampled in both models.
    Model-specific GWB parameters are NaN when their model is inactive, which
    is how ``HMChain.get_model_chain`` tells shared and unique parameters apart.

    Returns
    -------
    data : ndarray, shape (n_samples, n_params + 4)
    params : list of str  (pars.txt contents; sampler columns not included)
    """
    rng = np.random.default_rng(seed)
    params, cols = [], []

    for psr in pulsars:
        lA, g = _correlated_pair(
            rng, n_samples,
            mean=(rng.uniform(-14.5, -13.5), rng.uniform(2.0, 5.0)),
            sd=(0.25, 0.6), corr=-0.7, burn_len=burn_len,
            starts=(rng.uniform(-17, -12), rng.uniform(0.5, 6.5)))
        params += [f"{psr}_red_noise_log10_A", f"{psr}_red_noise_gamma"]
        cols += [lA, g]

    nmodel, state = _nmodel_trace(rng, n_samples, odds_ratio, switch_prob)

    # GWB parameters. HD is a bit tighter/higher amplitude than CURN, as one would see
    # when the correlated model fits better.
    gw = {
        0: _correlated_pair(rng, n_samples, mean=(-14.35, 4.0), sd=(0.18, 0.45), corr=-0.85,
                            burn_len=burn_len, starts=(-16.0, 2.0)),
        1: _correlated_pair(rng, n_samples, mean=(-14.30, 4.2), sd=(0.15, 0.40), corr=-0.85,
                            burn_len=burn_len, starts=(-16.0, 2.0)),
    }
    for m, tag in [(0, "crn"), (1, "hd")]:
        lA, g = gw[m]
        inactive = state != m
        lA, g = lA.copy(), g.copy()
        lA[inactive] = np.nan
        g[inactive] = np.nan
        params += [f"gw_{tag}_log10_A", f"gw_{tag}_gamma"]
        cols += [lA, g]

    params.append("nmodel")
    cols.append(nmodel)
    cols += _sampler_columns(rng, n_samples)

    return np.column_stack(cols), params


def write_hypermodel_run(outdir, labels=None, **kwargs):
    """Write a HyperModel run to disk in Enterprise's layout. kwargs go to ``make_hypermodel_chain``."""
    data, params = make_hypermodel_chain(**kwargs)
    outdir = _write_run(outdir, params, data.T)
    labels = labels or {"0": "CURN", "1": "HD"}
    (outdir / "model_labels.json").write_text(json.dumps(labels, indent=2))
    return outdir


#########################
# Realization batch
#########################
def write_realization_batch(outdir, n_realizations=30, n_samples=8_000,
                            pulsars=DEFAULT_PULSARS, gw_truth=DEFAULT_GW_TRUTH,
                            biased_realizations=(), seed=1):
    """
    Write ``n_realizations`` independent single-model runs around a common injection.

    For each realization the posterior centre is the truth plus a random offset of
    one posterior width, so ~95% of 95% credible intervals should contain the truth
    (a calibrated pipeline). Realizations listed in ``biased_realizations`` get an
    extra 6-sigma shift in the GWB amplitude to give the outlier tools something to find.

    Returns the truths dictionary (also written to ``<outdir>/truths.json``).
    """
    rng = np.random.default_rng(seed)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    truths = {}
    for psr in pulsars:
        truths[f"{psr}_red_noise_log10_A"] = float(rng.uniform(-14.5, -13.5))
        truths[f"{psr}_red_noise_gamma"] = float(rng.uniform(2.0, 5.0))
    truths.update({k: float(v) for k, v in gw_truth.items()})
    params = list(truths)  # pulsar RN first, then gw_gamma/gw_log10_A ordering from gw_truth

    widths = {p: (0.2 if "log10_A" in p else 0.5) for p in params}
    widths["gw_log10_A"], widths["gw_gamma"] = 0.12, 0.35

    for r in range(n_realizations):
        cols = []
        for p in params:
            centre = truths[p] + rng.normal(0.0, widths[p])
            if p == "gw_log10_A" and r in biased_realizations:
                centre += 6 * widths[p]
            cols.append(_ar1(rng, n_samples, centre, widths[p], rho=0.9,
                             start=centre + rng.normal(0, 5 * widths[p]), burn_len=800))
        cols += _sampler_columns(rng, n_samples)
        _write_run(outdir / f"sim_{r:03d}", params, cols)

    (outdir / "truths.json").write_text(json.dumps(truths, indent=2))
    return truths
