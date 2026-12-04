
import numpy as np
import emcee
from .core import HMChain

import warnings


def compute_odds_ratio(hma, m1_id=1, m0_id=0, weights_ratio=1.0):
    """
    B10 = (Samples_M1 / Samples_M0) / (weight_M1 / weight_M0)
    """
    states = np.round(hma.chain[:, hma.nmodel_idx])
    n1 = np.sum(states == m1_id)
    n0 = np.sum(states == m0_id)
    
    if n0 == 0: 
        warnings.warn(f"No samples in model 0, return infinite Bayes Factor")
        return np.inf
    if n1 == 0:
        warnings.warn(f"No samples in model 1, return zero Bayes Factor")

    odds_ratio = n1/n0
    bf = odds_ratio / weights_ratio
    return bf

def compute_oddsratio_thinned(hma, m1_id = 1, m0_id=0, weight_ratio = 1.0):
    """
    Computes the odds ratio after thinning using autocorrelation
    
    :param hma: Description
    :param m1_id: Description
    :param m0_id: Description
    :param weight_ratio: Description
    """

    nmodel = hma.chain[:, hma.nmodel_idx]
    nmodel_reshaped = nmodel[:,np.newaxis] #for emcee

    try:
        tau = emcee.autocorr.integrated_time(nmodel_reshaped)[0]
        thin = int(np.ceil(tau))
    except emcee.autocorr.AutocorrError:
        warnings.warn(f"Chain to short for reliable autocorrelation. Falling back to safe thining for calculation.")
        thin = max(1,len(nmodel) // 100)

    # keep every tau-th sample so the remaining samples are roughly independent
    n_samples = np.round(nmodel[::thin]).astype(int)

    n1 = np.sum(n_samples == m1_id)
    n0 = np.sum(n_samples == m0_id)

    if n0 == 0: 
        warnings.warn(f"No samples in model 0, return infinite Bayes Factor")
        return np.inf
    if n1 == 0:
        warnings.warn(f"No samples in model 1, return zero Bayes Factor")
        return 0

    odds = n1/n0 
    bf = odds / weight_ratio
    return bf 

def compute_oddsratio_with_uncertainty(hma,
                                       m1_id = 1, m0_id = 0,
                                       weight_ratio = 1, n_iterations = 1000,
                                       method = 'bootstrap', bf_distribution = False):
    """
    Docstring for compute_oddsratio_with_uncertainty
    
    :param hma: Description
    :param m1_id: Description
    :param m0_id: Description
    :param weight_ratio: Description
    :param n_iterations: Description
    """

    #method check
    supported_methods = ['bootstrap','block']
    if method not in supported_methods:
        raise ValueError(f"Method '{method}' ot recognized. Choose from {supported_methods}")
    
    bfs = np.zeros(n_iterations)
    nmodel_vals = hma.chain[:, hma.nmodel_idx]
    n_samples = len(nmodel_vals)

    if method == "block": #does block boostrapping
        #get autocorrelatin to create block sizes off of
        tau = int(np.ceil(emcee.autocorr.integrated_time(nmodel_vals[:,np.newaxis])[0]))
        block_size = int(2*tau) #twice autocorrelation
        n_blocks = int(np.ceil(n_samples / block_size))
        block_sets = np.arange(block_size) #helps with speed to premake this template for use
    
    #loop through iterations (number of bootstraps)
    for i in range(n_iterations):

        #check block again to go here -> this allows a default to be normal 
        if method == 'block':
            starting_points = np.random.randint(0, n_samples - block_size + 1, size = n_blocks)
            idx = (starting_points[:,None] + block_sets).ravel() #quickly make 1d idexes for the nmodel locations 
            resampled = nmodel_vals[idx[:n_samples]] #if the length is greater than samples, it will from the block creation, we only go up to the same amount
        # Resample with replacement
        else:
        #normal bootstrapping -> only worried about points not blocks of points
            idx = np.random.choice(n_samples, size=n_samples, replace=True)
            resampled = nmodel_vals[idx]
        
        states = np.round(resampled)
        n1 = np.sum(states == m1_id)
        n0 = np.sum(states == m0_id)
        
        if n0 > 0:
            odds = n1/n0
            bfs[i] = odds / weight_ratio
        else:
            bfs[i] = np.inf


    #remove infinities for better values
    bfs_finite = bfs[np.isfinite(bfs)]
    #now check to make sure there is a value
    if len(bfs_finite) == 0:
        warnings.warn(f"All BFs calculations were infinite")
        return np.inf, 0.0
    
    if bf_distribution:
        return np.mean(bfs_finite), np.std(bfs_finite), bfs #last one is used for plotting later
    else: 
        return np.mean(bfs_finite), np.std(bfs_finite)


def compute_oddsratio_transitions(hma, m1_id=1, m0_id=0, weight_ratio=1.0):
    """
    Odds ratio with an uncertainty from counting model transitions in the chain
    (the same estimate as enterprise_extensions.model_utils.odds_ratio).

    Each stay in a model counts as one independent visit, so the error depends on
    how many times the chain switched models. 
    
    Uses the full chain in its original order

    :param hma: HMChain
    :param m1_id: model in the numerator
    :param m0_id: model in the denominator
    :param weight_ratio: prior weight ratio (weight_M1 / weight_M0)
    :return: (bf, sigma)
    """
    states = np.round(hma.chain[:, hma.nmodel_idx])
    in_m1 = states == m1_id
    in_m0 = states == m0_id

    n1 = np.sum(in_m1)
    n0 = np.sum(in_m0)

    if n0 == 0:
        warnings.warn(f"No samples in model {m0_id}, return infinite Bayes Factor")
        return np.inf, 0.0
    if n1 == 0:
        warnings.warn(f"No samples in model {m1_id}, return zero Bayes Factor")
        return 0.0, 0.0

    bf = (n1 / n0) / weight_ratio

    #number of times the chain leaves each model (in model at i, not at i+1)
    leave_m1 = np.sum(in_m1[:-1] & ~in_m1[1:])
    leave_m0 = np.sum(in_m0[:-1] & ~in_m0[1:])

    if leave_m1 == 0 or leave_m0 == 0:
        warnings.warn("Chain never left one of the models, uncertainty can't be estimated")
        return bf, np.nan

    #relative variance of each count: 1/visits - 1/samples
    sigma = bf * np.sqrt((n1 - leave_m1) / (n1 * leave_m1)
                         + (n0 - leave_m0) / (n0 * leave_m0))
    return bf, sigma


def compute_split_rhat(samples, num_splits=2):
    """Gelman-Rubin diagnostic by splitting a single chain."""
    n_per_split = len(samples) // num_splits
    segments = samples[:num_splits * n_per_split].reshape(num_splits, n_per_split)
    
    W = np.mean(np.var(segments, axis=1, ddof=1))
    B = (n_per_split / (num_splits - 1)) * np.sum((np.mean(segments, axis=1) - np.mean(segments))**2)
    
    var_plus = ((n_per_split - 1) / n_per_split) * W + (1 / n_per_split) * B
    if W > 0:
        return np.sqrt(var_plus / W)
    else:
        return 1.0
