import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec

from .stats import compute_odds_ratio,compute_oddsratio_with_uncertainty

import warnings

#colors that I use throughout for the two models
c_m0 = '#4C72B0' # Muted Blue
c_m1 = '#DD8452' # Muted Orange

def plot_nmodel_trace(hma, shade_models = False, show_stats = False, show_avg = False, figsize = (10,4),savefig = None,
                      window = None):
    """
    Plots the trace of the Nmodel parameter in the Hypermodel chain.

    window: (start, stop) tuple of iterations to zoom in on. Long chains look like a solid block,
            so a window of a few thousand samples shows the model switching much more clearly.
            Stats in the text box are always for the full chain.
    """

    fig, ax = plt.subplots(figsize=figsize)
    nmod = hma.chain[:, hma.nmodel_idx]
    iterations = np.arange(len(nmod))
    if window is not None:
        sl = slice(*window)
        nmod, iterations = nmod[sl], iterations[sl]

    ax.plot(iterations,nmod, lw=0.5, color='#333333', alpha=0.5)
    ax.axhline(0.5, color='black', ls='--', lw=1.5)

    if shade_models:
        ymin, ymax = ax.get_ylim()
        ax.axhspan(ymin, 0.5, alpha=0.15, color=c_m0, label='Model 0',)
        ax.axhspan(0.5, ymax, alpha=0.15, color=c_m1, label='Model 1')

        #stronger end border
        ax.axhline(ymin,color= c_m0,lw=1.5,alpha=0.5)
        ax.axhline(ymax,color=c_m1,lw=1.5,alpha = 0.5)

    if show_avg: #think I want to make this its own figure below the trace
        #plots running average of Nmodel -> idk seemed like fun
        running_avg = np.cumsum(nmod) / np.arange(1, len(nmod) + 1)
        ax.plot(iterations,running_avg, lw=0.4, color='firebrick')

    
    ax.set_ylabel(r'$n_{\mathrm{model}}$')
    ax.set_xlabel('Iteration')

    ax.set_title('Trace plot: Nmodel')
    if shade_models:
        ax.legend(loc="lower right")

    if show_stats:
        # Add text box with stats of run
        prev = hma.model_fractions()
        stats_text = (
            f"Switch rate: {hma.switch_rate:.4f}\n"
            f"Model 0: {prev[0]:.1%}\n"
            f"Model 1: {prev[1]:.1%}"
        )
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
                fontsize=9, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    return fig

def plot_shared_parameters(hma, param_names):
    """
    Overlays posterior histograms of parameters shared between both models.
    
    """
    m0_df = hma.get_model_chain(0)
    m1_df = hma.get_model_chain(1)
    

    #get the shared paramters -> exact names or substrings (e.g. 'J1909' or 'gamma')
    if isinstance(param_names, str):
        param_names = [param_names]
    shared_pars = [c for c in m0_df.columns
                   if c in m1_df.columns and any(t == c or t in c for t in param_names)]
    if not shared_pars:
        print("NO SHARED PARAMETERS")
        return None
    
    ncols = 3
    nrows = int(np.ceil(len(shared_pars) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 3* nrows))
    axes = np.atleast_1d(axes).flatten()
    
    #plot shared
    for i, name in enumerate(shared_pars):

        #for naming axis
        col = i % ncols 
        axes[i].hist(m0_df[name], bins=40, density=True, alpha=0.5, label='Model 0', color=c_m0)
        axes[i].hist(m1_df[name], bins=40, density=True, alpha=0.5, label='Model 1', color=c_m1)

        axes[i].set_xlabel(f"{name}")
        if col == 0:
            axes[i].set_ylabel("PDF")
        else:
            axes[i].set_ylabel('')
    
    # Hide unused axes
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)
        
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc = 'upper right')

    fig.suptitle("Shared Model Parameters",fontsize=14,fontweight='bold',y=1.01)
    plt.tight_layout()

    return fig

def plot_all_parameters(hma,):
    """
    Plots ALL the parameters with shared overlaid and unique by themselves.

    :param hma: Description
    """
    m0_df = hma.get_model_chain(0)
    m1_df = hma.get_model_chain(1)
    
    # Get all unique parameter names across both models
    # Using a list of the union to preserve the order of pars
    all_params = list(dict.fromkeys(list(m0_df.columns) + list(m1_df.columns)))
    
    ncols = 3
    nrows = int(np.ceil(len(all_params) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 3 * nrows))
    axes = np.atleast_1d(axes).flatten()
    
    for i, name in enumerate(all_params):
        ax = axes[i]
        col = i % ncols 
        
        in_m0 = name in m0_df.columns
        in_m1 = name in m1_df.columns

        # Plot Model 0 if it exists
        if in_m0:
            ax.hist(m0_df[name], bins=40, density=True, alpha=0.5, 
                    label='Model 0' if not in_m1 else 'Model 0 (Shared)', 
                    color=c_m0)
        
        # Plot Model 1 if it exists
        if in_m1:
            ax.hist(m1_df[name], bins=40, density=True, alpha=0.5, 
                    label='Model 1' if not in_m0 else 'Model 1 (Shared)', 
                    color=c_m1)

        ax.set_xlabel(name, fontweight='bold')
        ax.set_ylabel("PDF" if col == 0 else "")
        
        

    # Hide unused axes
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper right', bbox_to_anchor=(1.0, 1.0))
    fig.suptitle("Comparison of All Model Parameters", fontsize=14, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    return fig

def plot_model_parameters(hma, model_id, pattern=None, ncols=4,histtype = 'stepfilled'):
    """
    Plots paramters in the given model. 
    """

    # Get all parameters for this model
    df = hma.get_model_chain(model_id)

    # Apply pattern filter search
    if pattern:
        plot_cols = [c for c in df.columns if pattern in c]
    else:
        plot_cols = [c for c in df.columns]
        
    if not plot_cols:
        print(f"No parameters found for Model {model_id} with pattern '{pattern}'")
        return None

    nrows = int(np.ceil(len(plot_cols) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4*ncols, 3*nrows))
    axes = np.atleast_1d(axes).flatten()
    
    colors = {0:c_m0,1:c_m1}
    color = colors[model_id] #gets color that should stay consistent with model ID
    
    for i, name in enumerate(plot_cols):
        axes[i].hist(df[name], bins=40, density=True, alpha=1, color=color, histtype=histtype)
        axes[i].set_xlabel(f"{name}")
        axes[i].set_ylabel("PDF")
        
    # Hide unused axes
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)
        
    fig.suptitle(f"Model {model_id} parameters", fontsize=14, y=1.0)
    plt.tight_layout()

    return fig

def plot_unique_paramters(hma,pattern=None,ncols =4):
 
    # Identify the unique parameters for every model
    model_ids = hma.model_ids
    all_unique_info = [] # Store as (name, model_id, data)

    for m_id in model_ids:
        df = hma.get_model_chain(m_id)
        
        # Compare against the aggregate of all OTHER models
        other_models = [i for i in model_ids if i != m_id]
        other_cols = set()
        for o_id in other_models:
            other_cols.update(hma.get_model_chain(o_id).columns)
        
        # Find columns unique to the current model
        unique_cols = [c for c in df.columns if c not in other_cols]
        
        # Filter by given pattern 
        if pattern:
            unique_cols = [c for c in unique_cols if pattern in c]
            
        for col in unique_cols:
            all_unique_info.append((col, m_id, df[col].values))

    if not all_unique_info:
        print(f"No unique parameters found matching pattern: '{pattern}'")
        return None

    # Setup the Plotting Grid
    num_plots = len(all_unique_info)
    nrows = int(np.ceil(num_plots / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4*ncols, 3.5*nrows))
    axes = np.atleast_1d(axes).flatten()

    # Plotting Loop
    for i, (name, m_id, data) in enumerate(all_unique_info):
        color = f'C{m_id}'  # Consistent coloring: M0=Blue, M1=Orange
        axes[i].hist(data, bins=40, density=True, alpha=0.6, color=color, 
                     label=f"Model {m_id}")
        
        axes[i].set_xlabel(f"{name}")
        axes[i].set_ylabel("PDF")
        axes[i].legend(loc='upper right', fontsize=8)

    # Hide unused axes
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle(f"Unique Parameters", fontsize=16, y=1.02)
    plt.tight_layout()

    return fig

def plot_unique_but_same_parameters(psc, stems, prefix = 'gw', model_ids=(0, 1),ncols=3):

    """
    If you want to this will plot uniquely named parameters between models that are similar in idea/concept/functionality
    such as 'gw_crn_gamma' and gw_hd_gamma' and plot them together. 

    Param:
    psc: obj
        My HM object
    stems: list
        The list of comparisons words to plot together

    """

    m0_df = psc.get_model_chain(model_ids[0])
    m1_df = psc.get_model_chain(model_ids[1])

    if isinstance(stems, str):
            stems = [stems]

    
    valid_stems = []
    for stem in stems:
        # match be prefix and the stem
        match0 = [c for c in m0_df.columns if c.startswith(prefix) and stem in c]
        match1 = [c for c in m1_df.columns if c.startswith(prefix) and stem in c]
        if match0 or match1:
            #checks for any matches and updates the plotting holders with found matches
            col0 = match0[0] if match0 else None #updates if this one had a match
            col1 = match1[0] if match1 else None #updates if the one ahd a match
            valid_stems.append((stem,col0,col1)) #hold everything together
        else:
            print(f"Warning: '{prefix}' + '{stem}' not found in either model. Moving to next stem")
    if not valid_stems:
        print(f"NO PARAMETERS FOUND")
        return None
    
    #now plot them 
    n_stems = len(stems)
    use_ncols = min(n_stems,ncols)
    nrows = int(np.ceil(n_stems / use_ncols))

    fig, axes = plt.subplots(nrows, use_ncols, figsize=(4 * use_ncols, 3*nrows))
    axes = np.atleast_1d(axes).flatten()
    for i, (stem, col0, col1) in enumerate(valid_stems): #has them all together

        if col0:
            axes[i].hist(m0_df[col0], bins=40, density=True, alpha=0.5, 
                         label=f"M{model_ids[0]}", color=c_m0)
        
        if col1:
            axes[i].hist(m1_df[col1], bins=40, density=True, alpha=0.5, 
                         label=f"M{model_ids[1]}", color=c_m1)

        axes[i].set_xlabel(f"{prefix}_{stem}")
        axes[i].set_ylabel("PDF")
        axes[i].legend(fontsize=8)

    for j in range(len(valid_stems),len(axes)):
        axes[j].axis('off')
    fig.suptitle(f"Model Parameters", fontsize=14,fontweight='bold',y=1.01,x=0.5)
    plt.tight_layout()
    return fig

def plot_running_bf(hma, m1_id=1, m0_id=0, stepsize=50, figsize = (10,6)):

    """
    Plots the odds ratio over the length of the chain. Second figure is 
    """

    from copy import copy 

    total_len = len(hma.chain)
    steps = np.linspace(total_len // 10, total_len, stepsize, dtype=int)
    bfs = []
    
    # Cretate tempory objects so they can increase in length and I don't mess up the original object
    temp_hma = copy(hma)
    
    for s in steps:
        temp_hma.chain = hma.chain[:s]
        bfs.append(compute_odds_ratio(temp_hma, m1_id, m0_id))
    
    bfs = np.array(bfs)
    log_bfs = np.log10(bfs)
    fig = plt.figure(figsize=figsize)
    gs = GridSpec(2,1, height_ratios=[3,1],hspace=0.1,)

    #add these personalized grids to the figure
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1],sharex=ax1)

    #bf vs samples plot
    #currently just repo
    avg_last10 = np.mean(log_bfs[-10:])
    ax1.plot(steps, log_bfs, marker='o', markersize=4, lw=2, color = 'slategray')
    ax1.axhline(avg_last10, color='0.3', ls='--', lw=1.5,
               label=f'Final Mean: {avg_last10:.2f}')
    
    ax1.set_ylabel(r'$log_{10}$ Odds Ratio')
    ax1.set_title('Odds ratio evolution')
    ax1.legend(loc='upper right')
    ax1.grid(True, which="both", ls="-", alpha=0.2)

    #plotting the relative change of the vlaues 
    relative_change = np.abs(np.diff(bfs) / bfs[:-1])
    ax2.plot(steps[1:], relative_change, marker='.', markersize=3, 
             lw=1.2, color='slategray')
    
    ax2.axhline(0.01, color='firebrick', ls='--', lw=1, label='1% threshold') #liking the firebrick over just 'red'
    #another fancy update, highlight parts where change is below 1%!!
    stable_mask = relative_change < 0.01
    ax2.fill_between(steps[1:], 0, relative_change, where=stable_mask, 
                     color='seagreen', alpha=0.2)
    

    ax2.set_xlabel('Chain Samples')
    ax2.tick_params(axis='x',which='both',top=True, direction='inout',)

    ax2.set_ylabel('Relative\nChange')
    ax2.set_yscale('log')
    ax2.legend(loc='upper right', fontsize=8)
    ax2.grid(True, which="both", ls="-", alpha=0.2)

    #fixing up the plot more
    plt.setp(ax1.get_xticklabels(),visible = False)

    return fig


def plot_odds_ratio_distribution(hma, m1_id=1, m0_id= 0,
                                n_iterations= 1000,weights_ratio = 1,
                                method ='bootstrap', show_stats = False,
                                bins = 20, figsize  = (10, 6)):
    """
    Plots histogram of Bayes factor distribution from multiple calculations.
    """

    from .stats import compute_oddsratio_with_uncertainty
    
    # Compute BF distribution
    bfmean,bfstd,bfs = compute_oddsratio_with_uncertainty(hma=hma, 
                                                          m1_id=m1_id, m0_id=m0_id, 
                                                          n_iterations=n_iterations, weight_ratio=weights_ratio,
                                                          method=method,bf_distribution=True)
    
    # Remove infinities for plotting
    bf_finite = bfs[np.isfinite(bfs)]
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Bfs distribution
    ax.hist(bf_finite, bins=bins, histtype='step', color='#2E86AB', 
            linewidth=2, label='BF Distribution')
    ax.axvline(bfmean, color='black', linestyle='-', linewidth=1.3, 
               label=f'Mean: {bfmean:.4f}')
    
    # Add shaded region for ±1 std
    ax.axvspan(bfmean - bfstd, #plus 1 sigma
               bfmean + bfstd, #minus 1 sigma
               alpha=0.2, color='gray', label=fr'$\pm 1\sigma$: {bfstd:.4f}')
    
    # Labels and formatting
    ax.set_xlabel('Bayes Factor', fontsize=12)
    ax.set_ylabel('Density', fontsize=12)
    ax.set_title(f'Bayes Factor Distribution (N={n_iterations})', 
                fontsize=14)
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    
    # Add text box with statistics 
    if show_stats:
        stats_text = (
            f"Mean BF: {bfmean:.4f}\n"
            f"Std BF: {bfstd:.4f}\n"
            f"log₁₀(BF): {np.log10(bfmean):.2f}"
        )
        ax.text(0.98, 0.98, stats_text, transform=ax.transAxes,
                fontsize=10, verticalalignment='top', horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()

    return fig

def plot_model_ratios_simplebar(psc, figsize=(8, 2)):

    """
    Plots a bar chart showing the percentage the sampler spends in each model
    
    :param psc: Description
    :param figsize: Description
    :return: Description
    :rtype: Figure
    """

    frac = psc.model_fractions()
    
    # get a sorted model list 
    sorted_keys = sorted(frac.keys())

    #pull out values for each model and get colors 
    color_map = {0:c_m0, 1:c_m1, 2:'C3'}
    colors = [color_map.get(m, '#cccccc') for m in sorted_keys]

    fig, ax = plt.subplots(figsize=figsize)

    # Make 1 bar chart from the left 
    left = 0
    for i, m in enumerate(sorted_keys):
        width = frac[m]
        bar = ax.barh(0, width, left=left, color=colors[i], edgecolor='white', height=0.6)
        
        #write which model and amount
        if width > 0.05: # Only label if the slice is big enough
            ax.text(left + width/2, 0, f"M{m}\n{width:.1%}", 
                    va='center', ha='center', color='white', 
                    fontweight='bold', fontsize=10)
        left += width

    # 4. Clean up the "Chart Junk"
    ax.set_yticks([]) # Remove y-axis
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(['0%', '25%', '50%', '75%', '100%'], color='gray', fontsize=9)
    
    # Remove all spines
    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.set_title('Posterior Model Probability', loc='left', pad=15, fontweight='bold')
    
    plt.tight_layout()
    return fig

def plot_model_ratios_sizedbar(hma, figsize=(8, 2)):
    """
    Makes a bar plot that diverges at the middle to convey weight to one side or the other. Works for 2 models
    
    :param hma: Description
    :param figsize: Description
    :return: Description
    :rtype: Figure
    """
    frac = hma.model_fractions()
    # Ensure we have both, default to 0 if one isn't there
    p0 = frac.get(0, 0)
    p1 = frac.get(1, 0)
    
    
    fig, ax = plt.subplots(figsize=figsize)
    
    #Need 2 bars each at the center going opposite ways 
    ax.barh(0, -(p0), color=c_m0, height=0.5, label='Model 0', align='center', alpha=0.9)
    ax.barh(0, p1, color=c_m1, height=0.5, label='Model 1', align='center', alpha=0.9)
    
    #zero line
    ax.axvline(0, color='black', lw=1.5)
    
    #Add the labels for each
    #added them at the end since it looked better than on top 
    ax.text(-p0 - 0.02, 0, f'Model 0\n{p0:.2f}', va='center', ha='right', fontweight='bold', color=c_m0)
    ax.text(p1 + 0.02, 0, f'Model 1\n{p1:.2f}', va='center', ha='left', fontweight='bold', color=c_m1)
    
    #better plot stuff
    ax.set_xlim(-1.05, 1.05)
    ax.set_yticks([])
    ax.set_xticks([-1, -0.5, 0, 0.5, 1])
    ax.set_xticklabels(['1', '0.5', '0', '0.5', '1'], color='gray', fontsize=9)
    
    # Remove spines
    for s in ['top', 'right', 'left']: #liked the bottome there
        ax.spines[s].set_visible(False)
        
    ax.set_title('Model Fractions', pad=20, fontweight='bold', fontsize=12)
    
    plt.tight_layout()
    return fig


def plot_model_ratio_flower(hma, figsize=(8, 4)):
    """
    Plots model fractions as a polar plot (bar chart that looks like a pie chart kind of). This is
    mimiced off of la_forge noise flower
    
    :param hma: Description
    :param figsize: Description
    """
    from matplotlib.colors import to_rgba #for color scaling

    frac = hma.model_fractions()

    sorted_keys = sorted(frac.keys())
    fractions = np.array([frac[m] for m in frac])

    color_map = {0:c_m0, 1:c_m1, 2:'C2'}
    colors = [color_map.get(m, '#cccccc') for m in sorted_keys]
    
    
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, polar=True) #polar plot
    
    #Need to get circular steps and split by number of models
    n_models = len(sorted_keys)
    theta = np.linspace(0.0, 2 * np.pi, n_models, endpoint=False)
    # Width of each wedge
    width = (2 * np.pi / n_models) * 0.95 #don't quite touch! It looks WAYYY better this way

    ####
    # for som prettier plotting
    #####
    #scale alpha by amount
    face_colors = []
    for i, p in enumerate(fractions):
        alpha = 0.2 + (p * 0.8) # Maps 0-1 probability to 0.2-1.0 alpha
        color_with_alpha = to_rgba(colors[i % len(colors)], alpha=alpha)
        face_colors.append(color_with_alpha)
    ###########

    #make small hole at center
    bars = ax.bar(theta, fractions, width=width, bottom=0.1, 
                  color=face_colors, edgecolor='white', lw=1)

    #The styling to go around and with weight
    ax.set_theta_zero_location("N") # Put first model at top
    ax.set_theta_direction(-1)      # Clockwise
    
    # Set labels for the models
    labels = [f"M{m}\n{p:.1%}" for m, p in zip(sorted_keys, fractions)]
    ax.set_xticks(theta)
    ax.set_xticklabels(labels, fontweight='bold')
    
    ax.set_ylim(0,1.0+0.1)
    ax.set_yticklabels([])
    ax.spines['polar'].set_visible(False)
    ax.grid(True, alpha=0.3)
    
    ax.set_title('Posterior Model Probability', pad=20, fontweight='bold')
    return fig



#################################################################
#################################################################
def plot_corner_comparison(psc, params, model_ids= (0, 1),
                           figsize= (12, 12)):
    """
    Side-by-side corner plots for comparing models.
    
    Requires: corner package (pip install corner)
    
    Parameters
    ----------
    psc : ProductSpaceChain
        Chain object
    params : list of str
        Parameters to include
    model_ids : tuple of int
        Models to compare
    figsize : tuple
        Figure size
    
    Returns
    -------
    plt.Figure
        Matplotlib figure
    
    Examples
    --------
    >>> import corner
    >>> params = ['efac', 'equad', 'gw_gamma', 'gw_log10_A']
    >>> fig = plot_corner_comparison(psc, params)
    """
    
    
    try:
        import corner  # optional dependency, only needed here
    except ImportError as e:
        raise ImportError("plot_corner_comparison() needs the corner package: pip install corner") from e

    fig = plt.figure(figsize=figsize)
    
    colors = ['#457B9D', '#E63946']
    
    for i, mid in enumerate(model_ids):
        df = psc.get_model_chain(mid)
        
        # Select only requested parameters that exist
        available = [p for p in params if p in df.columns]
        if not available:
            warnings.warn(f"No requested parameters found in Model {mid}")
            continue
        
        data = df[available].values
        
        # Create corner plot
        corner.corner(data, labels=available, color=colors[i],
                     fig=fig, plot_datapoints=False, 
                     plot_density=False, fill_contours=True,
                     levels=(0.68, 0.95), alpha=0.4,
                     label=f'Model {mid}')
    
    fig.suptitle('Model Comparison (Corner Plots)', fontsize=14, y=0.995)
    
    return fig


# correctly spelled alias, the original name is kept so older notebooks still work
plot_unique_parameters = plot_unique_paramters


def plot_mcmc_pp(ranks, show_stats=True, figsize=(6, 6)):
    """
    P-P plot of the truth's rank in each realization's posterior (from
    ``EnterpriseDiagnosticTool.check_95CI_recovery``). A calibrated pipeline gives
    uniform ranks, so the curve should stay inside the binomial sigma bands.

    Returns the figure and (if show_stats) a dict with the K-S statistic and p-value.
    """
    from scipy.stats import kstest

    emp_probs = np.sort(ranks)
    n = len(ranks)
    theory_prob = np.linspace(0, 1, n)

    fig, ax = plt.subplots(figsize=figsize)

    # binomial sigma at each point
    sigmas = np.sqrt(theory_prob * (1 - theory_prob) / n)
    for k, a in zip((1, 2, 3), (0.4, 0.3, 0.2)):
        ax.fill_between(theory_prob, theory_prob - k*sigmas, theory_prob + k*sigmas,
                        color='gray', alpha=a, label=rf'${k}\sigma$ region')

    ax.plot([0, 1], [0, 1], 'k--', alpha=0.7)
    ax.plot(theory_prob, emp_probs, color=c_m0, lw=2, label='PP curve')

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect('equal')
    ax.set_title(f'P-P Plot: {n} Realizations')
    ax.set_xlabel('Theoretical Cumulative Probability')
    ax.set_ylabel('Empirical Cumulative Probability')
    ax.legend(loc='upper left')
    ax.grid(alpha=0.2)

    stats = None
    if show_stats:
        ks_stat, p_value = kstest(ranks, 'uniform')
        # use (i+1)/(n+1) here so the band never has zero width at the end points
        expected = np.arange(1, n + 1) / (n + 1)
        band = 2 * np.sqrt(expected * (1 - expected) / n)
        stats = {"ks_statistic": ks_stat, "p_value": p_value,
                 "frac_within_2sigma": float(np.mean(np.abs(emp_probs - expected) <= band))}
    return fig, stats
