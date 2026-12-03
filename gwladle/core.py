#Class to reformat HM analyzer from for ever ago
#
import numpy as np
import pandas as pd
import arviz as az
import matplotlib.pyplot as plt
import json
from pathlib import Path
import xarray as xr
import os
from tqdm import tqdm



class HMChain:

    """
    Class for post process of an Enterprise HyperModel framework run.  
    """

    def __init__(self, data, params, burn=0.25):
        #initialize arguments and do some checking of to make sure things makes sense
        if not 0 <= burn < 1:
            raise ValueError(f"Burn must be between [0,1)]")
        
        #apply the burn and class variables
        start_idx = int(len(data) * burn)
        self.chain = data[start_idx:]
        self.params = params
        self.nmodel_idx = params.index('nmodel')
        
        #for the likelihood and posterior from MCMC runs
        self.lnlike_idx = self.params.index('lnlike') if 'lnlike' in self.params else None # usually not in params but will check
        self.lnpost_idx = self.params.index('lnpost') if 'lnpost' in self.params else None # usually not in params but will check
    
        #can just create variable that makes the models here and easily accessed elsewhere
        self._model_ids = np.unique(np.round(self.chain[:, self.nmodel_idx]).astype(int))

    ########
    # Model stuff
    ##########

    @property
    def model_ids(self):
        """
        The gets and returns array of the unique model IDs in the chain 
        """
        #updated so it doesn't call the np.unique(np.round(self.chain[:, self.nmodel_idx]).astype(int)) here
        #instead i do that above and always have and this is just a getter function and calls and returns them
        return self._model_ids
    
    def get_model_mask(self, model_id):
        """
        Function to make a mask of the samples in a specfic model
        
        :param self: Description
        :param model_id: Description
        """
        return np.round(self.chain[:,self.nmodel_idx]) == model_id
    
    
    def get_model_chain(self, model_id, exclude_params=None):

        """
        Gets the samples that belong to the specified model and returns them. 
        """
        mask = self.get_model_mask(model_id)
        df = pd.DataFrame(self.chain[mask], columns=self.params)
        
        # Drop columns that are entirely zero/NaN for this model
        df = df.loc[:, (df != 0).any(axis=0)] #drop zero
        df = df.dropna(axis=1, how='all') #drop NaN
        
        if exclude_params:
            df = df[[c for c in df.columns if exclude_params not in c]]
        return df

    def model_fractions(self):
        """
        Function that computes the fraction number of samples in each model 
        
        :param self: Description
        """
        counts = {m: np.sum(self.get_model_mask(m)) for m in self.model_ids}
        total = sum(counts.values())
        model_fractions = {m: c / total for m, c in counts.items()}

        return model_fractions
    
    @property
    def switch_rate(self):
        """
        Calculates the switch rate between the seperate models.
        """
        states = np.round(self.chain[:, self.nmodel_idx])
        switches = np.sum(states[1:] != states[:-1])
        if len(states) > 1: #makes sure there was a switch
            return switches / len(states)
        else:
            return 0.0 #no switches made

    def to_arviz(self, model_id):
        """
        Takes the data for a given model and converts it to an arviz object.
        -> I may want to also make this so it is possible to take the full chain and turn into the arviz object as will 
        """

        df = self.get_model_chain(model_id)
        posterior_dict = az.from_dict(posterior={c: df[c].values[np.newaxis, :] for c in df.columns})

        return posterior_dict
    
def load_hypermodel_chain(chaindir, 
                          chain_file = "chain_1.txt", par_file = "pars.txt"):
    """
    Loads the chain and parameters from a directory. 
    """
    chaindir = Path(chaindir)

    chain_path = chaindir / chain_file  #allows for different naming but only still open a .txt file (sorry)
    pars_path = chaindir / par_file 

    #make sure they are found
    if not chain_path.exists():
        raise FileNotFoundError(f"Chain file not found: {chain_path}")
    if not pars_path.exists():
        raise FileNotFoundError(f"Parameter file not found: {pars_path}")
    

    # Load parameter names
    with open(pars_path, 'r') as f:
        all_pars = [line.strip() for line in f if line.strip()]
    
    # columns appended by the sampler that usually aren't in pars.txt
    added_cols = ['lnpost', 'lnlike', 'pt_accept', 'chain_accept']
    full_params = all_pars + added_cols
    
    fullchain = np.loadtxt(chain_path)
    
    # Make sure things match up
    if fullchain.shape[1] != len(full_params):
        # Fallback logic if your sampler version differs
        print(f"Warning: Chain width {fullchain.shape[1]} != Param list {len(full_params)}")
        print(f"Adjusting for this mismatch...")
        print(f"Generically naming the extra paramters col_1, etc.")
        full_params = all_pars + [f"col_{i}" for i in range(fullchain.shape[1] - len(all_pars))]

    return fullchain, full_params

def load_model_labels(chaindir, labels_file = "model_labels.json"):
    """
    Loads the model labels from a .json if they were made
    
    :param chaindir: Description
    :param labels_file: Description
    """
    labels_path = Path(chaindir) / labels_file
    if not labels_path.exists():
        print(f"Warning: Model labels not found at {labels_path}")
        return {}
    with open(labels_path, 'r') as f:
        mlab = json.load(f)

    return mlab 


class EnterpriseDiagnosticTool:
    """
    Diagnostics for a batch of Enterprise runs (e.g. many noise realizations of the same injection).

    The chains are combined once into a single NetCDF file (via xarray/ArviZ), which is much
    faster and lighter on memory to work with than re-reading hundreds of text chains.

    Ways to build it:
        EnterpriseDiagnosticTool(netcdf_file='analysis.nc')                      # load an existing file
        EnterpriseDiagnosticTool(master_dir='path/to/chains')                    # read pars only, convert later
        EnterpriseDiagnosticTool(master_dir='path/to/chains', auto_convert=True) # convert now and load
    """
    def __init__(self,
                 master_dir = None,
                 netcdf_file = None,
                 n_chains = None,
                 auto_convert = False, burn_frac = 0.25, thin = 10,
                 overwrite = False):

        #Master_dir is top director where all directories containting output from enterprise live
        #look at all cases below when doing it
        # 1: A cdf.nc file is already given!
        # 2: A directory for chains is given!
        # 3: Neither is given!

        self.idata = None
        self.param_names = None #will load later based on which scenario
        self.master_dir = Path(master_dir) if master_dir is not None else None

        #check existence first -> quicker exit if there is an error
        if master_dir is None and netcdf_file is None:
            raise ValueError(
                "Must provide either master_dir or netcdf_file\n"
                "Examples:\n"
                "  EnterpriseDiagnosticTool(master_dir='/path/to/chains')\n"
                "  EnterpriseDiagnosticTool(netcdf_file='analysis.nc')\n"
                "  EnterpriseDiagnosticTool(master_dir='/path', auto_convert=True)")

        netcdf_path = Path(netcdf_file) if netcdf_file is not None else None

        # First case: a NetCDF file already exists, so just load it (unless asked to rebuild it)
        if netcdf_path is not None and netcdf_path.exists() and not (overwrite and self.master_dir):
            print(f"Loading existing NetCDF file: {netcdf_path}")
            self.load_netcdf(netcdf_path) #call loading function
            self.param_names = list(self.idata.posterior.data_vars) #we load the data from the netcdf loaded
            return

        #this was suggested as an extra catch
        if self.master_dir is None:
            raise FileNotFoundError(f"NetCDF file {netcdf_path} does not exist and no master_dir provided")

        # Second case: a directory of chains, read the parameter names and convert if asked
        if not self.master_dir.exists():
            raise FileNotFoundError(f"Master directory not found: {self.master_dir}")
        self.param_names = self._load_param_names()

        # auto convert, or a netcdf name was given that doesn't exist yet -> make it
        if auto_convert or netcdf_path is not None:
            if netcdf_path is None:
                # Make the netcdf with a standard name if none was chosen
                netcdf_path = self.master_dir / "analysis_chains.nc"
            if netcdf_path.exists() and not overwrite:
                print(f"Found existing NetCDF file: {netcdf_path} (pass overwrite=True to rebuild)")
                self.load_netcdf(netcdf_path)
            else:
                self.convert_to_netcdf(output_file=netcdf_path, burn_frac=burn_frac,
                                       thin=thin, n_chains=n_chains)

    ##############
    # SETUP and HELPERS
    ###############
    def _load_param_names(self):
        """
        Loads in the parameter names by using the first pars.txt that is found in the subdirectories.
        Note: This means this tel works under the assumption that all runs use the same parameters. 
        """
        pars_files = list(self.master_dir.glob("**/pars.txt"))
        if not pars_files:
            raise FileNotFoundError(f"No pars.txt found anywhere in {self.master_dir}")
        
        print(f"Using parameter definitions from: {pars_files[0]}")
        with open(pars_files[0], "r") as f:
            return [line.strip() for line in f if line.strip()]
        
    def _get_text_label(self,name):
        r"""
        Helper to make the labels better in plots. Which is condensing the to LaTex and simplifying to \gamma etc.
        """
        return name.replace('_', ' ').replace('log10','log').title()
    
    def _get_truths(self,var_names, truths_dict):
        """ Helper function to get the truths from a given dictionary"""
        if truths_dict is None:
            return None #handle this in plots instead
        #else return the values with provide keys
        else:
            return {k: v for k,v in truths_dict.items() if k in var_names} #uses k to check against names and then loads those keys with correpsonding values

    def convert_to_netcdf(self, output_file, burn_frac=0.25, thin=10, n_chains=None):
        """
        Processes chains even if they have different lengths.
        Includes a check for parameter consistency.
        This should be used to make things less memory intensive and faster -Thanks Gemini
        """
        chain_files = sorted(self.master_dir.glob("**/chain_1.txt"))
        if n_chains:
            chain_files = chain_files[:n_chains] #This is linear scaling, if you want more chains we always start at the beginning
                                                    #Maybe I will fix later, but who knows

        datasets = [] #lets hold the data here as we load 
        for cf in tqdm(chain_files):

            # Verify this specific run matches our master parameters -> check note for load params, we don't work with files that have different pars
            # Maybe I will fix this as well but less likely. This was made to look at similar chains so it makes sense for now
            local_pars_file = cf.parent / "pars.txt"
            if local_pars_file.exists():
                with open(local_pars_file, "r") as f:
                    local_pars = [line.strip() for line in f if line.strip()] #load pars from current file
                
                if local_pars != self.param_names: #compare files
                    print(f"Skipping {cf.parent.name}: Parameter mismatch with master list.")
                    continue
            

            #There is an error due to the addtion of 'lnlike', 'lnpost', 'chain_accept' etc from Enterprise
            #Need to catch this and fix to have the columns correct
            #create tempory df to do this
            temp_df = pd.read_csv(cf, sep='\t',nrows=5,header=None) #just to check the columns and pars lengths
            num_cols_in_chain = temp_df.shape[1]
            num_params = len(self.param_names)

            #catch extra and name -> May want to fix this to correctly name them later. Fixed it
            extra_cols_names = ['lnpost','lnlike','chain_accept','pt_chain_accept']
            extra_cols = [extra_cols_names[i] for i in range(num_cols_in_chain - num_params)]
            all_col_names = self.param_names + extra_cols #now full list with extra so pandas correctly handles all columns

            # Load the chain
            df = pd.read_csv(cf, sep='\t', header=None, names=all_col_names, #pandas!! Way better than np.loadtxt()
                             engine='c', low_memory=True)
            
            # Handle Burn-in and Thinning
            start = int(len(df) * burn_frac)
            df_cleaned = df.iloc[start::thin, :].reset_index(drop=True)
            
            # Convert the dataframe to a xr dataset. This works good with Arviz
            # I used 'draw' as a coordinate to handle chains of different lengths -> ideally they should be the same but had some stop early when I was doing this
            ds = xr.Dataset.from_dataframe(df_cleaned)
            ds = ds.rename({'index': 'draw'}).expand_dims(chain=[cf.parent.name])
            datasets.append(ds)

        if not datasets:
            raise FileNotFoundError(f"No usable chain_1.txt files found under {self.master_dir}")

        # Concatenate with an 'Outer Join'
        # If one chain is shorter, xarray fills missing draws with NaN #had help from Gemini with xr and concatenation, Arviz ignores NaN or at least it can
        full_ds = xr.concat(datasets, dim='chain')
        
        # Convert to InferenceData and save -> this is the crucial step and the main point of this class, it allows for better memor handling when analyzing the chains
        self.idata = az.InferenceData(posterior=full_ds)
        self.idata.to_netcdf(output_file)
        print(f"\nSUCCESS: Combined {len(datasets)} chains into {output_file}") #just and end remark

    def load_netcdf(self, file_path):
        """
        Loads the pre-processed dataset made from convert_to_netcdf
        """

        self.idata = az.from_netcdf(file_path)
        print(f"Loaded {file_path} into memory.")

    def find_params(self, search_term=None, param_type=None):
        """
        Helper to find parameter names by a search term name or a type of parameter 
        meaning a partial name. i.e amp for all parameters that have amp
        
        Parameters;
            seach_term: str,
                A key term for a parameter we are searching for
            param_type: str
                This codes the type of paramter which is just amp for all the amplitdues and gamma for the spectral indexes
        """
        all_vars = list(self.idata.posterior.data_vars)
        if search_term:
            return [v for v in all_vars if search_term in v]
        if param_type == "amp":
            return [v for v in all_vars if "log10_A" in v]
        if param_type == "gamma":
            return [v for v in all_vars if "gamma" in v]
        return all_vars
    
    # was working on doing this groups but decided to go with the find_params
    # can still call this function to get groups, I just don't use it anywhere
    @property
    def pulsar_groups(self):
        """Another helper to group the parameter names by pulsar prefixes! Often how I reference a pulsar"""
        groups = {}
        for p in self.param_names:
            psr = p.split('_')[0] #since params is usually pulsar_red_noise etc we can split by '_' and take the first element
            if psr not in groups:
                groups[psr] = [] #makes empty array in the dictionary with this key as pulsar
            groups[psr].append(p)
        return groups 
        
    ####################################################
    ####################################################
    # Analysis stuff
    ###################################################
    ###################################################

    #This is probably my most important function for this stuff -
    def plot_chain_comparison(self, 
                              search_terms=None, exclude_terms=None, chain_indices=None, truths = None,
                                ncols=4, alpha=0.3, include_labels = False, show_plot=True):
        """
        Plots overlapping histograms for selected chains.
        
        Parameters:
        -----------
        search_terms : str or list, optional
            Substrings to INCLUDE (e.g., 'J1909', 'gw'). If None, includes ALL.
        exclude_terms : str or list, optional
            Substrings to EXCLUDE (e.g., 'white_noise', 'gamma').
        chain_indices : list of int, optional
            Specific chain indices to compare (e.g., [0, 2, 5]). If None, uses all.
        """
        # Get parameters we want to plot -> filter if we only want a subset
        all_vars = list(self.idata.posterior.data_vars)
        
        #Check for terms to include and also exclude so we can go both ways 
        # can look at all except 1 term are we can only look at 1 term and the input is easy for both
        
        # Include these terms if given
        if search_terms:
            if isinstance(search_terms, str): #input should be array but added incase an string is given
                search_terms = [search_terms]
            discovered_vars = [v for v in all_vars if any(t in v for t in search_terms)]
        else:
            discovered_vars = all_vars

        # Exclude these terms if given
        if exclude_terms:
            if isinstance(exclude_terms, str): 
                exclude_terms = [exclude_terms]
            discovered_vars = [v for v in discovered_vars if not any(t in v for t in exclude_terms)]
        
        vars_to_plot = sorted(list(set(discovered_vars)))
        num_vars = len(vars_to_plot)
        var_truths = self._get_truths(vars_to_plot,truths)

        if num_vars == 0:
            print("No parameters matched the criteria.")
            return

        # Find the chains indexed. 
        # Also need to keep tack of inial indexing for legend colors later
        if chain_indices is not None:
            include_labels = True
        if chain_indices is None:
            chain_indices = range(len(self.idata.posterior.chain))
        
        # Setup figure grid to plot params on
        nrows = int(np.ceil(num_vars / ncols))
        fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(4*ncols, 3.5*nrows))
        axes = np.atleast_1d(axes).flatten()

        #faster utilizing arviz idata which is what we have 
        subset_idata = self.idata.posterior[vars_to_plot].isel(chain=chain_indices)
        #get min and max for each variable across chians
        min_vals = subset_idata.min(dim=["chain","draw"])
        max_vals = subset_idata.max(dim=["chain","draw"])
        hist_ranges = {}
        for pname in vars_to_plot: #only 1 for loop instead of 2
            hist_ranges[pname] = (min_vals[pname].values.item(), max_vals[pname].values.item())
    
        # This is where we actually plot
        # loop through all the variables and add the data for each one to the figure
        for k, pname in enumerate(vars_to_plot):
            ax = axes[k]
            
            for i, c_idx in enumerate(chain_indices):

                # Use positional indexing to get the correct chain label
                chain_name = self.idata.posterior.chain.values[c_idx]
                samples = self.idata.posterior[pname].isel(chain=c_idx).values.flatten()
                
                # Plot Histograms!

                # keep track of colors from include labels since if we want labels there should also be different colors
                if include_labels:
                    color = f"C{i}" #This is matplot lib default 
                                    #but have to do it by hand sinc I hav a different behavior for all chains also easier than 2 different plotting lines
                else:
                    color = 'steelblue' #one color if we don't want labels

                ax.hist(samples, 
                        bins=40, density=True, range=hist_ranges[pname],
                        alpha=alpha, histtype='stepfilled',color=color,
                        label=f"Realization {chain_name}")
                if var_truths:
                    if pname in var_truths:
                        truth_val= var_truths[pname]
                        if isinstance(truth_val,(list,np.ndarray)):
                            truth_val = truth_val[0]
                        ax.axvline(truth_val, color = 'black',lw=2,ls='--')
            
            ax.set_title(pname, fontsize=12)
            ax.set_xlabel("Value")
            ax.set_ylabel("Density")
        
        if include_labels:
            #label the chains if you are selecting specific ones else its just everything
            handles, labels = axes[0].get_legend_handles_labels()
            fig.legend(handles, labels, loc='upper right', bbox_to_anchor=(1.0, 1.0), ncol=1)

        # Cleanup extra figures so ther are blank
        for j in range(k + 1, len(axes)):
            axes[j].set_visible(False)

        fig.suptitle(f"Parameter Posteriors", y=1, fontsize=16)
        if show_plot:
            plt.tight_layout()
            plt.show()
        else:
            plt.close(fig)
        return fig

    def plot_pulsar_traces(self, pulsar_name, truths = None, save_dir=None, combine = False):

        """ 
        Plots the pulsar trace! Can include the truth for the injected value
        
        Parameters:
            pulsar_name: str
                Name of pulsar
            truths: dict
                Contains truths of the parameters
            save_dir: str
                Save directory
            combine: bool
                Tells arvize to combine all the different chains or not. Defaults to the chains being separate
        """
        vars = self.find_params(search_term=pulsar_name)
        if not vars:
            print(f"No parameters found for {pulsar_name}")
            return
        
        #plot first so we can add truths over it
        #plot the trace now -> need to figure out how to space the plot_trace() for better viewing = Fixed with the "constrained layout" call
        axes = az.plot_trace(self.idata, var_names=vars, 
                      compact=False, combined=combine,
                      backend_kwargs={"constrained_layout":True})
        
        #get truths
        var_truths = self._get_truths(vars,truths)
        if var_truths: 
            for i, var in enumerate(vars):
                if var in var_truths:
                    val = var_truths[var]
                    #more control over style of truths lines
                    axes[i, 0].axvline(val, color='black', lw=2, ls='--', zorder=5)
                    axes[i, 1].axhline(val, color='black', lw=2, ls='--', zorder=5)
        else:
            injection_lines = None

        
        plt.suptitle(f"Traces for {pulsar_name}", y=1.01)
        if save_dir:
            plt.savefig(Path(save_dir) / f"{pulsar_name}_trace.png", bbox_inches='tight')

        plt.show()

    def plot_2D_posteriors(self,search_terms,truths=None, show_plot=True):
        """Plots the 2D posteriors of a pulsar with the GWB params"""

        all_vars = list(self.idata.posterior.data_vars) # get all variables!!
        vars_to_plot = []

        if isinstance(search_terms,str):
            search_terms = [search_terms]
            
        for par in search_terms:
            vars_to_plot.extend([v for v in all_vars if par in v]) #keeps the pairing of pulsar paramters

        var_truths = self._get_truths(vars_to_plot, truths)
        
        axes = az.plot_pair(self.idata, var_names=vars_to_plot,
                     kind='kde',kde_kwargs={'hdi_probs': [0.68, 0.95],'contourf_kwargs': {'cmap': 'gray', 'alpha': 0.6},
                                            'contour_kwargs': {'colors': 'black', 'linewidths': 0.5}},
                     marginals=True, marginal_kwargs={'color': 'black', 'fill_kwargs': {'alpha': 0.2}},
                     reference_values=var_truths, 
                     reference_values_kwargs={'color': 'red', 'marker': 's'},
                     backend_kwargs={'constrained_layout':True})
        fig = np.atleast_1d(axes).ravel()[0].get_figure()
        if show_plot:
            plt.show()
        return fig

            
    ################################################################################
    #THESE NEXT 2 PLOTS AREN'T THE GREATEST AND ACTUALLY ARE A LITTLE REDUNDANT
    #AS I CAN DO MOST OF ALL THE SAME STUFF WITH THE ABOVE PLOTS 


    #want to have all traces for single realization -> like la_forge!
    def plot_all_traces_arviz_chunks(self, chain_index=0, output_pdf="global_traces.pdf"):
        """
        Uses arviz to plot the traces/posteriors of the chains. This chunks them because of how arviz works.
        Includes a save so we can save them to a multi-page PDF for better viewing of all chunks.
        """
        # Select one specific chain (realization)
        single_chain = self.idata.posterior.isel(chain=[chain_index])
        all_vars = list(single_chain.data_vars)


        # Split variables into chunks of 10 to keep the pages readable
        chunk_size = 10
        var_chunks = [all_vars[i:i + chunk_size] for i in range(0, len(all_vars), chunk_size)]
        
        for chunk in var_chunks:
            # Use ArviZ to plot the chunk
            axes = az.plot_trace(single_chain, var_names=chunk, compact=False,backend_kwargs={"constrained_layout":True})
            
            plt.subplots_adjust(hspace=0.7)
            fig = plt.gcf()
            fig.suptitle(f"Realization: {self.idata.posterior.chain.values[chain_index]}", y=1.02)
            plt.show()

    
    #all traces for parameters across chains
    def plot_overlaid_traces(self, search_terms, alpha=0.2, truths=None):
        """
        Plots traces from ALL realizations on top of each other.
        Accepts search terms to find parameters.
        """
        # Parameter Discovery Logic
        if isinstance(search_terms, str):
            search_terms = [search_terms]
            
        all_vars = list(self.idata.posterior.data_vars)
        discovered_vars = []
        for term in search_terms:
            discovered_vars.extend([v for v in all_vars if term in v])
        
        # Remove duplicates and sort
        discovered_vars = sorted(list(set(discovered_vars)))
        num_vars = len(discovered_vars)
        
        if num_vars == 0:
            print(f"No parameters found matching: {search_terms}")
            return

        # Setup Figure
        fig, axes = plt.subplots(2, num_vars, figsize=(12, 3 * num_vars))
        if num_vars == 1: axes = np.atleast_2d(axes)
        
        # Use discovered_vars for truths lookup
        var_truths = self._get_truths(discovered_vars, truths)

        # Plotting Loop
        for i, var in enumerate(discovered_vars):
            data = self.idata.posterior[var]
            # Plot each chain with low alpha 
            for chain_idx in range(len(data.chain)):
                axes[0, i].hist(data.isel(chain=chain_idx), 
                                color='steelblue', 
                                alpha=alpha, lw=0.5,
                                bins=40, density=True,
                                histtype = 'stepfilled')
                
            # Plot combined KDE 
            az.plot_kde(data.values.flatten(), ax=axes[1, i], 
                        fill_kwargs={'alpha': 0.2})
            
            # Add Truth Lines
            if var_truths:
                if var in var_truths:
                    val = var_truths[var]
                    axes[0, i].axvline(val, color='black', ls='--', lw=2, zorder=5)
            
            # Labels
            axes[1, i].set_xlabel(var, rotation=0, fontsize=12)
            
        plt.show()
    #######################################
    ##########################################

    #Currently broken as Arviz doesn't do a split rhat so it doesn't calculate rhat. I would need more chains for the same realization
    def check_convergence(self, ess_threshold=400, rhat_threshold=1.01, save_csv=None):
        """
        Check MCMC convergence for each realization independently using ESS and split-R-hat.
        
        For single chains, ArviZ automatically uses split-R-hat, which:
        1. Splits the chain in half
        2. Treats each half as a separate chain
        3. Calculates R-hat between the halves
        
        Parameters:
        -----------
        ess_threshold : int
            Minimum effective sample size per realization
        rhat_threshold : float
            Maximum allowed R-hat (1.01 is recommended for split chains)
        save_csv : str, optional
            Path to save diagnostics CSV
        
        Returns:
        --------
        DataFrame with convergence diagnostics per realization
        """
        all_vars = list(self.idata.posterior.data_vars)
        diagnostics = []
        
        print("Checking convergence for each realization...")
        for c_idx, chain_name in enumerate(tqdm(self.idata.posterior.chain.values)):
            # Create single-chain InferenceData for this realization
            temp_idata = self.idata.sel(chain=[chain_name])
            
            # Calculate ESS and R-hat for this realization
            #arviz doesn't do split rhat for single chains so rhat doesn't work. 
            ess = az.ess(temp_idata)
            rhat = az.rhat(temp_idata)
            
            for var in all_vars:
                ess_val = float(ess[var].values) #if var in ess else np.nan
                rhat_val = float(rhat[var].values) #if var in rhat else np.nan
                
                # Check both convergence criteria
                ess_converged = ess_val > ess_threshold
                rhat_converged = rhat_val < rhat_threshold if not np.isnan(rhat_val) else False
                
                diagnostics.append({
                    'Realization': chain_name,
                    'Parameter': var,
                    'Pulsar': var.split('_')[0] if '_' in var else 'Common',
                    'ESS': ess_val,
                    'R_hat': rhat_val,
                    'ESS_Converged': ess_converged,
                    'Rhat_Converged': rhat_converged,
                    'Both_Converged': ess_converged and rhat_converged
                })
        
        df = pd.DataFrame(diagnostics)
        
        if save_csv:
            df.to_csv(save_csv, index=False)
        
        
        return df
    
    def calculate_ensemble_metrics(self, truths_dict=None):
        """
        Calculates ensemble metrics for each parameter across all realizations.
        """

        all_vars = list(self.idata.posterior.data_vars)
        metrics = []

        #can precalculate with idata for global metrics
        global_means = self.idata.posterior.mean(dim=["chain","draw"])
        global_stds = self.idata.posterior.std(dim=["chain","draw"])
        for var in tqdm(all_vars):

            # Look at all realizations (chains) together and get stats
            # Mean of all draws in all chains
            ens_mean = float(global_means[var].values)
            ens_spread = float(global_stds[var].values)

            #truths,moved here since the same for each chain,don't need to reload each time
            truth = None
            if truths_dict and var in truths_dict:
                truth = truths_dict[var]
                if isinstance(truth, (list,np.ndarray)):
                    truth = truth[0]

            for c_idx, chain_name in enumerate(self.idata.posterior.chain.values):
                # per realization stats, think this is better than how I was doing it above
                samples = self.idata.posterior[var].isel(chain=c_idx).values.flatten()
                rr_mean = np.mean(samples)
                rr_std = np.std(samples)
                
                # Z relative to the Ensemble Average of the Realizations 
                # Want to look at how this realization compares to the whole - did I get a "outlier" realization?
                if ens_spread > 0:
                    z_ens = (rr_mean - ens_mean) / ens_spread
                else:
                    z_ens = 0

                results = {
                    'Realization': chain_name,
                    'Parameter': var,
                    'Pulsar': var.split('_')[0],
                    'Realization_Mean': rr_mean,
                    'Realization_Sd': rr_std,
                    'Ensemble_Mean': ens_mean,
                    'Ensemble_Spread': ens_spread,
                    'Z_Ensemble': z_ens}
                
                # Z relative to Truth -> if we have them 
                # can see if something is different than the actual -> did i get a "bad" realization?

                if truth is not None:
                    if rr_std > 0:
                        ztruth = (rr_mean - truth) / rr_std
                    else:
                        ztruth = 0

                    results["Truth_difference"] = rr_mean - truth
                    results["Z_score_Truth"] = ztruth

                metrics.append(results)
        return pd.DataFrame(metrics)
    
    #to make visual heatmap of the above function
    def plot_diagnostic_heatmap(self, metrics_df, metric='Z_Ensemble', cmap='RdBu_r'):
        """
        Plots a heatmap of a specific metric across parameters and realizations.
        Useful for spotting 'bad' pulsars or outlier chains.
        """
        # Pivot the data so Realizations are rows and Parameters are columns
        pivot_df = metrics_df.pivot(index='Realization', columns='Parameter', values=metric)
        pivot_df = pivot_df.dropna(axis=1, how='all') #e.g. sampler columns have no truth value
        
        # Calculate dynamic figure size based on the number of parameters
        fig_width = max(10, len(pivot_df.columns) * 0.5)
        fig_height = max(6, len(pivot_df.index) * 0.4)
        
        plt.figure(figsize=(fig_width, fig_height))
        
        # We use a diverging norm so 0 (no deviation) is always the neutral color (white)
        limit = max(abs(pivot_df.min().min()), abs(pivot_df.max().max()))
        
        im = plt.imshow(pivot_df, aspect='auto', cmap=cmap, 
                        vmin=-limit, vmax=limit)
        
        plt.colorbar(im, label=metric.replace('_', ' '))
        
        # Setup labels
        plt.xticks(range(len(pivot_df.columns)), pivot_df.columns, rotation=90, fontsize=8)
        plt.yticks(range(len(pivot_df.index)), pivot_df.index, fontsize=8)
        
        plt.title(f"Ensemble Diagnostic: {metric.replace('_', ' ')}", fontsize=14, pad=20)
        plt.xlabel("Parameters")
        plt.ylabel("Realizations")
        
        plt.tight_layout()
        plt.show()


    #function to look at 95% CI of run and if the truth is in it
    def check_95CI_recovery(self, var_name, truth_value, show_summary=True):
        """
        Checks how many realizations contain the 'truth_value' within their 95% CI.
        
        Parameters:
            var_name: str 
                The parameter name 
            truth_value: float
                 The injected signal value for the parameter
        """
        if self.idata is None:
            raise ValueError("No data loaded. Load a NetCDF file first.")

        # get posterior from file for the give name
        post = self.idata.posterior[var_name]
        
        chain_names = post.coords['chain'].values
        n_realizations = len(chain_names)
        
        results = []
        outliers = []

        #go through each realization and get samples, then 95% CI, and see if truth is within it
        for chain_name in chain_names:

            samples = post.sel(chain=chain_name).values.flatten()
            samples = samples[~np.isnan(samples)] 
            
            # Calculate 95% Credible Interval (2.5% and 97.5% percentiles)
            low, high = np.percentile(samples, [2.5, 97.5])
            
            # Check if truth is inside
            is_within = (low <= truth_value <= high)
            
            # Calculate rank for P-P plot (how many samples are below truth)
            rank = np.sum(samples < truth_value) / len(samples)
            
            res = {
                'chain': chain_name,
                'contained': is_within,
                'rank': rank,
                'interval': (low, high)
            }
            results.append(res)
            
            if not is_within:
                outliers.append(res)

        # Summary Statistics
        if show_summary:
            success_count = sum(r['contained'] for r in results)
            print(f"95% CI Recovery Analysis for {var_name}:")
            print(f"Truth Value: {truth_value}")
            print(f"Success Rate: {success_count}/{n_realizations} ({success_count/n_realizations:.1%})")
        
        return results, outliers
    #Currently just makes dataframe with information
    #can I turn this into a some visual information?
    def compare_realizations(self, realization_indices, search_terms=None, truths=None):
        """
        Tool to compare different realizations with each other!
       
        Parameters:
        -----------
        realization_indices : list
            Indices of realizations to compare (e.g., [0, 5, 12])
        search_terms : str or list
            Parameters to include
        truths : dict
            Injected values
        """

        #get the data and varaibles
        if isinstance(search_terms, str):
            search_terms = [search_terms]
        
        all_vars = list(self.idata.posterior.data_vars)
        if search_terms:
            vars_to_compare = [v for v in all_vars if any(t in v for t in search_terms)]
        else:
            vars_to_compare = all_vars
        
        var_truths = self._get_truths(vars_to_compare, truths)
        
        #now can look at comparisons
        #Create comparison dataframe
        comparison_data = []
        for var in vars_to_compare:

            #start with name of the parameter
            row = {'Parameter': var}
            
            #get the realization information -> actual bulk info
            for r_idx in realization_indices:
                chain_name = self.idata.posterior.chain.values[r_idx]
                samples = self.idata.posterior[var].isel(chain=r_idx).values.flatten()
                row[f'realization_{chain_name}_mean'] = np.mean(samples)
                row[f'realization_{chain_name}_std'] = np.std(samples)
            
            if var_truths and var in var_truths:
                row['Truth'] = var_truths[var]
            
            comparison_data.append(row) #add all the above information as a row!
        
        df = pd.DataFrame(comparison_data)
        
        #added this later same with the background_gradient  -> suggested for better comparisons instead of just the created datafram
        # Add deviation from truths column
        for r_idx in realization_indices:
            chain_name = self.idata.posterior.chain.values[r_idx]
            if 'Truth' in df.columns:
                df[f'realization_{chain_name}_bias'] = df[f'realization_{chain_name}_mean'] - df['Truth']
        
        return df.style.background_gradient(subset=[c for c in df.columns if 'bias' in c], 
                                        cmap='RdYlGn_r', vmin=-3, vmax=3)
    ###############
    # SOME bulk analysis withe saving
    ###############
    def get_realization_outlier_report(self, search_terms=None):
        """
        Ranks realizations by how far they deviated from the ensemble mean.
        Helps find the specific random seeds that caused 'bad' pulsar noise.
        """
        all_vars = list(self.idata.posterior.data_vars)
        vars_to_calc = [v for v in all_vars if (not search_terms or any(t in v for t in search_terms))]
        
        # Matrix of Means: (num_realizations x num_parameters)
        means_matrix = []
        for v in vars_to_calc:
            means_matrix.append(self.idata.posterior[v].mean(dim='draw').values)
        
        means_matrix = np.array(means_matrix).T # Shape: (Realizations, Params)
        
        # Calculate Global Ensemble Mean and Std for each parameter
        ens_means = np.mean(means_matrix, axis=0)
        ens_stds = np.std(means_matrix, axis=0)
        
        # Calculate Z-Scores (Deviations in units of ensemble sigma)
        z_scores = (means_matrix - ens_means) / ens_stds
        
        # Sum of absolute Z-scores per realization (Total Deviation)
        total_deviation = np.sum(np.abs(z_scores), axis=1)
        
        report = pd.DataFrame({
            'Realization_Index': range(len(total_deviation)),
            'Realization_Name': self.idata.posterior.chain.values,
            'Total_Ensemble_Deviation': total_deviation,
            'Avg_Z_Score': total_deviation / len(vars_to_calc)
        }).sort_values('Total_Ensemble_Deviation', ascending=False)
        
        print("--- Realization Outlier Report ---")
        print("High scores indicate 'Rogue' universes with atypical noise.")
        return report
    
    def export_outlier_report(self, truths_dict, sigma_threshold=3.0, output_dir="outliers"):
        """Works on using the Z score to find pulsars that may be a problem saves the plots for that pulsar to look at!!
        Parameter:
            truths_dict: dict
                Dictionary containting the truths of the parameters
        
        """
        stats = self.calculate_ensemble_metrics(truths_dict=truths_dict)
        outliers = stats[stats['Z_score_Truth'].abs() >= sigma_threshold]
        outlier_path = Path(output_dir)
        outlier_path.mkdir(parents=True, exist_ok=True)
        
        problem_pulsars = set([p.split('_')[0] for p in outliers['Parameter'] if "_" in p]) 
        for psr in problem_pulsars:
            fig = self.plot_2D_posteriors(psr, truths=truths_dict, show_plot=False)
            fig.savefig(outlier_path / f"{psr}_interference.png", bbox_inches='tight')
            plt.close(fig)

        outliers.to_csv(outlier_path / "outlier_list.csv", index=False)
        return outliers
