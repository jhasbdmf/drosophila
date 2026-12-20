import pandas as pd
import numpy as np

##########
# analysis
def load_exps(l_pqt):
    '''Load simulation results from disk

    Parameters
    ----------
    l_pkl : list
        List of parquet files with simulation results

    Returns
    -------
    exps : df
        data for all experiments 'path_res'
    '''
    # cycle through all experiments
    dfs = []
    for p in l_pqt:
        # load metadata from pickle
        with open(p, 'rb') as f:
            df = pd.read_parquet(p)
            df.loc[:, 't'] = df.loc[:, 't'].astype(float)
            dfs.append(df)

    df = pd.concat(dfs)

    return df

def get_rate(df, t_run, n_run, flyid2name=dict()):
    '''Calculate rate and standard deviation for all experiments
    in df

    Parameters
    ----------
    df : pd.DataFrame
        Dataframe generated with `load_exps` containing spike times
    t_run : float
        Trial duration in seconds
    n_run : int
        Number of trials
    flyid2name : dict (optional)
        Mapping between flywire IDs and custom names

    Returns
    -------
    df_rate : pd.DataFrame
        Dataframe with average firing rates
    df_std : pd.DataFrame
        Dataframe with standard deviation of firing rates
    '''

    rate, std, flyid, exp_name = [], [], [], []

    for e, df_e in df.groupby('exp_name', sort=False):
        for f, df_f in df_e.groupby('flywire_id'):

            r = np.zeros(n_run)
            for t, df_t in df_f.groupby('trial'):
                r[int(t)] = len(df_t) / t_run

            rate.append(r.mean())
            std.append(r.std())
            flyid.append(f)
            exp_name.append(e)

    d = {
        'r' : rate,
        'std': std,
        'flyid' : flyid,
        'exp_name' : exp_name,
    }
    df = pd.DataFrame(d)
    
    df_rate = df.pivot_table(columns='exp_name', index='flyid', values='r')
    df_std = df.pivot_table(columns='exp_name', index='flyid', values='std')
    
    if flyid2name:
        df_rate.insert(loc=0, column='name', value=df_rate.index.map(flyid2name).fillna(''))
        df_std.insert(loc=0, column='name', value=df_rate.index.map(flyid2name).fillna(''))

    return df_rate, df_std


##########
# annotation and mnist preprocessing helpers
def parse_annotations(path_tsv):
    """Parses neuron annotations: sensory inputs where cell_type is 'R1-6' and L2 readout neurons."""
    print(f">>> Parsing annotations from {path_tsv}...")
    df = pd.read_csv(path_tsv, sep='\t', low_memory=False)
    
    if 'root_id' in df.columns:
        df['root_id'] = df['root_id'].astype(str).str.split('.').str[0]
        
    sensory_mask = df['cell_type'].astype(str).str.strip() == 'R1-6'
    sensory_neurons = df.loc[sensory_mask, 'root_id'].tolist()
    
    l2_mask = df['cell_type'].astype(str).str.strip() == 'L2'
    l2_neurons = df.loc[l2_mask, 'root_id'].tolist()
    
    print(f"    Found {len(sensory_neurons)} sensory neurons (R1-6) in annotations.")
    print(f"    Found {len(l2_neurons)} L2 neurons in annotations.")
    
    return sensory_neurons, l2_neurons

def get_diverse_samples(dataset, n_samples, rng=None):
    """Fast vectorized label lookup without transforming 60,000 images."""
    targets = dataset.targets.numpy() if hasattr(dataset.targets, 'numpy') else np.array(dataset.targets)
    chosen_indices = []
    
    for c in np.unique(targets):
        idx = np.where(targets == c)[0][0]
        chosen_indices.append(idx)
        if len(chosen_indices) == n_samples:
            break
            
    if len(chosen_indices) < n_samples:
        remaining = np.setdiff1d(np.arange(len(targets)), chosen_indices)
        extra = (rng.choice if rng else np.random.choice)(remaining, n_samples - len(chosen_indices), replace=False)
        chosen_indices.extend(extra)
        
    imgs = [dataset[i][0].view(-1).numpy() for i in chosen_indices]
    lbls = targets[chosen_indices]
    return imgs, lbls

def get_valid_sensory_and_readout_indices(path_comp, path_tsv):
    """Loads completeness data and maps valid seeded R1-6 and L2 indices."""
    sensory_ids, readout_ids = parse_annotations(path_tsv)
    
    df_comp = pd.read_csv(path_comp, index_col=0)
    df_comp.index = df_comp.index.astype(str).str.split('.').str[0]
    flyid2i = {j: i for i, j in enumerate(df_comp.index)}

    valid_sensory_ids = [sid for sid in sensory_ids if sid in flyid2i]
    subset_rng = np.random.default_rng(seed=42)
    selected_sensory_ids = subset_rng.choice(valid_sensory_ids, min(784, len(valid_sensory_ids)), replace=False)
    sensory_indices = np.array([flyid2i[sid] for sid in selected_sensory_ids])
    
    readout_indices = np.array([flyid2i[lid] for lid in readout_ids if lid in flyid2i])
    
    return df_comp, flyid2i, sensory_indices, readout_indices