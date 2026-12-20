import numpy as np
import pandas as pd
import torch
from torchvision import datasets, transforms
from pathlib import Path
import glob
import os
from datetime import datetime
import pickle

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

# Import from your model script
from model import default_params, create_model, poi, silence
from brian2 import Network, StateMonitor, PoissonInput, mV, ms, Hz


#prefs.codegen.target = 'cpp'
#prefs.devices.cpp_standalone.openmp_threads = 6  

import sys

from brian2 import prefs

# Automatically configure target based on platform
if sys.platform.startswith('linux'):
    # Bypass ccache wrapper on Linux cluster nodes to ensure Cython test passes
   prefs.codegen.target = 'numpy'
else:
    # On Windows / Mac, try cython first, but let Brian handle it or fallback safely
    prefs.codegen.target = 'cython'

def parse_annotations(path_tsv):
    """Parses neuron annotations: sensory inputs where cell_type is 'R1-6' and LC11 readout neurons."""
    print(f">>> Parsing annotations from {path_tsv}...")
    df = pd.read_csv(path_tsv, sep='\t', low_memory=False)
    
    if 'root_id' in df.columns:
        df['root_id'] = df['root_id'].astype(str).str.split('.').str[0]
        
    # Find sensory neurons where cell_type is explicitly 'R1-6'
    sensory_mask = df['cell_type'].astype(str).str.strip() == 'R1-6'
    sensory_neurons = df.loc[sensory_mask, 'root_id'].tolist()
    
    # Find LC11 neurons
    lc11_mask = df['cell_type'].astype(str).str.contains('LC11', case=False, na=False) | \
                df['hemibrain_type'].astype(str).str.contains('LC11', case=False, na=False)
    lc11_neurons = df.loc[lc11_mask, 'root_id'].tolist()
    
    print(f"    Found {len(sensory_neurons)} sensory neurons (R1-6) in annotations.")
    print(f"    Found {len(lc11_neurons)} LC11 neurons in annotations.")
    
    return sensory_neurons, lc11_neurons

def mnist_to_poisson_rates(image_tensor, sensory_ids, df_comp_index, max_rate=300*Hz):
    """Flattens a 28x28 MNIST image (784 pixels) and maps pixels 1-to-1 
    to R1-6 sensory neurons that actually exist in the completeness dataframe index.
    """
    flat_img = image_tensor.view(-1).numpy() # Exactly 784 pixels
    flat_img = flat_img / 255.0
    
    # Filter sensory_ids to ONLY those present in the connectome completeness index
    valid_sensory_ids = [sid for sid in sensory_ids if sid in df_comp_index]
    
    # Use a fixed random generator with a seed to pick up to 784 valid sensory neurons
    subset_rng = np.random.default_rng(seed=42)
    if len(valid_sensory_ids) >= 784:
        selected_sensory_ids = subset_rng.choice(valid_sensory_ids, 784, replace=False).tolist()
    else:
        selected_sensory_ids = valid_sensory_ids
        
    rates = {}
    for idx, sid in enumerate(selected_sensory_ids):
        pixel_val = flat_img[idx % len(flat_img)]
        rates[sid] = pixel_val * max_rate
        
    return rates


'''
def run_mnist_trial_with_membrane_capture(exc_rates, slnc, path_comp, path_con, params):
    """
    Custom trial runner that captures membrane potentials (v) of all neurons 
    at the final time step of the simulation.
    """
    neu, syn, spk_mon = create_model(path_comp, path_con, params)
    
    df_comp = pd.read_csv(path_comp, index_col=0)
    df_comp.index = df_comp.index.astype(str).str.split('.').str[0]
    flyid2i = {j: i for i, j in enumerate(df_comp.index)}
    
    pois = []
    attached_count = 0
    for sid, rate in exc_rates.items():
        if sid in flyid2i:
            i = flyid2i[sid]
            p = PoissonInput(
                target=neu[i],
                target_var='g',
                N=1,
                rate=rate,
                weight=params['w_syn'] * params['f_poi']
            )
            neu[i].rfc = 0 * ms
            pois.append(p)
            attached_count += 1
            
    print(f">>> [DEBUG] Successfully attached Poisson input to {attached_count} sensory neurons.")
            
    syn = silence([flyid2i[s] for s in slnc if s in flyid2i], syn)
    
    state_mon = StateMonitor(neu, 'v', record=True)
    
    net = Network(neu, syn, spk_mon, state_mon, *pois)
    
    print(">>> Compiling and running Brian 2 network trial...")
    net.run(duration=params['t_run'])
    
    all_voltages = state_mon.v / mV
    print("Network-wide Min V:", np.min(all_voltages), "Max V:", np.max(all_voltages))
    print("Total recorded spikes across network:", len(spk_mon.i))
    
    final_v = state_mon.v[:, -1] / mV 
    
    i2flyid = {i: j for i, j in enumerate(df_comp.index)}
    v_dict = {i2flyid[i]: final_v[i] for i in range(len(final_v))}
    
    return v_dict
'''

def run_mnist_trial_with_membrane_capture(exc_rates, slnc, path_comp, path_con, params, lc11_ids):
    neu, syn, spk_mon = create_model(path_comp, path_con, params)
    
    df_comp = pd.read_csv(path_comp, index_col=0)
    df_comp.index = df_comp.index.astype(str).str.split('.').str[0]
    flyid2i = {j: i for i, j in enumerate(df_comp.index)}
    
    pois = []
    for sid, rate in exc_rates.items():
        if sid in flyid2i:
            i = flyid2i[sid]
            p = PoissonInput(
                target=neu[i],
                target_var='g',
                N=1,
                rate=rate,
                weight=params['w_syn'] * params['f_poi']
            )
            neu[i].rfc = 0 * ms
            pois.append(p)
            
    syn = silence([flyid2i[s] for s in slnc if s in flyid2i], syn)
    
    # MEMORY OPTIMIZATION: Only record state monitor for LC11 neuron indices!
    lc11_indices = [flyid2i[lc_id] for lc_id in lc11_ids if lc_id in flyid2i]
    state_mon = StateMonitor(neu, 'v', record=lc11_indices)
    
    net = Network(neu, syn, spk_mon, state_mon, *pois)
    net.run(duration=params['t_run'])
    
    # Extract final membrane potentials for LC11 neurons directly
    final_v_matrix = state_mon.v / mV  # Shape: (len(lc11_indices), time_steps)
    final_v_array = final_v_matrix[:, -1]
    
    v_dict = {lc11_ids[idx]: final_v_array[idx] for idx in range(len(lc11_indices))}
    return v_dict

def get_diverse_samples(dataset, n_samples, rng=None):
    """Grabs a set of indices ensuring a diverse spread of different digit classes."""
    targets = np.array([dataset[i][1] for i in range(len(dataset))])
    chosen_indices = []
    
    unique_classes = np.unique(targets)
    for c in unique_classes:
        idx = np.where(targets == c)[0][0]
        chosen_indices.append(idx)
        if len(chosen_indices) == n_samples:
            break
            
    if len(chosen_indices) < n_samples:
        remaining = np.setdiff1d(np.arange(len(dataset)), chosen_indices)
        if rng is not None:
            extra = rng.choice(remaining, n_samples - len(chosen_indices), replace=False)
        else:
            extra = np.random.choice(remaining, n_samples - len(chosen_indices), replace=False)
        chosen_indices.extend(extra)
        
    imgs = [dataset[i][0] for i in chosen_indices]
    lbls = np.array([dataset[i][1] for i in chosen_indices])
    return imgs, lbls

def main():
    # Configuration parameters for subset sizes
    n_train = 10
    n_test = 10
    train_from_scratch = False  # Set to True if you want to force retraining a new model

    # Paths pointing to your actual 630 dataset files
    path_comp = Path("2023_03_23_completeness_630_final.csv")
    path_con = Path("2023_03_23_connectivity_630_final.parquet")
    path_tsv = Path("Supplemental_file1_neuron_annotations.tsv")
    
    # Readouts checkpoint folder
    readouts_dir = Path("readouts")
    readouts_dir.mkdir(exist_ok=True)
    
    # Configure parameters
    params = default_params.copy()
    params['n_run'] = 1           
    params['t_run'] = 300 * ms    # Stimulation duration set to 300 ms
    params['r_poi'] = 300 * Hz    # Increased input firing rate
    params['f_poi'] = 500         # Increased synaptic weight scaling factor
    
    # 1. Parse annotations
    sensory_ids, lc11_ids = parse_annotations(path_tsv)
    
    if not sensory_ids or not lc11_ids:
        raise ValueError("Sensory or LC11 neuron lists are empty! Check annotation filters and column names.")

    # Pre-load completeness index for active valid sensory filtering
    df_comp_temp = pd.read_csv(path_comp, index_col=0)
    df_comp_index = df_comp_temp.index.astype(str).str.split('.').str[0]

    # 2. Load MNIST dataset and sample diverse test subset using an ISOLATED local random generator (Seed 42)
    print(f">>> Loading MNIST dataset and sampling {n_test} test images (with isolated test seed)...")
    test_rng = np.random.default_rng(42)
    
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0,), (1,))])
    test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
    X_test_imgs, y_test = get_diverse_samples(test_dataset, n_test, rng=test_rng)
    print(f"    Test labels distribution: {np.bincount(y_test)}")

    classifier = None
    scaler = None

    # Check for existing checkpoint if train_from_scratch is False
    checkpoint_files = sorted(glob.glob(str(readouts_dir / "readout_*.pkl")))
    if checkpoint_files and not train_from_scratch:
        latest_checkpoint = checkpoint_files[-1]
        print(f">>> Found existing checkpoint: {latest_checkpoint}. Loading latest readout model...")
        with open(latest_checkpoint, 'rb') as f:
            checkpoint_data = pickle.load(f)
            classifier = checkpoint_data['classifier']
            scaler = checkpoint_data['scaler']
            
        train_dataset_dummy = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
        _, y_train_dummy = get_diverse_samples(train_dataset_dummy, n_train)
        print(f"    Train labels distribution (reference): {np.bincount(y_train_dummy)}")
    else:
        if train_from_scratch:
            print(">>> train_from_scratch is True. Forcing retraining...")
        else:
            print(">>> No existing checkpoint found. Training a new readout model from scratch...")

        # Load training dataset (Completely unseeded/dynamic sampling for train images)
        train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
        X_train_imgs, y_train = get_diverse_samples(train_dataset, n_train)
        print(f"    Train labels distribution: {np.bincount(y_train)}")
        
        # 3. Simulate Train Set
        print(f">>> Simulating Brian 2 network for {n_train} MNIST Train images (t_run = {params['t_run']})...")
        X_train_features = []
        for idx, img in enumerate(X_train_imgs):
            print(f"    Processing train image {idx+1}/{n_train} (Label: {y_train[idx]})")
            exc_rates = mnist_to_poisson_rates(img, sensory_ids, df_comp_index, max_rate=params['r_poi'])
            v_dict = run_mnist_trial_with_membrane_capture(exc_rates, [], path_comp, path_con, params)
            
            features = [v_dict.get(lc_id, params['v_0']/mV) for lc_id in lc11_ids]
            X_train_features.append(features)
            
        X_train_features = np.array(X_train_features)
        
        # Diagnostic feature check
        print("    Feature stats -> Min:", np.min(X_train_features), "| Max:", np.max(X_train_features), "| Mean:", np.mean(X_train_features))

        # 4. Train Multinomial Logistic Regression Readout
        print(">>> Training Multinomial Logistic Regression readout on LC11 membrane potentials...")
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_features)
        
        classifier = LogisticRegression(
            multi_class='multinomial', 
            solver='lbfgs', 
            C=0.01,          
            max_iter=5000
        )
        classifier.fit(X_train_scaled, y_train)
        
        train_preds = classifier.predict(X_train_scaled)
        print(f"    Train Accuracy: {accuracy_score(y_train, train_preds) * 100:.1f}%")

        # Save checkpoint with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        checkpoint_path = readouts_dir / f"readout_{timestamp}.pkl"
        print(f">>> Saving readout checkpoint to {checkpoint_path}...")
        with open(checkpoint_path, 'wb') as f:
            pickle.dump({'classifier': classifier, 'scaler': scaler}, f)

    # 5. Simulate & Test Test Set
    print(f">>> Simulating Brian 2 network for {n_test} MNIST Test images (t_run = {params['t_run']})...")
    X_test_features = []
    for idx, img in enumerate(X_test_imgs):
        print(f"    Processing test image {idx+1}/{n_test} (Label: {y_test[idx]})")
        exc_rates = mnist_to_poisson_rates(img, sensory_ids, df_comp_index, max_rate=params['r_poi'])
        v_dict = run_mnist_trial_with_membrane_capture(exc_rates, [], path_comp, path_con, params)
        
        features = [v_dict.get(lc_id, params['v_0']/mV) for lc_id in lc11_ids]
        X_test_features.append(features)
        
    X_test_features = np.array(X_test_features)
    X_test_scaled = scaler.transform(X_test_features)
    
    test_preds = classifier.predict(X_test_scaled)
    print(f"    Test Accuracy: {accuracy_score(y_test, test_preds) * 100:.1f}%")
    print("    Predictions vs Ground Truth Summary:")
    print(f"    Preds: {test_preds}")
    print(f"    True : {y_test}")

if __name__ == '__main__':
    main()