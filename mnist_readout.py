import sys
import os
import multiprocessing
import numpy as np
import pandas as pd
import torch
from torchvision import datasets, transforms
from pathlib import Path
from datetime import datetime
import pickle
from joblib import Parallel, delayed

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

# Automatically configure target based on platform to prevent Linux cluster compiler errors
from brian2 import prefs
if sys.platform.startswith('linux'):
    prefs.codegen.target = 'numpy'
else:
    prefs.codegen.target = 'cython'

# Import from your model script
from model import default_params, create_model, poi, silence
from brian2 import Network, StateMonitor, PoissonInput, mV, ms, Hz

def parse_annotations(path_tsv):
    """Parses neuron annotations: sensory inputs where cell_type is 'R1-6' and LC11 readout neurons."""
    print(f">>> Parsing annotations from {path_tsv}...")
    df = pd.read_csv(path_tsv, sep='\t', low_memory=False)
    
    if 'root_id' in df.columns:
        df['root_id'] = df['root_id'].astype(str).str.split('.').str[0]
        
    sensory_mask = df['cell_type'].astype(str).str.strip() == 'R1-6'
    sensory_neurons = df.loc[sensory_mask, 'root_id'].tolist()
    
    lc11_mask = df['cell_type'].astype(str).str.contains('LC11', case=False, na=False) | \
                df['hemibrain_type'].astype(str).str.contains('LC11', case=False, na=False)
    lc11_neurons = df.loc[lc11_mask, 'root_id'].tolist()
    
    print(f"    Found {len(sensory_neurons)} sensory neurons (R1-6) in annotations.")
    print(f"    Found {len(lc11_neurons)} LC11 neurons in annotations.")
    
    return sensory_neurons, lc11_neurons

def mnist_to_poisson_rates(image_tensor, sensory_ids, df_comp_index, max_rate=400*Hz):
    """Flattens a 28x28 MNIST image (784 pixels) and maps pixels 1-to-1 
    to R1-6 sensory neurons that actually exist in the completeness dataframe index.
    """
    flat_img = image_tensor.view(-1).numpy()
    flat_img = flat_img / 255.0
    
    valid_sensory_ids = [sid for sid in sensory_ids if sid in df_comp_index]
    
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

def run_mnist_trial_with_membrane_capture(exc_rates, slnc, path_comp, path_con, params, lc11_ids):
    """
    Custom trial runner that captures membrane potentials (v) ONLY for LC11 neurons 
    to prevent memory overflow and OOM crashes.
    """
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
    
    lc11_indices = [flyid2i[lc_id] for lc_id in lc11_ids if lc_id in flyid2i]
    state_mon = StateMonitor(neu, 'v', record=lc11_indices)
    
    net = Network(neu, syn, spk_mon, state_mon, *pois)
    net.run(duration=params['t_run'])
    
    final_v_matrix = state_mon.v / mV  
    final_v_array = final_v_matrix[:, -1]
    
    v_dict = {lc11_ids[idx]: final_v_array[idx] for idx in range(len(lc11_indices))}
    return v_dict

def process_single_train_image(img, y_label, sensory_ids, df_comp_index, path_comp, path_con, params, lc11_ids):
    """Helper worker function for parallel image processing."""
    exc_rates = mnist_to_poisson_rates(img, sensory_ids, df_comp_index, max_rate=params['r_poi'])
    v_dict = run_mnist_trial_with_membrane_capture(exc_rates, [], path_comp, path_con, params, lc11_ids)
    features = [v_dict.get(lc_id, params['v_0']/mV) for lc_id in lc11_ids]
    return features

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
    # Automatically detect available CPUs and assign 80% to parallel execution
    total_cpus = os.cpu_count() or 1
    n_jobs = max(1, int(total_cpus * 0.8))
    print(f">>> Detected {total_cpus} available CPU cores. Utilizing {n_jobs} cores (80%) with THREADING backend.")

    # Configuration parameters for subset sizes
    n_train = 10
    n_test = 10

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
    params['t_run'] = 600 * ms    
    params['r_poi'] = 400 * Hz    
    params['f_poi'] = 600         
    
    # 1. Parse annotations
    sensory_ids, lc11_ids = parse_annotations(path_tsv)
    
    if not sensory_ids or not lc11_ids:
        raise ValueError("Sensory or LC11 neuron lists are empty! Check annotation filters and column names.")

    df_comp_temp = pd.read_csv(path_comp, index_col=0)
    df_comp_index = df_comp_temp.index.astype(str).str.split('.').str[0]

    # 2. Load MNIST dataset and sample diverse test subset (Seed 42)
    print(f">>> Loading MNIST dataset and sampling {n_test} test images (with isolated test seed)...")
    test_rng = np.random.default_rng(42)
    
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0,), (1,))])
    test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
    X_test_imgs, y_test = get_diverse_samples(test_dataset, n_test, rng=test_rng)
    print(f"    Test labels distribution: {np.bincount(y_test)}")

    print(">>> Forcing training of a new readout model from scratch...")

    train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    X_train_imgs, y_train = get_diverse_samples(train_dataset, n_train)
    print(f"    Train labels distribution: {np.bincount(y_train)}")
    
    # 3. Simulate Train Set in Parallel using THREADING backend
    print(f">>> Simulating Brian 2 network for {n_train} MNIST Train images in parallel using threading ({n_jobs} threads)...")
    
    results = Parallel(n_jobs=n_jobs, backend='threading', verbose=10)(
        delayed(process_single_train_image)(
            X_train_imgs[idx], y_train[idx], sensory_ids, df_comp_index, path_comp, path_con, params, lc11_ids
        ) for idx in range(n_train)
    )
    
    X_train_features = np.array(results)
    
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

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    checkpoint_path = readouts_dir / f"readout_{timestamp}.pkl"
    print(f">>> Saving new readout checkpoint to {checkpoint_path}...")
    with open(checkpoint_path, 'wb') as f:
        pickle.dump({'classifier': classifier, 'scaler': scaler}, f)

    # 5. Simulate & Test Test Set using THREADING backend
    print(f">>> Simulating Brian 2 network for {n_test} MNIST Test images in parallel...")
    test_results = Parallel(n_jobs=n_jobs, backend='threading', verbose=5)(
        delayed(process_single_train_image)(
            X_test_imgs[idx], y_test[idx], sensory_ids, df_comp_index, path_comp, path_con, params, lc11_ids
        ) for idx in range(n_test)
    )
    
    X_test_features = np.array(test_results)
    X_test_scaled = scaler.transform(X_test_features)
    
    test_preds = classifier.predict(X_test_scaled)
    print(f"    Test Accuracy: {accuracy_score(y_test, test_preds) * 100:.1f}%")
    print("    Predictions vs Ground Truth Summary:")
    print(f"    Preds: {test_preds}")
    print(f"    True : {y_test}")

if __name__ == '__main__':
    main()