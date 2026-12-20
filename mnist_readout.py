import sys
import os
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

from brian2 import prefs
if sys.platform.startswith('linux'):
    prefs.codegen.target = 'numpy'
else:
    prefs.codegen.target = 'cython'

from model import default_params, create_model
from brian2 import Network, PoissonGroup, Synapses, mV, ms, Hz

def parse_annotations(path_tsv):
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
        
    imgs = [dataset[i][0].view(-1).numpy() for i in chosen_indices] # Already [0, 1] via ToTensor()
    lbls = targets[chosen_indices]
    return imgs, lbls

def simulate_batch(img_batch, sensory_indices, lc11_indices, path_comp, path_con, params):
    """
    Builds the Brian2 network ONCE per worker process, then uses net.store() / net.restore()
    and a single vectorized PoissonGroup(784) to run a batch of images rapidly.
    """
    neu, syn, spk_mon = create_model(path_comp, path_con, params)
    
    # Disable refractory period for driven sensory targets
    neu.rfc[sensory_indices] = 0 * ms
    
    # 1 Vectorized PoissonGroup instead of 784 slow PoissonInput objects
    n_inp = len(sensory_indices)
    poi_grp = PoissonGroup(n_inp, rates=np.zeros(n_inp)*Hz)
    poi_syn = Synapses(poi_grp, neu, on_pre='g_post += w_poi', namespace={'w_poi': params['w_syn'] * params['f_poi']})
    poi_syn.connect(i=np.arange(n_inp), j=sensory_indices)
    
    # Omit spk_mon if not needed, or keep it light; no StateMonitor needed for final step!
    net = Network(neu, syn, poi_grp, poi_syn)
    net.store('initial')
    
    batch_features = []
    for flat_img in img_batch:
        net.restore('initial')
        # Map 784 pixels (already in [0, 1]) directly to firing rates
        poi_grp.rates = (flat_img[:n_inp] * params['r_poi'])
        net.run(duration=params['t_run'])
        
        # Read final membrane potential directly from NeuronGroup (0 memory overhead)
        final_v = (neu.v[:] / mV)[lc11_indices]
        batch_features.append(final_v)
        
    return batch_features
'''
def run_parallel_simulations(imgs, sensory_indices, lc11_indices, path_comp, path_con, params, n_jobs):
    # Split images into chunks so each worker builds the model only ONCE
    chunks = [imgs[i::n_jobs] for i in range(n_jobs) if len(imgs[i::n_jobs]) > 0]
    results = Parallel(n_jobs=len(chunks), backend='loky', verbose=10)(
        delayed(simulate_batch)(chunk, sensory_indices, lc11_indices, path_comp, path_con, params)
        for chunk in chunks
    )
    # Reassemble in original order
    ordered_features = [None] * len(imgs)
    for worker_idx, chunk_res in enumerate(results):
        for item_idx, feat in enumerate(chunk_res):
            ordered_features[worker_idx + item_idx * len(chunks)] = feat
    return np.array(ordered_features)
'''
def run_parallel_simulations(imgs, sensory_indices, lc11_indices, path_comp, path_con, params, n_jobs):
    # Runs efficiently in a single optimized process
    batch_features = simulate_batch(imgs, sensory_indices, lc11_indices, path_comp, path_con, params)
    return np.array(batch_features)

def main():
    # Cap workers to a safe number (e.g. up to 8) so RAM doesn't overflow (~1.5GB per worker)
    total_cpus = os.cpu_count() or 1
    #n_jobs = min(8, max(1, int(total_cpus * 0.5)))
    n_jobs = 1
    print(f">>> Detected {total_cpus} cores. Using {n_jobs} isolated worker processes (safe RAM footprint).")

    n_train = 10
    n_test = 10

    path_comp = Path("2023_03_23_completeness_630_final.csv")
    path_con = Path("2023_03_23_connectivity_630_final.parquet")
    path_tsv = Path("Supplemental_file1_neuron_annotations.tsv")
    readouts_dir = Path("readouts")
    readouts_dir.mkdir(exist_ok=True)
    
    params = default_params.copy()
    params['t_run'] = 600 * ms    
    params['r_poi'] = 400 * Hz    
    params['f_poi'] = 600         
    
    sensory_ids, lc11_ids = parse_annotations(path_tsv)
    df_comp = pd.read_csv(path_comp, index_col=0)
    df_comp.index = df_comp.index.astype(str).str.split('.').str[0]
    flyid2i = {j: i for i, j in enumerate(df_comp.index)}

    # Deterministically pick 784 valid R1-6 indices
    valid_sensory_ids = [sid for sid in sensory_ids if sid in flyid2i]
    subset_rng = np.random.default_rng(seed=42)
    selected_sensory_ids = subset_rng.choice(valid_sensory_ids, min(784, len(valid_sensory_ids)), replace=False)
    sensory_indices = np.array([flyid2i[sid] for sid in selected_sensory_ids])
    lc11_indices = np.array([flyid2i[lid] for lid in lc11_ids if lid in flyid2i])

    # Load MNIST (ToTensor already scales to [0.0, 1.0]!)
    transform = transforms.ToTensor()
    test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
    train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)

    X_test_imgs, y_test = get_diverse_samples(test_dataset, n_test, rng=np.random.default_rng(42))
    X_train_imgs, y_train = get_diverse_samples(train_dataset, n_train)
    print(f"    Train labels distribution: {np.bincount(y_train)}")
    print(f"    Test labels distribution:  {np.bincount(y_test)}")

    print(f">>> Simulating {n_train} Train images across {n_jobs} workers...")
    X_train_features = run_parallel_simulations(X_train_imgs, sensory_indices, lc11_indices, path_comp, path_con, params, n_jobs)
    print("    Feature stats -> Min:", np.min(X_train_features), "| Max:", np.max(X_train_features), "| Mean:", np.mean(X_train_features))

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_features)
    classifier = LogisticRegression(C=0.1, max_iter=5000)
    classifier.fit(X_train_scaled, y_train)
    print(f"    Train Accuracy: {accuracy_score(y_train, classifier.predict(X_train_scaled)) * 100:.1f}%")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    checkpoint_path = readouts_dir / f"readout_{timestamp}.pkl"
    with open(checkpoint_path, 'wb') as f:
        pickle.dump({'classifier': classifier, 'scaler': scaler}, f)

    print(f">>> Simulating {n_test} Test images across {n_jobs} workers...")
    X_test_features = run_parallel_simulations(X_test_imgs, sensory_indices, lc11_indices, path_comp, path_con, params, n_jobs)
    test_preds = classifier.predict(scaler.transform(X_test_features))
    print(f"    Test Accuracy: {accuracy_score(y_test, test_preds) * 100:.1f}%")
    print(f"    Preds: {test_preds}\n    True : {y_test}")

if __name__ == '__main__':
    main()