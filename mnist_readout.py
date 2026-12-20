import sys
import os
import numpy as np
import pandas as pd
import torch
from torchvision import datasets, transforms
from pathlib import Path
from datetime import datetime
import pickle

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
from utils import parse_annotations, get_diverse_samples, get_valid_sensory_and_readout_indices

def simulate_batch(img_batch, sensory_indices, l2_indices, path_comp, path_con, params):
    """Builds Brian2 network once, uses net.store/restore with vectorized PoissonGroup."""
    neu, syn, spk_mon = create_model(path_comp, path_con, params)
    neu.rfc[sensory_indices] = 0 * ms
    
    n_inp = len(sensory_indices)
    poi_grp = PoissonGroup(n_inp, rates=np.zeros(n_inp)*Hz)
    poi_syn = Synapses(poi_grp, neu, on_pre='g_post += w_poi', namespace={'w_poi': params['w_syn'] * params['f_poi']})
    poi_syn.connect(i=np.arange(n_inp), j=sensory_indices)
    
    net = Network(neu, syn, poi_grp, poi_syn)
    net.store('initial')
    
    batch_features = []
    for flat_img in img_batch:
        net.restore('initial')
        poi_grp.rates = (flat_img[:n_inp] * params['r_poi'])
        net.run(duration=params['t_run'])
        
        final_v = (neu.v[:] / mV)[l2_indices]
        batch_features.append(final_v)
        
    return batch_features

def main():
    n_train = 10
    n_test = 10

    path_comp = Path("2023_03_23_completeness_630_final.csv")
    path_con = Path("2023_03_23_connectivity_630_final.parquet")
    path_tsv = Path("Supplemental_file1_neuron_annotations.tsv")
    readouts_dir = Path("readouts")
    readouts_dir.mkdir(exist_ok=True)
    
    params = default_params.copy()
    params['t_run'] = 150 * ms    
    params['r_poi'] = 400 * Hz    
    params['f_poi'] = 600         
    
    df_comp, flyid2i, sensory_indices, l2_indices = get_valid_sensory_and_readout_indices(path_comp, path_tsv)
    print(f"    Mapped {len(l2_indices)} L2 neurons into active graph indices.")

    transform = transforms.ToTensor()
    test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
    train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)

    X_test_imgs, y_test = get_diverse_samples(test_dataset, n_test, rng=np.random.default_rng(42))
    X_train_imgs, y_train = get_diverse_samples(train_dataset, n_train)

    print(f">>> Simulating {n_train} Train images (Brian2 CPU)...")
    X_train_features = simulate_batch(X_train_imgs, sensory_indices, l2_indices, path_comp, path_con, params)
    X_train_features = np.array(X_train_features)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_features)
    classifier = LogisticRegression(C=0.1, max_iter=5000)
    classifier.fit(X_train_scaled, y_train)
    print(f"    Train Accuracy: {accuracy_score(y_train, classifier.predict(X_train_scaled)) * 100:.1f}%")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    checkpoint_path = readouts_dir / f"readout_l2_{timestamp}.pkl"
    with open(checkpoint_path, 'wb') as f:
        pickle.dump({'classifier': classifier, 'scaler': scaler}, f)

    print(f">>> Simulating {n_test} Test images (Brian2 CPU)...")
    X_test_features = simulate_batch(X_test_imgs, sensory_indices, l2_indices, path_comp, path_con, params)
    X_test_features = np.array(X_test_features)
    test_preds = classifier.predict(scaler.transform(X_test_features))
    print(f"    Test Accuracy: {accuracy_score(y_test, test_preds) * 100:.1f}%")

if __name__ == '__main__':
    main()