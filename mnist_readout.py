import numpy as np
import pandas as pd
import torch
from torchvision import datasets, transforms
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Import from your model script
from model import default_params, create_model, poi, silence
from brian2 import Network, StateMonitor, mV, ms, Hz

def parse_annotations(path_tsv):
    """Parses neuron annotations: sensory inputs where cell_type is 'R1-6' and LC11 readout neurons."""
    print(f">>> Parsing annotations from {path_tsv}...")
    df = pd.read_csv(path_tsv, sep='\t', low_memory=False)
    
    if 'root_id' in df.columns:
        df['root_id'] = df['root_id'].astype(str).str.split('.').str[0]
        
    # Find sensory neurons where cell_type is explicitly 'R1-6' (with strip to handle whitespace)
    sensory_mask = df['cell_type'].astype(str).str.strip() == 'R1-6'
    sensory_neurons = df.loc[sensory_mask, 'root_id'].tolist()
    
    # Find LC11 neurons
    lc11_mask = df['cell_type'].astype(str).str.contains('LC11', case=False, na=False) | \
                df['hemibrain_type'].astype(str).str.contains('LC11', case=False, na=False)
    lc11_neurons = df.loc[lc11_mask, 'root_id'].tolist()
    
    print(f"    Found {len(sensory_neurons)} sensory neurons (R1-6).")
    print(f"    Found {len(lc11_neurons)} LC11 neurons.")
    
    return sensory_neurons, lc11_neurons

def mnist_to_poisson_rates(image_tensor, sensory_ids, max_rate=150*Hz):
    """Flattens a 28x28 MNIST image and maps pixel intensities to Poisson firing rates for sensory neurons."""
    flat_img = image_tensor.view(-1).numpy() # 784 pixels
    flat_img = flat_img / 255.0
    
    n_pixels = len(flat_img)
    rates = {}
    for idx, sid in enumerate(sensory_ids):
        pixel_val = flat_img[idx % n_pixels]
        rates[sid] = pixel_val * max_rate
        
    return rates

def run_mnist_trial_with_membrane_capture(exc_rates, slnc, path_comp, path_con, params):
    """
    Custom trial runner that captures membrane potentials (v) of all neurons 
    at the final time step of the simulation (50 ms).
    """
    neu, syn, spk_mon = create_model(path_comp, path_con, params)
    
    df_comp = pd.read_csv(path_comp, index_col=0)
    flyid2i = {j: i for i, j in enumerate(df_comp.index)}
    
    pois = []
    for sid, rate in exc_rates.items():
        if sid in flyid2i:
            i = flyid2i[sid]
            p = PoissonInput(
                target=neu[i],
                target_var='v',
                N=1,
                rate=rate,
                weight=params['w_syn']*params['f_poi']
            )
            neu[i].rfc = 0 * ms
            pois.append(p)
            
    syn = silence([flyid2i[s] for s in slnc if s in flyid2i], syn)
    
    # StateMonitor to record membrane potential `v` across the simulation up to t_run (50 ms)
    state_mon = StateMonitor(neu, 'v', record=True)
    
    net = Network(neu, syn, spk_mon, state_mon, *pois)
    net.run(duration=params['t_run'])
    
    # Extract final membrane potentials at the last recorded time step
    final_v = state_mon.v[:, -1] / mV 
    
    i2flyid = {i: j for i, j in enumerate(df_comp.index)}
    v_dict = {i2flyid[i]: final_v[i] for i in range(len(final_v))}
    
    return v_dict

def get_diverse_samples(dataset, n_samples):
    """Grabs a set of indices ensuring a diverse spread of different digit classes."""
    targets = np.array([dataset[i][1] for i in range(len(dataset))])
    chosen_indices = []
    
    # Try to pick unique classes first for maximum variety
    unique_classes = np.unique(targets)
    for c in unique_classes:
        idx = np.where(targets == c)[0][0]
        chosen_indices.append(idx)
        if len(chosen_indices) == n_samples:
            break
            
    # If we need more samples, grab random remaining ones
    if len(chosen_indices) < n_samples:
        remaining = np.setdiff1d(np.arange(len(dataset)), chosen_indices)
        extra = np.random.choice(remaining, n_samples - len(chosen_indices), replace=False)
        chosen_indices.extend(extra)
        
    imgs = [dataset[i][0] for i in chosen_indices]
    lbls = np.array([dataset[i][1] for i in chosen_indices])
    return imgs, lbls

def main():
    # Configuration parameters for subset sizes
    n_train = 500
    n_test = 50

    # Paths pointing to your actual 630 dataset files
    path_comp = Path("2023_03_23_completeness_630_final.csv")
    path_con = Path("2023_03_23_connectivity_630_final.parquet")
    path_tsv = Path("Supplemental_file1_neuron_annotations.tsv")
    
    # Configure parameters
    params = default_params.copy()
    params['n_run'] = 1           # Single trial per image
    params['t_run'] = 150 * ms     # Reduced trial / stimulation duration to 50 ms
    
    # 1. Parse annotations
    sensory_ids, lc11_ids = parse_annotations(path_tsv)
    
    if not sensory_ids or not lc11_ids:
        raise ValueError("Sensory or LC11 neuron lists are empty! Check annotation filters and column names.")

    # 2. Load MNIST dataset and sample diverse subsets
    print(f">>> Loading MNIST dataset and sampling {n_train} train / {n_test} test images...")
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0,), (1,))])
    train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
    
    X_train_imgs, y_train = get_diverse_samples(train_dataset, n_train)
    X_test_imgs, y_test = get_diverse_samples(test_dataset, n_test)
    
    print(f"    Train labels distribution: {np.bincount(y_train)}")
    print(f"    Test labels distribution:  {np.bincount(y_test)}")
    
    # 3. Simulate Train Set
    print(f">>> Simulating Brian 2 network for {n_train} MNIST Train images (t_run = {params['t_run']})...")
    X_train_features = []
    for idx, img in enumerate(X_train_imgs):
        print(f"    Processing train image {idx+1}/{n_train} (Label: {y_train[idx]})")
        exc_rates = mnist_to_poisson_rates(img, sensory_ids, max_rate=params['r_poi'])
        v_dict = run_mnist_trial_with_membrane_capture(exc_rates, [], path_comp, path_con, params)
        
        features = [v_dict.get(lc_id, params['v_0']/mV) for lc_id in lc11_ids]
        X_train_features.append(features)
        
    X_train_features = np.array(X_train_features)

    print("Min feature value:", np.min(X_train_features))
    print("Max feature value:", np.max(X_train_features))
    print("Mean feature value:", np.mean(X_train_features))
    
    # 4. Train Multinomial Logistic Regression Readout with L2 Regularization
    print(">>> Training Multinomial Logistic Regression readout on LC11 membrane potentials...")
    classifier = LogisticRegression(
        multi_class='multinomial', 
        solver='lbfgs', 
        C=1.0,           # Regularization strength to prevent collapsing onto a single class
        max_iter=2000
    )
    classifier.fit(X_train_features, y_train)
    
    train_preds = classifier.predict(X_train_features)
    print(f"    Train Accuracy: {accuracy_score(y_train, train_preds) * 100:.1f}%")
    
    # 5. Simulate & Test Test Set
    print(f">>> Simulating Brian 2 network for {n_test} MNIST Test images (t_run = {params['t_run']})...")
    X_test_features = []
    for idx, img in enumerate(X_test_imgs):
        print(f"    Processing test image {idx+1}/{n_test} (Label: {y_test[idx]})")
        exc_rates = mnist_to_poisson_rates(img, sensory_ids, max_rate=params['r_poi'])
        v_dict = run_mnist_trial_with_membrane_capture(exc_rates, [], path_comp, path_con, params)
        
        features = [v_dict.get(lc_id, params['v_0']/mV) for lc_id in lc11_ids]
        X_test_features.append(features)
        
    X_test_features = np.array(X_test_features)
    
    test_preds = classifier.predict(X_test_features)
    print(f"    Test Accuracy: {accuracy_score(y_test, test_preds) * 100:.1f}%")
    print("    Predictions vs Ground Truth Summary:")
    print(f"    Preds: {test_preds}")
    print(f"    True : {y_test}")

if __name__ == '__main__':
    main()