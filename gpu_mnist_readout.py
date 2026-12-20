import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torchvision import datasets, transforms
from pathlib import Path
import snntorch as snn
from snntorch import surrogate
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

from utils import get_valid_sensory_and_readout_indices, get_diverse_samples

class ConnectomeReservoirSNN(nn.Module):
    """GPU-accelerated SNN with frozen anatomical connectome weights."""
    def __init__(self, path_comp, path_con, sensory_indices, l2_indices, num_steps=50):
        super().__init__()
        self.num_steps = num_steps
        self.sensory_indices = sensory_indices
        self.l2_indices = l2_indices
        
        print(">>> Loading connectome graph for GPU tensor conversion...")
        df_comp = pd.read_csv(path_comp, index_col=0)
        df_comp.index = df_comp.index.astype(str).str.split('.').str[0]
        df_con = pd.read_parquet(path_con)
        
        n_neurons = len(df_comp)
        weight_matrix = torch.zeros((n_neurons, n_neurons), dtype=torch.float32)
        
        pre = df_con['Presynaptic_Index'].values
        post = df_con['Postsynaptic_Index'].values
        weights = df_con['Excitatory x Connectivity'].values * 0.275
        
        for p_pre, p_post, w in zip(pre, post, weights):
            if p_pre < n_neurons and p_post < n_neurons:
                weight_matrix[p_post, p_pre] = float(w)
                
        self.connectome_weights = nn.Parameter(weight_matrix, requires_grad=False)
        
        spike_grad = surrogate.fast_sigmoid(slope=25)
        self.lif = snn.Leaky(beta=0.85, spike_grad=spike_grad, init_hidden=True)
        
    def forward(self, x_pixels):
        device = self.connectome_weights.device
        n_neurons = self.connectome_weights.shape[0]
        
        mem = torch.zeros(n_neurons, device=device)
        spk = torch.zeros(n_neurons, device=device)
        l2_membrane_recordings = []
        
        for step in range(self.num_steps):
            I_in = torch.zeros(n_neurons, device=device)
            pixel_vals = x_pixels[:len(self.sensory_indices)]
            I_in[self.sensory_indices] = pixel_vals * 2.0
            
            rec_current = torch.matmul(self.connectome_weights, spk)
            total_current = rec_current + I_in
            
            spk, mem = self.lif(total_current, mem)
            l2_membrane_recordings.append(mem[self.l2_indices])
            
        return torch.stack(l2_membrane_recordings).mean(dim=0)

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f">>> Running on device: {device}")
    
    n_train = 50
    n_test = 10
    num_steps = 30

    path_comp = Path("2023_03_23_completeness_630_final.csv")
    path_con = Path("2023_03_23_connectivity_630_final.parquet")
    path_tsv = Path("Supplemental_file1_neuron_annotations.tsv")
    
    df_comp, flyid2i, sensory_indices, l2_indices = get_valid_sensory_and_readout_indices(path_comp, path_tsv)
    
    sensory_tensor = torch.tensor(sensory_indices, dtype=torch.long)
    l2_tensor = torch.tensor(l2_indices, dtype=torch.long)
    
    model = ConnectomeReservoirSNN(path_comp, path_con, sensory_tensor, l2_tensor, num_steps=num_steps)
    model = model.to(device)

    transform = transforms.ToTensor()
    train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

    X_train_imgs, y_train = get_diverse_samples(train_dataset, n_train)
    X_test_imgs, y_test = get_diverse_samples(test_dataset, n_test)

    print(f">>> Extracting SNN features for {n_train} training images on {device}...")
    model.eval()
    X_train_features = []
    with torch.no_grad():
        for img in X_train_imgs:
            features = model(torch.tensor(img, dtype=torch.float32).to(device)).cpu().numpy()
            X_train_features.append(features)
            
    X_train_features = np.array(X_train_features)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_features)
    classifier = LogisticRegression(C=0.1, max_iter=5000)
    classifier.fit(X_train_scaled, y_train)
    print(f"    Train Accuracy: {accuracy_score(y_train, classifier.predict(X_train_scaled)) * 100:.1f}%")

    print(f">>> Extracting SNN features for {n_test} test images...")
    X_test_features = []
    with torch.no_grad():
        for img in X_test_imgs:
            features = model(torch.tensor(img, dtype=torch.float32).to(device)).cpu().numpy()
            X_test_features.append(features)
            
    X_test_features = np.array(X_test_features)
    test_preds = classifier.predict(scaler.transform(X_test_features))
    print(f"    Test Accuracy: {accuracy_score(y_test, test_preds) * 100:.1f}%")

if __name__ == '__main__':
    main()
