import torch
import torch.nn as nn
import scipy.sparse as sp
import numpy as np

# A mesma seed por garantia
torch.manual_seed(42)
np.random.seed(42)

device = torch.device("cpu")

labels = np.load("data/processed/back_on_track_labels.npy")
adj_csr = sp.load_npz("data/processed/flywire_subgraph_1500.npz")
total_frames = len(labels)
N = adj_csr.shape[0]

mask = torch.tensor((adj_csr.toarray() > 0).astype(np.float32), device=device)
initial_weights = torch.tensor(adj_csr.toarray(), dtype=torch.float32, device=device)

def get_time_features(T, num_features=128):
    t = torch.arange(T, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, num_features, 2).float() * -(np.log(100000.0) / num_features))
    features = torch.zeros(T, num_features)
    features[:, 0::2] = torch.sin(t * div_term)
    features[:, 1::2] = torch.cos(t * div_term)
    return features.to(device)

class ConnectomeReservoir(nn.Module):
    def __init__(self, num_neurons, mask, init_weights, alpha=0.3):
        super().__init__()
        self.N = num_neurons
        self.alpha = alpha
        self.register_buffer("mask", mask)
        self.W = nn.Parameter(init_weights.clone(), requires_grad=False)
        self.input_layer = nn.Linear(128, 128, bias=False)
        self.act = nn.Tanh()

    def forward(self, time_features):
        T = time_features.shape[0]
        h = torch.zeros(self.N, device=device)
        states = []
        clamped_W = self.W * self.mask
        sensory_inputs = self.input_layer(time_features)

        for t in range(T):
            sensory_drive = torch.zeros(self.N, device=device)
            sensory_drive[:128] = sensory_inputs[t]
            h_update = self.act(torch.matmul(clamped_W, h) + sensory_drive)
            h = (1 - self.alpha) * h + self.alpha * h_update
            states.append(h.clone())
            
        return torch.stack(states)

print("Restaurando pesos exatos e processando inferência...")
checkpoint = torch.load("models/flywire_back_on_track.pt", map_location=device, weights_only=True)

reservoir = ConnectomeReservoir(N, mask, initial_weights).to(device)
reservoir.input_layer.load_state_dict(checkpoint["input_layer"])
reservoir.eval()

# O readout no evaluate também precisa ser o MLP agora
readout = nn.Sequential(
    nn.Linear(N, 256),
    nn.ReLU(),
    nn.Linear(256, 1)
).to(device)
readout.load_state_dict(checkpoint["readout"])
readout.eval()

with torch.no_grad():
    X_features = get_time_features(total_frames, 128)
    H_states = reservoir(X_features)
    raw_outputs = readout(H_states)
    probabilities = torch.sigmoid(raw_outputs).squeeze().numpy()

threshold = 0.5
predicted_clicks = (probabilities >= threshold).astype(np.float32)

matches = (predicted_clicks == labels).sum()
accuracy = (matches / total_frames) * 100
ground_truth_clicks = (labels == 1.0).sum()
predicted_total = (predicted_clicks == 1.0).sum()

print("\n--- Relatório de Aderência à Macro ---")
print(f"Acurácia Geral: {accuracy:.2f}%")
print(f"Total de Frames: {total_frames}")
print(f"Frames originais pressionados: {ground_truth_clicks}")
print(f"Frames preditos pressionados:   {predicted_total}")

np.save("data/processed/flywire_predicted_actions.npy", predicted_clicks)
