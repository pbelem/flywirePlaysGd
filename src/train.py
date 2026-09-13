import torch
import torch.nn as nn
import scipy.sparse as sp
import numpy as np

# Fixar as seeds para garantir determinismo na inicialização do reservatório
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
        nn.init.uniform_(self.input_layer.weight, -5.0, 5.0)
        self.input_layer.weight.requires_grad = False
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

print("Simulando dinamica do conectoma com Leaky Integrator...")
X_features = get_time_features(total_frames, 128)
Y = torch.tensor(labels, dtype=torch.float32, device=device).unsqueeze(1)

reservoir = ConnectomeReservoir(N, mask, initial_weights).to(device)
reservoir.eval()

with torch.no_grad():
    H_states = reservoir(X_features)

print("\nTreinando camada motora não-linear (MLP)...")
# O readout ganha uma camada oculta para quebrar o mínimo local dos 71%
readout = nn.Sequential(
    nn.Linear(N, 256),
    nn.ReLU(),
    nn.Linear(256, 1)
).to(device)

pos_weight = (Y == 0).sum() / ((Y == 1).sum() + 1e-5)
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

optimizer = torch.optim.Adam(readout.parameters(), lr=0.005)
EPOCHS = 1500

for epoch in range(1, EPOCHS + 1):
    optimizer.zero_grad()
    pred = readout(H_states)
    loss = criterion(pred, Y)
    loss.backward()
    optimizer.step()
    
    if epoch % 100 == 0 or epoch == 1:
        with torch.no_grad():
            preds_bin = (torch.sigmoid(pred) > 0.5).float()
            acc = (preds_bin == Y).float().mean().item() * 100
        print(f"Epoch [{epoch:04d}/{EPOCHS:04d}] - Loss: {loss.item():.4f} | Acc: {acc:.2f}%")

# Salvando modelo completo (Reservoir Input + Readout)
torch.save({
    "readout": readout.state_dict(),
    "input_layer": reservoir.input_layer.state_dict(),
}, "models/flywire_back_on_track.pt")

print("\nModelo completo salvo em: 'models/flywire_back_on_track.pt'")
