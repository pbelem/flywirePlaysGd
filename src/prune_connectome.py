import pandas as pd
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

print("Carregando data/raw/proofread_connections_783.feather...")
df = pd.read_feather("data/raw/proofread_connections_783.feather")

print(f"Total de conexões sinápticas brutas: {len(df):,}")

# Filtro 1: Manter conexões com peso consistente
syn_threshold = 5
df_filtered = df[df["syn_count"] >= syn_threshold].copy()
print(f"Conexões após filtro (syn_count >= {syn_threshold}): {len(df_filtered):,}")

# Selecionar os N neurônios com maior conectividade global
N_TARGET = 1500
pre_counts = df_filtered["pre_pt_root_id"].value_counts()
post_counts = df_filtered["post_pt_root_id"].value_counts()
degree = pre_counts.add(post_counts, fill_value=0)
top_neurons = set(degree.nlargest(N_TARGET).index)

df_sub = df_filtered[
    df_filtered["pre_pt_root_id"].isin(top_neurons) & 
    df_filtered["post_pt_root_id"].isin(top_neurons)
].copy()

print(f"\nSubgrafo podado:")
print(f"Neurônios: {len(top_neurons)}")
print(f"Arestas (sinapses): {len(df_sub):,}")

# Mapear IDs para índices contíguos de 0 a N-1
neuron_to_idx = {nid: idx for idx, nid in enumerate(top_neurons)}
src = df_sub["pre_pt_root_id"].map(neuron_to_idx).values
dst = df_sub["post_pt_root_id"].map(neuron_to_idx).values
weights = df_sub["syn_count"].values.astype(np.float64)

# Construir matriz de adjacência esparsa (CSR) em float64 para cálculo espectral
adj_matrix = sp.csr_matrix((weights, (src, dst)), shape=(len(top_neurons), len(top_neurons)))

# Cálculo e normalização do raio espectral
print("\nCalculando raio espectral da matriz esparsa...")
eigenvalues, _ = spla.eigs(adj_matrix, k=1, which="LM")
raw_radius = float(np.abs(eigenvalues[0]))
print(f"Raio espectral bruto: {raw_radius:.4f}")

TARGET_RADIUS = 0.95
if raw_radius > 0:
    adj_matrix = adj_matrix.multiply(TARGET_RADIUS / raw_radius)
    check_eigenvalues, _ = spla.eigs(adj_matrix, k=1, which="LM")
    print(f"Raio espectral ajustado: {np.abs(check_eigenvalues[0]):.4f}")
else:
    print("Aviso: Raio espectral bruto é 0 (grafo sem ciclos úteis).")

# Converter para float32 e salvar
adj_matrix = adj_matrix.astype(np.float32)
sp.save_npz("data/processed/flywire_subgraph_1500.npz", adj_matrix)
print("\nMatriz salva com sucesso em: 'data/processed/flywire_subgraph_1500.npz'")
