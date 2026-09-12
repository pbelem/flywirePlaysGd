import pandas as pd
import numpy as np
import scipy.sparse as sp

print("Loading proofread_connections_783.feather...")
df = pd.read_feather("data/raw/proofread_connections_783.feather")

print(f"Total raw synaptic connections: {len(df):,}")
print("Columns found:", df.columns.tolist())
print("\nFirst 5 rows:")
print(df.head())

# Filter 1: Keep only strong synapses to reduce structural noise
# Weak biological connections (syn_count < 5) increase the matrix size without adding useful dynamics
syn_threshold = 5
df_filtered = df[df["syn_count"] >= syn_threshold].copy()
print(f"\nConnections after filtering (syn_count >= {syn_threshold}): {len(df_filtered):,}")

# Get the most highly connected unique neurons
neurons = np.unique(np.concatenate([df_filtered["pre_pt_root_id"].values, df_filtered["post_pt_root_id"].values]))
print(f"Total unique neurons in subset: {len(neurons):,}")

# Select the N most active neurons (highest connection degree) for the prototype
# A subcircuit of 1,000 to 2,000 neurons runs smoothly in memory and learns quickly
N_TARGET = 1500
pre_counts = df_filtered["pre_pt_root_id"].value_counts()
post_counts = df_filtered["post_pt_root_id"].value_counts()
degree = pre_counts.add(post_counts, fill_value=0)
top_neurons = set(degree.nlargest(N_TARGET).index)

df_sub = df_filtered[df_filtered["pre_pt_root_id"].isin(top_neurons) & df_filtered["post_pt_root_id"].isin(top_neurons)].copy()
print(f"\nFinal pruned subgraph:")
print(f"Neurons: {len(top_neurons)}")
print(f"Edges (synapses): {len(df_sub):,}")

# Map FlyWire's large IDs to contiguous indices from 0 to N-1
neuron_to_idx = {nid: idx for idx, nid in enumerate(top_neurons)}
src = df_sub["pre_pt_root_id"].map(neuron_to_idx).values
dst = df_sub["post_pt_root_id"].map(neuron_to_idx).values
weights = df_sub["syn_count"].values.astype(np.float32)

# Normalize synaptic weights
weights = weights / weights.max()

# Build sparse adjacency matrix (CSR)
adj_matrix = sp.csr_matrix((weights, (src, dst)), shape=(len(top_neurons), len(top_neurons)))
sp.save_npz("data/processed/flywire_subgraph_1500.npz", adj_matrix)

print("\nMatrix successfully saved: 'flywire_subgraph_1500.npz'")
