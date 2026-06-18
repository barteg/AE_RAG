import matplotlib.pyplot as plt
import numpy as np
import os

os.makedirs('plots', exist_ok=True)

# 1. Latency vs Recall Scatter Plot
methods = ['Raw (1536d)', 'PCA (128d)', 'PCA + Rerank', 'AE (128d)', 'AE + Rerank']
latency = [0.3646, 0.0370, 1.2786, 0.0610, 10.5380]
recall = [100.00, 78.60, 80.10, 80.10, 82.20]

plt.figure(figsize=(10, 6))
colors = ['gray', 'blue', 'lightblue', 'green', 'lightgreen']
markers = ['o', 's', '^', 's', '^']

for i in range(len(methods)):
    plt.scatter(latency[i], recall[i], c=colors[i], marker=markers[i], s=150, label=methods[i], edgecolors='black')

plt.xscale('log')
plt.xlabel('Latency (ms) - Log Scale')
plt.ylabel('Recall@10 (%)')
plt.title('Latency vs. Recall@10 for Compression Methods')
plt.grid(True, which="both", ls="--", alpha=0.5)
plt.legend()
plt.tight_layout()
plt.savefig('plots/latency_vs_recall.png', dpi=300)
plt.close()

# 2. PCA Dimension Sweep Plot (K=50)
dims = [64, 128, 256, 384, 512]
recalls_sweep = [63.3, 79.4, 91.8, 93.9, 95.9]

plt.figure(figsize=(10, 6))
plt.plot(dims, recalls_sweep, marker='o', linestyle='-', color='purple', linewidth=2, markersize=8)
plt.xlabel('PCA Bottleneck Dimension')
plt.ylabel('Recall@10 (%)')
plt.title('Impact of PCA Dimension on Recall (K=50)')
plt.grid(True, ls="--", alpha=0.7)
plt.xticks(dims)
plt.tight_layout()
plt.savefig('plots/pca_dim_sweep.png', dpi=300)
plt.close()

print("Plots generated successfully in the 'plots' directory.")
