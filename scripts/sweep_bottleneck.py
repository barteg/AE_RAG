import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
import pandas as pd
import yaml
import matplotlib.pyplot as plt
from autoencoder.model import Autoencoder
from data.loader import get_dataloader
from training.trainer import train_autoencoder
from sklearn.metrics.pairwise import cosine_similarity

def calculate_recall_at_k(original_scores, compressed_scores, k=10):
    recall_scores = []
    for i in range(len(original_scores)):
        orig_top_k = set(np.argsort(original_scores[i])[-k:])
        comp_top_k = set(np.argsort(compressed_scores[i])[-k:])
        intersection = orig_top_k.intersection(comp_top_k)
        recall_scores.append(len(intersection) / k)
    return np.mean(recall_scores)

def sweep():
    config_path = "config.yaml"
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    
    # input_dim = config['model']['input_dim']
    df = pd.read_csv("data/test_embeddings_1536.csv")
    input_dim = 1536
    embeddings = df.iloc[:, :input_dim].values.astype(np.float32)
    
    # Split embeddings: 80% database, remaining 20% (up to 100) queries to prevent bias
    split_idx = int(len(embeddings) * 0.8)
    db_embeddings = embeddings[:split_idx]
    query_embeddings = embeddings[split_idx:split_idx+100]
    
    test_dims = [32, 64, 128, 256, 384, 512]
    results = []
    
    # Precompute original similarities for 100 queries against database
    orig_sims = cosine_similarity(query_embeddings, db_embeddings)

    for dim in test_dims:
        print(f"\nEvaluating Bottleneck Dim: {dim}")
        model = Autoencoder(input_dim, dim)
        dataloader = get_dataloader(db_embeddings, batch_size=64)
        
        # Quick train for each dim on db_embeddings
        train_autoencoder(model, dataloader, epochs=20, lr=0.001)
        
        model.eval()
        with torch.no_grad():
            latent_embeddings = model.encoder(torch.FloatTensor(db_embeddings)).numpy()
            latent_queries = model.encoder(torch.FloatTensor(query_embeddings)).numpy()
            
        latent_sims = cosine_similarity(latent_queries, latent_embeddings)
        
        r1 = calculate_recall_at_k(orig_sims, latent_sims, k=1)
        r10 = calculate_recall_at_k(orig_sims, latent_sims, k=10)
        
        results.append({
            "dim": dim,
            "compression": input_dim / dim,
            "recall_1": r1,
            "recall_10": r10
        })

    results_df = pd.DataFrame(results)
    print("\n--- Sweep Results (1536d) ---")
    print(results_df)
    
    # Plotting
    plt.figure(figsize=(10, 6))
    plt.plot(results_df['dim'], results_df['recall_10'], marker='o', label='Recall@10')
    plt.plot(results_df['dim'], results_df['recall_1'], marker='s', label='Recall@1')
    plt.xlabel("Bottleneck Dimension")
    plt.ylabel("Recall")
    plt.title("Recall vs. Bottleneck Dimension (1536d Input)")
    plt.legend()
    plt.grid(True)
    os.makedirs("plots", exist_ok=True)
    plt.savefig("plots/bottleneck_sweep_1536.png")
    plt.close()
    
    print("\nSweep plot saved to 'plots/bottleneck_sweep_1536.png'.")

if __name__ == "__main__":
    sweep()
