import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity

def calculate_recall_at_k(original_scores, compressed_scores, k=10):
    recall_scores = []
    for i in range(len(original_scores)):
        orig_top_k = set(np.argsort(original_scores[i])[-k:])
        comp_top_k = set(np.argsort(compressed_scores[i])[-k:])
        intersection = orig_top_k.intersection(comp_top_k)
        recall_scores.append(len(intersection) / k)
    return np.mean(recall_scores)

def main():
    print("=== Evaluating PCA Embedding Compression ===")
    
    # 1. Load Data
    data_path = "data/test_embeddings_1536.csv"
    if not os.path.exists(data_path):
        print(f"Data file {data_path} not found. Please run download_data.py first.")
        return
        
    df = pd.read_csv(data_path)
    input_dim = 1536
    embeddings = df.iloc[:, :input_dim].values.astype(np.float32)
    
    # Split: 80% database/index, remaining 20% (up to 100) queries
    split_idx = int(len(embeddings) * 0.8)
    db_embeddings = embeddings[:split_idx]
    query_embeddings = embeddings[split_idx:split_idx+100]
    
    # Precompute original similarities for 100 queries against database
    orig_sims = cosine_similarity(query_embeddings, db_embeddings)
    
    test_dims = [32, 64, 128, 256, 384, 512]
    results = []
    
    for dim in test_dims:
        print(f"Evaluating Bottleneck Dim: {dim} via PCA...")
        pca = PCA(n_components=dim)
        
        # Fit on database embeddings
        pca.fit(db_embeddings)
        
        # Transform
        latent_embeddings = pca.transform(db_embeddings)
        latent_queries = pca.transform(query_embeddings)
        
        # In PCA, latent space is not unit-normalized by default.
        # We normalize latent embeddings for cosine similarity evaluation.
        latent_embeddings_norm = latent_embeddings / (np.linalg.norm(latent_embeddings, axis=1, keepdims=True) + 1e-9)
        latent_queries_norm = latent_queries / (np.linalg.norm(latent_queries, axis=1, keepdims=True) + 1e-9)
        
        latent_sims = cosine_similarity(latent_queries_norm, latent_embeddings_norm)
        
        r1 = calculate_recall_at_k(orig_sims, latent_sims, k=1)
        r10 = calculate_recall_at_k(orig_sims, latent_sims, k=10)
        
        results.append({
            "dim": dim,
            "compression": input_dim / dim,
            "recall_1": r1,
            "recall_10": r10
        })
        
    results_df = pd.DataFrame(results)
    print("\n--- PCA Sweep Results (1536d) ---")
    print(results_df)
    
    # Save to file
    output_file = "pca_results.txt"
    with open(output_file, "w") as f:
        f.write("=== PCA Embedding Compression Results (1536d) ===\n")
        f.write(results_df.to_string(index=False))
        f.write("\n")
    print(f"\nResults saved to '{output_file}'.")

if __name__ == "__main__":
    main()
