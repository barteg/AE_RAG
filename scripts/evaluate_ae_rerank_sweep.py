import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from autoencoder.model import Autoencoder
from data.loader import get_dataloader
from training.trainer import train_autoencoder

def calculate_recall_at_k(original_top_k_indices, proposed_top_k_indices):
    recall_scores = []
    for i in range(len(original_top_k_indices)):
        orig_set = set(original_top_k_indices[i])
        comp_set = set(proposed_top_k_indices[i])
        intersection = orig_set.intersection(comp_set)
        recall_scores.append(len(intersection) / len(orig_set))
    return np.mean(recall_scores)

def main():
    print("=== Evaluating Autoencoder with Two-Stage Reranking (K=50) ===")
    
    # 1. Load Data
    data_path = "data/test_embeddings_1536.csv"
    if not os.path.exists(data_path):
        print(f"Data file {data_path} not found. Please run download_data.py first.")
        return
        
    df = pd.read_csv(data_path)
    input_dim = 1536
    embeddings = df.iloc[:, :input_dim].values.astype(np.float32)
    
    # Split: 80% database, 20% queries (up to 100)
    split_idx = int(len(embeddings) * 0.8)
    db_embeddings = embeddings[:split_idx]
    query_embeddings = embeddings[split_idx:split_idx+100]
    
    # Precompute Ground Truth: top-10 neighbors in original high-dim space
    print("Precomputing high-dimensional search ground truth...")
    orig_sims = cosine_similarity(query_embeddings, db_embeddings)
    gt_top_10_indices = [np.argsort(orig_sims[i])[-10:] for i in range(len(query_embeddings))]
    
    test_dims = [128, 256, 384, 512]
    K = 50
    results = []
    
    for dim in test_dims:
        print(f"\n--- Training Autoencoder for Bottleneck Dim: {dim} ---")
        model = Autoencoder(input_dim, dim)
        dataloader = get_dataloader(db_embeddings, batch_size=64)
        
        # Train model for 30 epochs
        train_autoencoder(model, dataloader, epochs=30, lr=0.001)
        
        model.eval()
        with torch.no_grad():
            latent_embeddings = model.encoder(torch.FloatTensor(db_embeddings)).numpy()
            latent_queries = model.encoder(torch.FloatTensor(query_embeddings)).numpy()
            
        # Normalize latent embeddings for cosine similarity evaluation in the compressed space
        latent_embeddings_norm = latent_embeddings / (np.linalg.norm(latent_embeddings, axis=1, keepdims=True) + 1e-9)
        latent_queries_norm = latent_queries / (np.linalg.norm(latent_queries, axis=1, keepdims=True) + 1e-9)
        
        # Coarse stage search similarities
        coarse_sims = cosine_similarity(latent_queries_norm, latent_embeddings_norm)
        
        proposed_top_10_indices = []
        
        for idx in range(len(query_embeddings)):
            # Step 1: Coarse retrieval of top-K candidates from compressed space
            coarse_candidates_idx = np.argsort(coarse_sims[idx])[-K:]
            
            # Step 2: Decode (reconstruct) high-dim vectors for the top-K candidates using Decoder
            compressed_candidates = latent_embeddings[coarse_candidates_idx]
            with torch.no_grad():
                reconstructed_candidates = model.decoder(torch.FloatTensor(compressed_candidates)).numpy()
            
            # Step 3: Rerank reconstructed vectors against original query vector
            q_original = query_embeddings[idx]
            
            # Normalize query and candidates for cosine similarity
            q_norm = q_original / (np.linalg.norm(q_original) + 1e-9)
            recon_norms = np.linalg.norm(reconstructed_candidates, axis=1, keepdims=True) + 1e-9
            reconstructed_candidates_norm = reconstructed_candidates / recon_norms
            
            # Calculate similarities
            similarities = np.dot(reconstructed_candidates_norm, q_norm)
            
            # Sort top 10 from candidate subset
            top_candidate_indices = np.argsort(similarities)[-10:]
            final_match_idx = coarse_candidates_idx[top_candidate_indices]
            proposed_top_10_indices.append(final_match_idx)
            
        r10 = calculate_recall_at_k(gt_top_10_indices, proposed_top_10_indices)
        print(f"Dim: {dim:3d} | Retrieval Size K: {K:3d} -> Reranked Recall@10: {r10 * 100.0:.2f}%")
        
        results.append({
            "dim": dim,
            "K": K,
            "recall_10": r10
        })
        
    results_df = pd.DataFrame(results)
    # Save to file
    output_file = "ae_rerank_results.txt"
    with open(output_file, "w") as f:
        f.write("=== Autoencoder Reranking Dimension Sweep Results (K=50) ===\n")
        f.write(results_df.to_string(index=False))
        f.write("\n")
    print(f"\nSweep results saved to '{output_file}'.")

if __name__ == "__main__":
    main()
