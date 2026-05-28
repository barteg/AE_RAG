import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
import pandas as pd
import time
from sklearn.decomposition import PCA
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

def evaluate_two_stage_recall(model_type, model_obj, db_embeddings, query_embeddings, gt_top_10, dim=256, K=50):
    if model_type == "pca":
        # PCA projection
        latent_db = model_obj.transform(db_embeddings)
        latent_query = model_obj.transform(query_embeddings)
    else:
        # AE projection
        model_obj.eval()
        with torch.no_grad():
            latent_db = model_obj.encoder(torch.FloatTensor(db_embeddings)).numpy()
            latent_query = model_obj.encoder(torch.FloatTensor(query_embeddings)).numpy()
            
    # Normalize compressed spaces
    latent_db_norm = latent_db / (np.linalg.norm(latent_db, axis=1, keepdims=True) + 1e-9)
    latent_query_norm = latent_query / (np.linalg.norm(latent_query, axis=1, keepdims=True) + 1e-9)
    
    # Coarse search
    coarse_sims = cosine_similarity(latent_query_norm, latent_db_norm)
    
    proposed_top_10_indices = []
    for idx in range(len(query_embeddings)):
        # Retrieve K candidates
        coarse_candidates_idx = np.argsort(coarse_sims[idx])[-K:]
        
        # Decode/reconstruct candidates
        compressed_candidates = latent_db[coarse_candidates_idx]
        if model_type == "pca":
            reconstructed_candidates = model_obj.inverse_transform(compressed_candidates)
        else:
            with torch.no_grad():
                reconstructed_candidates = model_obj.decoder(torch.FloatTensor(compressed_candidates)).numpy()
                
        # Rerank
        q_original = query_embeddings[idx]
        q_norm = q_original / (np.linalg.norm(q_original) + 1e-9)
        recon_norms = np.linalg.norm(reconstructed_candidates, axis=1, keepdims=True) + 1e-9
        reconstructed_candidates_norm = reconstructed_candidates / recon_norms
        
        similarities = np.dot(reconstructed_candidates_norm, q_norm)
        
        # Sort top-10
        top_candidate_indices = np.argsort(similarities)[-10:]
        final_match_idx = coarse_candidates_idx[top_candidate_indices]
        proposed_top_10_indices.append(final_match_idx)
        
    return calculate_recall_at_k(gt_top_10, proposed_top_10_indices)

def main():
    print("=== Running PCA vs. Autoencoder Scaling Benchmark ===")
    
    # Load 1536d data
    data_path = "data/test_embeddings_1536.csv"
    if not os.path.exists(data_path):
        print(f"Data file {data_path} not found. Please run download_data.py first.")
        return
        
    df = pd.read_csv(data_path)
    input_dim = 1536
    embeddings = df.iloc[:, :input_dim].values.astype(np.float32)
    
    # Extract 100 queries from the very end of the dataset to keep them disjoint
    query_embeddings = embeddings[-100:]
    # Database pool: all embeddings except the queries
    db_pool = embeddings[:-100]
    
    # We test different sizes of database
    db_sizes = [200, 500, 1000, 1500, 2000]
    results = []
    
    for size in db_sizes:
        print(f"\n--- Benchmarking Database Size: {size} ---")
        db_embeddings = db_pool[:size]
        
        # Ground Truth similarities for this size
        orig_sims = cosine_similarity(query_embeddings, db_embeddings)
        gt_top_10 = [np.argsort(orig_sims[i])[-10:] for i in range(len(query_embeddings))]
        
        # 1. Fit PCA
        pca = PCA(n_components=128)
        pca.fit(db_embeddings)
        pca_recall = evaluate_two_stage_recall("pca", pca, db_embeddings, query_embeddings, gt_top_10, dim=128)
        
        # 2. Train Standard Autoencoder
        ae = Autoencoder(input_dim, 128)
        dataloader = get_dataloader(db_embeddings, batch_size=64)
        # Train for 35 epochs to allow convergence
        train_autoencoder(ae, dataloader, epochs=35, lr=0.001)
        ae_recall = evaluate_two_stage_recall("ae", ae, db_embeddings, query_embeddings, gt_top_10, dim=128)
        
        print(f"Size: {size:4d} | PCA Recall@10: {pca_recall*100.0:.2f}% | AE Recall@10: {ae_recall*100.0:.2f}%")
        
        results.append({
            "db_size": size,
            "pca_recall": pca_recall,
            "ae_recall": ae_recall,
            "gap": pca_recall - ae_recall
        })
        
    results_df = pd.DataFrame(results)
    print("\n--- Scaling Benchmark Final Results ---")
    print(results_df)
    
    # Write to file
    output_file = "scaling_results.txt"
    with open(output_file, "w") as f:
        f.write("=== PCA vs Autoencoder Scaling Benchmark (128d bottleneck, K=50) ===\n")
        f.write(results_df.to_string(index=False))
        f.write("\n")
    print(f"\nResults saved to '{output_file}'.")

if __name__ == "__main__":
    main()
