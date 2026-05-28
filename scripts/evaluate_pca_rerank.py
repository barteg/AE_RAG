import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity

def calculate_recall_at_k(original_top_k_indices, proposed_top_k_indices):
    recall_scores = []
    for i in range(len(original_top_k_indices)):
        orig_set = set(original_top_k_indices[i])
        comp_set = set(proposed_top_k_indices[i])
        intersection = orig_set.intersection(comp_set)
        recall_scores.append(len(intersection) / len(orig_set))
    return np.mean(recall_scores)

def main():
    print("=== Evaluating PCA with Two-Stage Reranking (128d Bottleneck) ===")
    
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
    
    # 2. Fit PCA (1536d -> 128d)
    bottleneck_dim = 128
    print(f"Fitting PCA model to compress vectors to {bottleneck_dim}d...")
    pca = PCA(n_components=bottleneck_dim)
    pca.fit(db_embeddings)
    
    # Compress
    latent_embeddings = pca.transform(db_embeddings)
    latent_queries = pca.transform(query_embeddings)
    
    # Precompute Ground Truth: top-10 neighbors in original high-dim space
    print("Precomputing high-dimensional search ground truth...")
    orig_sims = cosine_similarity(query_embeddings, db_embeddings)
    gt_top_10_indices = [np.argsort(orig_sims[i])[-10:] for i in range(len(query_embeddings))]
    
    # Normalize latent embeddings for cosine similarity evaluation in the compressed space
    latent_embeddings_norm = latent_embeddings / (np.linalg.norm(latent_embeddings, axis=1, keepdims=True) + 1e-9)
    latent_queries_norm = latent_queries / (np.linalg.norm(latent_queries, axis=1, keepdims=True) + 1e-9)
    
    # Coarse stage search similarities
    coarse_sims = cosine_similarity(latent_queries_norm, latent_embeddings_norm)
    
    # Sweep over coarse retrieval budget K
    test_Ks = [10, 20, 50, 100, 150, 200, 300, 400]
    results = []
    
    for K in test_Ks:
        print(f"Benchmarking Retrieval Size K = {K}...")
        proposed_top_10_indices = []
        
        for idx in range(len(query_embeddings)):
            # Step 1: Coarse retrieval of top-K candidates from compressed space
            coarse_candidates_idx = np.argsort(coarse_sims[idx])[-K:]
            
            # Step 2: Decode (reconstruct) high-dim vectors for the top-K candidates using PCA inverse transform
            compressed_candidates = latent_embeddings[coarse_candidates_idx]
            reconstructed_candidates = pca.inverse_transform(compressed_candidates)
            
            # Step 3: Rerank reconstructed vectors against the original uncompressed query vector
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
        results.append({
            "K": K,
            "recall_10": r10
        })
        print(f" -> Reranked Recall@10: {r10 * 100.0:.2f}%")
        
    results_df = pd.DataFrame(results)
    print("\n--- Two-Stage PCA Reranking Results ---")
    print(results_df)
    
    # Save to file
    output_file = "pca_rerank_results.txt"
    with open(output_file, "w") as f:
        f.write("=== PCA Two-Stage Rerank Results (128d) ===\n")
        f.write(results_df.to_string(index=False))
        f.write("\n")
    print(f"\nResults saved to '{output_file}'.")

if __name__ == "__main__":
    main()
