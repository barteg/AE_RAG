import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
import time
from sklearn.metrics.pairwise import cosine_similarity
from autoencoder.model import Autoencoder
from data.loader import get_dataloader

def calculate_recall_at_k(original_top_k_indices, proposed_top_k_indices):
    recall_scores = []
    for i in range(len(original_top_k_indices)):
        orig_set = set(original_top_k_indices[i])
        comp_set = set(proposed_top_k_indices[i])
        intersection = orig_set.intersection(comp_set)
        recall_scores.append(len(intersection) / len(orig_set))
    return np.mean(recall_scores)

# --- Matryoshka Autoencoder Training ---
def train_matryoshka_autoencoder(model, dataloader, epochs=30, lr=0.001, device="cpu"):
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    # We define nesting slices
    slices = [32, 64, 128, 256]
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for batch in dataloader:
            batch = batch.to(device)
            optimizer.zero_grad()
            
            # Encoder pass
            encoded = model.encoder(batch) # shape: [B, 256]
            
            loss = 0
            for d in slices:
                # 1. Slice and normalize
                bottleneck_slice = encoded[:, :d]
                bottleneck_slice_norm = nn.functional.normalize(bottleneck_slice, p=2, dim=1)
                
                # 2. Pad with zeros to feed to same decoder
                padded_slice = torch.zeros_like(encoded)
                padded_slice[:, :d] = bottleneck_slice_norm
                
                # 3. Decode
                decoded_slice = model.decoder(padded_slice)
                
                # 4. Reconstruction Loss
                recon_loss = nn.functional.mse_loss(decoded_slice, batch)
                
                # 5. Alignment Loss (batch-independent pairwise)
                batch_norm = nn.functional.normalize(batch, p=2, dim=1)
                orig_sim = torch.mm(batch_norm, batch_norm.t())
                latent_sim = torch.mm(bottleneck_slice_norm, bottleneck_slice_norm.t())
                align_loss = nn.functional.mse_loss(latent_sim, orig_sim)
                
                loss += recon_loss + 0.5 * align_loss
                
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
    return model

# --- Standard Autoencoder Training ---
def train_standard_autoencoder(model, dataloader, epochs=30, lr=0.001, device="cpu"):
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    for epoch in range(epochs):
        model.train()
        for batch in dataloader:
            batch = batch.to(device)
            optimizer.zero_grad()
            decoded, encoded = model(batch)
            
            recon_loss = nn.functional.mse_loss(decoded, batch)
            
            batch_norm = nn.functional.normalize(batch, p=2, dim=1)
            encoded_norm = nn.functional.normalize(encoded, p=2, dim=1)
            orig_sim = torch.mm(batch_norm, batch_norm.t())
            latent_sim = torch.mm(encoded_norm, encoded_norm.t())
            align_loss = nn.functional.mse_loss(latent_sim, orig_sim)
            
            loss = recon_loss + 0.5 * align_loss
            loss.backward()
            optimizer.step()
            
    return model

# --- Quantization Utilities ---
def quantize_sq8(vectors):
    # Quantize unit-length float vectors in range [-1.0, 1.0] to INT8 [-127, 127]
    q_vectors = np.round(vectors * 127).astype(np.int8)
    return q_vectors

def dequantize_sq8(q_vectors):
    return q_vectors.astype(np.float32) / 127.0

# --- Search Flow with Options ---
def run_two_stage_search(query_embeddings, db_embeddings, model, bottleneck_dim, 
                         gt_indices, K_budget=50, use_mrl=False, use_sq8=False, 
                         use_dynamic_k=False, dynamic_gamma=0.85):
    model.eval()
    
    # 1. Compress database and queries
    with torch.no_grad():
        encoded_db = model.encoder(torch.FloatTensor(db_embeddings)).numpy()
        encoded_queries = model.encoder(torch.FloatTensor(query_embeddings)).numpy()
        
    # Apply Matryoshka slicing if enabled
    if use_mrl:
        encoded_db = encoded_db[:, :bottleneck_dim]
        encoded_queries = encoded_queries[:, :bottleneck_dim]
        
    # Normalize
    encoded_db = encoded_db / (np.linalg.norm(encoded_db, axis=1, keepdims=True) + 1e-9)
    encoded_queries = encoded_queries / (np.linalg.norm(encoded_queries, axis=1, keepdims=True) + 1e-9)
    
    # Apply SQ8 quantization if enabled
    if use_sq8:
        # Quantize and dequantize to simulate quantization noise
        q_db = quantize_sq8(encoded_db)
        q_queries = quantize_sq8(encoded_queries)
        
        encoded_db = dequantize_sq8(q_db)
        encoded_queries = dequantize_sq8(q_queries)
        # Re-normalize just in case
        encoded_db = encoded_db / (np.linalg.norm(encoded_db, axis=1, keepdims=True) + 1e-9)
        encoded_queries = encoded_queries / (np.linalg.norm(encoded_queries, axis=1, keepdims=True) + 1e-9)
        
    # Coarse search
    coarse_sims = cosine_similarity(encoded_queries, encoded_db)
    
    proposed_indices = []
    actual_Ks = []
    
    for idx in range(len(query_embeddings)):
        # Determine K budget
        sims_q = coarse_sims[idx]
        
        if use_dynamic_k:
            # Sort similarities descending
            sorted_sim_args = np.argsort(sims_q)[::-1]
            top_sim = sims_q[sorted_sim_args[0]]
            # Find how many candidates lie within gamma threshold of top similarity
            threshold = top_sim * dynamic_gamma
            num_above_threshold = np.sum(sims_q >= threshold)
            # Clip between min 20 and max 150 candidates
            K_curr = int(np.clip(num_above_threshold, 20, 150))
        else:
            K_curr = K_budget
            
        actual_Ks.append(K_curr)
        
        # Step 1: Coarse retrieval
        coarse_candidates_idx = np.argsort(sims_q)[-K_curr:]
        
        # Step 2: Reconstruct high-dim representations
        compressed_candidates = encoded_db[coarse_candidates_idx]
        
        # If we sliced via MRL, we must zero-pad back to full bottleneck size (256) for the decoder
        if use_mrl and bottleneck_dim < 256:
            padded_candidates = np.zeros((len(compressed_candidates), 256), dtype=np.float32)
            padded_candidates[:, :bottleneck_dim] = compressed_candidates
        else:
            padded_candidates = compressed_candidates
            
        with torch.no_grad():
            reconstructed_candidates = model.decoder(torch.FloatTensor(padded_candidates)).numpy()
            
        # Step 3: Rerank
        q_original = query_embeddings[idx]
        q_norm = q_original / (np.linalg.norm(q_original) + 1e-9)
        recon_norms = np.linalg.norm(reconstructed_candidates, axis=1, keepdims=True) + 1e-9
        reconstructed_candidates_norm = reconstructed_candidates / recon_norms
        
        similarities = np.dot(reconstructed_candidates_norm, q_norm)
        
        # Sort top-10
        top_candidate_indices = np.argsort(similarities)[-10:]
        final_match_idx = coarse_candidates_idx[top_candidate_indices]
        proposed_indices.append(final_match_idx)
        
    recall_10 = calculate_recall_at_k(gt_indices, proposed_indices)
    return recall_10, np.mean(actual_Ks)

def main():
    print("=== Benchmarking Advanced Autoencoder Combinations ===")
    
    # Load data
    data_path = "data/test_embeddings_1536.csv"
    df = pd.read_csv(data_path)
    input_dim = 1536
    embeddings = df.iloc[:, :input_dim].values.astype(np.float32)
    
    # Split
    split_idx = int(len(embeddings) * 0.8)
    db_embeddings = embeddings[:split_idx]
    query_embeddings = embeddings[split_idx:split_idx+100]
    
    # Ground Truth
    orig_sims = cosine_similarity(query_embeddings, db_embeddings)
    gt_indices = [np.argsort(orig_sims[i])[-10:] for i in range(len(query_embeddings))]
    
    # 1. Train models
    print("\nTraining Standard Autoencoder (256d bottleneck)...")
    std_ae = Autoencoder(input_dim, 256)
    dataloader = get_dataloader(db_embeddings, batch_size=64)
    train_standard_autoencoder(std_ae, dataloader, epochs=30, lr=0.001)
    
    print("\nTraining Matryoshka Autoencoder (256d bottleneck with 32d, 64d, 128d slices)...")
    mat_ae = Autoencoder(input_dim, 256)
    train_matryoshka_autoencoder(mat_ae, dataloader, epochs=30, lr=0.001)
    
    # 2. Evaluate combinations
    experiments = [
        # Baseline
        {"name": "Standard AE (256d, K=50)", "model": std_ae, "dim": 256, "mrl": False, "sq8": False, "dyn": False, "K": 50},
        
        # Scalar Quantization (SQ8)
        {"name": "Standard AE + SQ8 (256d, K=50)", "model": std_ae, "dim": 256, "mrl": False, "sq8": True, "dyn": False, "K": 50},
        
        # Dynamic K
        {"name": "Standard AE + Dynamic K (256d)", "model": std_ae, "dim": 256, "mrl": False, "sq8": False, "dyn": True, "K": 50},
        {"name": "Standard AE + SQ8 + Dynamic K (256d)", "model": std_ae, "dim": 256, "mrl": False, "sq8": True, "dyn": True, "K": 50},
        
        # Matryoshka AE (MAE) nested slices
        {"name": "Matryoshka AE (MAE) (128d slice, K=50)", "model": mat_ae, "dim": 128, "mrl": True, "sq8": False, "dyn": False, "K": 50},
        {"name": "Matryoshka AE (MAE) (64d slice, K=50)", "model": mat_ae, "dim": 64, "mrl": True, "sq8": False, "dyn": False, "K": 50},
        {"name": "Matryoshka AE (MAE) (32d slice, K=50)", "model": mat_ae, "dim": 32, "mrl": True, "sq8": False, "dyn": False, "K": 50},
        
        # Matryoshka AE + SQ8
        {"name": "MAE + SQ8 (128d slice, K=50)", "model": mat_ae, "dim": 128, "mrl": True, "sq8": True, "dyn": False, "K": 50},
        {"name": "MAE + SQ8 (64d slice, K=50)", "model": mat_ae, "dim": 64, "mrl": True, "sq8": True, "dyn": False, "K": 50},
        
        # Matryoshka AE + Dynamic K
        {"name": "MAE + Dynamic K (128d slice)", "model": mat_ae, "dim": 128, "mrl": True, "sq8": False, "dyn": True, "K": 50},
        {"name": "MAE + Dynamic K (64d slice)", "model": mat_ae, "dim": 64, "mrl": True, "sq8": False, "dyn": True, "K": 50},
        
        # The Grand Combo (MAE + SQ8 + Dynamic K)
        {"name": "MAE + SQ8 + Dynamic K (128d slice)", "model": mat_ae, "dim": 128, "mrl": True, "sq8": True, "dyn": True, "K": 50},
        {"name": "MAE + SQ8 + Dynamic K (64d slice)", "model": mat_ae, "dim": 64, "mrl": True, "sq8": True, "dyn": True, "K": 50},
    ]
    
    print("\n--- Running Evaluations ---")
    results = []
    
    for exp in experiments:
        # Run search
        recall, avg_k = run_two_stage_search(
            query_embeddings, db_embeddings, exp["model"], exp["dim"], gt_indices,
            K_budget=exp["K"], use_mrl=exp["mrl"], use_sq8=exp["sq8"], use_dynamic_k=exp["dyn"]
        )
        
        # Size calculation
        # Float32 is 4 bytes, SQ8 (INT8) is 1 byte
        bytes_per_coord = 1 if exp["sq8"] else 4
        vector_bytes = exp["dim"] * bytes_per_coord
        compression_ratio = (1536 * 4) / vector_bytes
        
        results.append({
            "Experiment": exp["name"],
            "Dimension": exp["dim"],
            "SQ8 (Quantized)": "Yes" if exp["sq8"] else "No",
            "Dynamic K": "Yes" if exp["dyn"] else "No",
            "Avg K Budget": f"{avg_k:.1f}",
            "Compression": f"{compression_ratio:.1f}x",
            "Recall@10": f"{recall * 100.0:.2f}%"
        })
        print(f"{exp['name']:<50} | Recall@10 = {recall*100.0:.2f}% | Size = {vector_bytes}B | Avg K = {avg_k:.1f}")
        
    results_df = pd.DataFrame(results)
    
    # Save to file
    output_file = "advanced_ae_results.txt"
    with open(output_file, "w") as f:
        f.write("=== Advanced Autoencoder Combination Benchmark Results ===\n")
        f.write(results_df.to_string(index=False))
        f.write("\n")
    print(f"\nResults saved to '{output_file}'.")

if __name__ == "__main__":
    main()
