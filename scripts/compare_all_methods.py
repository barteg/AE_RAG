import sys
import os
import torch
import numpy as np
import pandas as pd
import time
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity
from autoencoder.model import Autoencoder
from training.trainer import train_autoencoder
from data.loader import get_dataloader

def calculate_recall_at_10(gt_indices, pred_indices):
    recall_scores = []
    for i in range(len(gt_indices)):
        gt_set = set(gt_indices[i])
        pred_set = set(pred_indices[i])
        intersection = gt_set.intersection(pred_set)
        recall_scores.append(len(intersection) / 10)
    return np.mean(recall_scores)

def main():
    print("=== Comprehensive AE-RAG Benchmark: Raw vs PCA vs AE ===")
    
    # 1. Load Data
    data_path = "data/test_embeddings_1536.csv"
    if not os.path.exists(data_path):
        print(f"Data file {data_path} not found. Please run scripts/download_data.py.")
        return
        
    df = pd.read_csv(data_path)
    input_dim = 1536
    embeddings = df.iloc[:, :input_dim].values.astype(np.float32)
    
    # Scale up database for better latency profiling
    target_size = 10000
    if len(embeddings) < target_size:
        print(f"Scaling up database from {len(embeddings)} to {target_size} for latency profiling...")
        repeats = (target_size // len(embeddings)) + 1
        embeddings = np.tile(embeddings, (repeats, 1))[:target_size]

    # Split: 90% database, 10% queries (up to 100)
    split_idx = int(len(embeddings) * 0.9)
    db_embeddings = embeddings[:split_idx]
    query_embeddings = embeddings[split_idx:split_idx+100]
    
    print(f"Database size: {len(db_embeddings)} vectors")
    print(f"Query size: {len(query_embeddings)} vectors")
    print(f"Original Dimension: {input_dim}")
    
    # 2. Ground Truth (Raw 1536d Search)
    print("\n--- Method 1: Raw High-Dimensional Search (1536d) ---")
    start = time.time()
    raw_sims = cosine_similarity(query_embeddings, db_embeddings)
    raw_latency = (time.time() - start) * 1000 / len(query_embeddings)
    gt_top_10_indices = [np.argsort(raw_sims[i])[-10:] for i in range(len(query_embeddings))]
    print(f"Avg Latency: {raw_latency:.4f} ms | Recall@10: 100.00% (Baseline)")

    # 3. PCA Baseline (128d)
    bottleneck_dim = 128
    print(f"\n--- Method 2: PCA Compression ({bottleneck_dim}d) ---")
    pca = PCA(n_components=bottleneck_dim)
    pca.fit(db_embeddings)
    
    db_pca = pca.transform(db_embeddings)
    q_pca = pca.transform(query_embeddings)
    
    start = time.time()
    pca_sims = cosine_similarity(q_pca, db_pca)
    pca_latency = (time.time() - start) * 1000 / len(query_embeddings)
    pca_top_10_indices = [np.argsort(pca_sims[i])[-10:] for i in range(len(query_embeddings))]
    pca_recall = calculate_recall_at_10(gt_top_10_indices, pca_top_10_indices)
    print(f"Avg Latency: {pca_latency:.4f} ms | Recall@10: {pca_recall*100.0:.2f}%")

    # 4. PCA Two-Stage (Retrieve K=50, Rerank)
    print(f"\n--- Method 3: PCA Two-Stage Rerank (Retrieve 50 -> Rerank 10) ---")
    K = 50
    pca_rerank_indices = []
    start_all = time.time()
    for i in range(len(query_embeddings)):
        # Stage 1: Coarse retrieval
        coarse_idx = np.argsort(pca_sims[i])[-K:]
        # Stage 2: Reconstruct & Rerank
        reconstructed = pca.inverse_transform(db_pca[coarse_idx])
        rerank_sims = cosine_similarity(query_embeddings[i:i+1], reconstructed)
        top_rerank_local = np.argsort(rerank_sims[0])[-10:]
        pca_rerank_indices.append(coarse_idx[top_rerank_local])
    pca_rerank_latency = (time.time() - start_all) * 1000 / len(query_embeddings)
    pca_rerank_recall = calculate_recall_at_10(gt_top_10_indices, pca_rerank_indices)
    print(f"Avg Latency: {pca_rerank_latency:.4f} ms | Recall@10: {pca_rerank_recall*100.0:.2f}%")

    # 5. Autoencoder (128d)
    print(f"\n--- Method 4: Autoencoder Compression ({bottleneck_dim}d) ---")
    model = Autoencoder(input_dim, bottleneck_dim)
    dataloader = get_dataloader(db_embeddings, batch_size=128)
    # Better training: more epochs, tuned sim_weight
    train_autoencoder(model, dataloader, epochs=100, lr=0.001, sim_weight=1.0)
    
    model.eval()
    with torch.no_grad():
        db_ae = model.encoder(torch.FloatTensor(db_embeddings)).numpy()
        q_ae = model.encoder(torch.FloatTensor(query_embeddings)).numpy()
        
    start = time.time()
    ae_sims = cosine_similarity(q_ae, db_ae)
    ae_latency = (time.time() - start) * 1000 / len(query_embeddings)
    ae_top_10_indices = [np.argsort(ae_sims[i])[-10:] for i in range(len(query_embeddings))]
    ae_recall = calculate_recall_at_10(gt_top_10_indices, ae_top_10_indices)
    print(f"Avg Latency: {ae_latency:.4f} ms | Recall@10: {ae_recall*100.0:.2f}%")

    # 6. AE Two-Stage (Retrieve K=50, Rerank)
    print(f"\n--- Method 5: AE Two-Stage Rerank (Retrieve 50 -> Rerank 10) ---")
    ae_rerank_indices = []
    start_all = time.time()
    for i in range(len(query_embeddings)):
        # Stage 1: Coarse retrieval
        coarse_idx = np.argsort(ae_sims[i])[-K:]
        # Stage 2: Reconstruct & Rerank
        with torch.no_grad():
            reconstructed = model.decoder(torch.FloatTensor(db_ae[coarse_idx])).numpy()
        rerank_sims = cosine_similarity(query_embeddings[i:i+1], reconstructed)
        top_rerank_local = np.argsort(rerank_sims[0])[-10:]
        ae_rerank_indices.append(coarse_idx[top_rerank_local])
    ae_rerank_latency = (time.time() - start_all) * 1000 / len(query_embeddings)
    ae_rerank_recall = calculate_recall_at_10(gt_top_10_indices, ae_rerank_indices)
    print(f"Avg Latency: {ae_rerank_latency:.4f} ms | Recall@10: {ae_rerank_recall*100.0:.2f}%")

    # Final Summary Table
    print("\n" + "="*50)
    print(f"{'Method':<25} | {'Latency (ms)':<12} | {'Recall@10':<10}")
    print("-" * 50)
    print(f"{'Raw (1536d)':<25} | {raw_latency:<12.4f} | {'100.00%':<10}")
    print(f"{'PCA (128d)':<25} | {pca_latency:<12.4f} | {f'{pca_recall*100:.2f}%':<10}")
    print(f"{'PCA + Rerank':<25} | {pca_rerank_latency:<12.4f} | {f'{pca_rerank_recall*100:.2f}%':<10}")
    print(f"{'AE (128d)':<25} | {ae_latency:<12.4f} | {f'{ae_recall*100:.2f}%':<10}")
    print(f"{'AE + Rerank':<25} | {ae_rerank_latency:<12.4f} | {f'{ae_rerank_recall*100:.2f}%':<10}")
    print("="*50)

if __name__ == "__main__":
    main()
