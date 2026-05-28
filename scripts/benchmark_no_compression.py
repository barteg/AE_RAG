import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
import pandas as pd
import time
import shutil
import matplotlib.pyplot as plt
from autoencoder.model import Autoencoder
from training.trainer import train_autoencoder
from data.loader import get_dataloader
from indexing.manager import ChromaManager
from pipeline.flow import CompressionPipeline
from sklearn.metrics.pairwise import cosine_similarity

def main():
    print("=== AE-RAG vs No-Compression Benchmark ===")
    
    # 1. Load simulated 1536d data
    data_path = "data/test_embeddings_1536.csv"
    if not os.path.exists(data_path):
        print(f"Data file {data_path} not found. Please run download_data.py first.")
        return
        
    df = pd.read_csv(data_path)
    input_dim = 1536
    embeddings = df.iloc[:, :input_dim].values.astype(np.float32)
    
    # Split: 80% database, 20% (up to 100) queries
    split_idx = int(len(embeddings) * 0.8)
    db_embeddings = embeddings[:split_idx]
    query_embeddings = embeddings[split_idx:split_idx+100]
    
    print(f"Database size: {len(db_embeddings)} vectors")
    print(f"Query size: {len(query_embeddings)} vectors")
    print(f"Dimension: {input_dim}")
    
    # 2. Train a 128d Autoencoder
    bottleneck_dim = 128
    print(f"\nTraining Autoencoder (1536d -> {bottleneck_dim}d)...")
    model = Autoencoder(input_dim, bottleneck_dim)
    dataloader = get_dataloader(db_embeddings, batch_size=64)
    train_autoencoder(model, dataloader, epochs=25, lr=0.001)
    
    # 3. Setup Chroma DBs
    persist_dir_raw = "./chroma_db_raw"
    persist_dir_comp = "./chroma_db_comp"
    
    for d in [persist_dir_raw, persist_dir_comp]:
        if os.path.exists(d):
            shutil.rmtree(d)
            
    print("\nInitializing ChromaDB for raw (uncompressed) embeddings...")
    raw_manager = ChromaManager(collection_name="raw_embeddings", persist_directory=persist_dir_raw)
    
    print("Indexing raw embeddings...")
    raw_ids = [f"raw_{i}" for i in range(len(db_embeddings))]
    raw_manager.add_embeddings(db_embeddings, raw_ids)
    
    print("Initializing ChromaDB for compressed embeddings...")
    comp_manager = ChromaManager(collection_name="compressed_embeddings", persist_directory=persist_dir_comp)
    pipeline = CompressionPipeline(model.encoder, model.decoder, comp_manager)
    
    print("Indexing compressed embeddings...")
    compressed_db = pipeline.compress(db_embeddings)
    comp_ids = [f"comp_{i}" for i in range(len(db_embeddings))]
    comp_manager.add_embeddings(compressed_db, comp_ids)
    
    # 4. Benchmarking
    print("\n--- Running Latency & Accuracy Benchmark ---")
    
    # A. Raw (No Compression) Search
    raw_times = []
    raw_results_indices = []
    
    for q in query_embeddings:
        start = time.time()
        # Query ChromaDB directly in 1536d
        res = raw_manager.query(q.reshape(1, -1), n_results=10)
        raw_times.append(time.time() - start)
        # Parse match indices from IDs (e.g. raw_12 -> 12)
        match_idx = [int(match_id.split("_")[1]) for match_id in res['ids'][0]]
        raw_results_indices.append(match_idx)
        
    avg_raw_time = np.mean(raw_times) * 1000  # ms
    print(f"Direct Search (No Compression): Avg Latency = {avg_raw_time:.4f} ms | Recall = 100.0% (Ground Truth)")
    
    # B. Two-Stage Compressed Search (Retrieve K=50, Rerank to top 10)
    K_retrieved = 50
    comp_times = []
    comp_results_indices = []
    
    for q in query_embeddings:
        start = time.time()
        # Run the full retrieve-and-rerank flow
        res = pipeline.search_and_rerank(q, n_results=K_retrieved)
        comp_times.append(time.time() - start)
        # We take the top 10 from the reranked list
        top_10 = res[:10]
        match_idx = [int(match['id'].split("_")[1]) for match in top_10]
        comp_results_indices.append(match_idx)
        
    avg_comp_time = np.mean(comp_times) * 1000  # ms
    
    # Calculate Reranked Recall@10 against Ground Truth raw search results
    recall_10_scores = []
    for i in range(len(query_embeddings)):
        gt_set = set(raw_results_indices[i])
        ae_set = set(comp_results_indices[i])
        intersection = gt_set.intersection(ae_set)
        recall_10_scores.append(len(intersection) / 10)
        
    avg_recall_10 = np.mean(recall_10_scores) * 100.0
    print(f"Two-Stage Retrieve-&-Rerank (Compression): Avg Latency = {avg_comp_time:.4f} ms | Recall@10 = {avg_recall_10:.2f}%")
    
    # 5. Storage / Memory Comparison
    raw_size_mb = (db_embeddings.nbytes) / (1024 * 1024)
    comp_size_mb = (compressed_db.nbytes) / (1024 * 1024)
    compression_saving = (1 - comp_size_mb / raw_size_mb) * 100.0
    
    print(f"\n--- Storage & Memory Footprint Comparison ---")
    print(f"Raw Database Vectors Size: {raw_size_mb:.4f} MB")
    print(f"Compressed Database Vectors Size: {comp_size_mb:.4f} MB")
    print(f"RAM / Disk Space Saving: {compression_saving:.2f}% ({raw_size_mb/comp_size_mb:.2f}x reduction)")
    
    # Clean up directories
    for d in [persist_dir_raw, persist_dir_comp]:
        if os.path.exists(d):
            shutil.rmtree(d)

if __name__ == "__main__":
    main()
