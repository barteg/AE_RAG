import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from autoencoder.model import Autoencoder

class TripletEmbeddingDataset(Dataset):
    def __init__(self, embeddings, top_k_indices):
        self.embeddings = torch.FloatTensor(embeddings)
        self.top_k_indices = top_k_indices
        self.num_samples = len(embeddings)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # Anchor
        anchor = self.embeddings[idx]
        
        # Positive: random choice from top-10 neighbors
        pos_idx = np.random.choice(self.top_k_indices[idx])
        positive = self.embeddings[pos_idx]
        
        # Negative: random choice not in top-10 neighbors and not anchor
        neg_idx = np.random.randint(0, self.num_samples)
        while neg_idx == idx or neg_idx in self.top_k_indices[idx]:
            neg_idx = np.random.randint(0, self.num_samples)
        negative = self.embeddings[neg_idx]
        
        return anchor, positive, negative

def calculate_recall_at_k(original_scores, compressed_scores, k=10):
    recall_scores = []
    for i in range(len(original_scores)):
        orig_top_k = set(np.argsort(original_scores[i])[-k:])
        comp_top_k = set(np.argsort(compressed_scores[i])[-k:])
        intersection = orig_top_k.intersection(comp_top_k)
        recall_scores.append(len(intersection) / k)
    return np.mean(recall_scores)

def train_triplet_autoencoder(model, db_embeddings, top_k_indices, epochs=40, lr=0.001, triplet_weight=2.0):
    device = "cpu"
    model.to(device)
    triplet_criterion = nn.TripletMarginLoss(margin=0.3, p=2)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    dataset = TripletEmbeddingDataset(db_embeddings, top_k_indices)
    dataloader = DataLoader(dataset, batch_size=64, shuffle=True)
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for anchor, positive, negative in dataloader:
            optimizer.zero_grad()
            
            # Encoder & Decoder pass
            decoded_anchor, encoded_anchor = model(anchor)
            encoded_positive = model.encoder(positive)
            encoded_negative = model.encoder(negative)
            
            # 1. Reconstruction Loss
            recon_loss = nn.functional.mse_loss(decoded_anchor, anchor)
            
            # 2. Triplet Margin Loss (in latent space)
            trip_loss = triplet_criterion(encoded_anchor, encoded_positive, encoded_negative)
            
            loss = recon_loss + triplet_weight * trip_loss
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
    return model

def main():
    print("=== Evaluating Triplet Loss Embedding Compression ===")
    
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
    
    # Normalize database embeddings to compute cosine similarity correctly
    db_embeddings_norm = db_embeddings / (np.linalg.norm(db_embeddings, axis=1, keepdims=True) + 1e-9)
    
    # 2. Precompute Top-10 Neighbors in original space for Triplet Selection
    print("Precomputing nearest neighbors...")
    sims_db = np.dot(db_embeddings_norm, db_embeddings_norm.T)
    # top_k_indices contains the indices of top-10 neighbors (excluding self)
    top_k_indices = []
    for i in range(len(db_embeddings)):
        # Argsort ascending, get top 11, exclude self (which is at the end)
        sorted_idx = np.argsort(sims_db[i])
        # Find index of self and remove it
        self_pos = np.where(sorted_idx == i)[0][0]
        sorted_idx = np.delete(sorted_idx, self_pos)
        top_k_indices.append(sorted_idx[-10:])
        
    # Precompute original similarities for queries against database
    orig_sims = cosine_similarity(query_embeddings, db_embeddings)
    
    test_dims = [32, 64, 128, 256, 384, 512]
    results = []
    
    for dim in test_dims:
        print(f"\nEvaluating Bottleneck Dim: {dim} via Triplet Loss...")
        model = Autoencoder(input_dim, dim)
        
        # Train model with Triplet Margin Loss
        train_triplet_autoencoder(model, db_embeddings, top_k_indices, epochs=30, lr=0.001, triplet_weight=5.0)
        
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
    print("\n--- Triplet Loss Sweep Results (1536d) ---")
    print(results_df)
    
    # Save to file
    output_file = "triplet_results.txt"
    with open(output_file, "w") as f:
        f.write("=== Triplet Loss Embedding Compression Results (1536d) ===\n")
        f.write(results_df.to_string(index=False))
        f.write("\n")
    print(f"\nResults saved to '{output_file}'.")

if __name__ == "__main__":
    main()
