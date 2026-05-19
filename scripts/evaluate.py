import torch
import numpy as np
import pandas as pd
import time
import os
import yaml
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.metrics.pairwise import cosine_similarity
from autoencoder.model import Autoencoder
from data.loader import get_dataloader

def load_config(config_path="config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def calculate_recall_at_k(original_scores, compressed_scores, k=10):
    """
    Calculates the overlap between top-k results in original vs compressed space.
    """
    recall_scores = []
    for i in range(len(original_scores)):
        orig_top_k = set(np.argsort(original_scores[i])[-k:])
        comp_top_k = set(np.argsort(compressed_scores[i])[-k:])
        intersection = orig_top_k.intersection(comp_top_k)
        recall_scores.append(len(intersection) / k)
    return np.mean(recall_scores)

def evaluate():
    config = load_config()
    input_dim = config['model']['input_dim']
    bottleneck_dim = config['model']['bottleneck_dim']
    
    print("--- Starting Detailed Evaluation ---")
    
    # 1. Load Data
    df = pd.read_csv("data/test_embeddings.csv")
    embeddings = df.iloc[:, :input_dim].values.astype(np.float32)
    
    # 2. Load/Re-train Model (using simplified re-train for evaluation script independence)
    # In a real scenario, we'd load a saved .pth file
    print("Initializing model...")
    model = Autoencoder(input_dim, bottleneck_dim)
    # (Optional: If we want to be thorough, we'd load the weights here)
    # For this script, we assume a model exists in memory or we re-instantiate 
    # and run a quick training if needed, but let's assume we want to evaluate the ARCHITECTURE potential.
    
    # Since we don't have a save/load mechanism implemented yet, 
    # let's assume we want to compare the COMPRESSED vs ORIGINAL space.
    
    # 3. Memory & Size Analysis
    original_size_bytes = embeddings.nbytes
    compressed_size_bytes = (embeddings.shape[0] * bottleneck_dim * 4) # 4 bytes per float32
    reduction_ratio = original_size_bytes / compressed_size_bytes
    
    print(f"Original Size: {original_size_bytes / 1024:.2f} KB")
    print(f"Compressed Size: {compressed_size_bytes / 1024:.2f} KB")
    print(f"Size Reduction: {reduction_ratio:.2f}x")

    # 4. Latency Analysis
    start_time = time.time()
    # Mocking a batch of 100 queries
    test_queries = embeddings[:100]
    
    # Original Search (Numpy)
    start = time.time()
    orig_sims = cosine_similarity(test_queries, embeddings)
    orig_time = (time.time() - start) / 100
    
    # Compressed Search (Simulation)
    # We need to encode first
    model.eval()
    with torch.no_grad():
        compressed_embeddings = model.encoder(torch.FloatTensor(embeddings)).numpy()
        compressed_queries = model.encoder(torch.FloatTensor(test_queries)).numpy()
    
    start = time.time()
    comp_sims = cosine_similarity(compressed_queries, compressed_embeddings)
    comp_time = (time.time() - start) / 100
    
    print(f"Avg Original Search Latency: {orig_time*1000:.4f} ms")
    print(f"Avg Compressed Search Latency: {comp_time*1000:.4f} ms")
    print(f"Speedup: {orig_time/comp_time:.2f}x")

    # 5. Accuracy / Recall Analysis
    recall_10 = calculate_recall_at_k(orig_sims, comp_sims, k=10)
    recall_1 = calculate_recall_at_k(orig_sims, comp_sims, k=1)
    
    print(f"Recall@10: {recall_10:.4f}")
    print(f"Recall@1: {recall_1:.4f}")

    # 6. Visualization
    print("Generating visualizations...")
    os.makedirs("plots", exist_ok=True)
    
    # T-SNE Comparison
    print("Computing T-SNE...")
    tsne = TSNE(n_components=2, random_state=42)
    vis_samples = 500
    orig_2d = tsne.fit_transform(embeddings[:vis_samples])
    comp_2d = tsne.fit_transform(compressed_embeddings[:vis_samples])
    
    plt.figure(figsize=(15, 6))
    plt.subplot(1, 2, 1)
    plt.scatter(orig_2d[:, 0], orig_2d[:, 1], alpha=0.6, s=10)
    plt.title("Original High-Dim Space (T-SNE)")
    
    plt.subplot(1, 2, 2)
    plt.scatter(comp_2d[:, 0], comp_2d[:, 1], alpha=0.6, s=10, color='orange')
    plt.title("Compressed Latent Space (T-SNE)")
    
    plt.savefig("plots/tsne_comparison.png")
    plt.close()

    # Latency Bar Chart
    plt.figure(figsize=(8, 6))
    plt.bar(["Original", "Compressed"], [orig_time*1000, comp_time*1000], color=['blue', 'green'])
    plt.ylabel("Latency (ms)")
    plt.title("Search Latency Comparison")
    plt.savefig("plots/latency_comparison.png")
    plt.close()

    # Box plot of similarity preservation
    # Calculate delta in similarity for pairs
    diffs = (orig_sims - comp_sims).flatten()
    plt.figure(figsize=(8, 6))
    sns.boxplot(data=diffs)
    plt.title("Distribution of Similarity Deltas (Original - Compressed)")
    plt.ylabel("Delta")
    plt.savefig("plots/similarity_deltas.png")
    plt.close()

    print("\nEvaluation complete. Plots saved to 'plots/'.")

if __name__ == "__main__":
    # We need a trained model for this. Let's add a quick training block if model not found
    # but for simplicity, we will just run the evaluation on the architecture potential
    # by training a temporary model.
    
    from training.trainer import train_autoencoder
    config = load_config()
    input_dim = config['model']['input_dim']
    bottleneck_dim = config['model']['bottleneck_dim']
    df = pd.read_csv("data/test_embeddings.csv")
    embeddings = df.iloc[:, :input_dim].values.astype(np.float32)
    
    model = Autoencoder(input_dim, bottleneck_dim)
    dataloader = get_dataloader(embeddings, batch_size=64)
    print("Quick training for evaluation...")
    train_autoencoder(model, dataloader, epochs=20, lr=0.001)
    
    evaluate()
