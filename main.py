import torch
import numpy as np
import yaml
from autoencoder.model import Autoencoder
from data.loader import get_dataloader
from indexing.manager import ChromaManager
from pipeline.flow import CompressionPipeline
from training.trainer import train_autoencoder

def load_config(config_path="config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def generate_synthetic_data(num_samples, dim):
    return np.random.randn(num_samples, dim).astype(np.float32)

def main():
    # 1. Load configuration
    config = load_config()
    input_dim = config['model']['input_dim']
    bottleneck_dim = config['model']['bottleneck_dim']
    epochs = config['training']['epochs']
    batch_size = config['training']['batch_size']
    lr = config['training']['learning_rate']
    device = config['training']['device']
    
    print(f"--- Starting AE-RAG Pipeline ---")
    print(f"Input Dim: {input_dim}, Bottleneck Dim: {bottleneck_dim}")

    # 2. Generate synthetic embeddings
    print("Generating synthetic data...")
    num_train = 1000
    num_index = 500
    train_embeddings = generate_synthetic_data(num_train, input_dim)
    index_embeddings = generate_synthetic_data(num_index, input_dim)
    
    import os
    weights_path = config['training'].get('weights_path', None)
    
    # 3. Train or Load Autoencoder
    model = Autoencoder(input_dim, bottleneck_dim)
    if weights_path and os.path.exists(weights_path):
        print(f"Loading pre-trained model weights from: {weights_path}")
        model.load_state_dict(torch.load(weights_path, map_location=device))
        model.to(device)
        trained_model = model
    else:
        print("Training Autoencoder...")
        dataloader = get_dataloader(train_embeddings, batch_size=batch_size)
        trained_model = train_autoencoder(model, dataloader, epochs=epochs, lr=lr, device=device, save_path=weights_path)
    
    # 4. Initialize ChromaDB
    print("Initializing ChromaDB and indexing compressed vectors...")
    chroma_manager = ChromaManager(
        collection_name=config['chroma']['collection_name'],
        persist_directory=config['chroma']['persist_directory']
    )
    
    pipeline = CompressionPipeline(trained_model.encoder, trained_model.decoder, chroma_manager)
    
    # Compress and Index
    compressed_index_vectors = pipeline.compress(index_embeddings)
    ids = [f"id_{i}" for i in range(num_index)]
    metadatas = [{"original_idx": i} for i in range(num_index)]
    
    chroma_manager.add_embeddings(
        embeddings=compressed_index_vectors,
        ids=ids,
        metadatas=metadatas
    )
    
    # 5. Search and Decode
    print("Performing search and decode...")
    query_embedding = generate_synthetic_data(1, input_dim)[0]
    
    # Note: search_and_rerank expects results['embeddings'] from ChromaDB.
    # By default, ChromaDB collection.query returns 'embeddings' if provided in 'include'.
    # I need to ensure the manager supports this or the pipeline handles it.
    
    # Let's check manager.py again. It uses self.collection.query.
    # We should modify manager.py to include 'embeddings' in the query results.
    
    results = pipeline.search_and_rerank(query_embedding, n_results=5)
    
    print("\n--- Reranked Search Results ---")
    for res in results:
        print(f"ID: {res['id']}, Cosine Similarity (Reconstructed): {res['similarity']:.4f}")
    
    print("\nPipeline execution complete.")

if __name__ == "__main__":
    main()
