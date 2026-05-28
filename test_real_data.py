import torch
import numpy as np
import yaml
import pandas as pd
from autoencoder.model import Autoencoder
from data.loader import get_dataloader
from indexing.manager import ChromaManager
from pipeline.flow import CompressionPipeline
from training.trainer import train_autoencoder
import os
import shutil

def load_config(config_path="config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def main():
    config = load_config()
    input_dim = config['model']['input_dim']
    bottleneck_dim = config['model']['bottleneck_dim']
    epochs = config['training']['epochs']
    batch_size = config['training']['batch_size']
    lr = config['training']['learning_rate']
    device = config['training']['device']
    
    print(f"--- Starting Real Data Testing ---")
    
    # Load Real Data
    data_path = "data/test_embeddings.csv"
    if not os.path.exists(data_path):
        print("Data not found. Run download_data.py first.")
        return
        
    df = pd.read_csv(data_path)
    # Extract only the embedding columns (assumed to be the first input_dim columns)
    embeddings = df.iloc[:, :input_dim].values.astype(np.float32)
    texts = df['text'].values
    
    print(f"Loaded {len(embeddings)} embeddings with dimension {embeddings.shape[1]}")

    # Split into train and index
    split_idx = int(len(embeddings) * 0.8)
    train_embeddings = embeddings[:split_idx]
    index_embeddings = embeddings[split_idx:]
    index_texts = texts[split_idx:]
    
    # 1. Train or Load Autoencoder
    weights_path = config['training'].get('weights_path', None)
    model = Autoencoder(input_dim, bottleneck_dim)
    
    if weights_path and os.path.exists(weights_path):
        print(f"Loading pre-trained model weights from: {weights_path}")
        model.load_state_dict(torch.load(weights_path, map_location=device))
        model.to(device)
        trained_model = model
    else:
        print("Training Autoencoder on real embeddings...")
        dataloader = get_dataloader(train_embeddings, batch_size=batch_size)
        trained_model = train_autoencoder(model, dataloader, epochs=epochs, lr=lr, device=device, save_path=weights_path)
    
    # 2. Setup ChromaDB
    if os.path.exists(config['chroma']['persist_directory']):
        shutil.rmtree(config['chroma']['persist_directory'])
        
    chroma_manager = ChromaManager(
        collection_name="real_data_test",
        persist_directory=config['chroma']['persist_directory']
    )
    
    pipeline = CompressionPipeline(trained_model.encoder, trained_model.decoder, chroma_manager)
    
    # 3. Index
    print("Indexing compressed vectors...")
    compressed_index_vectors = pipeline.compress(index_embeddings)
    ids = [f"doc_{i}" for i in range(len(index_embeddings))]
    metadatas = [{"text": str(t)[:100] + "..."} for t in index_texts]
    
    chroma_manager.add_embeddings(
        embeddings=compressed_index_vectors,
        ids=ids,
        metadatas=metadatas
    )
    
    # 4. Test Search
    print("Testing pipeline with a sample query from index...")
    sample_idx = 0
    query_embedding = index_embeddings[sample_idx]
    query_text = index_texts[sample_idx]
    
    print(f"\nQuery Text (Original): {query_text[:100]}...")
    
    results = pipeline.search_and_rerank(query_embedding, n_results=5)
    
    print("\n--- Pipeline Results (Reranked) ---")
    for res in results:
        # Get metadata for the result
        meta = chroma_manager.collection.get(ids=[res['id']])['metadatas'][0]
        print(f"ID: {res['id']}, Similarity: {res['similarity']:.4f}, Preview: {meta['text']}")
    
    print("\nReal data test complete.")

if __name__ == "__main__":
    main()
