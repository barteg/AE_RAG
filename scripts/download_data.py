import pandas as pd
import numpy as np
from sklearn.datasets import fetch_20newsgroups
from sentence_transformers import SentenceTransformer
import os

def download_and_embed(num_samples=2500):
    print(f"Fetching {num_samples} samples from 20 Newsgroups...")
    newsgroups = fetch_20newsgroups(subset='all', remove=('headers', 'footers', 'quotes'))
    texts = newsgroups.data[:num_samples]
    
    # We'll use 'all-mpnet-base-v2' (768d) and project/pad to simulate 1536d 
    # OR better, just use a 768d high-quality model as the 'big' baseline.
    # To truly simulate 1536d like OpenAI, we can concatenate two different embeddings.
    print("Loading SentenceTransformer models to simulate 1536d...")
    model1 = SentenceTransformer('all-mpnet-base-v2') # 768d
    model2 = SentenceTransformer('multi-qa-mpnet-base-dot-v1') # 768d
    
    print("Generating dual embeddings (this may take a few minutes)...")
    emb1 = model1.encode(texts, show_progress_bar=True)
    emb2 = model2.encode(texts, show_progress_bar=True)
    
    # Concatenate to 1536d
    embeddings = np.concatenate([emb1, emb2], axis=1)
    
    # Save to CSV
    df = pd.DataFrame(embeddings)
    df['text'] = texts
    
    output_path = "data/test_embeddings_1536.csv"
    os.makedirs("data", exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Saved {len(df)} embeddings to {output_path}")
    print(f"Embedding dimension: {embeddings.shape[1]}")
    return output_path, embeddings.shape[1]

if __name__ == "__main__":
    download_and_embed()
