import torch
import numpy as np

class CompressionPipeline:
    def __init__(self, encoder, decoder, chroma_manager):
        self.encoder = encoder
        self.decoder = decoder
        self.chroma_manager = chroma_manager
        self.encoder.eval()
        self.decoder.eval()

    def compress(self, high_dim_embeddings):
        with torch.no_grad():
            compressed = self.encoder(torch.FloatTensor(high_dim_embeddings))
        return compressed.numpy()

    def decode(self, compressed_embeddings):
        with torch.no_grad():
            decoded = self.decoder(torch.FloatTensor(compressed_embeddings))
        return decoded.numpy()

    def search_and_rerank(self, query_embedding, n_results=10):
        """
        1. Compress query embedding.
        2. Search ChromaDB for candidates.
        3. Decode candidate embeddings.
        4. Rerank using reconstructed high-dim structure (Vectorized).
        """
        # 1. Compress
        compressed_query = self.compress(query_embedding.reshape(1, -1))

        # 2. Search
        results = self.chroma_manager.query(compressed_query, n_results=n_results)
        
        candidate_embeddings = np.array(results['embeddings'][0])
        candidate_ids = results['ids'][0]
        
        # 3. Decode (Reconstruct)
        decoded_candidates = self.decode(candidate_embeddings)

        # 4. Vectorized Rerank logic
        # Normalize query and candidates for cosine similarity
        q = query_embedding / (np.linalg.norm(query_embedding) + 1e-9)
        recon_norms = np.linalg.norm(decoded_candidates, axis=1, keepdims=True) + 1e-9
        decoded_normalized = decoded_candidates / recon_norms
        
        # Matrix multiplication for all similarities at once
        similarities = np.dot(decoded_normalized, q)
        
        reranked_results = []
        for i in range(len(candidate_ids)):
            reranked_results.append({
                "id": candidate_ids[i],
                "similarity": float(similarities[i]),
                "reconstructed_vector": decoded_candidates[i]
            })
            
        # Sort by similarity descending
        reranked_results.sort(key=lambda x: x['similarity'], reverse=True)

        return reranked_results

