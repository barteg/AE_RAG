# AE-RAG: Embedding Compression Pipeline

This project implements a two-stage retrieval pipeline using a PyTorch Autoencoder to compress high-dimensional embeddings and ChromaDB for efficient indexing and search.

## Architecture

1.  **Compression**: A high-dimensional embedding (e.g., 1536d) is passed through a trained Encoder to produce a bottleneck representation (e.g., 128d).
2.  **Indexing**: Compressed vectors are indexed in ChromaDB.
3.  **Search**: Queries are compressed and matched against the collection.
4.  **Decoding**: Top-K candidates' compressed vectors are passed through the Decoder to reconstruct an approximation of the original high-dimensional vector.
5.  **Reranking**: The reconstructed vectors can be used for precise reranking against the query.

## Project Structure

- `autoencoder/`: PyTorch model definitions.
- `data/`: Dataset and DataLoader utilities.
- `indexing/`: ChromaDB collection management.
- `pipeline/`: High-level flow implementation.
- `training/`: Model training logic.
- `config.yaml`: Hyperparameters and configuration.

## Usage

(Coming soon: reproduction script and training data examples)
