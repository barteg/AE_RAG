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

## Dataset

The benchmark evaluation uses the **20 Newsgroups** dataset (via `sklearn.datasets`). 
*   **Size:** 2,500 text samples (headers, footers, and quotes removed).
*   **Embedding Generation:** To simulate high-dimensional 1536d embeddings (similar to OpenAI's `text-embedding-ada-002`), the dataset is encoded using two 768d `SentenceTransformer` models (`all-mpnet-base-v2` and `multi-qa-mpnet-base-dot-v1`) and concatenated along the feature axis.

You can download and generate the test embeddings by running:
```bash
python scripts/download_data.py
```

## Usage

(Coming soon: reproduction script and training data examples)

# Engineering Analysis: Vector Compression in RAG (PCA vs. Autoencoders)

## 1. Introduction

In Retrieval-Augmented Generation (RAG) systems, text embeddings (e.g., 1536-dimensional vectors) present scaling challenges:
1. **Memory constraints:** 1 million 1536d vectors require ~6.1 GB of RAM.
2. **Compute constraints:** High-dimensional cosine similarity calculations are computationally expensive.

This analysis evaluates dimensionality reduction from 1536d to 128d (a 12x reduction) comparing **Principal Component Analysis (PCA)** and an **Autoencoder (AE)**.

---

## 2. Methodology and Mathematical Context

### 2.1 Principal Component Analysis (PCA)
PCA computes the covariance matrix to find principal components representing maximum variance. As a linear transformation, it assumes data lies on a linear hyperplane, which may lead to overlapping clusters when dealing with non-linear linguistic relationships.

### 2.2 Autoencoder (AE)
The Autoencoder utilizes non-linear activation functions (e.g., ReLU), allowing the encoder to map the high-dimensional space into a lower-dimensional bottleneck while better preserving local neighborhood structures.

```mermaid
graph LR
    subgraph PCA ["PCA (Linear Projection)"]
        A[1536d Vector] -->|W^T * x| B[128d Vector]
    end

    subgraph AE ["Autoencoder (Non-Linear)"]
        C[1536d Vector] -->|Encoder| D[128d Bottleneck]
        D -->|Decoder| E[1536d Reconstruction]
    end
```

---

## 3. Single-Stage Retrieval Benchmark

Single-stage retrieval searches the compressed 128d queries directly against the 128d database.

| Method | Latency (ms) | Recall@10 | Memory (1M vectors) |
| :--- | :--- | :--- | :--- |
| **Raw (1536d)** | `0.3646` | `100.00%` | ~6.14 GB |
| **PCA (128d)** | `0.0370` | `78.60%` | ~512 MB |
| **AE (128d)** | `0.0610` | `80.10%` | ~512 MB |

**Observations:**
- The AE achieves a marginally higher recall (80.10% vs 78.60%), likely due to the non-linear manifold mapping preserving semantic clusters better than global variance projection.
- AE inference adds ~0.024ms of latency over PCA due to the forward pass through the encoder layers. Both remain significantly faster than the uncompressed baseline.

---

## 4. Two-Stage Reranking Evaluation

The two-stage approach retrieves $K=50$ candidates in the 128d space, reconstructs them to 1536d, and reranks them via exact cosine similarity.

| Method | Latency (ms) | Recall@10 | Relative Latency |
| :--- | :--- | :--- | :--- |
| **Raw (1536d)** | `0.3646` | `100.00%` | 1.0x |
| **PCA + Rerank** | `1.2786` | `80.10%` | 3.5x slower |
| **AE + Rerank** | `10.5380` | `82.20%` | 28.9x slower |

![Latency vs Recall](plots/latency_vs_recall.png)

**Observations:**
- **Inference Overhead:** The AE + Rerank method takes 10.5ms per query. Executing the decoder network dynamically over 50 vectors eliminates the latency benefits of compression, making it slower than performing a raw search over the entire dataset.
- **Recall Limits:** Reconstructed reranking peaks at 82.20% because candidates absent from the initial top 50 in the 128d space cannot be recovered. 

---

## 5. Hyperparameter Sweep Analysis

### 5.1 Dimensionality vs. Recall
We evaluated PCA bottleneck dimensions from 64d to 512d:

![PCA Dimension Sweep](plots/pca_dim_sweep.png)

- **64d:** 63.3%
- **128d:** 79.4%
- **256d:** 91.8% 
- **384d:** 93.9%
- **512d:** 95.9%

The recall drop from 256d to 128d is ~12%, while dropping below 128d results in a severe loss of representation capability. The intrinsic dimensionality of the dataset likely resides between 128 and 256.

### 5.2 Retrieval Pool Size ($K$)
Testing $K \in \{20, 50, 100, 400\}$ for PCA reranking showed that expanding the initial candidate pool beyond $K=50$ did not yield measurable recall improvements, suggesting that misaligned vectors fall significantly outside the local neighborhood in the compressed space.

---

## 6. Recommendations

1. **Primary Deployment:** The **Single-Stage Autoencoder (128d)** offers the optimal balance, delivering 80.1% recall while reducing RAM requirements by 12x and maintaining sub-millisecond query latency.
2. **Cold-Start Scenarios:** If the data distribution is subject to frequent, unpredictable shifts, **PCA** is a viable alternative that avoids the risk of neural concept drift and does not require GPU training.
3. **Decoupled Reranking:** If higher recall (>90%) is required alongside memory constraints, avoid dynamic reconstruction. Instead, maintain the 128d index in RAM for candidate generation and retrieve the raw 1536d vectors from a high-throughput SSD Key-Value store for final reranking.
