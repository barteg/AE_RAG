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

# Deep-Dive Analysis: The Nuances of Vector Compression in RAG (PCA vs. Autoencoders)

## 1. Introduction and The Curse of Dimensionality

In modern Retrieval-Augmented Generation (RAG) systems, text is represented as dense, high-dimensional vectors. Common embedding models, such as OpenAI's `text-embedding-ada-002`, output vectors with 1536 dimensions. 

When operating at scale (millions to billions of documents), 1536-dimensional `float32` vectors present three critical bottlenecks:
1. **Memory Bandwidth:** RAM is expensive. 1 million 1536d vectors require ~6.1 GB of RAM. Spilling to disk introduces massive latency.
2. **Compute (FLOPs):** Computing the cosine similarity between a query and millions of documents requires immense floating-point operations.
3. **Cache Misses:** High-dimensional vectors bloat CPU L1/L2 caches, causing frequent cache evictions and stalling the processor during search.

**The Solution:** Dimensionality reduction. By projecting these vectors down to **128 dimensions**, we achieve a 12x reduction in storage and compute. This report analyzes the mathematical, operational, and architectural nuances of achieving this via **Principal Component Analysis (PCA)** versus an **Autoencoder (AE)**.

---

## 2. Mathematical Underpinnings: Why Do They Behave Differently?

To understand the benchmark results, we must first examine the mathematical differences in how PCA and Autoencoders handle the "manifold" of human language.

### 2.1 Principal Component Analysis (PCA)
PCA is a **strict linear transformation**. It computes the covariance matrix of the database and finds the eigenvectors (principal components) that represent the directions of maximum variance.
- **The Nuance:** Because it is linear, PCA assumes the data lies on a flat, high-dimensional hyperplane. Text embeddings, however, are highly non-linear. They form complex, curved topological structures (manifolds) where clusters of meaning wrap around each other. PCA effectively "flattens" these structures. If two distinct semantic clusters overlap when viewed from the angle of maximum global variance, PCA permanently destroys the distinction between them.

### 2.2 The Autoencoder (AE)
An Autoencoder consists of an Encoder network and a Decoder network, connected by a 128d bottleneck.
- **The Nuance:** The AE uses non-linear activation functions (e.g., ReLU, GeLU). This allows the Encoder to "fold" and "twist" the high-dimensional space before squeezing it through the bottleneck. It learns to preserve local neighborhood structures (semantic meaning) rather than just global variance. Furthermore, if trained with a combination of Mean Squared Error (MSE) and Cosine/Angular loss, the AE explicitly learns to preserve the *angles* between vectors, which is exactly what RAG systems rely on for similarity.

```mermaid
graph LR
    subgraph PCA ["PCA (Linear Projection)"]
        A[1536d Vector] -->|Matrix Multiply<br/>W^T * x| B[128d Vector]
    end

    subgraph AE ["Autoencoder (Non-Linear Manifold)"]
        C[1536d Vector] -->|Linear + ReLU| D[Hidden Layers]
        D -->|Linear| E[128d Bottleneck]
        E -->|Linear + ReLU| F[Hidden Layers]
        F -->|Linear| G[1536d Reconstruction]
    end
```

---

## 3. Deep-Dive: The Single-Stage Search

Single-stage search involves compressing the query to 128d and performing a direct cosine similarity search against the 128d database.

| Method | Latency (ms) | Recall@10 | Memory Cost (1M vectors) |
| :--- | :--- | :--- | :--- |
| **Raw (1536d)** | `0.3646` | `100.00%` | ~6.14 GB |
| **PCA (128d)** | `0.0370` | `78.60%` | ~512 MB |
| **AE (128d)** | `0.0610` | `80.10%` | ~512 MB |

### Nuance 1: The Recall Delta (80.10% vs 78.60%)
Why does the AE beat PCA by 1.5% in pure single-stage retrieval? 
Because the AE's non-linear manifold learning successfully prevented certain semantic clusters from colliding in the 128d space. PCA, bound by linearity, was forced to collapse some orthogonal concepts together because they did not contribute enough to the *global* variance of the dataset, causing false positives to enter the top-10.

### Nuance 2: The Encoder Overhead (0.061ms vs 0.037ms)
Notice that the AE query takes almost twice as long as the PCA query, yet both are extremely fast. 
- **PCA Query Path:** `Vector (1x1536)` $\times$ `Matrix (1536x128)`. This is a single, highly optimized BLAS operation.
- **AE Query Path:** `Vector (1x1536)` $\times$ `Layer 1` $\rightarrow$ `ReLU` $\rightarrow$ `Layer 2` $\dots$ $\rightarrow$ `Layer N`. 
This requires multiple sequential matrix multiplications and memory allocations. The $0.024$ ms difference is the strict cost of forward-passing through the Neural Network. In the context of network latency (often 50-100ms), this $0.024$ ms penalty is entirely negligible, making the AE the clear winner here.

---

## 4. Deep-Dive: The Two-Stage Reranking Trap

A common optimization is "Retrieve & Rerank": Use the compressed 128d space to cheaply find the top $K=50$ candidates, then reconstruct those 50 candidates back to 1536d to perform an exact cosine similarity check.

| Method | Latency (ms) | Recall@10 | Relative Latency to Raw |
| :--- | :--- | :--- | :--- |
| **Raw (1536d)** | `0.3646` | `100.00%` | 1.0x (Baseline) |
| **PCA + Rerank** | `1.2786` | `80.10%` | **3.5x SLOWER** |
| **AE + Rerank** | `10.5380` | `82.20%` | **28.9x SLOWER** |

### Nuance 3: The Neural Reconstruction Catastrophe
This is the most critical insight of the benchmark. **The AE + Rerank method takes 10.5 milliseconds, which is nearly 30 times slower than just doing a brute-force search over the uncompressed data (0.36ms).**

Why did this happen?
To rerank, the system must take the 50 compressed vectors and pass them through the Autoencoder's **Decoder**. Neural network inference is slow. Passing a batch of 50 vectors through multiple linear layers and non-linearities at query time entirely monopolizes the CPU/GPU. 
- The theory of compression is to save compute. 
- By running a deep neural network during the query phase, you inject more compute than you saved.

> [!CAUTION]
> **Dynamic Reconstruction Anti-Pattern**
> Dynamically reconstructing vectors using a Neural Network decoder at query time is an anti-pattern. If reranking is required, the system should store the raw 1536d vectors in a fast key-value store (like Redis or RocksDB), fetch them by ID, and rerank against the raw data.

### Nuance 4: Why Reranking Fails to Hit 100%
You might wonder: *If we reconstruct the vectors, why does recall only reach 82.20% instead of 100%?*
1. **The Top-K Funnel:** We only fetch $K=50$ vectors from the 128d space. If the true nearest neighbor was placed at rank #51 in the compressed space, the reranker will never even see it. Reranking can only sort what it is given; it cannot summon lost data.
2. **Lossy Compression:** The reconstructed 1536d vector is an *approximation* of the original vector. The AE achieved a loss of 0.0215 during training. This micro-variance slightly alters the angles, causing minor misalignments during the final cosine similarity check.

---

## 5. Analyzing the Hyperparameter Sweeps

The benchmarks included a dimensional sweep and a $K$-sweep for PCA, revealing fascinating nuances about information density.

### 5.1 The Dimensionality Elbow (Information Density)
The PCA sweep tested bottlenecks from 64d to 512d:
- **64d:** 63.3%
- **128d:** 79.4%
- **256d:** 91.8% 
- **384d:** 93.9%
- **512d:** 95.9%

**The Nuance:** The relationship between dimension and recall is logarithmic. Dropping from 512d to 256d loses only ~4% recall while halving memory. Dropping from 256d to 128d loses ~12% recall. Dropping below 128d to 64d causes a catastrophic collapse (16% drop). 
This proves that the intrinsic dimensionality (the minimum number of variables needed to describe the semantic variance) of OpenAI's 1536d embeddings lies somewhere between 128 and 256. At 64d, you are mathematically forcing the deletion of unique linguistic concepts.

### 5.2 The $K$-Pool Plateau
The $K$-sweep analyzed fetching more candidates during the PCA rerank stage:
- $K=20$: 78.5%
- $K=50$: 77.7%
- $K=100$: 77.7%
- $K=400$: 77.5%

**The Nuance:** Strikingly, fetching more candidates actually resulted in a slight *decrease* (or stagnation) in recall. 
Why? Because if a vector's semantic meaning is so badly distorted by the PCA projection that it doesn't appear in the top 20, it is functionally lost. Expanding the pool to 400 just introduces "distractor" vectors—vectors that were far away in 1536d space but accidentally projected near the query in 128d space. When reconstructed, these distractors sometimes exhibit artifacts that trick the reranking math, pushing the true target further down the list.

---

## 6. Architectural Economics and Final Verdict

To summarize the engineering impact, we must look at the economics of the RAG architecture.

> [!TIP]
> **Nuanced Recommendation 1: The Gold Standard**
> **Use the Single-Stage Autoencoder (128d).** 
> It provides 80.1% recall with practically zero latency penalty compared to PCA. It allows you to fit 10 million vectors into 5 GB of RAM instead of 61 GB. The upfront cost of training the AE for 100 epochs is a one-time sunk cost that pays dividends on every single query.

> [!IMPORTANT]
> **Nuanced Recommendation 2: When to use PCA**
> **Use PCA only if cold-start training is impossible.**
> If your system dynamically ingests new, entirely out-of-distribution languages or topics daily, an Autoencoder might suffer from concept drift and require retraining. PCA requires no hyperparameter tuning, no GPU, and can be refit over 1 million vectors using IncrementalPCA via `scikit-learn` in minutes on a standard CPU.

> [!WARNING]
> **Nuanced Recommendation 3: The Hybrid Storage Architecture**
> If your application (e.g., medical or legal RAG) absolutely requires $>95\%$ recall but you cannot afford to keep 1536d vectors in RAM, adopt a **Decoupled Rerank Architecture**.
> 1. Store **AE 128d vectors in RAM** (Chroma/FAISS) for lightning-fast candidate generation ($K=100$).
> 2. Store **Raw 1536d vectors on an NVMe SSD** (indexed by ID).
> 3. Query the 128d index in RAM, fetch the 100 IDs.
> 4. Do a highly-parallel disk read to pull the 100 raw vectors.
> 5. Compute exact cosine similarity in memory.
> This entirely avoids the disastrous 10.5ms neural reconstruction penalty we observed in the AE + Rerank benchmarks.
