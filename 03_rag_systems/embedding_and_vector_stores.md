# Embeddings and Vector Stores

Embeddings and vector stores form the retrieval backbone of every RAG system. Interviews test both conceptual understanding (what embeddings represent) and practical knowledge (choosing the right vector store, similarity metrics, hybrid search).

---

## Fundamentals

### Q1. What is a text embedding and what does the vector represent?

**Answer:**

A text embedding is a fixed-length dense vector (typically 384 to 3072 floating point numbers) that encodes the semantic meaning of a piece of text. Texts with similar meanings have vectors that are close together in the vector space.

**How embeddings are produced:**
- A transformer model (e.g., `text-embedding-3-small`) reads the input text
- It produces contextualised token representations
- These are pooled (mean pooling of token vectors, or the `[CLS]` token) into a single vector
- The vector is optionally L2-normalised

**What "closeness" means:**
The position in the vector space encodes relationships learned during training on large text corpora. Related concepts cluster together:
- "dog" and "puppy" are close
- "car" and "automobile" are close
- "cat" and "interest rate" are far apart

**Critical limitation:** An embedding represents meaning at the time of encoding — it does not update. If a product name changes, the old embedding is stale and must be recomputed.

---

### Q2. What are the main similarity metrics used in vector search and when should you use each?

**Answer:**

**Cosine similarity:**
```
cos(A, B) = (A · B) / (||A|| * ||B||)
Range: [-1, 1], higher = more similar
```
- Measures the angle between vectors, ignoring magnitude
- Use when vectors have variable magnitudes (raw embeddings before normalisation)
- Most common default for semantic text search

**Dot product:**
```
A · B = sum(a_i * b_i)
```
- When vectors are L2-normalised, dot product equals cosine similarity
- Dot product is faster to compute than cosine (no norm division)
- OpenAI and most modern embedding models produce normalised vectors — use dot product for speed

**L2 (Euclidean) distance:**
```
L2(A, B) = sqrt(sum((a_i - b_i)^2))
Range: [0, inf], lower = more similar
```
- Measures straight-line distance in vector space
- More sensitive to magnitude differences
- Appropriate for image embeddings and some scientific embeddings
- Less commonly used for text; cosine usually performs better

**Practical rule:** Check your embedding model's documentation. Most modern text embedding models recommend cosine or dot product. If the model produces normalised vectors (OpenAI, Cohere, most sentence-transformers), cosine and dot product are equivalent and dot product is faster.

---

### Q3. Compare FAISS, Chroma, Pinecone, Weaviate, and Qdrant. What are the key differences?

**Answer:**

| Feature | FAISS | Chroma | Pinecone | Weaviate | Qdrant |
|---|---|---|---|---|---|
| Type | Library (in-process) | Library / local server | Managed cloud service | Open source / cloud | Open source / cloud |
| Persistence | Manual (save/load) | Built-in | Fully managed | Built-in | Built-in |
| Metadata filtering | No (index only) | Yes | Yes | Yes (GraphQL) | Yes (payload filters) |
| Hybrid search | No (dense only) | No (dense only) | Yes (sparse+dense) | Yes (BM25+dense) | Yes (sparse+dense) |
| Scale | Single machine | Single machine | Petabyte scale | Distributed | Distributed |
| Operational cost | Free (self-managed) | Free (self-managed) | Paid SaaS | Self-host or cloud | Self-host or cloud |
| Best for | Prototyping, research | Local dev, small apps | Production SaaS | Complex knowledge graphs | Production self-hosted |

**Choosing guidance:**
- **Prototype / local dev:** Chroma (zero-config, persistent, metadata filtering)
- **Research, maximum speed, no operational overhead:** FAISS (flat index for exact, HNSW/IVF for approximate)
- **Production SaaS, no infra management:** Pinecone
- **Production, self-hosted, full control:** Qdrant (excellent performance/feature balance)
- **Graph-based knowledge + vector search:** Weaviate

---

### Q4. Quiz — Multiple Choice

**You are building a prototype RAG system that will run locally on a developer's laptop. Which vector store is most appropriate?**

A) Pinecone, because it has the most features
B) FAISS with a flat index, because it gives exact results
C) Chroma, because it requires no infrastructure, supports metadata filtering, and persists to disk
D) Weaviate, because it supports hybrid search out of the box

**Correct answer: C**

Chroma is the standard choice for local development: it runs in-process or as a local server, requires no external services, and handles persistence and metadata filtering automatically.

- A (Pinecone) requires a cloud account, network access, and API keys — inappropriate for a local prototype.
- B (FAISS flat) gives exact results but has no metadata filtering, no built-in persistence, and requires manual index management.
- D (Weaviate) is a full server that needs Docker or a cloud deployment — overkill for a local prototype.

---

## Intermediate

### Q5. What is the difference between bi-encoder and cross-encoder models, and where does each fit in a RAG pipeline?

**Answer:**

**Bi-encoder (used for retrieval):**
- Encodes query and document independently using the same encoder
- Produces a vector for query: `v_q = E(query)` and for each document: `v_d = E(doc)`
- Similarity is fast: `score = v_q · v_d` (just a dot product)
- Vectors can be pre-computed for all documents offline
- Trade-off: because query and document are encoded independently, the model cannot model their interaction — accuracy is lower than cross-encoder
- Examples: `text-embedding-3-small`, `bge-large-en`, `e5-large`

**Cross-encoder (used for reranking):**
- Takes the query and a document concatenated as a single input: `E("[query] [SEP] [document]")`
- The attention mechanism can directly model query–document interactions
- Produces a relevance score (not a vector)
- Cannot be pre-computed — must run at query time for each candidate
- Much more accurate but O(k) inference cost per query
- Examples: `cross-encoder/ms-marco-MiniLM-L-6-v2`, Cohere Rerank

**Pipeline pattern:**
```
Query
  |
  v
Bi-encoder --> ANN search --> top-100 candidates (fast, approximate)
  |
  v
Cross-encoder reranker --> top-5 results (slow but accurate)
  |
  v
LLM generation
```

This two-stage pattern is the industry standard: use a bi-encoder to efficiently filter a large index down to a candidate set, then use a more expensive cross-encoder to accurately rerank the small candidate set.

---

### Q6. Explain how HNSW indexing works and why it enables fast approximate nearest neighbour search at scale.

**Answer:**

**The problem:** Exact nearest neighbour search is O(N * d) — for 50 million documents, checking every vector is impractical at query time.

**HNSW (Hierarchical Navigable Small World)** is a graph-based ANN index that achieves sub-linear search time.

**Core idea — layered graph:**
```
Layer 2 (sparse): [A] ------- [F]
Layer 1 (medium): [A]--[C]--[F]--[H]
Layer 0 (dense):  [A]-[B]-[C]-[D]-[E]-[F]-[G]-[H]
```
- Each node is a document vector
- Higher layers have fewer nodes (like a highway map)
- Lower layers have more nodes and shorter edges (local streets)
- Each node has edges to its nearest neighbours in the same layer

**Search algorithm:**
1. Enter the graph at a fixed entry point in the highest layer
2. Greedily move to the nearest neighbour of the query vector
3. Drop down one layer and continue greedy search from that point
4. At layer 0, perform a more exhaustive local search

**Why it is fast:** The hierarchical structure means long-distance traversal happens in sparse upper layers (few nodes checked), while precise local search happens in the dense lower layer over a small neighbourhood.

**Key parameters:**
- `M`: number of connections per node. Higher M = better recall, more memory, slower build.
- `ef_construction`: candidate list size during index build. Higher = better quality index, slower build.
- `ef_search`: candidate list size during search. Higher = better recall, slower query.

**Recall vs. speed trade-off:** At `ef_search=50`, HNSW typically achieves >95% recall at 100–200x speedup over exact search.

---

### Q7. What is metadata filtering in a vector store and how does it interact with ANN search?

**Answer:**

**What metadata filtering is:**
Vector stores allow each document chunk to carry arbitrary key-value metadata (source file, date, author, category, etc.). At query time, you can specify filter conditions that must be satisfied alongside the similarity score.

Example:
```python
# Retrieve only chunks from documents published after 2024
results = vector_store.similarity_search(
    query="quarterly revenue trends",
    k=5,
    filter={"year": {"$gte": 2024}, "department": "finance"}
)
```

**Why it matters:** Without metadata filtering, a query about "2025 budget" might retrieve "2019 budget" documents that are semantically similar. Metadata filtering ensures the right subset of documents is searched.

**Two implementation strategies:**

**Pre-filtering (filter before ANN search):**
- Identify all documents matching the metadata filter
- Run ANN search only within that subset
- Problem: if the filtered subset is small, ANN graph connectivity may be poor (HNSW is less accurate on small subsets). Some stores materialise a filtered HNSW graph — expensive.

**Post-filtering (filter after ANN search):**
- Run full ANN search to get top-K results
- Discard those that fail the metadata filter
- Problem: you may end up with fewer than k results, or even zero, if the filter is restrictive

**Best practice:** Use post-filtering with a larger over-fetch (retrieve top-50, filter down to top-5). Qdrant, Weaviate, and Pinecone each have specific optimisations — check their documentation for the recommended approach.

---

### Q8. Quiz — Multiple Choice

**An embedding model produces vectors that are NOT L2-normalised. You want to find documents semantically similar to a query. Which similarity metric should you use?**

A) Dot product, because it is fastest
B) Cosine similarity, because it is invariant to vector magnitude
C) L2 distance, because unnormalised vectors require it
D) Jaccard similarity, because it handles sparse vectors

**Correct answer: B**

Cosine similarity normalises for magnitude, so two vectors that point in the same direction will score high regardless of their scale. For non-normalised embeddings, dot product would be dominated by high-magnitude vectors (longer documents often produce higher-magnitude embeddings), leading to biased results.

- A is wrong: dot product is fastest but incorrect for non-normalised vectors.
- C is wrong: L2 distance is sensitive to magnitude too and is generally less effective for text embeddings than cosine.
- D is wrong: Jaccard is for sets (sparse binary vectors), not dense text embeddings.

---

## Advanced

### Q9. How does hybrid search combine dense and sparse retrieval, and what is Reciprocal Rank Fusion?

**Answer:**

**The motivation:** Dense retrieval excels at semantic matching; sparse retrieval (BM25) excels at exact keyword matching. Hybrid search uses both and merges the results.

**Score fusion (weighted combination):**
```python
# Requires scores to be in compatible ranges (normalise first)
hybrid_score = alpha * dense_score + (1 - alpha) * bm25_score
```
Problem: BM25 scores and cosine scores are on different scales. Normalisation is required and alpha must be tuned per use case.

**Reciprocal Rank Fusion (RRF):** avoids score normalisation entirely:
```python
def rrf_score(rank: int, k: int = 60) -> float:
    return 1.0 / (k + rank)

def merge_ranked_lists(
    dense_results: list[tuple[str, int]],   # (doc_id, rank)
    sparse_results: list[tuple[str, int]],  # (doc_id, rank)
    k: int = 60
) -> dict[str, float]:
    scores: dict[str, float] = {}
    for doc_id, rank in dense_results:
        scores[doc_id] = scores.get(doc_id, 0.0) + rrf_score(rank, k)
    for doc_id, rank in sparse_results:
        scores[doc_id] = scores.get(doc_id, 0.0) + rrf_score(rank, k)
    return dict(sorted(scores.items(), key=lambda x: x[1], reverse=True))
```

**Why RRF works:** A document that ranks highly in both lists gets a high combined score. A document that ranks first in one list but does not appear in the other still gets a partial score. The constant `k=60` dampens the importance of very high ranks (prevents a rank-1 result from completely dominating).

**Sparse index options:**
- BM25: implemented by Elasticsearch, OpenSearch, Weaviate, Redis
- SPLADE: learned sparse representations that are denser than BM25 but still sparse
- Pinecone sparse-dense: uses learned sparse vectors alongside dense vectors in the same index

---

### Q10. Explain embedding model selection criteria for production. What trade-offs exist between OpenAI embeddings, Cohere embeddings, and local open-source models?

**Answer:**

**Evaluation dimensions:**

| Criterion | OpenAI (text-embedding-3) | Cohere embed-v3 | Local (bge, e5, GTE) |
|---|---|---|---|
| MTEB benchmark | Strong (3-large: 64.6) | Strong (64.5) | Competitive (bge-large: 63.6) |
| Dimensions | 256–3072 (Matryoshka) | 1024 | 768–1024 |
| Multilingual | 3-large is multilingual | Strong multilingual | Varies by model |
| Latency | API round-trip (~50–100ms) | API round-trip | Local (<10ms on GPU) |
| Cost at scale | Per-token billing | Per-token billing | Infrastructure cost only |
| Data privacy | Data sent to third party | Data sent to third party | Fully on-premises |
| Custom fine-tuning | No | Yes (fine-tune API) | Yes (open weights) |
| Matryoshka support | Yes (text-embedding-3) | No | Some (bge-m3) |

**Matryoshka Representation Learning (MRL):**
OpenAI's `text-embedding-3` models support dimension truncation: you can use the first 256 dimensions of a 1536-dim vector with only modest quality loss (~1–2% on MTEB). This reduces storage cost and speeds up ANN search.

**Decision framework:**
- **Privacy-sensitive data (healthcare, legal, finance):** Local models are mandatory. bge-large-en-v1.5 or GTE-large are production-grade.
- **Multilingual requirements:** Cohere embed-v3 or text-embedding-3-large (strong multilingual). Local: bge-m3 supports 100+ languages.
- **Prototyping / general use:** `text-embedding-3-small` is excellent value (1536 dims, low cost, strong quality).
- **High-volume production (cost-sensitive):** Local models on GPU instances. One-time infrastructure cost versus ongoing per-token billing.

**Common interview mistake:** Assuming API embeddings are always better quality. Local models like bge-large are within 1–2% of OpenAI on most benchmarks and are faster with local inference.

---

### Q11. What is the dimensionality curse in high-dimensional vector spaces and how does it affect ANN search quality?

**Answer:**

**The curse of dimensionality** refers to the phenomenon where distances between points in high-dimensional spaces become increasingly similar as dimensionality grows. In the limit, the ratio of the farthest to nearest neighbour approaches 1 — all points are roughly equidistant.

**Implications for vector search:**
- With 1536-dimensional vectors, the "signal" that distinguishes a highly relevant document from a moderately relevant one shrinks relative to the noise from irrelevant dimensions.
- ANN algorithms (HNSW, IVF) were designed for lower dimensions and can lose effectiveness above ~1000 dimensions in some configurations.
- The more dimensions, the more memory consumed per vector: `50M * 1536 * 4 bytes = ~300GB` just for raw float32 vectors.

**Mitigations:**

1. **Dimensionality reduction (PCA):** Project to lower dimensions (e.g., 1536 → 256). Preserves most variance but requires fitting PCA on your corpus. Quality loss depends on corpus.

2. **Matryoshka embeddings:** Train models so that the first N dimensions encode a coarser representation and later dimensions add detail. Truncation to 256 dims at query time with minimal quality loss.

3. **Quantisation (vector compression):**
   - **Scalar quantisation (SQ8):** Compress float32 to int8. 4x memory reduction, ~1% quality loss.
   - **Product Quantisation (PQ):** Split vector into sub-vectors, quantise each. 8–32x memory reduction, larger quality hit.
   - FAISS, Qdrant, and Weaviate support both.

4. **Binary embeddings:** Threshold each dimension to 0/1. Extremely compact (1536 bits = 192 bytes vs. 6144 bytes for float32). Use Hamming distance. Quality loss is significant but acceptable for initial retrieval stages.

**Production pattern:** Full-precision vectors for reranking, quantised vectors for initial ANN retrieval. This maintains accuracy while reducing memory footprint.

---

### Q12. Quiz — Multiple Choice

**You have 100 million document chunks, each embedded as a 1536-dimensional float32 vector. Storing raw vectors requires approximately 600GB. You need to reduce storage to under 100GB with minimal quality loss. Which approach is most appropriate?**

A) Switch from cosine similarity to dot product — this halves the index size
B) Apply Product Quantisation (PQ) to compress vectors to 1/8 of their size, accepting a modest quality trade-off
C) Use HNSW instead of flat index — HNSW uses less memory
D) Reduce k from 10 to 3 — fewer retrieved results means less memory

**Correct answer: B**

Product Quantisation compresses each vector by representing it as a sequence of codebook indices rather than raw floats. An 8x compression ratio is standard (600GB → 75GB), with ~2–5% recall loss recoverable via re-scoring with original vectors. This directly addresses the storage problem.

- A is wrong: the similarity metric does not affect storage size. Cosine and dot product both store the same number of float32 values.
- C is wrong: HNSW adds graph edge data (increases memory versus flat) but dramatically improves query speed. It does not reduce vector storage.
- D is wrong: k affects query-time cost (how many results are returned), not the storage size of the index.
