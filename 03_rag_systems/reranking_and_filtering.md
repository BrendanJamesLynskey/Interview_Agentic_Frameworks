# Reranking and Retrieval Filtering

After initial retrieval, the top-k results from a vector search are an approximation — they are ranked by embedding similarity, which is a coarse proxy for relevance. Reranking and filtering techniques refine this initial set to improve what the LLM actually receives as context.

---

## Fundamentals

### Q1. Why is reranking necessary if vector search already returns the most similar documents?

**Answer:**

Vector search returns the most *embedding-similar* documents, not the most *relevant* documents. These are related but not identical concepts.

**Why embedding similarity falls short:**

1. **Bi-encoder approximation:** Embedding models encode query and document independently. The model cannot capture query–document interaction (e.g., "which specific claim in this document answers the query?"). Cross-encoder rerankers process the query and document together, modelling their interaction directly.

2. **Embedding space is lossy:** A 1536-dimensional vector compresses potentially thousands of tokens of information. Fine-grained relevance signals are lost in this compression.

3. **ANN is approximate:** Most production vector stores use approximate nearest neighbour search (HNSW, IVF). Top-k results may not be the true mathematical top-k — some highly relevant documents may be missed and some lower-relevance documents included.

4. **Redundancy:** The top-5 results might all be from the same source document, section, or perspective. No diversity.

**The two-stage paradigm:**
```
Stage 1: Bi-encoder ANN search
    -> Fast, approximate, operates over millions of vectors
    -> Returns top-50 to top-100 candidates

Stage 2: Cross-encoder reranker
    -> Slow (O(k) inference), highly accurate
    -> Operates on the small candidate set (50-100 docs)
    -> Returns top-5 to top-10 for LLM context
```

Reranking is cheap at the second stage because you are only running inference on 50–100 pairs, not millions.

---

### Q2. What is a cross-encoder and how does it differ from the bi-encoder used for retrieval?

**Answer:**

**Bi-encoder:**
```
query  -> [Encoder] -> v_query (vector)
doc    -> [Encoder] -> v_doc   (vector)
score  = dot(v_query, v_doc)
```
- Encodes each input independently
- Score is a simple vector operation
- Vectors can be pre-computed and cached
- Cannot model query-document interactions

**Cross-encoder:**
```
[query] [SEP] [doc] -> [Encoder] -> relevance score (scalar)
```
- Concatenates query and document as a single input
- The full attention mechanism models every interaction between query tokens and document tokens
- Cannot pre-compute: must run for every (query, doc) pair at query time
- Significantly more accurate for relevance judgements

**Practical cross-encoder options:**
- `cross-encoder/ms-marco-MiniLM-L-6-v2` — fast, small, good quality
- `cross-encoder/ms-marco-electra-base` — higher quality, slower
- Cohere Rerank API — cloud service, strong multilingual support
- `BAAI/bge-reranker-large` — strong open-source option

**When to skip reranking:**
- Very small index (<1,000 documents) where bi-encoder quality is already high
- Strict latency requirements (<200ms total) where adding a reranker exceeds the budget
- Cost constraints where the additional inference per query is prohibitive

---

### Q3. What is Maximal Marginal Relevance (MMR) and what problem does it solve?

**Answer:**

**The redundancy problem:** Standard top-k similarity search returns the k most similar documents to the query. If many documents in the index cover the same topic, the top results will be near-duplicates. The LLM receives redundant context that wastes the context window without adding information.

**MMR** (Carbonell & Goldstein, 1998) selects documents that are both relevant to the query AND diverse relative to already-selected documents:

```
MMR = argmax_d [ lambda * sim(d, query) - (1 - lambda) * max_d'_in_selected sim(d, d') ]
```

At each selection step:
- `sim(d, query)`: reward documents similar to the query
- `max sim(d, d')`: penalise documents similar to already-selected documents
- `lambda`: controls the relevance/diversity trade-off (0 = pure diversity, 1 = pure relevance)

**Algorithm:**
```
selected = []
candidates = all_retrieved_docs (e.g., top-50)

for i in range(k):
    scores = []
    for d in candidates - selected:
        relevance = sim(d, query)
        redundancy = max(sim(d, s) for s in selected) if selected else 0
        scores.append(lambda * relevance - (1 - lambda) * redundancy)
    selected.append(candidates[argmax(scores)])

return selected
```

**LangChain usage:**
```python
retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 5, "fetch_k": 20, "lambda_mult": 0.7}
)
# fetch_k: initial candidate pool size
# lambda_mult: relevance weight (0.7 = moderately diversity-aware)
```

**When MMR helps most:** Corpora with many near-duplicate documents (e.g., multiple versions of the same policy, web scraped pages with similar content).

---

### Q4. Quiz — Multiple Choice

**You are building a RAG system for a legal document corpus. Users ask questions about specific clauses. Your bi-encoder retrieval returns 20 candidates, but analysis shows the top-5 selected candidates often contain 3 results from the same contract section. Which technique most directly addresses this?**

A) Increase chunk_size so that each chunk covers more of the contract
B) Use Maximal Marginal Relevance (MMR) to penalise already-selected similar documents
C) Switch from cosine similarity to L2 distance
D) Add a cross-encoder reranker

**Correct answer: B**

MMR directly penalises selecting documents that are too similar to already-selected ones, promoting diversity across different contract sections. This solves the redundancy problem described.

- A (larger chunks) would reduce the number of chunks per section but does not prevent the same section from dominating the top results.
- C (changing similarity metric) does not address redundancy — L2 would still score similar documents highly.
- D (cross-encoder reranker) improves relevance ranking but does not enforce diversity. It would still rank the three similar chunks highly if they are all individually relevant.

---

## Intermediate

### Q5. Explain contextual compression and how the `ContextualCompressionRetriever` works in LangChain.

**Answer:**

**The problem:** Retrieved chunks often contain more text than is relevant to the specific query. A 500-token chunk retrieved for "What is the refund policy?" might contain 400 tokens about return shipping, payment processing, and international orders — but only 100 tokens directly answer the question. Injecting the full 500-token chunk wastes context window space.

**Contextual compression** post-processes each retrieved chunk to extract only the relevant portions:

**Types of compressors:**

1. **LLM-based extraction:** Ask an LLM to extract the relevant sentences from each chunk.
2. **Embedding-based filtering:** Remove sentences whose embeddings are not similar enough to the query.

**LangChain implementation:**
```python
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import (
    LLMChainExtractor,
    EmbeddingsFilter,
    DocumentCompressorPipeline,
)

# Option 1: LLM-based extraction (highest quality, highest cost)
llm_compressor = LLMChainExtractor.from_llm(llm)

# Option 2: Embedding similarity filter (fast, cheaper)
embeddings_filter = EmbeddingsFilter(
    embeddings=embedding_model,
    similarity_threshold=0.76
)

# Option 3: Pipeline (filter first to reduce LLM calls, then extract)
pipeline = DocumentCompressorPipeline(
    transformers=[embeddings_filter, llm_compressor]
)

compression_retriever = ContextualCompressionRetriever(
    base_compressor=pipeline,
    base_retriever=base_retriever
)
```

**Trade-offs:**
- LLM-based extraction: best compression quality, adds 1 LLM call per retrieved chunk (significant cost and latency)
- Embedding filter: cheap and fast, but can drop relevant sentences that happen to embed differently from the query
- Pipeline: best quality-cost balance for production

**When to use:** When retrieved chunks are large (512+ tokens) and questions tend to be very specific. Not worthwhile when chunks are already small and focused.

---

### Q6. How does the Self-Query Retriever work and when should it be used over standard metadata filtering?

**Answer:**

**Standard metadata filtering** requires the user or application code to explicitly specify the filter:
```python
results = retriever.get_relevant_documents(
    "revenue growth",
    filter={"year": 2024, "region": "EMEA"}  # developer must know these fields
)
```
This works when filters are known in advance (e.g., a UI with dropdown menus). It fails when filters must be inferred from the user's natural language query.

**Self-Query Retriever** uses an LLM to parse the user's natural language query into:
1. A semantic search query (the meaning to embed)
2. A structured metadata filter (extracted from the query text)

```
User query: "Find documents about revenue growth in EMEA from 2024"
    |
    v
LLM Parser produces:
  query = "revenue growth"
  filter = {"year": {"$eq": 2024}, "region": {"$eq": "EMEA"}}
    |
    v
Vector store receives BOTH the query embedding AND the structured filter
```

**LangChain setup (abbreviated):**
```python
from langchain.retrievers.self_query.base import SelfQueryRetriever
from langchain.chains.query_constructor.base import AttributeInfo

metadata_field_info = [
    AttributeInfo(name="year", description="Publication year", type="integer"),
    AttributeInfo(name="region", description="Geographic region", type="string"),
    AttributeInfo(name="department", description="Business department", type="string"),
]

retriever = SelfQueryRetriever.from_llm(
    llm=llm,
    vectorstore=vectorstore,
    document_contents="Business performance reports",
    metadata_field_info=metadata_field_info,
)
```

**When to use:** When users express time ranges, categories, or other structured constraints in natural language. When a pre-built filter UI is impractical (chat interface).

**Limitations:** Requires an LLM call before retrieval (latency + cost). LLM filter extraction can fail on ambiguous queries. Not all vector stores support all filter operators.

---

### Q7. What is an Ensemble Retriever and when does it outperform a single retriever?

**Answer:**

An Ensemble Retriever runs multiple independent retrievers and merges their results using Reciprocal Rank Fusion.

**Canonical use case:** combining dense (embedding) and sparse (BM25) retrieval:

```python
from langchain.retrievers import BM25Retriever, EnsembleRetriever
from langchain_community.vectorstores import Chroma

# Dense retriever
dense_retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

# Sparse (BM25) retriever
bm25_retriever = BM25Retriever.from_documents(docs)
bm25_retriever.k = 5

# Ensemble
ensemble = EnsembleRetriever(
    retrievers=[bm25_retriever, dense_retriever],
    weights=[0.5, 0.5]  # equal weight; tune based on query type
)

results = ensemble.get_relevant_documents("Python 3.11 asyncio changes")
```

**Why this works:**
- BM25 will rank highly any document containing "Python 3.11" or "asyncio" — exact keyword match
- Dense retrieval will rank highly documents semantically related to "Python async programming changes"
- RRF merges both ranked lists; documents that appear high in both lists get the best combined scores

**Other ensemble combinations:**
- Multiple embedding models with different training data
- MMR retriever + standard similarity retriever (diversity + relevance)
- Filtered retriever (recent documents) + unfiltered retriever (historical context)

**When ensemble underperforms a single retriever:**
- The two retrievers return very different result sets with no overlap. RRF will interleave them, potentially returning less-relevant results from each.
- One retriever is significantly better than the other — weighting should be skewed or the weaker retriever dropped.

---

### Q8. Quiz — Multiple Choice

**A user query is: "What were the key risks mentioned in the 2023 annual report for the pharmaceutical segment?" You want the system to automatically apply a year and segment filter without requiring the developer to pre-specify it. Which retriever pattern is most appropriate?**

A) MMR retriever with lambda=0.5
B) Self-Query Retriever that uses an LLM to extract year=2023 and segment="pharmaceutical" as metadata filters
C) Ensemble retriever combining BM25 and dense retrieval
D) Parent Document Retriever with child chunk size of 100 tokens

**Correct answer: B**

The Self-Query Retriever is specifically designed to extract structured filters from natural language queries. "2023" and "pharmaceutical segment" are structured metadata values that should be applied as hard filters, not semantic search terms. This ensures only relevant documents are searched.

- A (MMR) adds diversity among results but does not filter by year or segment.
- C (Ensemble) improves recall via hybrid search but does not extract and apply structured metadata filters from the query text.
- D (Parent Document Retriever) improves context quality but does not filter by year or segment.

---

## Advanced

### Q9. Design a complete post-retrieval pipeline that maximises answer quality for a financial research assistant. Walk through each stage and justify your design choices.

**Answer:**

**Context:** Users ask analytical questions about financial reports (e.g., "Compare EBITDA growth between Q3 2023 and Q3 2024 for our top 5 clients"). Reports are stored as structured PDF documents with year/quarter/client metadata.

**Pipeline design:**

```
User query
    |
    v
[1. Self-Query Parser]
    - LLM extracts: clients=["top 5"], metric="EBITDA", years=[2023, 2024], quarters=[3]
    - Constructs metadata pre-filter

[2. Hybrid Retrieval (Ensemble)]
    - BM25 leg: exact match on "EBITDA", "Q3 2023", client names
    - Dense leg: semantic match for "earnings before interest taxes depreciation amortisation"
    - Metadata filter applied: year IN [2023, 2024] AND quarter = 3
    - Fetch top-50 candidates from each leg
    - RRF merge -> top-50 combined

[3. Cross-Encoder Reranker]
    - Score all 50 candidates against query
    - Return top-15 ranked chunks

[4. MMR Deduplication]
    - From top-15, apply MMR with lambda=0.8 (relevance-heavy)
    - Ensures we get at least one chunk per distinct client/year combination
    - Return top-8 diverse chunks

[5. Contextual Compression]
    - For each of the 8 chunks, strip sentences unrelated to EBITDA and the query time period
    - Reduces 8 * 512-token chunks to ~8 * 150-token compressed excerpts
    - Total context: ~1200 tokens vs ~4096 tokens without compression

[6. LLM Generation]
    - Receive compressed, diverse, relevant context
    - Generate comparative analysis
```

**Justification for each stage:**
1. Self-query: the query has explicit structured constraints (years, quarter) that must be hard filters, not soft semantic signals
2. Hybrid retrieval: financial reports contain both technical terms (exact keyword match needed) and conceptual relationships (semantic match needed)
3. Cross-encoder: reorders the candidate set more accurately than bi-encoder similarity alone
4. MMR: prevents all 8 context slots being used by the same client's report (we need comparative diversity across clients)
5. Contextual compression: financial reports are dense; irrelevant sections about governance, risk disclosures etc. waste context for a specific metrics query

**Cost vs. quality trade-off acknowledged:** This pipeline is expensive (LLM call for self-query, cross-encoder inference, LLM call for compression, LLM call for generation). For a financial research tool where answer quality is paramount and queries are low-volume, this is justified. For a high-volume consumer application, stages 3 and 5 would likely be the first to be removed.

---

### Q10. How would you evaluate the effectiveness of a reranker on your specific corpus, and what metrics would you report to stakeholders?

**Answer:**

**The core evaluation question:** Does adding the reranker improve the quality of what is passed to the LLM?

**Offline evaluation methodology:**

1. **Build a test set:** Collect 200–500 representative queries with known-correct source documents (ground-truth relevance judgements). These can come from:
   - User feedback (thumbs up/down) from a deployed system
   - Manual annotation by domain experts
   - LLM-generated (GPT-4 reads documents and generates plausible questions)

2. **Measure retrieval quality at two stages:**

| Metric | What it measures | Formula |
|---|---|---|
| Recall@k (pre-rerank) | Does the gold doc appear in the bi-encoder top-k? | |gold docs in top-k| / |gold docs| |
| MRR@k (pre-rerank) | How early does the gold doc appear? | mean(1/rank_of_first_gold_doc) |
| Recall@k (post-rerank) | Does the gold doc appear in the reranker top-k? | same formula, after reranking |
| MRR@k (post-rerank) | How much earlier is the gold doc after reranking? | same formula, after reranking |
| NDCG@k | Normalised quality of the ranked list | weighted by position |

3. **End-to-end evaluation:**
   - Run the full RAG pipeline with and without reranking
   - For each query, generate an answer and score it against the ground-truth answer
   - Metrics: faithfulness (does the answer only use retrieved context?), answer correctness (is the answer factually correct?)

**Reporting to stakeholders (non-technical framing):**
- "Before reranking, the correct document was found in the top 5 results 72% of the time. After reranking, this rose to 89%."
- "Answer accuracy (verified against known-correct answers) improved from 68% to 81%."
- "Latency increased by 180ms per query."
- "Monthly cost increase: $X for reranker API calls."

**The stakeholder conversation:** Reranking adds latency and cost. Your job is to demonstrate the quality improvement is worth it by quantifying both sides of the trade-off.

---

### Q11. Quiz — Multiple Choice

**After adding a cross-encoder reranker to your RAG pipeline, you observe that end-to-end faithfulness scores improve by 12%, but p95 latency increases from 1.2 seconds to 2.8 seconds, exceeding your SLA of 2.0 seconds. What is the best approach?**

A) Remove the reranker — meeting the SLA is more important than faithfulness
B) Replace the cross-encoder with a smaller/faster cross-encoder model, measure the quality/latency trade-off, and select the model that meets the SLA with the least quality regression
C) Increase the SLA to 3.0 seconds
D) Run the reranker asynchronously after returning the initial answer to the user

**Correct answer: B**

This is an engineering trade-off problem. The correct response is to find the point on the quality-latency Pareto frontier that satisfies the constraint. Smaller cross-encoder models (e.g., MiniLM-L-6 vs. BERT-large) offer 3–5x speedup with modest quality reduction. Measure whether the smaller model still delivers a meaningful faithfulness improvement within the SLA budget.

- A sacrifices a 12% faithfulness gain without exploring intermediate options — premature.
- C is a business decision (changing the SLA) that should only be made after exhausting technical optimisations.
- D (async reranking) means the first answer returned to the user is still the unreranked result — the user gets the worse answer first, which defeats the purpose.
