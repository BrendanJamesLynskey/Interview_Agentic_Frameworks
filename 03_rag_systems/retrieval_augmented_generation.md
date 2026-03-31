# Retrieval Augmented Generation (RAG)

RAG is one of the most commonly tested topics in LLM engineering interviews. Expect questions at every level — from "what is RAG?" to architectural trade-offs and failure mode analysis.

---

## Fundamentals

### Q1. What is Retrieval Augmented Generation and why does it exist?

**Answer:**

RAG is a technique that augments an LLM's response by first retrieving relevant external documents and injecting them into the prompt context before generation.

The core problem RAG solves: LLMs are trained on a fixed snapshot of data. They cannot know about:
- Events after their training cutoff
- Private or proprietary data (internal documents, databases)
- Highly specific facts that were underrepresented in training data

Rather than relying solely on the model's parametric memory (weights), RAG adds a non-parametric memory store (a retrieval index) that can be updated without retraining.

**The basic flow:**
```
User query
    |
    v
[Retriever] --> searches document index
    |
    v
Retrieved chunks (context)
    |
    v
[LLM] <-- prompt = "Given this context: {chunks}, answer: {query}"
    |
    v
Final answer
```

**Why this matters:** The LLM is now grounded. It can cite sources, and its answers are constrained by what was retrieved — reducing hallucination on factual questions.

---

### Q2. When would you choose RAG over fine-tuning?

**Answer:**

This is a classic interview trade-off question. The key is understanding what each technique actually does.

| Dimension | RAG | Fine-tuning |
|---|---|---|
| Knowledge updates | Add/remove documents instantly | Requires retraining |
| Data freshness | Can be real-time | Frozen at training time |
| Factual grounding | Strong (cites source) | Weaker (parametric memory blends facts) |
| Reasoning style / tone | Unchanged | Can be modified |
| Cost | Inference + retrieval cost | One-time training cost + inference |
| Explainability | High (can show retrieved docs) | Low (black box) |
| Proprietary data volume | Any size (stored externally) | Must fit training pipeline |

**Use RAG when:**
- Data changes frequently (news, product catalogs, internal docs)
- You need citations / auditability
- Data is too large or sensitive to bake into weights
- Quick iteration is needed — no GPU budget for retraining

**Use fine-tuning when:**
- You want the model to learn a particular output style or format
- You want to teach domain-specific reasoning that is hard to retrieval-augment
- You have a small, stable knowledge base and low latency is critical

**Common mistake to avoid:** Saying "RAG is always better." Fine-tuning genuinely outperforms RAG for style adaptation and when sub-100ms latency with no retrieval hop is required.

---

### Q3. Describe the three stages of a RAG pipeline.

**Answer:**

**Stage 1: Indexing (offline)**
- Load source documents (PDFs, HTML, databases, etc.)
- Split documents into chunks
- Embed each chunk using an embedding model to produce a dense vector
- Store vectors + original text in a vector store

**Stage 2: Retrieval (online, per query)**
- Embed the user's query using the same embedding model
- Perform similarity search against the vector store
- Return the top-k most similar chunks

**Stage 3: Generation (online, per query)**
- Construct a prompt: system instructions + retrieved chunks + user query
- Pass the prompt to the LLM
- Return the generated answer (optionally with source citations)

Each stage has distinct failure modes. Indexing errors (bad chunking) hurt retrieval. Retrieval errors (wrong chunks) hurt generation. Generation errors (ignoring context) produce hallucinations even with good retrieval.

---

### Q4. What is the difference between naive RAG and advanced RAG?

**Answer:**

**Naive RAG** (the straightforward implementation):
1. Chunk documents with a fixed size
2. Embed with a single model
3. Query → top-k similarity search → stuff chunks into prompt → generate

Problems with naive RAG:
- Retrieved chunks may be redundant or contradictory
- A short query may not embed well enough to retrieve the right chunks
- Chunk boundaries split important context (sentence or paragraph split mid-idea)
- No grading of relevance — irrelevant chunks pollute the context
- Single-step retrieval cannot handle multi-hop questions

**Advanced RAG** adds pre-retrieval, retrieval, and post-retrieval improvements:

| Phase | Technique | Problem it solves |
|---|---|---|
| Pre-retrieval | Query rewriting / HyDE | Poor query embedding quality |
| Pre-retrieval | Query decomposition | Multi-hop questions |
| Retrieval | Hybrid search (dense + sparse) | Keyword vs. semantic mismatch |
| Retrieval | Multi-vector indexing | Context boundary problems |
| Post-retrieval | Reranking (cross-encoder) | Bi-encoder approximation errors |
| Post-retrieval | Contextual compression | Irrelevant text in retrieved chunks |
| Post-retrieval | MMR deduplication | Redundant top-k results |

**Modular RAG** goes further and treats retrieval as a configurable pipeline with plug-in components (routing, fusion, adaptive retrieval), rather than a fixed linear flow.

---

### Q5. Quiz — Multiple Choice

**Which of the following is the PRIMARY advantage of RAG over fine-tuning for an enterprise knowledge base that updates weekly?**

A) RAG produces higher quality prose than a fine-tuned model
B) RAG can incorporate new information without retraining the model weights
C) RAG eliminates all hallucinations because the model only reads retrieved text
D) RAG is always cheaper to operate than a fine-tuned model

**Correct answer: B**

- A is wrong: response quality depends on the LLM and prompt, not on whether RAG is used.
- C is wrong: RAG reduces hallucination on grounded facts but does not eliminate it. The model can still ignore or misinterpret the context.
- D is wrong: at high query volume, retrieval infrastructure adds cost. Fine-tuned models can be cheaper per query if the knowledge base is stable.

---

## Intermediate

### Q6. Walk through how Hypothetical Document Embeddings (HyDE) improve retrieval.

**Answer:**

**The problem it solves:** A short user query like "battery degradation causes" has a different embedding distribution than the detailed technical paragraphs that answer it. This distribution mismatch hurts cosine similarity.

**HyDE approach (Gao et al., 2022):**
1. Given the user query, ask the LLM to generate a *hypothetical* document that would answer the query — even if it contains hallucinated facts.
2. Embed the hypothetical document (not the original query) and use that vector for retrieval.
3. The hypothetical document's embedding is in the same "answer space" as real documents in the index, yielding better retrieval matches.

```
User: "What causes battery degradation?"
   |
   v
LLM generates: "Battery degradation occurs due to
  lithium plating, SEI layer growth, and electrolyte
  decomposition. Cycling at high temperatures..."
   |
   v
Embed this hypothetical answer -> vector v_hyp
   |
   v
Similarity search with v_hyp against index
```

**Trade-off:** HyDE adds one LLM call before retrieval, increasing latency and cost. It can also retrieve poorly if the LLM's hypothetical document is far off-topic.

---

### Q7. Explain the difference between dense retrieval and sparse retrieval. When would you use hybrid search?

**Answer:**

**Dense retrieval:**
- Represents query and documents as continuous vectors (embeddings)
- Captures semantic meaning: "automobile" matches "car"
- Learned by a neural model (e.g., `text-embedding-3-small`, `bge-large`)
- Similarity computed by cosine or dot product

**Sparse retrieval (BM25 / TF-IDF):**
- Represents text as bags of words with term frequency weighting
- Exact keyword matching: "Python 3.11 release notes" will score highly for chunks containing those exact words
- No neural model required; fast and deterministic
- Misses synonyms and paraphrases

**Hybrid search** combines both:
```
score_hybrid = alpha * score_dense + (1 - alpha) * score_bm25
```
Or use Reciprocal Rank Fusion (RRF) to merge ranked lists without calibrating a weight:
```
RRF_score(d) = sum over retrievers: 1 / (k + rank_of_d)
```

**When hybrid beats either alone:**
- Technical documentation with version numbers, error codes, model names — sparse catches exact tokens
- General knowledge questions — dense handles paraphrasing
- Most production RAG systems benefit from hybrid because query types vary

**Common interview mistake:** Claiming dense retrieval is always superior. BM25 is still highly competitive on many benchmarks, and sparse retrieval has zero embedding inference cost.

---

### Q8. What are the key RAG evaluation metrics and how are they measured?

**Answer:**

RAG evaluation has three axes: the quality of what was retrieved, and the quality of the final generated answer. The RAGAS framework formalises these.

**Retrieval metrics:**

| Metric | What it measures | How |
|---|---|---|
| Context Precision | Are the retrieved chunks actually relevant to the answer? | For each retrieved chunk, is it used in the ground-truth answer? |
| Context Recall | Did retrieval find all the chunks needed to answer? | How much of the ground-truth answer can be attributed to retrieved context? |

**Generation metrics:**

| Metric | What it measures | How |
|---|---|---|
| Faithfulness | Does the answer contain only claims supported by the retrieved context? | LLM judge: break answer into claims, check each against context |
| Answer Relevance | Does the answer actually address the user's question? | Embed question and answer, measure cosine similarity; or LLM judge |

**Why faithfulness matters most in production:**
- A faithful answer may be incomplete (low recall) but it will not hallucinate.
- Unfaithful answers are the highest-risk failure in enterprise RAG (wrong facts stated with confidence).

**End-to-end metric:**
- Answer Correctness = weighted blend of faithfulness + factual accuracy against ground truth

**Tooling:** RAGAS, TruLens, and UpTrain all automate these evaluations using LLM-as-judge.

---

### Q9. Describe three concrete failure modes of RAG and how to diagnose each.

**Answer:**

**Failure mode 1: Retrieval misses the relevant document ("retrieval miss")**
- Symptom: Model says "I don't have information about X" but X is clearly in the knowledge base.
- Diagnosis: Run retrieval in isolation. Check what top-k results are returned. Compute embedding similarity between query and the gold document.
- Root causes: Poor chunking split the relevant context across two chunks. Query–document embedding mismatch (HyDE may help). The document was never indexed (ingestion bug).
- Fix: Improve chunking, add hybrid search, add query rewriting.

**Failure mode 2: Retrieved chunks are irrelevant ("retrieval noise")**
- Symptom: Model generates a plausible-sounding but wrong answer, or says something only loosely related to the question.
- Diagnosis: Log and inspect retrieved chunks for every query. Calculate context precision score.
- Root causes: Chunks are too small (no context) or too large (diluted signal). Top-k is set too high. No reranking step.
- Fix: Add a reranker, reduce k, improve chunk size, add metadata pre-filtering.

**Failure mode 3: Model ignores the context ("faithfulness failure")**
- Symptom: The retrieved chunks contain the correct answer, but the model generates something different, drawing on its parametric memory instead.
- Diagnosis: Check faithfulness score (RAGAS). Verify the context is actually being passed in the prompt (logging).
- Root causes: Context window overflow (chunks pushed out). Prompt structure places context after the question (recency bias). Model is too strongly "opinionated" on a topic.
- Fix: Prioritise most relevant chunks, reduce total context length, adjust prompt structure to lead with context.

---

### Q10. Quiz — Multiple Choice

**You observe that your RAG system has high context recall but low faithfulness. What is the most likely explanation?**

A) The embedding model is too weak to find relevant documents
B) The retrieved documents contain the needed information, but the LLM is generating answers not grounded in that context
C) The chunks are too large and contain irrelevant text
D) BM25 scoring is overriding dense retrieval results

**Correct answer: B**

High context recall means retrieval is finding the right documents. Low faithfulness means the generator is not using them — it is producing claims not supported by the retrieved context. This is a generation-side problem, not a retrieval problem.

- A describes low context recall (retrieval miss) — the opposite situation.
- C would typically manifest as low context precision, not low faithfulness.
- D is unrelated to the faithfulness metric.

---

## Advanced

### Q11. How would you design a RAG system for a 500-document internal knowledge base versus a 50-million-document corpus? What changes at each layer?

**Answer:**

This question tests whether you understand that RAG architecture must be sized to the data scale.

**Small corpus (500 documents):**
- Vector store: In-memory (FAISS flat index or Chroma). No distributed infrastructure needed.
- Chunking: Can afford larger chunks (512–1024 tokens) — fewer retrieval candidates.
- Embedding model: Any quality model; latency is not a bottleneck.
- k for retrieval: Can retrieve more candidates (k=10–20) since reranking a small set is cheap.
- Index updates: Full re-index on every update is acceptable (seconds).
- Evaluation: Manual spot-checking is feasible.

**Large corpus (50M documents):**
- Vector store: Distributed ANN index — Pinecone, Weaviate, or Qdrant with HNSW or IVF-PQ indexing. Approximate nearest neighbour is required; exact search is O(N) and impractical.
- Chunking: Smaller chunks (256–512 tokens) to keep index size manageable and precision high.
- Embedding model: Throughput matters. Consider local batch inference (bge, e5) to avoid per-query API costs.
- k for retrieval: Retrieve a larger initial set (k=50–100), then rerank to top 5–10. The ANN approximation at scale means first-stage recall is lower.
- Index updates: Streaming ingestion pipeline (Kafka → embedding service → upsert to vector store). Cannot batch re-index.
- Evaluation: Automated RAGAS/TruLens evaluation on a sampled test set is mandatory.
- Additional concerns: Namespace/tenant isolation, cost of embedding 50M documents (significant), index warm-up time, staleness lag between document update and index update.

---

### Q12. Explain multi-vector indexing (specifically the parent document retriever pattern) and when it outperforms naive chunking.

**Answer:**

**The problem with naive chunking:** To maximise retrieval precision, you want small chunks (a single focused idea embeds cleanly). But to give the LLM useful context, you need larger passages. These two goals conflict.

**Multi-vector indexing** resolves this by decoupling the retrieval unit from the context unit:

```
Source document
    |
    +--- Split into LARGE parent chunks (e.g., full sections, 1000 tokens)
    |        stored in a document store (not indexed for search)
    |
    +--- Split each parent into SMALL child chunks (e.g., 200 tokens)
             embedded and stored in the vector store (indexed for search)

At query time:
1. Search the vector store with the query -> returns small child chunks
2. Look up the parent ID for each child chunk
3. Return the full parent chunk to the LLM as context
```

**When it outperforms naive chunking:**
- Long documents where a short phrase is the key signal but the LLM needs the surrounding paragraph for context
- Structured documents (legal contracts, research papers) where a figure caption is the retrieval hook but the table is the actual answer
- Questions that reference a concept defined in one sentence but elaborated across a paragraph

**Variants:**
- **Summary indexing:** Instead of child chunks, generate LLM summaries of each parent and embed the summary for retrieval, but return the full parent.
- **Hypothetical questions indexing:** For each chunk, generate hypothetical questions it would answer and embed those for retrieval (improves alignment with query distribution).

---

### Q13. A senior engineer asks you to reduce RAG latency from 4 seconds to under 1 second without sacrificing answer quality. Walk through your optimisation approach systematically.

**Answer:**

First, profile to find where time is actually spent. Typical breakdown:

```
Query embedding:    ~50ms  (often negligible)
Vector search:     ~100ms  (can be 500ms+ at scale with exact search)
LLM generation:  ~2500ms  (often the dominant cost)
Reranking:         ~400ms  (if using a cross-encoder)
Prompt assembly:    ~10ms
Total:           ~3060ms
```

**Optimisations by component:**

**1. Vector search (if it is slow):**
- Switch from flat/exact index to HNSW (approximate). Typical speedup: 10–100x at the cost of <1% recall loss.
- Reduce embedding dimensionality (e.g., Matryoshka Representation Learning allows truncating to 256-dim from 1536-dim with small quality loss).
- Pre-filter with metadata to reduce the search space before ANN search.

**2. Reranking (if present):**
- Replace cross-encoder reranker (full pairwise inference) with a lighter listwise reranker or a smaller cross-encoder (MiniLM vs. full BERT).
- Cache reranking results for repeated queries.
- Consider removing reranking if retrieval quality is already sufficient — measure the quality impact first.

**3. LLM generation (usually the biggest win):**
- Use a smaller model for generation if quality allows (e.g., GPT-4o-mini vs. GPT-4o). Often 3–5x faster.
- Reduce context length: tighter reranking means fewer chunks injected, shorter prompt, faster generation.
- Use streaming to improve perceived latency even if total latency is unchanged.
- Cache common queries: semantic caching (embed query, check cosine similarity to cached queries) can serve repeated questions instantly.

**4. Parallelisation:**
- Query embedding and metadata pre-filter can run in parallel.
- In agentic RAG, multiple sub-queries can retrieve in parallel.

**5. Eager retrieval / pre-fetching:**
- If the user interface allows it, begin retrieval as the user is typing (speculative retrieval on partial queries).

Target: with HNSW, reduced context, and a smaller generation model, 1 second is typically achievable.

---

### Q14. Quiz — Multiple Choice

**Your RAG system retrieves 10 chunks per query. You notice that chunks 1–3 are almost identical (near-duplicate content from slightly different source documents). This is hurting generation quality. Which technique most directly addresses this specific problem?**

A) HyDE (Hypothetical Document Embeddings)
B) Maximal Marginal Relevance (MMR) during retrieval
C) Adding a cross-encoder reranker
D) Increasing chunk size

**Correct answer: B**

MMR explicitly penalises retrieved documents that are too similar to already-selected documents. It balances relevance to the query with diversity among retrieved results. This directly solves the near-duplicate chunks problem.

- A (HyDE) improves query–document embedding alignment; it does not deduplicate results.
- C (cross-encoder reranker) reorders by relevance to the query but does not remove redundant chunks unless they score lower than diverse alternatives.
- D (increasing chunk size) addresses context boundary issues, not deduplication.

---

### Q15. How do you handle the "lost in the middle" problem in RAG, and what does research say about it?

**Answer:**

**The problem (Liu et al., 2023 — "Lost in the Middle"):**
LLMs are better at using information placed at the beginning or end of their context window. Information buried in the middle of a long context is frequently ignored during generation, even when it is the most relevant.

**Measured effect:** In experiments, accuracy dropped significantly when the relevant document was placed in the middle of a 20-document context, compared to placing it first or last.

**Mitigations:**

1. **Reduce k aggressively:** Instead of sending 10 chunks, use a reranker to select only the 3–4 most relevant. Less context means the critical information is less likely to be buried.

2. **Reorder by relevance:** Place the most relevant chunk first (not in the middle). Some RAG frameworks implement "lost-in-the-middle-aware" reordering that places highest-scoring chunks at both ends.

3. **Contextual compression:** Use an LLM to compress each chunk to only the sentences relevant to the query before assembly. This shrinks total context, reducing burial risk.

4. **Long-context models:** Models with improved long-context attention (Gemini 1.5, Claude with extended context) mitigate but do not eliminate this effect.

5. **Map-reduce generation:** Split the retrieved chunks, generate partial answers from each independently, then synthesise. Avoids single-pass long-context generation entirely.

**Interview takeaway:** Retrieving more documents is not always better. Quality and position of context matter, not just quantity.
