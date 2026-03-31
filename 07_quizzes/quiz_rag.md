# Quiz: RAG Systems

20 multiple-choice questions covering embeddings, vector stores, chunking, reranking, and agentic RAG patterns.
Each question has four options (A–D). Answers and explanations are at the bottom.

---

## Questions

**Q1.** What does an embedding model produce, and why is the output useful for retrieval?

A) A compressed version of the text that is smaller in bytes  
B) A dense numerical vector where semantically similar texts produce vectors that are close in the embedding space  
C) A sparse bag-of-words representation like TF-IDF  
D) A parse tree of the text's syntactic structure  

---

**Q2.** In a vector store retrieval, what metric is most commonly used to measure similarity between a query embedding and stored document embeddings?

A) Euclidean distance  
B) Manhattan distance  
C) Cosine similarity  
D) Jaccard similarity  

---

**Q3.** You have a 500-page PDF. Which chunking strategy is likely to produce the best retrieval results?

A) Split on every newline regardless of content  
B) Use a `RecursiveCharacterTextSplitter` with `chunk_size=1000` and `chunk_overlap=200`  
C) Embed the entire PDF as a single document  
D) Split on sentence boundaries only, with no overlap  

---

**Q4.** What is the purpose of `chunk_overlap` in a text splitter?

A) To detect duplicate content and skip it  
B) To ensure that information at the boundary between two chunks appears in both, preventing context loss when a fact spans a split point  
C) To increase the total number of chunks for finer-grained retrieval  
D) To improve embedding quality by exposing the model to repeated text  

---

**Q5.** What is the difference between a sparse retriever (e.g., BM25) and a dense retriever (e.g., embedding-based)?

A) Sparse retrievers use neural networks; dense retrievers use keyword statistics  
B) Sparse retrievers rely on exact keyword matching with term frequency statistics; dense retrievers use embedding similarity to capture semantic meaning  
C) Dense retrievers are always more accurate than sparse retrievers  
D) Sparse retrievers only work on short documents; dense retrievers work on any length  

---

**Q6.** What is "hybrid retrieval" and why is it often more effective than either approach alone?

A) Retrieving documents from two separate vector stores and merging results  
B) Combining sparse (BM25) and dense (embedding) retrieval scores, then re-ranking the merged results using Reciprocal Rank Fusion (RRF) or similar  
C) Retrieving documents in two passes: first by keyword, then by metadata filter  
D) Using two different embedding models and averaging their scores  

---

**Q7.** After retrieving the top-20 candidate documents, you want to re-rank them before passing the top-5 to the LLM. Which component is designed for this?

A) A second embedding model  
B) A cross-encoder re-ranker (e.g., `CohereRerank` or a `sentence-transformers` cross-encoder)  
C) A language model invoked with all 20 documents to pick the best 5  
D) A metadata filter applied after retrieval  

---

**Q8.** What is the key technical difference between a bi-encoder and a cross-encoder, and why does it matter for retrieval?

A) Bi-encoders encode query and document separately (enabling pre-computation); cross-encoders encode the (query, document) pair together (more accurate but cannot pre-compute)  
B) Bi-encoders are only for image retrieval; cross-encoders are for text  
C) Cross-encoders are faster than bi-encoders because they share parameters  
D) Bi-encoders produce sparse vectors; cross-encoders produce dense vectors  

---

**Q9.** What is the "lost in the middle" problem in RAG systems?

A) Documents that are too long for the context window are truncated in the middle  
B) When many retrieved documents are placed in the LLM's context, the model tends to rely more on documents at the start and end of the context, overlooking relevant information placed in the middle  
C) Chunks that span page breaks lose their formatting and become unreadable  
D) Embeddings for documents in the middle of the training corpus are of lower quality  

---

**Q10.** What is "contextual compression" in LangChain retrieval?

A) Compressing the embedding vectors to reduce storage size  
B) Post-processing retrieved documents to extract only the passages most relevant to the query, reducing noise in the LLM's context  
C) Summarising the entire corpus before embedding to reduce the number of chunks  
D) Using a smaller embedding model to compress retrieval time  

---

**Q11.** What is a "parent document retriever" pattern, and what problem does it solve?

A) A retriever that always uses the parent directory for file retrieval  
B) Chunks are small for accurate retrieval, but the retrieved chunk's parent (larger containing document) is passed to the LLM — balancing retrieval precision with LLM context richness  
C) A hierarchical retriever that searches high-level summaries first, then retrieves detailed sub-documents  
D) A retriever that inherits configuration from a parent retriever class  

---

**Q12.** What is HyDE (Hypothetical Document Embedding) and when is it useful?

A) An embedding model trained on synthetic data  
B) Generating a hypothetical answer to the query with the LLM, embedding that hypothetical answer, and using it as the query vector — useful when the query and relevant documents have very different phrasing  
C) Creating dummy documents to test retrieval pipeline accuracy  
D) A technique to embed documents that contain images  

---

**Q13.** In agentic RAG, what distinguishes it from naive RAG?

A) Agentic RAG always uses a larger embedding model  
B) Agentic RAG uses an LLM to decide when to retrieve, what query to use, whether the retrieved results are sufficient, and whether to re-retrieve or reformulate the query  
C) Agentic RAG retrieves documents before every LLM call automatically  
D) Agentic RAG stores conversation history in a vector store  

---

**Q14.** What is "RAG fusion" and how does it improve retrieval?

A) Merging two RAG systems trained on different corpora  
B) Generating multiple query reformulations for the user's question, retrieving results for each, and fusing the ranked lists using Reciprocal Rank Fusion to produce a more robust final ranking  
C) Combining retrieval results with web search results  
D) Fine-tuning the RAG system on user feedback data  

---

**Q15.** Why is chunking strategy important for embedding quality?

A) Larger chunks always produce better embeddings  
B) The embedding model has a maximum context window; chunks must fit within it, and chunks that are too large dilute the semantic signal, while chunks that are too small lose context  
C) Embedding models only accept chunks of exactly 512 characters  
D) Chunking strategy affects the vector database's index type, not embedding quality  

---

**Q16.** What does `MultiVectorRetriever` enable that a standard vector retriever does not?

A) Storing multiple copies of the same document in different vector stores  
B) Associating multiple embeddings (e.g., summaries, hypothetical questions, child chunks) with a single parent document, and retrieving the parent document when any embedding matches  
C) Running vector search against multiple databases in parallel  
D) Generating multiple responses from a single retrieval result  

---

**Q17.** You notice that your RAG system retrieves the correct documents but the LLM still gives wrong answers. What are the most likely root causes?

A) The embedding model is too small  
B) The retrieved documents contain the answer but the LLM fails to extract it (instruction following issue), the chunk containing the answer is truncated, or the answer is buried in a large noisy context  
C) The vector store's index needs rebuilding  
D) The query embedding distance threshold is set too high  

---

**Q18.** What is "self-querying retrieval" in LangChain?

A) A retriever that uses the LLM to generate embedding queries  
B) A retriever where the LLM translates a natural language query into both a semantic search query and structured metadata filters, which are both applied to the vector store  
C) A retriever that queries itself recursively to find the most relevant chunks  
D) A retriever that caches previous query results and reuses them  

---

**Q19.** In an agentic RAG system, what is CRAG (Corrective RAG)?

A) A technique that corrects spelling errors in retrieved documents  
B) A pattern where the agent evaluates retrieved document relevance, and if documents are deemed irrelevant, triggers a web search or query reformulation before generating a response  
C) A retrieval system that automatically corrects its index when documents are updated  
D) A multi-agent system where different agents are responsible for different document collections  

---

**Q20.** You are building a RAG system for a codebase. Which chunking approach is most appropriate?

A) `RecursiveCharacterTextSplitter` with `chunk_size=500`  
B) A language-aware splitter (e.g., `PythonCodeTextSplitter` or AST-based) that respects function and class boundaries  
C) Split on blank lines (paragraph splitting)  
D) Embed each file as a single chunk regardless of length  

---

## Answers

**A1. B** — An embedding model produces a dense numerical vector (typically 768-1536 dimensions). Semantic similarity is captured by vector proximity: documents about similar topics produce vectors that are close together, enabling similarity search.
- A is wrong: embeddings are not compression in the byte-reduction sense; they are fixed-size vectors regardless of text length.
- C is wrong: sparse bag-of-words (TF-IDF, BM25) is a different, non-neural approach.
- D is wrong: parse trees are from NLP parsers, not embedding models.

**A2. C** — Cosine similarity is the standard metric because it measures the angle between vectors, which is invariant to vector magnitude. For normalised embeddings, cosine similarity equals the dot product.
- A is wrong: Euclidean distance is used in some systems but is sensitive to vector magnitude and less common.
- B is wrong: Manhattan distance is rarely used for embeddings.
- D is wrong: Jaccard similarity operates on sets, not continuous vectors.

**A3. B** — `RecursiveCharacterTextSplitter` tries to split on semantic boundaries (paragraphs, sentences, words) before character splits, and `chunk_overlap=200` preserves context at boundaries. It is the standard best practice.
- A is wrong: splitting on every newline produces tiny, low-context chunks and is too aggressive.
- C is wrong: a 500-page PDF as one chunk far exceeds model context windows and produces a single embedding that is too diluted to be useful for specific query retrieval.
- D is wrong: sentence-only splitting with no overlap risks information loss at sentence boundaries, and sentences alone may be too short for meaningful embeddings.

**A4. B** — `chunk_overlap` copies the tail end of one chunk into the start of the next. This preserves information that spans a split point (e.g., a sentence that finishes on one chunk boundary and whose meaning is not complete in isolation).
- A is wrong: overlap does not detect duplicates.
- C is wrong: overlap increases the total bytes stored but does not increase the number of distinct chunks (it just adds repeated content).
- D is wrong: embedding quality is not improved by repeating text within a corpus.

**A5. B** — Sparse retrievers (BM25, TF-IDF) rely on exact term matching with statistical weighting. Dense retrievers use neural embeddings to capture semantic similarity, enabling matches even when query and document share no exact keywords.
- A is wrong: the descriptions are reversed.
- C is wrong: dense retrievers are better for semantic/conceptual queries, but sparse retrievers often outperform on exact keyword matching (product names, codes, proper nouns).
- D is wrong: document length is handled separately from the retriever type.

**A6. B** — Hybrid retrieval combines BM25 (strong on exact keyword matches) and embedding search (strong on semantic similarity). Reciprocal Rank Fusion merges the two ranked lists. This outperforms either alone across diverse query types.
- A is wrong: that is multi-store retrieval, not hybrid.
- C is wrong: that is filtered retrieval.
- D is wrong: averaging embedding scores from two models is ensemble retrieval, not hybrid retrieval in the standard sense.

**A7. B** — Cross-encoder re-rankers (Cohere Rerank, `ms-marco-MiniLM` cross-encoders) compare the query against each candidate document jointly, producing more accurate relevance scores than bi-encoder embeddings. This is the standard re-ranking approach.
- A is wrong: a second embedding model is still a bi-encoder and provides the same type of signal.
- C is wrong: sending 20 documents to an LLM for ranking is expensive, slow, and inconsistent — and is "LLM-as-judge" re-ranking, not the standard approach.
- D is wrong: metadata filtering is applied before retrieval or as a hard filter, not as a relevance re-ranker.

**A8. A** — Bi-encoders encode query and document independently, enabling document embeddings to be pre-computed and stored. At query time, only the query is encoded, and similarity is computed against pre-computed vectors (fast). Cross-encoders encode the (query, document) pair together, capturing their interaction, but cannot pre-compute document representations (slower, more accurate for ranking).
- B is wrong: both are for text.
- C is wrong: cross-encoders are slower because they must process each (query, document) pair at query time.
- D is wrong: neither produces sparse vectors by default.

**A9. B** — Research has shown that LLMs pay most attention to information at the beginning and end of long contexts and tend to miss relevant information placed in the middle. This is a known architectural characteristic of attention mechanisms.
- A is wrong: truncation is a separate problem (context length limit), not the "lost in the middle" phenomenon.
- C is wrong: page break formatting is an unrelated document processing issue.
- D is wrong: there is no known degradation for documents in the middle of a training corpus.

**A10. B** — `ContextualCompressionRetriever` post-processes each retrieved document to extract only the portions relevant to the query, removing irrelevant boilerplate. This reduces the noise in the LLM's context window.
- A is wrong: vector compression (quantisation) is an index efficiency technique, not contextual compression.
- C is wrong: pre-summarisation is a separate indexing strategy.
- D is wrong: the model size is not what "contextual compression" refers to.

**A11. B** — The parent document retriever uses small child chunks for precise embedding search (narrow enough to match specific queries) but returns the larger parent document to the LLM (broad enough for full context). This solves the trade-off between retrieval precision and generation quality.
- A is wrong: "parent directory" is a filesystem concept, not relevant here.
- C is wrong: that describes a hierarchical/summary retriever, which is a different but related pattern.
- D is wrong: "parent class" is an OOP concept, not relevant here.

**A12. B** — In HyDE, the LLM generates a hypothetical (plausible but not necessarily real) answer to the query. That answer is embedded and used as the search vector. The intuition is that the hypothetical answer's embedding is closer to real answer documents than the original question's embedding — useful when questions and answers have very different vocabulary.
- A is wrong: HyDE is not about training data.
- C is wrong: dummy documents for testing are not HyDE.
- D is wrong: HyDE is not specific to multimodal content.

**A13. B** — Agentic RAG treats retrieval as a deliberate action: the LLM decides if retrieval is needed, formulates the optimal query, evaluates whether results are sufficient, and may reformulate or re-retrieve. This is in contrast to naive RAG which blindly retrieves on every query.
- A is wrong: the embedding model size is orthogonal.
- C is wrong: always retrieving before every LLM call is naive RAG behaviour.
- D is wrong: conversation history storage is a separate concern (memory).

**A14. B** — RAG Fusion generates multiple reformulations of the original query (using an LLM), retrieves documents for each reformulation, and then applies Reciprocal Rank Fusion to merge the multiple ranked result sets into one more robust ranking.
- A is wrong: merging different corpora's RAG systems is a different architecture.
- C is wrong: combining with web search is a different technique.
- D is wrong: feedback-based fine-tuning is training, not RAG fusion.

**A15. B** — Embedding models have a maximum token input (e.g., 512-8192 tokens depending on the model). Chunks exceeding this are silently truncated. Chunks that are too large also produce diluted embeddings that don't specifically match any one query. Chunks that are too small lack enough context for the model to produce meaningful embeddings.
- A is wrong: the relationship is not linear; there is an optimal range.
- C is wrong: 512 characters is not a universal constraint; it depends on the model's token limit.
- D is wrong: chunking strategy directly affects which text is embedded together, which is the core of embedding quality.

**A16. B** — `MultiVectorRetriever` stores multiple embeddings per document (e.g., summaries, hypothetical questions, small child chunks) alongside a pointer to the original parent document. Similarity search is performed against the smaller/processed representations, but the full parent document is returned to the LLM.
- A is wrong: storing multiple copies is redundant storage, not what this does.
- C is wrong: parallel multi-store search is `MergerRetriever`.
- D is wrong: multiple responses from one result is a generation pattern, not a retrieval one.

**A17. B** — The most common causes of correct retrieval + wrong answers are: the LLM failing to attend to the relevant passage in a long context (instruction following), the answer being at a chunk boundary and split across two chunks (only one retrieved), or excessive irrelevant context diluting the LLM's focus.
- A is wrong: if the correct documents are retrieved, the embedding model is working correctly.
- C is wrong: if retrieval is correct, the index is not the problem.
- D is wrong: if retrieval is correct, the distance threshold is fine.

**A18. B** — Self-querying retrieval uses an LLM to parse the user's natural language query into two components: a semantic query string (for vector search) and structured metadata filters (for exact filtering). For example, "find Python tutorials published after 2023" → `query="Python tutorial", filter={year: {gt: 2023}}`.
- A is wrong: that is HyDE or query expansion.
- C is wrong: recursive retrieval is not self-querying.
- D is wrong: caching is a separate concern.

**A19. B** — CRAG (Corrective RAG) adds a relevance evaluation step: after retrieval, the agent assesses whether the retrieved documents are actually relevant to the query. If they are not (score below a threshold), it triggers a corrective action such as web search or query reformulation before generating the response.
- A is wrong: CRAG is about relevance correction, not text correction.
- C is wrong: automatic index correction on document updates is a separate infrastructure concern.
- D is wrong: CRAG is not inherently multi-agent.

**A20. B** — Code files have semantic units (functions, classes, methods) that should not be split at arbitrary character positions. A language-aware splitter that respects AST boundaries ensures each chunk contains a complete, meaningful code unit that makes sense in isolation.
- A is wrong: character-based splitting is poorly suited for code — it would split functions mid-definition.
- C is wrong: blank-line splitting is better than character splitting but still doesn't respect function/class boundaries in code.
- D is wrong: a 1000-line file embedded as one chunk would exceed most embedding model token limits and produce a diluted, unfocused embedding.
