# Chunking Strategies

Chunking is one of the most under-appreciated aspects of RAG. Poor chunking causes retrieval failures that no amount of reranking or prompt engineering can fix. Interviewers use chunking questions to separate candidates who have actually built RAG systems from those who have only read about them.

---

## Fundamentals

### Q1. Why must documents be chunked before indexing, and what happens if chunks are too small or too large?

**Answer:**

**Why chunking is necessary:**
- Embedding models have a maximum token limit (typically 512–8192 tokens). Long documents cannot be embedded as a single unit.
- Even if a model could embed a 100-page document, the resulting vector would average across all topics in that document. The semantic signal for any specific section would be diluted — retrieval would be imprecise.
- LLMs have context window limits. You cannot pass a full document corpus as context; you must select the relevant portions.

**Too-small chunks:**
- Each chunk lacks sufficient context. A sentence like "It was introduced in version 3.2" with no surrounding text gives the LLM no useful information.
- Retrieval may find the right sentence but the model cannot answer without knowing *what* "it" refers to.
- More chunks to embed and store increases cost and search time.

**Too-large chunks:**
- Each chunk covers multiple topics, so the embedding vector is a blend of all of them.
- Retrieval precision drops: a chunk about "authentication and authorisation and session management" will rank reasonably for many queries but be optimal for none.
- When the chunk is injected into the LLM prompt, most of its content is irrelevant to the query — wasting context window tokens and sometimes confusing the model.

**The practical sweet spot:** 256–512 tokens for most use cases, with overlap of 10–20% to prevent context loss at boundaries. The optimal value depends on document type and query characteristics.

---

### Q2. How does LangChain's `RecursiveCharacterTextSplitter` work and why is it preferred over a simple fixed-size splitter?

**Answer:**

**Fixed-size splitter:** Splits text every N characters regardless of content. It will split mid-sentence, mid-paragraph, or even mid-word. This is fast but creates incoherent chunks.

**`RecursiveCharacterTextSplitter`** uses a priority-ordered list of separators and tries each in turn:

```python
# Default separator priority (LangChain)
separators = ["\n\n", "\n", ". ", " ", ""]

# Algorithm:
# 1. Try to split on "\n\n" (paragraph boundaries) first
# 2. If resulting chunks are still too large, split those on "\n"
# 3. If still too large, split on ". " (sentence boundaries)
# 4. If still too large, split on " " (word boundaries)
# 5. As a last resort, split on "" (character level)
```

**Why this is better:**
- Paragraph boundaries are almost always the correct split point — semantically coherent units
- Falls back to sentence, then word boundaries, preserving as much coherence as possible
- The resulting chunks are not guaranteed to be semantically complete, but they are much more natural than character-exact splits

**Key parameters:**
```python
from langchain.text_splitter import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=512,        # target size in characters (or tokens if using tokenizer)
    chunk_overlap=50,      # overlap between consecutive chunks
    length_function=len,   # use tiktoken for token-accurate sizing
)
```

**Critical gotcha:** `chunk_size` defaults to characters, not tokens. A 512-character chunk might be only 100 tokens or as many as 400 tokens depending on content. Use `tiktoken` as the `length_function` for token-accurate chunking when the embedding model has a strict token limit.

---

### Q3. What is chunk overlap and why is it important?

**Answer:**

Chunk overlap means that the end of one chunk is repeated at the beginning of the next chunk.

```
Without overlap (chunk_size=100, overlap=0):
Chunk 1: [tokens 1-100]
Chunk 2: [tokens 101-200]

With overlap (chunk_size=100, overlap=20):
Chunk 1: [tokens 1-100]
Chunk 2: [tokens 81-180]   <- 20 tokens repeated
Chunk 3: [tokens 161-260]
```

**Why it matters:** Without overlap, any information that spans a chunk boundary is lost. A sentence that starts in chunk 1 and ends in chunk 2 will be incomplete in both. When retrieval returns only chunk 1, the model gets a truncated statement.

**With overlap:** Both chunk 1 and chunk 2 contain the complete boundary sentence. Retrieval of either chunk provides the full context.

**Trade-off:** Overlap increases total storage and embedding cost proportionally. With 20% overlap, you store 20% more data and compute 20% more embeddings. The quality improvement almost always justifies this cost.

**Typical overlap values:**
- Short chunks (128 tokens): 10–20 token overlap
- Medium chunks (512 tokens): 50–100 token overlap
- Long chunks (1024 tokens): 100–200 token overlap

---

### Q4. Quiz — Multiple Choice

**You are chunking a technical manual with fixed 500-character chunks and zero overlap. A user asks about a configuration setting whose name appears at the end of chunk 7 and whose valid values are described at the start of chunk 8. What is the most likely retrieval outcome?**

A) Both chunks will be retrieved because they have similar embeddings
B) Neither chunk will be sufficient on its own; the setting name and its values are split across the boundary
C) Chunk 7 will be retrieved and will contain enough information to answer the question
D) The embedding model will join the chunks automatically during indexing

**Correct answer: B**

With zero overlap and a hard boundary at the 500-character mark, chunk 7 ends just as the setting name appears (incomplete context), and chunk 8 starts with values but no mention of the setting name. Retrieval may return one or both, but neither is self-contained enough for the LLM to give a complete answer.

- A is plausible but does not solve the problem — even retrieving both, the split means each is incomplete at the boundary.
- C is wrong because chunk 7 ends with only the setting name and not the values.
- D is wrong: embedding models encode each chunk independently; there is no joining step.

---

## Intermediate

### Q5. Describe semantic chunking and when it produces better results than recursive character splitting.

**Answer:**

**Recursive character splitting** uses structural cues (paragraph breaks, newlines) to find split points, but it is blind to the actual semantic content. Two adjacent paragraphs might discuss completely different sub-topics.

**Semantic chunking** uses embedding similarity to decide where to split:

**Algorithm:**
1. Split the document into sentences (using spaCy, NLTK, or regex)
2. Embed each sentence individually
3. Compute cosine similarity between consecutive sentences: `sim(sentence_i, sentence_i+1)`
4. Identify "breakpoints" — places where similarity drops significantly (a topic change)
5. Group consecutive sentences into chunks, splitting at breakpoints

```
Sentences:    [s1]--[s2]--[s3]--[s4]--[s5]--[s6]
Similarity:    0.92  0.88  0.91  0.31  0.89  0.85
                              ^
                         Topic change here
Chunks: [s1, s2, s3, s4] | [s5, s6, ...]
```

**When semantic chunking wins:**
- Long-form documents that change topics within paragraphs (news articles, research papers, narrative text)
- Mixed-content documents (sections covering different subjects without clear headings)
- When retrieval precision is more important than indexing speed

**When recursive splitting is sufficient:**
- Documents already well-structured by paragraphs or headings
- High-volume ingestion pipelines where the embedding cost of sentence-level processing is prohibitive (semantic chunking requires embedding every sentence during indexing, not just chunks)
- Short documents where the number of sentences is small anyway

**Cost trade-off:** Semantic chunking is significantly more expensive to compute during indexing because every sentence must be embedded. For a 10,000-sentence corpus, that is 10,000 embedding calls versus ~1,000 chunk embedding calls.

---

### Q6. Explain document-aware chunking (by headers and sections) and how LangChain implements it.

**Answer:**

**The problem with generic splitters:** A well-structured document (API docs, legal contracts, HR handbooks) has semantic meaning in its hierarchy. A chunk that belongs to "Section 3.2: Authentication" should carry that label so retrieval and the LLM know its context.

**Document-aware chunking with `MarkdownHeaderTextSplitter`:**
```python
from langchain.text_splitter import MarkdownHeaderTextSplitter

headers_to_split_on = [
    ("#",  "H1"),
    ("##", "H2"),
    ("###", "H3"),
]

splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on)
docs = splitter.split_text(markdown_document)

# Each doc has metadata populated:
# doc.metadata = {"H1": "User Guide", "H2": "Authentication", "H3": "OAuth Setup"}
# doc.page_content = "To configure OAuth, navigate to Settings..."
```

**Why this matters:**
1. **Context in metadata:** The chunk knows it came from "Authentication > OAuth Setup". This metadata can be used for pre-filtering ("only search authentication docs") or injected into the LLM prompt.
2. **Semantic coherence:** Chunks do not cross section boundaries. A chunk from the "Installation" section will never be mixed with content from the "Troubleshooting" section.
3. **Breadcrumb generation:** You can prepend the header hierarchy to the chunk text before embedding: "User Guide > Authentication > OAuth Setup: To configure OAuth..." — this improves embedding quality.

**For PDFs and Word documents:** Use `HTMLHeaderTextSplitter` after converting to HTML, or extract sections using document-specific parsers (pypdf, python-docx).

---

### Q7. What is the Parent Document Retriever pattern and how does it solve the precision vs. context trade-off?

**Answer:**

**The dilemma:**
- Small chunks (128 tokens): high retrieval precision (focused embedding), but too little context for the LLM to generate a good answer
- Large chunks (1024 tokens): rich context for the LLM, but imprecise embeddings (too many topics blended)

**Parent Document Retriever** separates indexing units from context units:

```
Ingest step:
  source_doc (5000 tokens)
      |
      +-- Split into PARENT chunks (1000 tokens each): stored in docstore
      |       parent_1, parent_2, parent_3, parent_4, parent_5
      |
      +-- Split each parent into CHILD chunks (200 tokens each):
              embedded and stored in vector store
              child_1a, child_1b, child_1c, child_1d, child_1e (from parent_1)
              child_2a, child_2b, ...

Query step:
  query -> embed -> ANN search over CHILD chunks
        -> returns child_2c (high similarity)
        -> look up parent_id("parent_2")
        -> retrieve full parent_2 (1000 tokens) from docstore
        -> send parent_2 to LLM as context
```

**Result:** Retrieval uses tight, focused child embeddings for precision. The LLM receives rich parent context.

**LangChain implementation:**
```python
from langchain.retrievers import ParentDocumentRetriever
from langchain.storage import InMemoryStore
from langchain.text_splitter import RecursiveCharacterTextSplitter

parent_splitter = RecursiveCharacterTextSplitter(chunk_size=2000)
child_splitter = RecursiveCharacterTextSplitter(chunk_size=400)

store = InMemoryStore()  # or a persistent key-value store

retriever = ParentDocumentRetriever(
    vectorstore=vectorstore,
    docstore=store,
    child_splitter=child_splitter,
    parent_splitter=parent_splitter,
)

retriever.add_documents(docs)
retrieved = retriever.get_relevant_documents("my query")
# Returns parent-sized chunks, not child-sized ones
```

---

### Q8. Quiz — Multiple Choice

**Which chunking strategy is most appropriate for a corpus of 10,000 scientific research papers, each with a structured abstract, introduction, methods, results, and discussion sections?**

A) Fixed 500-character chunks with no overlap
B) RecursiveCharacterTextSplitter with default separators
C) Document-aware chunking that splits on section headings, keeping each section as a separate chunk
D) Semantic chunking based on sentence-level embedding similarity

**Correct answer: C**

Scientific papers have well-defined section boundaries that carry semantic meaning. Splitting on "Abstract", "Introduction", "Methods", "Results", "Discussion" headings ensures that retrieved chunks are topically coherent and the metadata (section type) can be used to filter results. A methods-specific query should not retrieve abstract content.

- A is poor: ignores structure entirely, creates incoherent boundary splits.
- B improves on A but still ignores the meaningful document structure.
- D would produce valid results but at extreme computational cost (embedding every sentence in 10,000 papers during ingestion), and the section structure is already an ideal natural split point.

---

## Advanced

### Q9. How do you approach chunking strategy selection for a heterogeneous corpus (PDFs, HTML, SQL tables, markdown, code)?

**Answer:**

A single chunking strategy cannot optimally handle all document types. Production systems need per-type chunking pipelines.

**Routing architecture:**
```python
def get_chunker(document_type: str) -> TextSplitter:
    strategies = {
        "markdown":  MarkdownHeaderTextSplitter(headers_to_split_on=[...]),
        "html":      HTMLHeaderTextSplitter(headers_to_split_on=[...]),
        "code":      RecursiveCharacterTextSplitter.from_language(Language.PYTHON),
        "pdf":       RecursiveCharacterTextSplitter(chunk_size=512, chunk_overlap=64),
        "csv_table": TableChunker(rows_per_chunk=10),
        "json":      JSONRecursiveChunker(max_depth=3),
    }
    return strategies.get(document_type, default_splitter)
```

**Type-specific considerations:**

**Code:**
- Split on function/class/method boundaries, not character counts
- A function must not be split mid-body
- LangChain provides `RecursiveCharacterTextSplitter.from_language(Language.PYTHON)` which uses Python syntax-aware separators: `["class ", "def ", "\n\n", "\n", " ", ""]`

**Tables (CSV, SQL, markdown tables):**
- Embed each row with column headers repeated: "Product: Widget A, Price: 19.99, Category: Electronics"
- Alternatively, embed the entire table as a summary plus individual rows
- Never split a table row across chunks

**HTML/Web pages:**
- Strip boilerplate (nav, footer, ads) before chunking — these pollute embeddings
- Use `HTMLHeaderTextSplitter` to preserve semantic hierarchy
- `<article>` and `<section>` tags are natural boundaries

**PDFs:**
- PDFs have no guaranteed text structure — layout-based parsing is needed
- Tools: `pymupdf`, `pdfplumber`, `unstructured` (which classifies elements as titles, paragraphs, tables, figures)
- Unstructured's element-based chunking preserves document structure better than raw text extraction

**Evaluation:** After implementing chunking, run a retrieval evaluation: for each question in your test set, does the correct source chunk appear in the top-5 results? Iterate on chunking strategy until this metric is satisfactory.

---

### Q10. Explain the trade-offs in chunk size on a production system where latency, cost, and answer quality are all constrained.

**Answer:**

Chunk size affects every layer of the system. This is a systems design question as much as a RAG question.

**Effect of smaller chunks (128–256 tokens):**

| Dimension | Effect |
|---|---|
| Embedding quality | Better: focused embedding, high cosine similarity to relevant query |
| Retrieval precision | Higher: less noise per chunk |
| Context per chunk | Lower: LLM may lack surrounding context |
| Number of chunks | 4–8x more chunks for the same corpus |
| Index size | Proportionally larger |
| Embedding cost (ingestion) | Proportionally higher |
| Vector search latency | Slightly slower (more vectors to search) |
| Context assembly | Need more chunks for same context length; more retrieval calls |

**Effect of larger chunks (512–2048 tokens):**

| Dimension | Effect |
|---|---|
| Embedding quality | Worse: embedding is a blend of multiple topics |
| Retrieval precision | Lower: more irrelevant text per chunk |
| Context per chunk | Higher: LLM has full context |
| Number of chunks | Fewer chunks total |
| LLM prompt length | Longer per retrieved chunk; fewer chunks needed |
| Generation cost | Higher token count per query |
| "Lost in the middle" risk | Higher (larger chunks push key info away from chunk edges) |

**Optimising for a constrained system:**

If *latency* is the primary constraint: use larger chunks (fewer to retrieve, shorter ANN search) with tight post-retrieval compression.

If *cost* is the primary constraint: minimise k (retrieve fewer chunks), use contextual compression to strip irrelevant sentences before passing to the (expensive) LLM.

If *answer quality* is the primary constraint: use the Parent Document Retriever pattern — small chunks for precise retrieval, large parent chunks for rich LLM context.

**Empirical approach:** There is no universal optimal chunk size. The correct answer is to benchmark on your specific corpus and query distribution. Evaluate context precision, context recall, and faithfulness at chunk_size = 128, 256, 512, 1024 and select based on your system's constraints.

---

### Q11. Quiz — Multiple Choice

**You are ingesting a Python codebase (500 `.py` files) into a RAG system for a code-assistance tool. Users will ask questions like "show me how authentication is handled" or "what does the UserService class do?". Which chunking approach will produce the best retrieval results?**

A) Split every file into 512-character chunks using RecursiveCharacterTextSplitter with default separators
B) Use one chunk per file (embed the entire file)
C) Use RecursiveCharacterTextSplitter configured with Python-aware separators (class/function boundaries) and add file path and function name as metadata
D) Use semantic chunking on the raw text of each Python file

**Correct answer: C**

Python-aware splitting respects function and class boundaries — the natural semantic units in code. Adding file path and function name as metadata enables metadata filtering and improves retrieval (the user asking about "UserService" can filter by class name). This is exactly what `RecursiveCharacterTextSplitter.from_language(Language.PYTHON)` is designed for.

- A splits mid-function, creating incoherent code chunks that are syntactically broken and semantically incomplete.
- B creates overly large chunks; a 500-line file produces a diluted embedding that matches many queries vaguely rather than specific queries precisely.
- D (semantic chunking based on sentence embeddings) is designed for prose, not code. Code does not follow sentence structure; the embedding-similarity heuristic for topic changes does not apply to code logic flow.
