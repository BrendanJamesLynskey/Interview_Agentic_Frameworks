# Agentic RAG Patterns

Agentic RAG moves beyond the fixed retrieve-then-generate pipeline. Instead of a single retrieval pass, the system reasons about whether retrieval was successful, decides whether to search again or differently, and adapts its strategy based on intermediate results. These patterns are heavily tested in senior engineering interviews.

---

## Fundamentals

### Q1. What distinguishes "agentic RAG" from standard RAG?

**Answer:**

**Standard RAG** is a fixed, linear pipeline:
```
query -> retrieve -> generate -> answer
```
The pipeline does not evaluate its own outputs. It cannot detect that retrieved documents are irrelevant, that the generated answer is inconsistent with the context, or that the question requires multiple retrieval steps.

**Agentic RAG** introduces a decision layer: the system evaluates intermediate outputs and decides what to do next:

```
query
  |
  v
retrieve
  |
  v
[grade documents] -- are they relevant?
  |           |
  YES         NO
  |           |
generate    [web search fallback / reformulate query]
  |
  v
[grade answer] -- does it answer the question? is it grounded?
  |          |
  YES        NO
  |          |
return    [regenerate / retrieve more]
```

**The key property of agentic RAG:** the system has *conditionals* — execution paths that depend on evaluated quality signals. This requires:
1. A grading/evaluation mechanism (usually an LLM judge or structured output from an LLM)
2. An orchestration layer that routes between paths based on grades (LangGraph, LangChain agents, or custom state machines)

**Why this matters in interviews:** Understanding where standard RAG fails and why agentic patterns are needed demonstrates architectural maturity. Be prepared to describe the failure modes that motivate each pattern.

---

### Q2. Explain query rewriting for RAG. Why can a user's raw query perform poorly in retrieval?

**Answer:**

**Why raw queries underperform:**

1. **Vague or ambiguous queries:** "How does it work?" — no clear subject for embedding.
2. **Colloquial language vs. technical documents:** User asks "how do I stop getting logged out?" but the document says "session timeout configuration". Different vocabulary, similar meaning.
3. **Short queries lack context:** "Python GIL" matches too broadly across the corpus.
4. **Conversational follow-ups:** In a multi-turn chat, "What about the second method?" requires knowing what was discussed in previous turns.

**Query rewriting strategies:**

**Step-back prompting:** Before answering the specific question, generate a more general question that retrieves relevant background knowledge:
```
Original: "What is the syntax for a Python dataclass with post-init validation?"
Step-back: "How do Python dataclasses work?"
Retrieve using step-back query, then answer the specific question
```

**Query expansion:** Generate multiple related queries and retrieve for all of them:
```
Original: "session timeout configuration"
Expanded: [
  "session timeout configuration",
  "user authentication session duration",
  "automatic logout after inactivity",
  "how to set session expiry"
]
Retrieve for each, merge with RRF
```

**Conversational rewriting:** Inject chat history to make the query standalone:
```python
# LangChain: create_history_aware_retriever
# Reformulates "What about the second method?" into
# "What is the second method for configuring session timeouts?"
```

**HyDE (Hypothetical Document Embeddings):** Generate a hypothetical answer and embed that instead of the query (covered in retrieval_augmented_generation.md).

---

### Q3. Describe the Corrective RAG (CRAG) pattern at a high level.

**Answer:**

**Corrective RAG** (Yan et al., 2024) introduces a corrective step after retrieval: before generating an answer, the system evaluates whether the retrieved documents are actually relevant to the query. If they are not, it falls back to an alternative knowledge source (typically web search) rather than generating from irrelevant context.

**Three-state evaluation:**
- **Correct:** At least one retrieved document is highly relevant → proceed to generate
- **Incorrect:** No retrieved documents are relevant → discard all, use web search
- **Ambiguous:** Documents are partially relevant → refine the query and retrieve again, supplement with web search

**Flow:**
```
query
  |
  v
[Vector retrieval] -> documents
  |
  v
[Relevance grader] (LLM with structured output: "yes"/"no"/"ambiguous" per document)
  |
  +-- CORRECT -----> [Refine docs] -> [Generate]
  |
  +-- INCORRECT ---> [Web search] -> [Generate from web results]
  |
  +-- AMBIGUOUS ---> [Rewrite query] -> [Web search to supplement] -> [Generate]
```

**The key insight:** It is better to admit that local retrieval failed and search the web than to generate an answer from irrelevant context. Generating from irrelevant context produces confident-sounding hallucinations.

**Implementation requirement:** A grading LLM that can evaluate per-document relevance. This is typically a cheap LLM call (GPT-3.5-turbo or GPT-4o-mini) with a structured output schema.

---

### Q4. Quiz — Multiple Choice

**In a standard RAG pipeline, a user asks "What is the Q4 2024 revenue for ACME Corp?". The system retrieves documents about ACME Corp's Q3 2024 earnings and generates an answer with Q3 figures while saying "Q4 revenue was...". What failure mode is this and which agentic RAG pattern most directly prevents it?**

A) This is a chunking failure; semantic chunking would prevent it
B) This is a faithfulness failure where the model ignores context; self-RAG with a hallucination grader most directly prevents it
C) This is a retrieval miss; CRAG with a relevance grader would detect that Q3 documents are not relevant to a Q4 query
D) This is an embedding failure; switching to a better embedding model would prevent it

**Correct answer: C**

The retrieved documents are Q3 documents — they are factually about ACME Corp but do not contain Q4 data. A CRAG relevance grader would detect this mismatch (Q4 query, Q3 documents) and trigger the fallback path (web search or return "information not available") rather than allowing generation from wrong-period documents.

- B (self-RAG hallucination grader) would catch the model inventing Q4 figures, but by that point the wrong generation has already occurred. CRAG prevents generation from wrong context upfront.
- A (chunking) and D (embedding model) are upstream issues that would improve retrieval quality but cannot guarantee the right temporal document is always retrieved.

---

## Intermediate

### Q5. Explain the Self-RAG pattern in detail. What grading steps does it introduce and what loop does it create?

**Answer:**

**Self-RAG** (Asai et al., 2023) makes the generation model itself responsible for evaluating retrieval utility and output quality. Rather than a fixed retrieve-then-generate flow, Self-RAG uses *reflection tokens* to decide at each step whether to retrieve, whether retrieved context was useful, and whether the generated output is grounded and relevant.

**The four grading steps:**

**1. Retrieve decision:** Should retrieval even be used for this query?
- Some queries (factual, date-sensitive) benefit from retrieval
- Some queries (general reasoning, code generation from description) may not need retrieval
- An LLM classifier decides: `retrieve = "yes" | "no"`

**2. ISREL — Is Retrieved Document Relevant?**
- After retrieval, grade each document: `isrel = "relevant" | "partially_relevant" | "irrelevant"`
- Filter out irrelevant documents before generation

**3. ISSUP — Is the Generated Answer Supported by the Context?**
- After generating a passage, grade whether each claim in the passage is supported by the retrieved documents
- `issup = "fully_supported" | "partially_supported" | "not_supported"`
- If not supported: re-generate or mark the answer as uncertain

**4. ISUSE — Is the Answer Useful / Does it Address the Question?**
- Grade the final answer for relevance to the original question
- `isuse = score 1–5`
- If low: retrieve more documents and try again

**The loop:**
```
query
  |
  v
[Retrieve decision] -> no -> [Generate directly]
        |
        yes
        |
        v
[Retrieve documents]
        |
        v
[ISREL grader] -> filter irrelevant docs
        |
        v
[Generate answer segments]
        |
        v
[ISSUP grader] -> claims not supported? -> regenerate segment
        |
        v
[ISUSE grader] -> answer not useful? -> retrieve more, loop
        |
        v
Final answer
```

**Key difference from CRAG:** Self-RAG evaluates the *output* (hallucination check) as well as the *input* (document relevance). CRAG only evaluates document relevance before generation. Self-RAG catches cases where the model was given good context but still generated unsupported claims.

---

### Q6. How does Adaptive RAG decide which retrieval strategy to use, and what are the routing options?

**Answer:**

**Adaptive RAG** (Jeong et al., 2024) classifies each incoming query and routes it to the most appropriate strategy, rather than applying the same pipeline to every query.

**Query classifier:** A lightweight model (or an LLM with a structured output schema) categorises the query:

```python
class QueryType(str, Enum):
    SIMPLE_FACTUAL = "simple"      # Direct answer available in LLM memory
    KNOWLEDGE_BASE = "rag"          # Answer in the indexed documents
    CURRENT_EVENTS = "web_search"   # Requires fresh information
    MULTI_HOP = "iterative_rag"     # Requires multiple retrieval steps
```

**Routing logic:**
```
"What is the capital of France?"
    -> SIMPLE_FACTUAL -> answer directly from LLM (no retrieval)

"What does section 4.2 of our employee handbook say about remote work?"
    -> KNOWLEDGE_BASE -> single-pass RAG against internal docs

"What were the major AI releases announced this week?"
    -> CURRENT_EVENTS -> web search (Tavily, SerpAPI)

"How did the compensation policy change compare to what was proposed in Q2 2023?"
    -> MULTI_HOP -> retrieve policy change doc + retrieve Q2 2023 proposal, compare
```

**Benefits:**
- Avoids unnecessary retrieval overhead for questions the LLM can answer directly
- Avoids retrieving from a stale local index for time-sensitive questions
- Handles multi-hop questions that single-pass RAG fails on

**Implementation considerations:**
- The classifier must be fast (it adds latency before any retrieval)
- Classification errors are costly: routing a knowledge-base question to "direct answer" causes hallucination
- In practice, the classifier is often a few-shot prompted LLM with a structured output schema

---

### Q7. What is multi-step retrieval / iterative RAG and when is a single retrieval pass insufficient?

**Answer:**

**When single-pass RAG fails:**

**Multi-hop questions:** "What is the relationship between the technology mentioned in the 2023 partnership agreement and the product roadmap for 2025?"
- Step 1: Retrieve 2023 partnership agreement → find the technology name
- Step 2: Use that technology name to retrieve from the 2025 roadmap → find the relationship
- Neither step can be done without the result of the previous step

**Subquestion decomposition:**
Complex questions can be broken into sub-questions, each requiring its own retrieval:
```
"Compare the authentication approach in our Python SDK with our Java SDK"
    |
    +-- Sub-question 1: "Python SDK authentication approach" -> retrieve
    +-- Sub-question 2: "Java SDK authentication approach" -> retrieve
    +-- Synthesis: "Compare these two approaches"
```

**Query decomposition strategies:**

**Sequential decomposition:** Execute sub-queries in order, using previous answers to inform the next query.
```
Q: "What is the CEO's stated position on the technology mentioned in the 2024 investor letter?"
Step 1: Retrieve 2024 investor letter -> extract: "technology = quantum computing"
Step 2: Retrieve CEO statements about quantum computing
```

**Parallel decomposition:** Identify independent sub-queries and execute simultaneously:
```
Q: "Compare revenue and employee count trends at our main competitors"
Parallel: ["Competitor A revenue trends", "Competitor B revenue trends",
           "Competitor A employee count", "Competitor B employee count"]
```

**LangGraph implementation pattern:**
```python
# State carries retrieved_context that accumulates across steps
class RAGState(TypedDict):
    question: str
    sub_questions: list[str]
    context: list[str]       # grows with each retrieval step
    answer: str

# Graph: decompose -> [retrieve_1 || retrieve_2 || ...] -> synthesise
```

---

### Q8. Quiz — Multiple Choice

**A user asks: "Based on the contract signed with Vendor X, what is the penalty for missing SLAs, and how does this compare to the penalty terms that were proposed in the original RFP?" This requires retrieving two separate documents. Which agentic RAG pattern handles this correctly?**

A) Corrective RAG — it will detect the first retrieval is insufficient and fall back to web search
B) Self-RAG — it will grade whether each retrieved document is relevant
C) Multi-step / iterative RAG with query decomposition — the question is broken into two sub-questions, each with its own retrieval pass
D) HyDE — generating a hypothetical answer will improve the embedding for a single retrieval pass

**Correct answer: C**

This is a two-hop question requiring retrieval from two distinct source documents: the signed contract and the original RFP. Query decomposition correctly identifies "penalty in signed contract" and "penalty in original RFP" as two independent sub-queries, each with its own retrieval pass.

- A (CRAG) detects retrieval failure and falls back to web search — it does not decompose into multiple sub-retrievals. The signed contract may be retrieved correctly; CRAG would not know to also retrieve the RFP.
- B (self-RAG) evaluates output quality but does not decompose the question into multiple retrieval steps.
- D (HyDE) improves single-query embedding quality but still performs only one retrieval pass.

---

## Advanced

### Q9. Design a complete agentic RAG architecture for a customer support system that handles three question types: account-specific (requires database lookup), policy-based (requires document retrieval), and general product questions (LLM can answer directly).

**Answer:**

**Requirements:**
- Route correctly between three knowledge sources
- Gracefully handle ambiguous queries that span categories
- Cite sources for policy-based answers
- Handle cases where retrieval fails or returns insufficient information

**Architecture:**

```
User query
    |
    v
[1. Intent Classifier] (LLM, structured output)
    |
    +-- "account" -------> [2a. Customer DB Lookup Tool]
    |                           - SQL query for account data
    |                           - Returns structured data
    |
    +-- "policy" --------> [2b. Policy RAG Pipeline]
    |                           - Self-query: extract product/topic filters
    |                           - Hybrid retrieval + reranking
    |                           - Returns cited chunks
    |
    +-- "product" -------> [2c. Direct LLM Generation]
    |                           - No retrieval needed
    |                           - Answer from model's knowledge
    |
    +-- "ambiguous" -----> [2d. Multi-source Retrieval]
                                - Parallel: DB lookup + policy retrieval
                                - Synthesise

[3. CRAG Relevance Check] (for paths 2b and 2d only)
    - Grade retrieved docs for relevance
    - If irrelevant: escalate to human agent OR return "I need to look into this further"
    - (Do not web search customer policy questions — accuracy critical)

[4. Answer Generator]
    - Receives context from the appropriate path
    - Generates answer with citations (for policy path)
    - Applies guardrails: do not speculate on account status; do not invent policy

[5. Self-RAG Output Grader]
    - ISSUP: is the answer supported by retrieved context?
    - If not: flag for human review, do not return to customer
    - ISUSE: does the answer address the question?
    - If low score: trigger fallback to human agent
```

**Key design decisions and justifications:**

1. **No web search fallback:** Customer support requires authoritative answers from verified sources. Web search might return incorrect third-party information about the company's policies.

2. **CRAG before generation, Self-RAG after generation:** CRAG prevents generating from wrong context (wrong product policy). Self-RAG catches hallucination even when context looks relevant.

3. **Human escalation as the fallback (not web search):** For account-specific or policy questions that the system cannot answer confidently, escalating to a human is safer than guessing. The system should know the boundaries of its confidence.

4. **Structured citations:** Policy answers must cite the specific document and section. This allows customers to verify and supports auditability/compliance.

---

### Q10. Explain the RAG-Fusion pattern. How does it improve over standard multi-query retrieval?

**Answer:**

**Standard multi-query retrieval:**
1. Generate N alternative phrasings of the user query
2. Retrieve top-k documents for each phrasing
3. Take the union of all results (or simply concatenate them)

**Problem with naive union:** You may end up with 5 * top-10 = 50 documents, many redundant, with no principled ranking. The LLM receives too much context.

**RAG-Fusion** (Raudaschl, 2023):
1. Generate N alternative phrasings using an LLM
2. Retrieve top-k documents for each phrasing independently
3. Apply Reciprocal Rank Fusion across all N ranked lists to produce a single merged ranking
4. Take the top-k from the merged ranking

```python
def rag_fusion(
    query: str,
    vectorstore,
    n_queries: int = 4,
    k_per_query: int = 10,
    final_k: int = 5
) -> list[Document]:
    # Step 1: generate alternative queries
    alternative_queries = generate_queries(query, n=n_queries)
    all_queries = [query] + alternative_queries

    # Step 2: retrieve for each query
    all_ranked_results: list[list[Document]] = []
    for q in all_queries:
        results = vectorstore.similarity_search(q, k=k_per_query)
        all_ranked_results.append(results)

    # Step 3: RRF merge
    scores: dict[str, float] = {}
    doc_map: dict[str, Document] = {}
    for ranked_list in all_ranked_results:
        for rank, doc in enumerate(ranked_list):
            doc_id = doc.metadata["id"]
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (60 + rank + 1)
            doc_map[doc_id] = doc

    # Step 4: return top final_k
    sorted_ids = sorted(scores, key=lambda x: scores[x], reverse=True)
    return [doc_map[did] for did in sorted_ids[:final_k]]
```

**Why RAG-Fusion outperforms naive union:**
- RRF consistently surfaces documents that score well across multiple query phrasings — these documents are robustly relevant, not just a lucky match for one specific phrasing
- The final ranking is principled, not arbitrary
- Documents that appear in only one query's results (likely noise) are ranked lower

**Cost:** N+1 embedding calls (for alternative queries) + N * k retrieval calls. The RRF step is pure computation, negligible cost.

---

### Q11. Quiz — Multiple Choice

**You are implementing adaptive RAG. Your query classifier routes the question "What is 2 + 2?" to the "knowledge_base" path because it contains a number, causing unnecessary retrieval latency. What is the most principled fix?**

A) Add "2 + 2" to the vector store so retrieval will find it quickly
B) Retrain or fine-tune the query classifier on a labelled dataset that includes simple factual and arithmetic queries labelled as "direct_answer"
C) Add a post-retrieval CRAG step that will detect the retrieved documents are irrelevant to arithmetic
D) Increase the retrieval timeout threshold

**Correct answer: B**

The classifier is miscategorising simple/arithmetic queries as knowledge-base queries. The fix is to improve the classifier: add representative examples of "direct_answer" queries (arithmetic, general knowledge, conversational) to its training data or few-shot examples. This addresses the root cause.

- A is absurd in principle and does not scale to all possible simple queries.
- C would eventually catch the error but wastes retrieval latency and compute before doing so. It is a downstream bandage, not a root-cause fix.
- D does not change the routing decision; it just changes how long the system waits for a retrieval result.
