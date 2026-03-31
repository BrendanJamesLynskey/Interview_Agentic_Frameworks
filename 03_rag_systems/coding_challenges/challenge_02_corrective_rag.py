"""
Challenge 02: Corrective RAG (CRAG) with LangGraph
====================================================
Implement the Corrective RAG pattern using LangGraph.

Pipeline:
  1. Retrieve documents from a vector store
  2. Grade each document's relevance to the query
  3. Decision:
     - If at least one document is relevant -> generate answer
     - If all documents are irrelevant -> fall back to "web search"
     - If results are ambiguous -> rewrite query and search web to supplement
  4. Generate final answer from filtered/supplemented context

Key concepts demonstrated:
- Conditional graph edges (branching based on graded output)
- Structured LLM output (Pydantic schema for grade decisions)
- State management across graph nodes
- Mock tool pattern for standalone execution

Reference: Yan et al. (2024) "Corrective Retrieval Augmented Generation"

Interview talking points:
- Why grading documents before generation prevents confident hallucinations
- The three-way decision (correct/incorrect/ambiguous) and its trade-offs
- How the grader prompt affects false positive/negative rates
- Cost implications: grading adds N LLM calls (one per retrieved document)
"""

from __future__ import annotations

import random
from typing import Any, Literal

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.pydantic_v1 import BaseModel, Field
from typing_extensions import TypedDict

from langgraph.graph import END, StateGraph


# ---------------------------------------------------------------------------
# State definition
# ---------------------------------------------------------------------------

class CRAGState(TypedDict):
    """
    Shared state passed between all nodes in the CRAG graph.

    Notes on design:
    - documents: populated by retrieval, filtered/replaced by the grader decision
    - generation: final answer, populated in the last step
    - web_search_needed: flag set by the grader to trigger the web search path
    - rewritten_query: set when the grader decides "ambiguous" and rewrites the query
    """
    question: str
    documents: list[Document]         # retrieved (and potentially filtered) docs
    graded_documents: list[Document]  # only relevant docs, after grading
    generation: str                   # final answer
    web_search_needed: bool           # flag: should we use web search?
    rewritten_query: str              # rewritten query for supplementary search
    grade_summary: str                # human-readable summary of grading outcome


# ---------------------------------------------------------------------------
# Pydantic schemas for structured LLM outputs
# ---------------------------------------------------------------------------

class RelevanceGrade(BaseModel):
    """Grade for a single document's relevance to a query."""
    binary_score: Literal["yes", "no"] = Field(
        description="'yes' if the document is relevant to the question, 'no' otherwise"
    )
    reasoning: str = Field(
        description="Brief explanation of why the document is or is not relevant"
    )


class GradingSummary(BaseModel):
    """Overall summary after grading all retrieved documents."""
    decision: Literal["correct", "incorrect", "ambiguous"] = Field(
        description=(
            "'correct' if at least half the docs are relevant, "
            "'incorrect' if none are relevant, "
            "'ambiguous' if some are relevant but supplementary search would help"
        )
    )
    relevant_doc_count: int
    total_doc_count: int


# ---------------------------------------------------------------------------
# Mock components
# ---------------------------------------------------------------------------

# Mock knowledge base: documents that exist in our index
MOCK_KNOWLEDGE_BASE = [
    Document(
        page_content=(
            "LangGraph is a library for building stateful, multi-actor applications "
            "with LLMs. It extends LangChain with the ability to define graph-based "
            "execution flows where nodes are Python functions and edges determine "
            "routing between nodes. LangGraph supports conditional edges, cycles, "
            "and persistent state via checkpointers."
        ),
        metadata={"source": "langgraph_docs.txt", "relevance_keywords": ["langgraph", "graph", "langchain"]},
    ),
    Document(
        page_content=(
            "Corrective RAG (CRAG) improves standard RAG by adding a document grading "
            "step before generation. After retrieval, each document is evaluated for "
            "relevance to the query. If documents are deemed irrelevant, the system "
            "falls back to web search rather than generating from poor context."
        ),
        metadata={"source": "crag_paper.txt", "relevance_keywords": ["crag", "corrective", "rag", "grading"]},
    ),
    Document(
        page_content=(
            "Python asyncio enables concurrent execution of I/O-bound tasks. "
            "The event loop runs coroutines defined with async/await syntax. "
            "Key primitives include asyncio.gather() for parallel execution and "
            "asyncio.Queue for producer-consumer patterns."
        ),
        metadata={"source": "python_asyncio.txt", "relevance_keywords": ["python", "asyncio", "concurrent"]},
    ),
    Document(
        page_content=(
            "FAISS (Facebook AI Similarity Search) is a library for efficient "
            "similarity search over dense vectors. It supports exact search (flat "
            "index) and approximate search (IVF, HNSW). FAISS is the standard "
            "choice for in-memory vector search in RAG prototypes."
        ),
        metadata={"source": "faiss_overview.txt", "relevance_keywords": ["faiss", "vector", "search", "index"]},
    ),
]


class MockVectorStore:
    """Simple mock vector store using keyword-based similarity."""

    def __init__(self, documents: list[Document]) -> None:
        self._documents = documents

    def similarity_search(self, query: str, k: int = 4) -> list[Document]:
        """Return documents sorted by keyword overlap with query."""
        query_words = set(query.lower().split())
        scored = []
        for doc in self._documents:
            keywords = set(doc.metadata.get("relevance_keywords", []))
            overlap = len(query_words & keywords)
            # Add some noise to simulate approximate retrieval
            score = overlap + random.uniform(0, 0.5)
            scored.append((score, doc))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [doc for _, doc in scored[:k]]


class MockLLMGrader:
    """
    Mock LLM that grades document relevance.

    In production:
        from langchain_openai import ChatOpenAI
        grader_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        grader = grader_llm.with_structured_output(RelevanceGrade)
    """

    def grade_document(self, question: str, document: Document) -> RelevanceGrade:
        """Grade a document's relevance to a question."""
        question_lower = question.lower()
        doc_lower = document.page_content.lower()
        keywords = document.metadata.get("relevance_keywords", [])

        # Simple keyword matching as proxy for semantic relevance
        is_relevant = any(kw in question_lower for kw in keywords)

        return RelevanceGrade(
            binary_score="yes" if is_relevant else "no",
            reasoning=(
                f"Document contains keywords {keywords}. "
                f"Query contains matching terms: {is_relevant}"
            ),
        )

    def rewrite_query(self, question: str) -> str:
        """Rewrite a query to improve web search results."""
        # In production, an LLM would rephrase this more intelligently
        return f"Explain in detail: {question} — including recent developments"


class MockWebSearchTool:
    """
    Mock web search that returns canned results.

    In production:
        from langchain_community.tools.tavily_search import TavilySearchResults
        web_search = TavilySearchResults(max_results=3)
    """

    def search(self, query: str) -> list[Document]:
        """Return mock web search results for any query."""
        return [
            Document(
                page_content=(
                    f"Web search result for '{query}': This is a comprehensive "
                    "explanation retrieved from the web. It covers the topic in detail "
                    "and provides up-to-date information that may not be in the local "
                    "knowledge base. Key points: (1) the concept was introduced in 2023, "
                    "(2) it has been widely adopted in production systems, "
                    "(3) best practices continue to evolve."
                ),
                metadata={"source": "web_search", "url": "https://example.com/result"},
            )
        ]


class MockAnswerLLM:
    """
    Mock answer generator.

    In production:
        from langchain_openai import ChatOpenAI
        answer_llm = ChatOpenAI(model="gpt-4o", temperature=0)
    """

    def generate(self, question: str, context_docs: list[Document]) -> str:
        context = "\n\n".join(d.page_content[:300] for d in context_docs)
        sources = [d.metadata.get("source", "unknown") for d in context_docs]
        return (
            f"[Mock Answer] Based on {len(context_docs)} document(s) "
            f"(sources: {sources}), here is the answer to '{question}': "
            f"The context indicates: {context[:200]}..."
        )


# ---------------------------------------------------------------------------
# Graph node functions
# ---------------------------------------------------------------------------

def retrieve_node(state: CRAGState) -> dict:
    """
    Node 1: Retrieve documents from the vector store.

    Populates state["documents"] with top-k results.
    """
    print(f"\n[Node: retrieve] Retrieving for query: '{state['question']}'")
    vector_store = MockVectorStore(MOCK_KNOWLEDGE_BASE)
    docs = vector_store.similarity_search(state["question"], k=4)
    print(f"[Node: retrieve] Retrieved {len(docs)} documents")
    for i, doc in enumerate(docs):
        print(f"  [{i+1}] {doc.metadata['source']}")
    return {"documents": docs}


def grade_documents_node(state: CRAGState) -> dict:
    """
    Node 2: Grade each retrieved document for relevance to the query.

    This is the core of CRAG. The grader evaluates each document independently.
    The overall decision (correct/incorrect/ambiguous) determines the routing.

    Cost note: This node makes N LLM calls (one per document). For k=4, that is
    4 cheap LLM calls (using a small model like gpt-4o-mini) before the expensive
    generation call.
    """
    print(f"\n[Node: grade_documents] Grading {len(state['documents'])} documents")
    grader = MockLLMGrader()

    relevant_docs = []
    irrelevant_docs = []

    for doc in state["documents"]:
        grade = grader.grade_document(state["question"], doc)
        print(f"  [{doc.metadata['source']}] -> {grade.binary_score}: {grade.reasoning}")
        if grade.binary_score == "yes":
            relevant_docs.append(doc)
        else:
            irrelevant_docs.append(doc)

    # Determine overall decision
    total = len(state["documents"])
    relevant_count = len(relevant_docs)

    if relevant_count == 0:
        decision = "incorrect"
    elif relevant_count == total:
        decision = "correct"
    else:
        decision = "ambiguous"  # some relevant, some not

    summary = (
        f"Grading complete: {relevant_count}/{total} documents relevant. "
        f"Decision: {decision}"
    )
    print(f"\n[Node: grade_documents] {summary}")

    # Set web_search_needed flag based on decision
    web_search_needed = decision in ("incorrect", "ambiguous")

    # For "incorrect", discard all retrieved docs (they are all useless)
    # For "ambiguous", keep the relevant ones and supplement with web search
    # For "correct", use only the relevant docs
    docs_to_keep = relevant_docs if decision in ("correct", "ambiguous") else []

    # If rewriting for web search, do it here
    rewritten_query = state["question"]
    if web_search_needed:
        rewritten_query = grader.rewrite_query(state["question"])
        print(f"[Node: grade_documents] Rewritten query: '{rewritten_query}'")

    return {
        "graded_documents": docs_to_keep,
        "web_search_needed": web_search_needed,
        "rewritten_query": rewritten_query,
        "grade_summary": summary,
    }


def web_search_node(state: CRAGState) -> dict:
    """
    Node 3a: Perform web search as a fallback when local retrieval fails.

    This node runs only when the grader determined that local documents
    are insufficient (incorrect or ambiguous).

    Web search supplements (ambiguous) or replaces (incorrect) local docs.
    """
    print(f"\n[Node: web_search] Searching web for: '{state['rewritten_query']}'")
    web_tool = MockWebSearchTool()
    web_results = web_tool.search(state["rewritten_query"])
    print(f"[Node: web_search] Found {len(web_results)} web result(s)")

    # Combine web results with any surviving graded documents
    combined_docs = state["graded_documents"] + web_results
    return {"graded_documents": combined_docs}


def generate_node(state: CRAGState) -> dict:
    """
    Node 4: Generate the final answer from the filtered/supplemented context.

    At this point, state["graded_documents"] contains only relevant documents
    (either from the original retrieval, supplemented by web search, or
    entirely replaced by web search results).

    The LLM is now less likely to hallucinate because irrelevant context
    has been removed.
    """
    docs = state["graded_documents"]
    print(f"\n[Node: generate] Generating answer from {len(docs)} document(s)")

    if not docs:
        generation = (
            "I was unable to find relevant information to answer this question. "
            "Please try rephrasing your query or consult a different source."
        )
    else:
        answer_llm = MockAnswerLLM()
        generation = answer_llm.generate(state["question"], docs)

    print(f"[Node: generate] Answer generated")
    return {"generation": generation}


# ---------------------------------------------------------------------------
# Routing function
# ---------------------------------------------------------------------------

def route_after_grading(state: CRAGState) -> Literal["web_search", "generate"]:
    """
    Conditional edge: decides whether to perform web search or go directly to generation.

    This is the branching logic that makes CRAG "corrective":
    - If local retrieval was sufficient -> generate directly
    - If local retrieval was insufficient -> supplement/replace with web search first

    Called after grade_documents_node completes.
    """
    if state["web_search_needed"]:
        print("[Router] -> web_search (local retrieval insufficient)")
        return "web_search"
    else:
        print("[Router] -> generate (local retrieval sufficient)")
        return "generate"


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

def build_crag_graph() -> Any:
    """
    Assemble the CRAG LangGraph.

    Graph topology:
        retrieve -> grade_documents -> [conditional] -> web_search -> generate
                                                     -> generate (directly)

    The conditional edge implements the CRAG correction step.
    """
    workflow = StateGraph(CRAGState)

    # Add nodes
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("grade_documents", grade_documents_node)
    workflow.add_node("web_search", web_search_node)
    workflow.add_node("generate", generate_node)

    # Set entry point
    workflow.set_entry_point("retrieve")

    # Fixed edges
    workflow.add_edge("retrieve", "grade_documents")
    workflow.add_edge("web_search", "generate")  # after web search, always generate
    workflow.add_edge("generate", END)

    # Conditional edge: branching after grading
    workflow.add_conditional_edges(
        "grade_documents",
        route_after_grading,
        {
            "web_search": "web_search",
            "generate":   "generate",
        },
    )

    return workflow.compile()


# ---------------------------------------------------------------------------
# Main execution
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 70)
    print("Corrective RAG (CRAG) Demo")
    print("=" * 70)

    app = build_crag_graph()

    test_cases = [
        {
            "description": "Query that should be CORRECT (relevant docs in index)",
            "question": "What is LangGraph and how does it extend LangChain?",
        },
        {
            "description": "Query that should be INCORRECT (no relevant docs in index)",
            "question": "What is the current exchange rate between USD and EUR?",
        },
        {
            "description": "Query that should be AMBIGUOUS (partially relevant docs)",
            "question": "What is the best vector search index for rag applications?",
        },
    ]

    for i, test in enumerate(test_cases, 1):
        print(f"\n{'#' * 70}")
        print(f"Test Case {i}: {test['description']}")
        print(f"{'#' * 70}")

        initial_state: CRAGState = {
            "question": test["question"],
            "documents": [],
            "graded_documents": [],
            "generation": "",
            "web_search_needed": False,
            "rewritten_query": "",
            "grade_summary": "",
        }

        # Execute the graph
        final_state = app.invoke(initial_state)

        # Display results
        print(f"\n[RESULT]")
        print(f"  Question:    {final_state['question']}")
        print(f"  Grade:       {final_state['grade_summary']}")
        print(f"  Web search:  {'Yes' if final_state['web_search_needed'] else 'No'}")
        print(f"  Answer:      {final_state['generation'][:200]}...")

    print(f"\n{'=' * 70}")
    print("CRAG Demo Complete")
    print()
    print("Key architecture observations:")
    print("1. Grading happens BEFORE generation — irrelevant context is blocked")
    print("2. The conditional edge implements the core 'corrective' step")
    print("3. Web search supplements (ambiguous) or replaces (incorrect) local retrieval")
    print("4. The grading LLM should be cheap (gpt-4o-mini) — it is called per-document")
    print("5. The generation LLM can be more capable (gpt-4o) — called only once per query")
