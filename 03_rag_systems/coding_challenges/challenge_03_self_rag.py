"""
Challenge 03: Self-RAG with LangGraph
=======================================
Implement the Self-RAG pattern using LangGraph.

Self-RAG (Asai et al., 2023) introduces four reflection steps:

1. RETRIEVE DECISION: Should retrieval even be used for this query?
   -> Some queries can be answered from LLM knowledge directly (no retrieval needed)
   -> Some queries require factual retrieval

2. ISREL (Is Retrieved Document Relevant?):
   -> After retrieval, grade each document for relevance to the query
   -> Filter out irrelevant documents before generation

3. ISSUP (Is the Generated Answer Supported by the Context?):
   -> After generation, grade whether each claim is grounded in the retrieved context
   -> If not supported: regenerate (up to max_retries times)

4. ISUSE (Is the Answer Useful?):
   -> Does the answer actually address the user's question?
   -> If not useful: retrieve more documents and try again

Key difference from CRAG:
- CRAG checks documents BEFORE generation (pre-generation filtering)
- Self-RAG also checks the OUTPUT after generation (post-generation hallucination check)
- Self-RAG can decide to skip retrieval entirely for certain query types

Interview talking points:
- The four grading steps and what each catches
- Why ISSUP is the most important for reducing hallucination
- How the retry loop is bounded (max_retries state counter)
- The retrieve-or-not decision and when it fires
- Cost implications: up to 4 additional LLM calls per query
"""

from __future__ import annotations

import random
from typing import Any, Literal

from langchain_core.documents import Document
from langchain_core.pydantic_v1 import BaseModel, Field
from typing_extensions import TypedDict

from langgraph.graph import END, StateGraph


# ---------------------------------------------------------------------------
# State definition
# ---------------------------------------------------------------------------

class SelfRAGState(TypedDict):
    """
    Shared state for the Self-RAG graph.

    Fields accumulate across nodes:
    - documents: retrieved docs, filtered by ISREL grader
    - generation: the current generated answer (may be rewritten if ISSUP fails)
    - retrieve_decision: "yes" or "no" from the retrieve decision node
    - isrel_passed: True if at least some retrieved docs are relevant
    - issup_score: "fully_supported" | "partially_supported" | "not_supported"
    - isuse_score: int 1-5, how useful the answer is
    - retry_count: tracks how many regeneration attempts have occurred
    - final_answer: the approved answer returned to the user
    """
    question: str
    documents: list[Document]
    generation: str
    retrieve_decision: str           # "yes" or "no"
    isrel_passed: bool               # True = at least one doc is relevant
    issup_score: str                 # support grade for current generation
    isuse_score: int                 # usefulness score 1-5
    retry_count: int                 # bounded retry counter
    final_answer: str


# Retry budget: max number of times to regenerate before giving up
MAX_RETRIES = 2


# ---------------------------------------------------------------------------
# Pydantic schemas for structured LLM outputs
# ---------------------------------------------------------------------------

class RetrieveDecision(BaseModel):
    """Should retrieval be used for this query?"""
    should_retrieve: Literal["yes", "no"] = Field(
        description=(
            "'yes' if the question requires factual retrieval from a knowledge base. "
            "'no' if the question can be answered from general knowledge (e.g., math, "
            "definitions, code generation from description)."
        )
    )
    reasoning: str


class IsRelGrade(BaseModel):
    """Relevance grade for a single retrieved document."""
    binary_score: Literal["yes", "no"]
    reasoning: str


class IsSupGrade(BaseModel):
    """
    Is the generated answer supported by the retrieved context?
    The most important grader — directly addresses hallucination.
    """
    support_level: Literal["fully_supported", "partially_supported", "not_supported"] = Field(
        description=(
            "'fully_supported': all claims in the answer can be traced to the context. "
            "'partially_supported': most claims are grounded, some may be inferred. "
            "'not_supported': the answer contains claims not in the provided context."
        )
    )
    unsupported_claims: list[str] = Field(
        description="List of specific claims in the answer not supported by the context",
        default_factory=list,
    )


class IsUseGrade(BaseModel):
    """Does the answer actually address the user's question?"""
    usefulness_score: int = Field(
        description="Score 1-5: 5=fully addresses question, 1=does not address question at all",
        ge=1,
        le=5,
    )
    reasoning: str


# ---------------------------------------------------------------------------
# Mock components
# ---------------------------------------------------------------------------

MOCK_KNOWLEDGE_BASE = [
    Document(
        page_content=(
            "Self-RAG is a framework that teaches language models to retrieve, "
            "generate, and critique their own outputs. It uses special reflection "
            "tokens (ISREL, ISSUP, ISUSE) to control the generation process. "
            "Unlike standard RAG, Self-RAG decides on a per-instance basis whether "
            "retrieval is beneficial."
        ),
        metadata={"source": "self_rag_paper.txt", "keywords": ["self-rag", "retrieval", "generation"]},
    ),
    Document(
        page_content=(
            "Hallucination in LLMs refers to the generation of factually incorrect "
            "or fabricated information. It is a major challenge in production AI systems. "
            "Grounding techniques like RAG, CRAG, and Self-RAG aim to reduce hallucination "
            "by constraining the model to generate only claims supported by retrieved evidence."
        ),
        metadata={"source": "hallucination_survey.txt", "keywords": ["hallucination", "grounding", "rag"]},
    ),
    Document(
        page_content=(
            "LangGraph enables building stateful, multi-step LLM applications as graphs. "
            "Nodes are Python functions that read and write to a shared TypedDict state. "
            "Conditional edges implement branching logic. Cycles are supported, enabling "
            "retry and correction loops — essential for patterns like Self-RAG and CRAG."
        ),
        metadata={"source": "langgraph_docs.txt", "keywords": ["langgraph", "graph", "state"]},
    ),
    Document(
        page_content=(
            "The capital of Australia is Canberra. Despite Sydney and Melbourne being "
            "larger cities, Canberra was purpose-built to serve as the federal capital. "
            "It was chosen as a compromise between the rival claims of Sydney and Melbourne."
        ),
        metadata={"source": "geography.txt", "keywords": ["australia", "capital", "canberra"]},
    ),
]


class MockVectorStore:
    def similarity_search(self, query: str, k: int = 3) -> list[Document]:
        query_words = set(query.lower().split())
        scored = []
        for doc in MOCK_KNOWLEDGE_BASE:
            keywords = set(doc.metadata.get("keywords", []))
            overlap = len(query_words & keywords) + random.uniform(0, 0.3)
            scored.append((overlap, doc))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [doc for _, doc in scored[:k]]


class MockSelfRAGLLM:
    """
    Mock LLM that simulates all four Self-RAG grading steps.

    In production, each grader would be:
        grader_llm = ChatOpenAI(model="gpt-4o-mini").with_structured_output(GradeSchema)
    """

    def decide_retrieve(self, question: str) -> RetrieveDecision:
        """Step 1: Should we retrieve for this query?"""
        # Heuristic: factual questions need retrieval; math/code may not
        factual_indicators = ["what is", "who is", "when did", "how does", "explain"]
        needs_retrieval = any(ind in question.lower() for ind in factual_indicators)
        return RetrieveDecision(
            should_retrieve="yes" if needs_retrieval else "no",
            reasoning=f"Question appears {'factual' if needs_retrieval else 'computational/general'}",
        )

    def grade_relevance(self, question: str, doc: Document) -> IsRelGrade:
        """Step 2 (ISREL): Is this document relevant to the question?"""
        question_words = set(question.lower().split())
        keywords = set(doc.metadata.get("keywords", []))
        relevant = bool(question_words & keywords)
        return IsRelGrade(
            binary_score="yes" if relevant else "no",
            reasoning=f"Keyword overlap: {question_words & keywords}",
        )

    def generate_answer(self, question: str, docs: list[Document]) -> str:
        """Generate an answer grounded in the provided documents."""
        if not docs:
            return f"I cannot find specific information about '{question}' in my knowledge base."
        context_preview = docs[0].page_content[:200]
        return (
            f"Based on the retrieved information: {context_preview}... "
            f"This directly addresses your question about '{question}'."
        )

    def grade_support(self, answer: str, docs: list[Document]) -> IsSupGrade:
        """
        Step 3 (ISSUP): Is the answer supported by the retrieved context?

        This is the hallucination checker. In production, this would extract
        claims from the answer and verify each against the context.
        """
        if not docs:
            return IsSupGrade(
                support_level="not_supported",
                unsupported_claims=["No context documents available"],
            )

        context = " ".join(d.page_content.lower() for d in docs)

        # Simple heuristic: does the answer reference words from the context?
        answer_words = set(answer.lower().split())
        context_words = set(context.split())
        overlap_ratio = len(answer_words & context_words) / max(len(answer_words), 1)

        if overlap_ratio > 0.3:
            return IsSupGrade(support_level="fully_supported", unsupported_claims=[])
        elif overlap_ratio > 0.15:
            return IsSupGrade(
                support_level="partially_supported",
                unsupported_claims=["Some claims require additional verification"],
            )
        else:
            return IsSupGrade(
                support_level="not_supported",
                unsupported_claims=["Answer appears to draw on knowledge outside the retrieved context"],
            )

    def grade_usefulness(self, question: str, answer: str) -> IsUseGrade:
        """Step 4 (ISUSE): Does the answer actually address the question?"""
        # Heuristic: does the answer mention words from the question?
        q_words = set(question.lower().replace("?", "").split())
        a_words = set(answer.lower().split())
        overlap = len(q_words & a_words) / max(len(q_words), 1)

        score = min(5, max(1, int(overlap * 10)))
        return IsUseGrade(
            usefulness_score=score,
            reasoning=f"Question-answer term overlap: {overlap:.2f}",
        )


# ---------------------------------------------------------------------------
# Graph node functions
# ---------------------------------------------------------------------------

def decide_retrieve_node(state: SelfRAGState) -> dict:
    """
    Node 1: Decide whether retrieval is needed for this query.

    Self-RAG's first reflection step. If retrieval is not needed,
    the graph skips directly to generation without any retrieval overhead.
    """
    print(f"\n[Node: decide_retrieve] Question: '{state['question']}'")
    llm = MockSelfRAGLLM()
    decision = llm.decide_retrieve(state["question"])
    print(f"[Node: decide_retrieve] Decision: {decision.should_retrieve} ({decision.reasoning})")
    return {"retrieve_decision": decision.should_retrieve}


def retrieve_node(state: SelfRAGState) -> dict:
    """Node 2: Retrieve documents (only runs if retrieve_decision == 'yes')."""
    print(f"\n[Node: retrieve] Retrieving documents for: '{state['question']}'")
    vs = MockVectorStore()
    docs = vs.similarity_search(state["question"], k=3)
    print(f"[Node: retrieve] Retrieved {len(docs)} documents")
    return {"documents": docs}


def grade_documents_node(state: SelfRAGState) -> dict:
    """
    Node 3 (ISREL): Grade retrieved documents for relevance.

    Filters out irrelevant documents. If all documents are irrelevant,
    isrel_passed = False will trigger a fallback path.
    """
    print(f"\n[Node: grade_documents (ISREL)] Grading {len(state['documents'])} docs")
    llm = MockSelfRAGLLM()
    relevant_docs = []

    for doc in state["documents"]:
        grade = llm.grade_relevance(state["question"], doc)
        marker = "RELEVANT" if grade.binary_score == "yes" else "IRRELEVANT"
        print(f"  [{marker}] {doc.metadata['source']}: {grade.reasoning}")
        if grade.binary_score == "yes":
            relevant_docs.append(doc)

    passed = len(relevant_docs) > 0
    print(f"[Node: grade_documents] isrel_passed={passed} ({len(relevant_docs)} relevant docs kept)")
    return {
        "documents": relevant_docs,
        "isrel_passed": passed,
    }


def generate_node(state: SelfRAGState) -> dict:
    """
    Node 4: Generate an answer from the (filtered) documents.

    Called after retrieval+grading, or directly if retrieval was skipped.
    May be called multiple times if ISSUP grading fails (retry loop).
    """
    attempt = state.get("retry_count", 0) + 1
    print(f"\n[Node: generate] Generation attempt {attempt}")
    llm = MockSelfRAGLLM()

    docs = state.get("documents", [])
    generation = llm.generate_answer(state["question"], docs)
    print(f"[Node: generate] Generated: {generation[:100]}...")
    return {"generation": generation, "retry_count": attempt - 1}


def grade_generation_node(state: SelfRAGState) -> dict:
    """
    Node 5 (ISSUP + ISUSE): Grade the generated answer.

    Two grades:
    - ISSUP: is the answer grounded in the retrieved context? (anti-hallucination)
    - ISUSE: does the answer actually address the question? (relevance check)

    These grades determine whether to:
    - Accept the answer (both pass)
    - Regenerate (ISSUP fails)
    - Retrieve more documents (ISUSE fails)
    """
    print(f"\n[Node: grade_generation (ISSUP + ISUSE)]")
    llm = MockSelfRAGLLM()

    # ISSUP: support check
    issup = llm.grade_support(state["generation"], state.get("documents", []))
    print(f"  ISSUP: {issup.support_level}")
    if issup.unsupported_claims:
        print(f"  Unsupported claims: {issup.unsupported_claims}")

    # ISUSE: usefulness check
    isuse = llm.grade_usefulness(state["question"], state["generation"])
    print(f"  ISUSE: {isuse.usefulness_score}/5 ({isuse.reasoning})")

    return {
        "issup_score": issup.support_level,
        "isuse_score": isuse.usefulness_score,
    }


def finalise_node(state: SelfRAGState) -> dict:
    """Node 6: Accept the generation as the final answer."""
    print(f"\n[Node: finalise] Accepting answer")
    return {"final_answer": state["generation"]}


def no_retrieval_generate_node(state: SelfRAGState) -> dict:
    """
    Node for queries where retrieval was skipped.

    The model answers directly from its parametric memory.
    No ISSUP check is possible (no context to compare against).
    """
    print(f"\n[Node: no_retrieval_generate] Answering without retrieval")
    answer = (
        f"[Direct answer — no retrieval] For '{state['question']}', "
        "this can be answered from general knowledge: this is a definitional or "
        "computational question that does not require document retrieval."
    )
    return {"final_answer": answer, "generation": answer}


def retrieval_failed_node(state: SelfRAGState) -> dict:
    """Node for when ISREL fails — no relevant documents found."""
    print(f"\n[Node: retrieval_failed] No relevant documents found")
    answer = (
        f"I was unable to find relevant documents to answer '{state['question']}'. "
        "The question may be outside the scope of the available knowledge base."
    )
    return {"final_answer": answer}


# ---------------------------------------------------------------------------
# Routing functions (conditional edges)
# ---------------------------------------------------------------------------

def route_after_retrieve_decision(
    state: SelfRAGState,
) -> Literal["retrieve", "no_retrieval_generate"]:
    """Route based on whether retrieval is needed."""
    if state["retrieve_decision"] == "yes":
        return "retrieve"
    else:
        return "no_retrieval_generate"


def route_after_isrel(
    state: SelfRAGState,
) -> Literal["generate", "retrieval_failed"]:
    """Route based on whether any relevant documents were found."""
    if state["isrel_passed"]:
        return "generate"
    else:
        return "retrieval_failed"


def route_after_grading(
    state: SelfRAGState,
) -> Literal["finalise", "generate", "retrieve"]:
    """
    Route after the ISSUP + ISUSE grading step.

    Decision tree:
    1. ISSUP fails (not_supported): regenerate with same documents (retry loop)
       - But only up to MAX_RETRIES times
    2. ISUSE < 3 (not useful): retrieve more documents and start over
    3. Both pass: finalise and return the answer
    """
    issup = state["issup_score"]
    isuse = state["isuse_score"]
    retries = state["retry_count"]

    print(f"\n[Router] issup={issup}, isuse={isuse}, retries={retries}/{MAX_RETRIES}")

    if issup == "not_supported" and retries < MAX_RETRIES:
        print("[Router] -> generate (ISSUP failed, regenerating)")
        return "generate"
    elif isuse < 3 and retries < MAX_RETRIES:
        print("[Router] -> retrieve (ISUSE failed, re-retrieving with more focus)")
        return "retrieve"
    else:
        if retries >= MAX_RETRIES:
            print(f"[Router] -> finalise (retry budget exhausted after {retries} attempts)")
        else:
            print("[Router] -> finalise (answer accepted)")
        return "finalise"


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

def build_self_rag_graph() -> Any:
    """
    Assemble the Self-RAG LangGraph.

    Graph topology:
        decide_retrieve
            |
            +-- (no retrieval) --> no_retrieval_generate --> END
            |
            +-- (retrieve) --> retrieve --> grade_documents (ISREL)
                                                |
                                                +-- (fail) --> retrieval_failed --> END
                                                |
                                                +-- (pass) --> generate
                                                                    |
                                                               grade_generation (ISSUP+ISUSE)
                                                                    |
                                                    +-----------+---+----------+
                                                    |           |              |
                                                 generate    retrieve      finalise
                                                (retry)    (re-retrieve)     |
                                                                            END

    The cycle in the graph (generate -> grade_generation -> generate) is the
    Self-RAG retry loop, bounded by MAX_RETRIES in the state.
    """
    workflow = StateGraph(SelfRAGState)

    # Add all nodes
    workflow.add_node("decide_retrieve",       decide_retrieve_node)
    workflow.add_node("retrieve",              retrieve_node)
    workflow.add_node("grade_documents",       grade_documents_node)
    workflow.add_node("generate",              generate_node)
    workflow.add_node("grade_generation",      grade_generation_node)
    workflow.add_node("finalise",              finalise_node)
    workflow.add_node("no_retrieval_generate", no_retrieval_generate_node)
    workflow.add_node("retrieval_failed",      retrieval_failed_node)

    # Entry point
    workflow.set_entry_point("decide_retrieve")

    # Fixed edges
    workflow.add_edge("retrieve",              "grade_documents")
    workflow.add_edge("generate",              "grade_generation")
    workflow.add_edge("finalise",              END)
    workflow.add_edge("no_retrieval_generate", END)
    workflow.add_edge("retrieval_failed",      END)

    # Conditional edges (the Self-RAG reflection points)
    workflow.add_conditional_edges(
        "decide_retrieve",
        route_after_retrieve_decision,
        {
            "retrieve":              "retrieve",
            "no_retrieval_generate": "no_retrieval_generate",
        },
    )
    workflow.add_conditional_edges(
        "grade_documents",
        route_after_isrel,
        {
            "generate":          "generate",
            "retrieval_failed":  "retrieval_failed",
        },
    )
    workflow.add_conditional_edges(
        "grade_generation",
        route_after_grading,
        {
            "generate":  "generate",   # ISSUP failed: regenerate (creates the cycle)
            "retrieve":  "retrieve",   # ISUSE failed: retrieve fresh documents
            "finalise":  "finalise",   # Both passed: accept and return
        },
    )

    return workflow.compile()


# ---------------------------------------------------------------------------
# Main execution
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 70)
    print("Self-RAG Demo")
    print("=" * 70)
    print(f"MAX_RETRIES per query: {MAX_RETRIES}")

    app = build_self_rag_graph()

    test_cases = [
        {
            "description": "Factual query with relevant docs in index (expect: retrieve -> generate -> finalise)",
            "question": "What is Self-RAG and how does it work?",
        },
        {
            "description": "Factual query with no relevant docs (expect: retrieve -> grading_fails -> retrieval_failed)",
            "question": "What is the population of Tokyo in 2025?",
        },
        {
            "description": "Computational query — should skip retrieval (expect: no_retrieval_generate)",
            "question": "What is 17 multiplied by 23?",
        },
        {
            "description": "Query that may trigger retry loop",
            "question": "How does hallucination grounding work in language models?",
        },
    ]

    for i, test in enumerate(test_cases, 1):
        print(f"\n{'#' * 70}")
        print(f"Test Case {i}: {test['description']}")
        print(f"{'#' * 70}")

        initial_state: SelfRAGState = {
            "question": test["question"],
            "documents": [],
            "generation": "",
            "retrieve_decision": "",
            "isrel_passed": False,
            "issup_score": "",
            "isuse_score": 0,
            "retry_count": 0,
            "final_answer": "",
        }

        final_state = app.invoke(initial_state)

        print(f"\n[RESULT]")
        print(f"  Question:         {final_state['question']}")
        print(f"  Retrieve used:    {final_state['retrieve_decision']}")
        print(f"  ISSUP score:      {final_state.get('issup_score', 'N/A')}")
        print(f"  ISUSE score:      {final_state.get('isuse_score', 'N/A')}")
        print(f"  Retry count:      {final_state.get('retry_count', 0)}")
        print(f"  Final answer:     {final_state['final_answer'][:200]}...")

    print(f"\n{'=' * 70}")
    print("Self-RAG Demo Complete")
    print()
    print("Key differences from CRAG:")
    print("1. Self-RAG has a RETRIEVE DECISION step (CRAG always retrieves)")
    print("2. Self-RAG grades the GENERATED OUTPUT (CRAG only grades retrieved docs)")
    print("3. Self-RAG can LOOP to regenerate if ISSUP fails (CRAG is one-pass after fallback)")
    print("4. Self-RAG requires up to 4 additional LLM calls vs. 1 in CRAG")
    print("5. Self-RAG is more thorough but also more expensive than CRAG")
