"""
Challenge 02: Agentic RAG with LangGraph
==========================================
Build a Retrieval-Augmented Generation (RAG) system where the agent
makes active decisions rather than following a fixed retrieve-then-generate pipeline.

The agent can:
  1. Retrieve documents based on the query
  2. Evaluate whether the retrieved documents are relevant
  3. Re-query with a modified search term if quality is poor
  4. Generate an answer from the retrieved context
  5. Evaluate the answer's quality and trigger further retrieval if needed

Graph topology:
  START -> retrieve -> grade_documents -> [re_query | generate] -> [grade_answer | END]
                          |                    |                          |
                          v                    v                          v
                     [sufficient] -> generate  [re_retrieved] -> grade_documents

Key concepts:
  - Conditional edges based on document relevance grading
  - Loop for re-querying with a refined search term
  - State that tracks retrieval history to avoid duplicate searches
  - Grade node that evaluates both document relevance and answer quality

Note: Uses a mock LLM and mock retriever for standalone execution.
"""

from typing import Annotated, TypedDict, Optional, Literal
from operator import add

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.callbacks.manager import CallbackManagerForLLMRun

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages


# ---------------------------------------------------------------------------
# Mock retriever
# ---------------------------------------------------------------------------

KNOWLEDGE_BASE = {
    "langchain": [
        Document(
            page_content=(
                "LangChain is a framework for building applications with large language models. "
                "It provides abstractions for prompts, chains, agents, and memory. "
                "LangChain Expression Language (LCEL) enables declarative chain composition."
            ),
            metadata={"source": "langchain_docs", "relevance_score": 0.95}
        ),
        Document(
            page_content=(
                "LangChain integrates with over 50 LLM providers including OpenAI, Anthropic, "
                "Google, Cohere, and open-source models via Hugging Face. It supports vector "
                "stores such as Chroma, Pinecone, FAISS, and pgvector."
            ),
            metadata={"source": "langchain_integrations", "relevance_score": 0.88}
        ),
    ],
    "langgraph": [
        Document(
            page_content=(
                "LangGraph is a library for building stateful, multi-actor applications with LLMs. "
                "It extends LangChain by providing a graph-based execution model with cycles, "
                "conditional edges, and persistent checkpointing."
            ),
            metadata={"source": "langgraph_overview", "relevance_score": 0.97}
        ),
        Document(
            page_content=(
                "LangGraph supports human-in-the-loop workflows via interrupt_before and "
                "interrupt_after configuration. Checkpointers (MemorySaver, SqliteSaver, "
                "PostgresSaver) enable conversation persistence and time-travel debugging."
            ),
            metadata={"source": "langgraph_hitl", "relevance_score": 0.91}
        ),
    ],
    "rag": [
        Document(
            page_content=(
                "Retrieval-Augmented Generation (RAG) combines LLM generation with retrieval "
                "from an external knowledge base. The basic pipeline: embed the query, "
                "retrieve top-K similar documents, inject them into the prompt, and generate."
            ),
            metadata={"source": "rag_fundamentals", "relevance_score": 0.93}
        ),
        Document(
            page_content=(
                "Advanced RAG techniques include: re-ranking retrieved documents, "
                "hypothetical document embedding (HyDE), multi-query retrieval, "
                "and RAG fusion for combining results from multiple queries."
            ),
            metadata={"source": "advanced_rag", "relevance_score": 0.87}
        ),
    ],
    "transformer": [
        Document(
            page_content=(
                "The Transformer architecture (Vaswani et al., 2017) introduced self-attention "
                "as the core mechanism for sequence modelling. It replaced recurrent networks "
                "with fully parallelisable attention layers."
            ),
            metadata={"source": "transformer_paper", "relevance_score": 0.94}
        ),
    ],
}


def mock_retrieve(query: str, k: int = 3) -> list[Document]:
    """
    Mock retriever that returns documents based on keyword matching.
    In production, replace with a vector store similarity search.
    """
    query_lower = query.lower()
    results = []

    for keyword, docs in KNOWLEDGE_BASE.items():
        if keyword in query_lower:
            results.extend(docs[:k])

    if not results:
        # No keyword match — return a low-relevance document
        results = [
            Document(
                page_content=f"No specific information found for: {query}",
                metadata={"source": "fallback", "relevance_score": 0.1}
            )
        ]

    return results[:k]


# ---------------------------------------------------------------------------
# State definition
# ---------------------------------------------------------------------------

class AgenticRAGState(TypedDict):
    # Core inputs and outputs
    original_question: str
    current_query: str          # may be refined during re-querying
    messages: Annotated[list[BaseMessage], add_messages]

    # Retrieval state
    retrieved_documents: list[Document]
    document_grades: list[str]  # "relevant" or "irrelevant" per document
    past_queries: Annotated[list[str], add]  # track all queries attempted

    # Generation state
    generated_answer: Optional[str]
    answer_grade: Optional[str]  # "useful" or "not_useful"

    # Loop controls
    retrieval_attempts: int
    max_retrieval_attempts: int
    generation_attempts: int
    max_generation_attempts: int


# ---------------------------------------------------------------------------
# Mock LLM for grading and generation
# ---------------------------------------------------------------------------

class MockRAGLLM(BaseChatModel):
    """
    Mock LLM that simulates:
    - Document relevance grading
    - Answer generation
    - Answer quality grading
    - Query reformulation
    """

    model_name: str = "mock-rag"

    @property
    def _llm_type(self) -> str:
        return "mock-rag"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        last_content = str(messages[-1].content).lower() if messages else ""

        if "grade" in last_content and "document" in last_content:
            content = self._grade_document(last_content)
        elif "grade" in last_content and "answer" in last_content:
            content = self._grade_answer(last_content)
        elif "reformulate" in last_content or "rephrase" in last_content or "better query" in last_content:
            content = self._reformulate_query(last_content)
        else:
            content = self._generate_answer(last_content)

        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=content))])

    def _grade_document(self, prompt: str) -> str:
        if "no specific information" in prompt or "not found" in prompt:
            return "irrelevant"
        if any(kw in prompt for kw in ["langchain", "langgraph", "rag", "transformer"]):
            return "relevant"
        return "irrelevant"

    def _grade_answer(self, prompt: str) -> str:
        if "no specific information" in prompt or "cannot answer" in prompt:
            return "not_useful"
        if "synthesised" in prompt or "based on the context" in prompt:
            return "useful"
        return "useful"

    def _reformulate_query(self, prompt: str) -> str:
        if "langchain" in prompt:
            return "LangChain LCEL chains runnables architecture"
        if "rag" in prompt:
            return "retrieval augmented generation techniques advanced"
        return "alternative search terms for the original query"

    def _generate_answer(self, prompt: str) -> str:
        if "no specific information" in prompt or not any(
            kw in prompt for kw in ["langchain", "langgraph", "rag", "transformer"]
        ):
            return "Based on the retrieved context, I cannot provide a definitive answer to this question."
        return (
            "Based on the retrieved context: "
            "The answer synthesises information from the retrieved documents. "
            "The key points are: (1) the concept is well-established in the field, "
            "(2) it builds on previous work, and (3) it has practical applications."
        )


# Import Any after class definition to avoid forward-ref issues
from typing import Any


# ---------------------------------------------------------------------------
# Node functions
# ---------------------------------------------------------------------------

llm = MockRAGLLM()


def retrieve_node(state: AgenticRAGState) -> dict:
    """Retrieve documents for the current query."""
    query = state["current_query"]
    print(f"[retrieve] Query: {query!r}")

    docs = mock_retrieve(query, k=3)
    print(f"[retrieve] Found {len(docs)} documents")

    return {
        "retrieved_documents": docs,
        "document_grades": [],  # reset grades for new retrieval
        "past_queries": [query],
        "retrieval_attempts": state["retrieval_attempts"] + 1,
    }


def grade_documents_node(state: AgenticRAGState) -> dict:
    """Grade each retrieved document for relevance to the original question."""
    question = state["original_question"]
    docs = state["retrieved_documents"]
    grades = []

    for doc in docs:
        grade_prompt = f"""Grade this document for relevance.
Question: {question}
Document content: {doc.page_content[:200]}
Is this document relevant? Reply with only 'relevant' or 'irrelevant'."""

        response = llm.invoke(grade_prompt)
        grade = response.content.strip().lower()
        grades.append(grade)
        print(f"[grade_docs] Document '{doc.metadata['source']}': {grade}")

    return {"document_grades": grades}


def rewrite_query_node(state: AgenticRAGState) -> dict:
    """Rewrite the query to improve retrieval quality."""
    question = state["original_question"]
    past = state.get("past_queries", [])

    reformulate_prompt = (
        f"The current search query returned irrelevant documents. "
        f"Original question: {question}\n"
        f"Tried queries: {past}\n"
        f"Please provide a better query to reformulate and rephrase the search."
    )

    response = llm.invoke(reformulate_prompt)
    new_query = response.content.strip()
    print(f"[rewrite_query] New query: {new_query!r}")

    return {"current_query": new_query}


def generate_node(state: AgenticRAGState) -> dict:
    """Generate an answer from the relevant retrieved documents."""
    question = state["original_question"]
    relevant_docs = [
        doc for doc, grade in zip(state["retrieved_documents"], state["document_grades"])
        if grade == "relevant"
    ]

    if not relevant_docs:
        context = "No relevant context available."
    else:
        context = "\n\n".join(
            f"[Source: {doc.metadata['source']}]\n{doc.page_content}"
            for doc in relevant_docs
        )

    generate_prompt = (
        f"Answer the question based ONLY on the following context.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}"
    )

    response = llm.invoke(generate_prompt)
    answer = response.content.strip()
    print(f"[generate] Answer: {answer[:80]}...")

    return {
        "generated_answer": answer,
        "generation_attempts": state["generation_attempts"] + 1,
        "messages": [AIMessage(content=answer)],
    }


def grade_answer_node(state: AgenticRAGState) -> dict:
    """Grade whether the generated answer is useful for the question."""
    question = state["original_question"]
    answer = state["generated_answer"]

    grade_prompt = (
        f"Grade this answer for usefulness.\n"
        f"Question: {question}\n"
        f"Answer: {answer}\n"
        f"Is this answer useful? Reply with only 'useful' or 'not_useful'."
    )

    response = llm.invoke(grade_prompt)
    grade = response.content.strip().lower()
    print(f"[grade_answer] Answer grade: {grade}")

    return {"answer_grade": grade}


# ---------------------------------------------------------------------------
# Router functions
# ---------------------------------------------------------------------------

def route_after_grading(state: AgenticRAGState) -> str:
    """After grading documents: generate if sufficient, re-query if not."""
    grades = state["document_grades"]
    relevant_count = grades.count("relevant")
    total = len(grades)

    print(f"[route] {relevant_count}/{total} documents relevant")

    if state["retrieval_attempts"] >= state["max_retrieval_attempts"]:
        print("[route] -> generate (max retrieval attempts reached)")
        return "generate"

    if relevant_count == 0:
        print("[route] -> rewrite_query (no relevant documents)")
        return "rewrite_query"

    if relevant_count < total // 2:
        print("[route] -> rewrite_query (most documents irrelevant)")
        return "rewrite_query"

    print("[route] -> generate (sufficient relevant documents)")
    return "generate"


def route_after_answer(state: AgenticRAGState) -> str:
    """After grading the answer: END if useful, re-retrieve if not."""
    grade = state.get("answer_grade", "not_useful")
    gen_attempts = state["generation_attempts"]
    max_gen = state["max_generation_attempts"]

    if grade == "useful":
        print("[route] -> END (answer is useful)")
        return END

    if gen_attempts >= max_gen:
        print("[route] -> END (max generation attempts reached)")
        return END

    print("[route] -> rewrite_query (answer not useful — will re-retrieve)")
    return "rewrite_query"


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

def build_agentic_rag_graph() -> Any:
    """
    Build the agentic RAG graph.

    Topology:
      START -> retrieve -> grade_documents
                              |
                    +---------+----------+
                    |                    |
              (relevant)           (irrelevant)
                    |                    |
               generate          rewrite_query -> retrieve (loop)
                    |
             grade_answer
                    |
             +------+------+
             |             |
          (useful)    (not useful)
             |             |
            END      rewrite_query -> retrieve (loop)
    """
    graph = StateGraph(AgenticRAGState)

    graph.add_node("retrieve", retrieve_node)
    graph.add_node("grade_documents", grade_documents_node)
    graph.add_node("rewrite_query", rewrite_query_node)
    graph.add_node("generate", generate_node)
    graph.add_node("grade_answer", grade_answer_node)

    # Entry: always start with retrieval
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "grade_documents")

    # After grading docs: generate if sufficient, rewrite if not
    graph.add_conditional_edges(
        "grade_documents",
        route_after_grading,
        {"generate": "generate", "rewrite_query": "rewrite_query"},
    )

    # After rewriting: re-retrieve (creates the retrieval loop)
    graph.add_edge("rewrite_query", "retrieve")

    # After generation: grade the answer
    graph.add_edge("generate", "grade_answer")

    # After grading answer: end if useful, re-retrieve if not
    graph.add_conditional_edges(
        "grade_answer",
        route_after_answer,
        {"rewrite_query": "rewrite_query", END: END},
    )

    return graph.compile()


def create_initial_state(question: str) -> AgenticRAGState:
    """Create a properly initialised state for the RAG agent."""
    return {
        "original_question": question,
        "current_query": question,
        "messages": [HumanMessage(content=question)],
        "retrieved_documents": [],
        "document_grades": [],
        "past_queries": [],
        "generated_answer": None,
        "answer_grade": None,
        "retrieval_attempts": 0,
        "max_retrieval_attempts": 3,
        "generation_attempts": 0,
        "max_generation_attempts": 2,
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Challenge 02: Agentic RAG with LangGraph")
    print("=" * 60)

    rag_app = build_agentic_rag_graph()

    test_questions = [
        "What is LangGraph and how does it support human-in-the-loop?",
        "Explain RAG and advanced retrieval techniques.",
        "What is the capital of France?",  # no relevant docs — triggers re-query
    ]

    for question in test_questions:
        print(f"\n{'='*60}")
        print(f"Question: {question}")
        print("-" * 60)

        state = create_initial_state(question)
        result = rag_app.invoke(state, config={"recursion_limit": 20})

        print(f"\nFINAL ANSWER: {result['generated_answer']}")
        print(f"Answer grade: {result['answer_grade']}")
        print(f"Retrieval attempts: {result['retrieval_attempts']}")
        print(f"Queries tried: {result['past_queries']}")
        print(f"Documents retrieved: {len(result['retrieved_documents'])}")
        print(f"Relevant documents: {result['document_grades'].count('relevant')}/{len(result['document_grades'])}")
