"""
Challenge 01: Basic RAG Pipeline
=================================
Build a basic Retrieval Augmented Generation pipeline from scratch.

Requirements:
- Load documents (mock data for standalone execution)
- Split documents into chunks using RecursiveCharacterTextSplitter
- Embed chunks and store in a FAISS or Chroma vector store
- Implement a retrieval chain that answers questions from the indexed documents
- Run without external API keys using mock LLM and embedding components

Skills tested:
- Understanding of the index -> retrieve -> generate pipeline
- Correct use of LangChain document loaders, splitters, and vector stores
- Building a RetrievalQA or LCEL retrieval chain
- Understanding of what gets passed to the LLM as context

Interview talking points:
- Why chunk size affects retrieval quality
- Difference between similarity_search and as_retriever
- How the prompt template structures context + question for the LLM
- Trade-offs between FAISS (in-memory) and Chroma (persistent)
"""

from __future__ import annotations

from typing import Any

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseLLM
from langchain_core.outputs import Generation, LLMResult
from langchain_core.prompts import PromptTemplate
from langchain_core.vectorstores import VectorStore
from langchain_community.vectorstores import FAISS


# ---------------------------------------------------------------------------
# Mock components for standalone execution (no API keys required)
# ---------------------------------------------------------------------------

class MockEmbeddings(Embeddings):
    """
    Deterministic mock embedding model.

    In a real system you would use:
        from langchain_openai import OpenAIEmbeddings
        embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    Or a local model:
        from langchain_community.embeddings import HuggingFaceEmbeddings
        embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")

    The mock produces vectors based on word overlap with a small vocabulary,
    so semantically similar texts receive similar (but not identical) vectors.
    This is enough to demonstrate the pipeline structure.
    """

    def __init__(self, dim: int = 16) -> None:
        self.dim = dim
        # Small vocabulary for computing mock similarity
        self._vocab = [
            "python", "langchain", "retrieval", "embedding", "vector",
            "chunk", "document", "index", "search", "query",
            "answer", "context", "model", "language", "ai", "data",
        ]

    def _text_to_vector(self, text: str) -> list[float]:
        """Produce a dim-length vector based on word presence in text."""
        text_lower = text.lower()
        vec = []
        for word in self._vocab[:self.dim]:
            # Simple overlap score: 1.0 if word in text, else 0.1
            vec.append(1.0 if word in text_lower else 0.1)
        # L2 normalise
        magnitude = sum(v ** 2 for v in vec) ** 0.5
        return [v / magnitude for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._text_to_vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._text_to_vector(text)


class MockLLM(BaseLLM):
    """
    Mock LLM that returns a canned response incorporating the context.

    In a real system you would use:
        from langchain_openai import ChatOpenAI
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    Or a local model:
        from langchain_community.llms import Ollama
        llm = Ollama(model="llama3.2")
    """

    @property
    def _llm_type(self) -> str:
        return "mock"

    def _generate(
        self,
        prompts: list[str],
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> LLMResult:
        generations = []
        for prompt in prompts:
            # Extract context from prompt (between "Context:" and "Question:")
            if "Context:" in prompt and "Question:" in prompt:
                context_start = prompt.index("Context:") + len("Context:")
                question_start = prompt.index("Question:")
                context = prompt[context_start:question_start].strip()
                question = prompt[question_start + len("Question:"):].strip()

                # Simulate grounded answer using first 200 chars of context
                answer = (
                    f"Based on the provided context, {question.lower()} "
                    f"According to the documents: {context[:200]}..."
                )
            else:
                answer = "I cannot answer based on the provided context."

            generations.append([Generation(text=answer)])

        return LLMResult(generations=generations)


# ---------------------------------------------------------------------------
# Mock document corpus
# ---------------------------------------------------------------------------

MOCK_DOCUMENTS = [
    Document(
        page_content=(
            "LangChain is a framework for building applications powered by language models. "
            "It provides tools for chaining LLM calls, managing prompts, and integrating "
            "with external data sources. LangChain supports Python and JavaScript. "
            "Key components include chains, agents, memory, and document loaders."
        ),
        metadata={"source": "langchain_overview.txt", "topic": "frameworks"},
    ),
    Document(
        page_content=(
            "Retrieval Augmented Generation (RAG) is a technique that combines information "
            "retrieval with text generation. In RAG, relevant documents are retrieved from "
            "a knowledge base and provided as context to an LLM before it generates an answer. "
            "This reduces hallucination and enables the model to answer questions about "
            "private or up-to-date information."
        ),
        metadata={"source": "rag_overview.txt", "topic": "rag"},
    ),
    Document(
        page_content=(
            "Vector stores are databases optimised for storing and searching dense vector "
            "embeddings. Common vector stores include FAISS (in-memory), Chroma (persistent, "
            "local), Pinecone (managed cloud), and Qdrant (self-hosted). FAISS is ideal for "
            "prototyping because it requires no server setup. Pinecone is popular for "
            "production deployments requiring automatic scaling."
        ),
        metadata={"source": "vector_stores.txt", "topic": "infrastructure"},
    ),
    Document(
        page_content=(
            "Text chunking is the process of splitting long documents into smaller pieces "
            "before embedding. The RecursiveCharacterTextSplitter is the recommended "
            "default splitter in LangChain. It splits on paragraph breaks, then sentence "
            "boundaries, then word boundaries — prioritising natural language boundaries "
            "over fixed character counts. Chunk overlap prevents information loss at "
            "chunk boundaries."
        ),
        metadata={"source": "chunking_guide.txt", "topic": "rag"},
    ),
    Document(
        page_content=(
            "Python is a high-level programming language known for its readability and "
            "large ecosystem. It is the dominant language for data science and machine "
            "learning applications. Key libraries include NumPy for numerical computing, "
            "Pandas for data manipulation, and PyTorch / TensorFlow for deep learning. "
            "Python 3.11 introduced significant performance improvements over 3.10."
        ),
        metadata={"source": "python_guide.txt", "topic": "programming"},
    ),
    Document(
        page_content=(
            "Embedding models convert text into fixed-length dense vectors. OpenAI's "
            "text-embedding-3-small model produces 1536-dimensional vectors and is "
            "widely used for production RAG systems. For privacy-sensitive applications, "
            "local embedding models like bge-large-en-v1.5 from BAAI offer competitive "
            "quality without sending data to external APIs. Embedding quality is measured "
            "using MTEB benchmark scores."
        ),
        metadata={"source": "embeddings_guide.txt", "topic": "embeddings"},
    ),
]


# ---------------------------------------------------------------------------
# Core pipeline functions
# ---------------------------------------------------------------------------

def load_and_split_documents(
    documents: list[Document],
    chunk_size: int = 300,
    chunk_overlap: int = 50,
) -> list[Document]:
    """
    Split raw documents into smaller chunks for indexing.

    In a real system, documents would be loaded from files:
        from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
        loader = DirectoryLoader("./docs", glob="**/*.pdf", loader_cls=PyPDFLoader)
        raw_docs = loader.load()

    Args:
        documents: List of Document objects to split.
        chunk_size: Target size in characters per chunk.
        chunk_overlap: Number of characters to overlap between consecutive chunks.

    Returns:
        List of chunked Document objects with original metadata preserved.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        # Default separators: paragraph breaks first, then sentence, then word
        separators=["\n\n", "\n", ". ", " ", ""],
        # Keep original metadata on each chunk
        add_start_index=True,  # adds "start_index" to metadata for debugging
    )

    chunks = splitter.split_documents(documents)
    print(f"[Indexing] Split {len(documents)} documents into {len(chunks)} chunks")
    return chunks


def build_vector_store(
    chunks: list[Document],
    embeddings: Embeddings,
) -> VectorStore:
    """
    Embed document chunks and store in FAISS for similarity search.

    FAISS uses an exact flat index by default — suitable for small corpora.
    For large corpora, use FAISS with an IVF or HNSW index, or switch to
    a vector store that supports ANN natively (Qdrant, Weaviate).

    Args:
        chunks: Document chunks to embed and index.
        embeddings: Embedding model to use.

    Returns:
        Populated FAISS vector store ready for similarity search.
    """
    print(f"[Indexing] Embedding {len(chunks)} chunks...")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    print(f"[Indexing] Vector store built successfully")
    return vectorstore


def build_rag_chain(
    vectorstore: VectorStore,
    llm: BaseLLM,
    k: int = 3,
) -> Any:
    """
    Build a RAG chain using LCEL (LangChain Expression Language).

    The chain follows the pattern:
        1. Retrieve: embed query, find top-k similar chunks
        2. Format: inject retrieved chunks into a prompt template
        3. Generate: LLM produces answer grounded in context

    LCEL alternative to the deprecated RetrievalQA chain.

    Args:
        vectorstore: Populated vector store to retrieve from.
        llm: Language model to generate answers.
        k: Number of documents to retrieve per query.

    Returns:
        A callable LCEL chain that takes {"question": str} and returns str.
    """
    from langchain_core.runnables import RunnablePassthrough
    from langchain_core.output_parsers import StrOutputParser

    # Create retriever from vector store
    # search_type="mmr" would add diversity; "similarity" returns pure top-k
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )

    # Prompt template that structures context + question for the LLM
    # The quality of this template significantly affects answer quality.
    prompt_template = PromptTemplate(
        input_variables=["context", "question"],
        template=(
            "You are a helpful assistant. Answer the question based ONLY on the "
            "provided context. If the context does not contain the answer, say "
            "'I don't have enough information to answer this question.'\n\n"
            "Context:\n{context}\n\n"
            "Question: {question}\n\n"
            "Answer:"
        ),
    )

    def format_docs(docs: list[Document]) -> str:
        """Join retrieved document chunks into a single context string."""
        # In production, include source metadata for citations:
        # return "\n\n".join(f"[Source: {d.metadata.get('source', 'unknown')}]\n{d.page_content}" for d in docs)
        return "\n\n".join(d.page_content for d in docs)

    # LCEL chain: retriever -> format -> prompt -> LLM -> parse
    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt_template
        | llm
        | StrOutputParser()
    )

    return chain, retriever  # return retriever for inspection in tests


def run_query(
    chain: Any,
    retriever: Any,
    question: str,
    show_sources: bool = True,
) -> str:
    """
    Execute a RAG query and optionally display retrieved source documents.

    Args:
        chain: The compiled LCEL RAG chain.
        retriever: The retriever (for source inspection).
        question: Natural language question to answer.
        show_sources: If True, print the retrieved source chunks.

    Returns:
        The generated answer string.
    """
    print(f"\n{'='*60}")
    print(f"Question: {question}")
    print(f"{'='*60}")

    if show_sources:
        # Inspect what the retriever found (useful for debugging)
        source_docs = retriever.get_relevant_documents(question)
        print(f"\nRetrieved {len(source_docs)} source chunks:")
        for i, doc in enumerate(source_docs, 1):
            source = doc.metadata.get("source", "unknown")
            preview = doc.page_content[:100].replace("\n", " ")
            print(f"  [{i}] {source}: {preview}...")

    answer = chain.invoke(question)
    print(f"\nAnswer: {answer}")
    return answer


# ---------------------------------------------------------------------------
# Main execution
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("RAG Pipeline Demo")
    print("=" * 60)

    # --- Step 1: Initialise mock components ---
    # In production, replace these with real API-backed models:
    #   embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    #   llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    embeddings = MockEmbeddings(dim=16)
    llm = MockLLM()

    # --- Step 2: Load and split documents ---
    chunks = load_and_split_documents(
        documents=MOCK_DOCUMENTS,
        chunk_size=300,   # characters per chunk
        chunk_overlap=50, # overlap to prevent boundary information loss
    )

    # Inspect chunk sizes to verify splitting behaved as expected
    chunk_sizes = [len(c.page_content) for c in chunks]
    print(f"\nChunk size stats: min={min(chunk_sizes)}, max={max(chunk_sizes)}, "
          f"avg={sum(chunk_sizes) // len(chunk_sizes)}")

    # --- Step 3: Build vector store ---
    vectorstore = build_vector_store(chunks, embeddings)

    # --- Step 4: Build RAG chain ---
    chain, retriever = build_rag_chain(vectorstore, llm, k=3)

    # --- Step 5: Run test queries ---
    test_questions = [
        "What is LangChain and what are its key components?",
        "What is RAG and how does it reduce hallucinations?",
        "Which vector stores are best for production deployments?",
        "How does text chunking work?",
        "What is the MTEB benchmark?",  # answer is in the documents
        "What is the capital of France?",  # not in documents — should trigger "no info"
    ]

    for question in test_questions:
        run_query(chain, retriever, question, show_sources=True)

    # --- Step 6: Demonstrate direct similarity search ---
    print("\n" + "=" * 60)
    print("Direct similarity search (no LLM generation):")
    print("=" * 60)
    query = "embedding models for production"
    direct_results = vectorstore.similarity_search_with_score(query, k=3)
    for doc, score in direct_results:
        print(f"  Score: {score:.4f} | Source: {doc.metadata.get('source')} | "
              f"Preview: {doc.page_content[:80]}...")

    # --- Step 7: Save and reload vector store ---
    print("\n[Persistence] Saving vector store to disk...")
    vectorstore.save_local("./faiss_index_demo")
    print("[Persistence] Saved. To reload:")
    print("  vectorstore = FAISS.load_local('./faiss_index_demo', embeddings,")
    print("                                 allow_dangerous_deserialization=True)")

    print("\nPipeline demo complete.")
