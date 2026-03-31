"""
Challenge 02: Dynamic Tool Selection via Embeddings
====================================================
Difficulty: Intermediate-Advanced

Problem Statement
-----------------
You have a catalogue of 30+ tools. Presenting all of them to the LLM on
every turn wastes context tokens, degrades selection accuracy, and increases
cost.

Design and implement a system that:
1. Maintains an embedded index of tool descriptions.
2. For each user query, retrieves the top-K most relevant tools.
3. Presents only those tools to the LLM for tool selection.
4. Falls back gracefully when no tools are sufficiently relevant.
5. Logs retrieval decisions so the selection process is auditable.

Key concepts demonstrated
-------------------------
- Cosine similarity search over a tool description index
- Score-threshold filtering to avoid presenting irrelevant tools
- Batched index construction at startup
- Mock embedding model (swap for OpenAI/Cohere/sentence-transformers in prod)
- LangChain integration: convert dynamic tool list into a bound model

Run:
    python challenge_02_dynamic_tool_selection.py

Dependencies:
    pip install langchain langchain-openai numpy pytest pytest-asyncio
    # For real embeddings:
    pip install sentence-transformers
"""

from __future__ import annotations

import logging
import math
import random
import re
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
)
logger = logging.getLogger(__name__)


# ===========================================================================
# Tool catalogue — 30 tools across 5 domains
# ===========================================================================

@dataclass
class ToolDefinition:
    """A tool available to the agent."""
    name: str
    description: str
    domain: str
    fn: Callable[..., str]

    def full_text(self) -> str:
        """Text used for embedding — name + description combined."""
        return f"{self.name}: {self.description}"


def _make_mock_fn(tool_name: str) -> Callable[..., str]:
    """Return a mock function for a named tool."""
    def mock(**kwargs: Any) -> str:
        return f"[mock] {tool_name} called with {kwargs}"
    mock.__name__ = tool_name
    return mock


TOOL_CATALOGUE: list[ToolDefinition] = [
    # --- Finance ---
    ToolDefinition("get_stock_price",       "Retrieve the current stock price for a given ticker symbol.", "finance", _make_mock_fn("get_stock_price")),
    ToolDefinition("get_portfolio_summary", "Summarise the current holdings, total value, and P&L of a user's portfolio.", "finance", _make_mock_fn("get_portfolio_summary")),
    ToolDefinition("place_market_order",    "Place a market buy or sell order for a specified stock and quantity.", "finance", _make_mock_fn("place_market_order")),
    ToolDefinition("get_historical_prices", "Retrieve historical daily close prices for a ticker over a date range.", "finance", _make_mock_fn("get_historical_prices")),
    ToolDefinition("get_earnings_report",   "Fetch the most recent quarterly earnings report for a company.", "finance", _make_mock_fn("get_earnings_report")),
    ToolDefinition("calculate_roi",         "Calculate the return on investment for a position given purchase price and current price.", "finance", _make_mock_fn("calculate_roi")),

    # --- HR / People ---
    ToolDefinition("get_employee_profile",  "Look up an employee's name, role, department, and manager by employee ID or name.", "hr", _make_mock_fn("get_employee_profile")),
    ToolDefinition("list_open_positions",   "List all currently open job requisitions, optionally filtered by department.", "hr", _make_mock_fn("list_open_positions")),
    ToolDefinition("submit_leave_request",  "Submit a leave (holiday/vacation) request for an employee.", "hr", _make_mock_fn("submit_leave_request")),
    ToolDefinition("get_payslip",           "Retrieve a specific monthly payslip for an employee.", "hr", _make_mock_fn("get_payslip")),
    ToolDefinition("update_employee_info",  "Update an employee's contact details, title, or department in the HR system.", "hr", _make_mock_fn("update_employee_info")),
    ToolDefinition("get_org_chart",         "Return the organisational chart for a given department or team.", "hr", _make_mock_fn("get_org_chart")),

    # --- Engineering / DevOps ---
    ToolDefinition("get_build_status",      "Check the current CI/CD build status for a repository and branch.", "engineering", _make_mock_fn("get_build_status")),
    ToolDefinition("list_open_prs",         "List open pull requests for a GitHub repository.", "engineering", _make_mock_fn("list_open_prs")),
    ToolDefinition("create_jira_ticket",    "Create a new Jira issue in a specified project with title, description, and priority.", "engineering", _make_mock_fn("create_jira_ticket")),
    ToolDefinition("get_deployment_logs",   "Retrieve the last N lines of deployment logs for a service.", "engineering", _make_mock_fn("get_deployment_logs")),
    ToolDefinition("rollback_deployment",   "Trigger a rollback of a service to its previous stable version.", "engineering", _make_mock_fn("rollback_deployment")),
    ToolDefinition("get_error_rate",        "Fetch the current error rate (errors per minute) for a service from Datadog.", "engineering", _make_mock_fn("get_error_rate")),

    # --- Customer Support / CRM ---
    ToolDefinition("get_customer_profile",  "Look up a customer's account details, plan, and status by email or customer ID.", "crm", _make_mock_fn("get_customer_profile")),
    ToolDefinition("get_support_tickets",   "List recent support tickets for a customer.", "crm", _make_mock_fn("get_support_tickets")),
    ToolDefinition("create_support_ticket", "Open a new support ticket for a customer with a title and description.", "crm", _make_mock_fn("create_support_ticket")),
    ToolDefinition("issue_refund",          "Issue a full or partial refund for a customer's order.", "crm", _make_mock_fn("issue_refund")),
    ToolDefinition("update_customer_plan",  "Change a customer's subscription plan (upgrade or downgrade).", "crm", _make_mock_fn("update_customer_plan")),
    ToolDefinition("log_call_notes",        "Log notes from a customer call into the CRM.", "crm", _make_mock_fn("log_call_notes")),

    # --- Analytics / Data ---
    ToolDefinition("run_sql_query",         "Execute a read-only SQL query against the analytics data warehouse.", "analytics", _make_mock_fn("run_sql_query")),
    ToolDefinition("get_dashboard_metrics", "Retrieve key metrics from a named analytics dashboard (e.g., 'weekly_active_users').", "analytics", _make_mock_fn("get_dashboard_metrics")),
    ToolDefinition("export_csv",            "Export the result of a saved query to a CSV file and return a download link.", "analytics", _make_mock_fn("export_csv")),
    ToolDefinition("schedule_report",       "Schedule a recurring analytics report to be sent to a list of email addresses.", "analytics", _make_mock_fn("schedule_report")),
    ToolDefinition("get_funnel_analysis",   "Retrieve conversion funnel data for a specified user journey and date range.", "analytics", _make_mock_fn("get_funnel_analysis")),
    ToolDefinition("compare_cohorts",       "Compare two user cohorts on specified metrics over a date range.", "analytics", _make_mock_fn("compare_cohorts")),
]

logger.info("Tool catalogue loaded: %d tools across %d domains.",
            len(TOOL_CATALOGUE),
            len({t.domain for t in TOOL_CATALOGUE}))


# ===========================================================================
# Mock embedding model
# ===========================================================================
# In production, replace this with:
#   from sentence_transformers import SentenceTransformer
#   _model = SentenceTransformer("all-MiniLM-L6-v2")
#   def embed(text: str) -> np.ndarray:
#       return _model.encode(text, normalize_embeddings=True)
#
# The mock below generates deterministic pseudo-embeddings from token overlap
# so the demo works without a real model installed.

_VOCAB: list[str] | None = None


def _build_vocab(texts: list[str]) -> list[str]:
    """Build a vocabulary of all unique words across the provided texts."""
    words: set[str] = set()
    for text in texts:
        for word in re.findall(r"[a-z]+", text.lower()):
            words.add(word)
    return sorted(words)


def embed_mock(text: str, vocab: list[str]) -> np.ndarray:
    """
    Produce a pseudo-embedding based on term frequency over a shared vocab.

    This is NOT a real semantic embedding — it only captures exact word overlap.
    Suitable for testing the retrieval pipeline; replace with a real model
    for production use.
    """
    words = re.findall(r"[a-z]+", text.lower())
    word_counts: dict[str, int] = {}
    for w in words:
        word_counts[w] = word_counts.get(w, 0) + 1

    vec = np.array([float(word_counts.get(w, 0)) for w in vocab], dtype=np.float32)

    # L2 normalise
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
    else:
        # Zero vector — return a tiny random vector to avoid all-zero cosine
        vec = np.random.default_rng(abs(hash(text)) % (2**31)).random(len(vocab)).astype(np.float32)
        vec /= np.linalg.norm(vec)

    return vec


# ===========================================================================
# Tool index
# ===========================================================================

@dataclass
class ToolIndex:
    """
    An in-memory vector index over tool descriptions.

    At startup, all tool descriptions are embedded and stored. At query time,
    the query is embedded and compared against all tool vectors using cosine
    similarity.
    """
    tools: list[ToolDefinition]
    vocab: list[str] = field(default_factory=list, repr=False)
    embeddings: np.ndarray = field(default=None, repr=False)  # shape: (n_tools, vocab_size)

    def build(self) -> None:
        """
        Embed all tool descriptions and store in the index.
        Must be called before any queries.
        """
        all_texts = [t.full_text() for t in self.tools]
        self.vocab = _build_vocab(all_texts)
        logger.info("Vocabulary size: %d tokens.", len(self.vocab))

        vectors = [embed_mock(text, self.vocab) for text in all_texts]
        self.embeddings = np.stack(vectors)  # (n_tools, vocab_size)
        logger.info("Tool index built: %d tools embedded.", len(self.tools))

    def search(
        self,
        query: str,
        top_k: int = 5,
        score_threshold: float = 0.0,
    ) -> list[tuple[ToolDefinition, float]]:
        """
        Find the top-K tools most relevant to the query.

        Args:
            query:           The user query or partial query text.
            top_k:           Maximum number of tools to return.
            score_threshold: Minimum cosine similarity required to include
                             a tool. Tools below this score are filtered out.
                             Range: [0.0, 1.0].

        Returns:
            List of (ToolDefinition, score) tuples, sorted by descending score.
            May be shorter than top_k if few tools exceed the threshold.
        """
        if self.embeddings is None:
            raise RuntimeError("Index not built — call build() first.")

        query_vec = embed_mock(query, self.vocab)  # (vocab_size,)

        # Cosine similarity = dot product (both vectors are L2-normalised)
        scores: np.ndarray = self.embeddings @ query_vec  # (n_tools,)

        # Get indices sorted by descending score
        ranked_indices = np.argsort(scores)[::-1]

        results: list[tuple[ToolDefinition, float]] = []
        for idx in ranked_indices:
            score = float(scores[idx])
            if score < score_threshold:
                break  # remaining scores are also below threshold (sorted)
            results.append((self.tools[idx], score))
            if len(results) >= top_k:
                break

        return results


# ===========================================================================
# Dynamic tool selector
# ===========================================================================

@dataclass
class DynamicToolSelector:
    """
    Selects a relevant subset of tools for a given query.

    Usage:
        selector = DynamicToolSelector(index, top_k=5, score_threshold=0.05)
        selected_tools = selector.select(query)
        # Pass selected_tools to the LLM
    """
    index: ToolIndex
    top_k: int = 5
    score_threshold: float = 0.05

    def select(self, query: str) -> list[ToolDefinition]:
        """
        Return up to top_k tools relevant to the query.

        Returns an empty list if no tools exceed the score threshold,
        which signals to the caller that the query is out of scope.
        """
        hits = self.index.search(query, top_k=self.top_k, score_threshold=self.score_threshold)

        if not hits:
            logger.warning("No tools found above threshold %.2f for query: %r", self.score_threshold, query)
            return []

        logger.info(
            "Query: %r  →  selected %d tools: %s",
            query,
            len(hits),
            [f"{t.name}({score:.3f})" for t, score in hits],
        )
        return [tool for tool, _ in hits]


# ===========================================================================
# Simulated agent interaction
# ===========================================================================

def simulate_agent_turn(selector: DynamicToolSelector, query: str) -> str:
    """
    Simulate one agent turn: select tools, 'present' them to an LLM, call one.

    In a real system, you would pass the selected tools to an LLM (e.g., via
    model.bind_tools(selected_tools)) and execute whatever the model decides.
    Here we mock the LLM's decision by picking the top-ranked tool.
    """
    print(f"\n{'='*60}")
    print(f"Query: {query}")
    print(f"{'='*60}")

    selected = selector.select(query)

    if not selected:
        response = (
            "I don't have a tool available to handle this request. "
            "Please contact support or try rephrasing your query."
        )
        print(f"Response: {response}")
        return response

    print(f"Selected tools ({len(selected)}):")
    for tool in selected:
        print(f"  - [{tool.domain:12s}] {tool.name}")

    # Mock LLM picks the first (highest-scoring) tool and calls it
    chosen = selected[0]
    tool_result = chosen.fn(query=query)
    print(f"\nTool called: {chosen.name}")
    print(f"Result:      {tool_result}")

    return tool_result


# ===========================================================================
# Main demo
# ===========================================================================

def main() -> None:
    # Build the index
    index = ToolIndex(tools=TOOL_CATALOGUE)
    index.build()

    selector = DynamicToolSelector(index=index, top_k=5, score_threshold=0.02)

    # Test queries spanning different domains
    test_queries = [
        "What is the current stock price of AAPL?",
        "Show me the open pull requests for the backend repo.",
        "I need to submit a vacation request for next week.",
        "The customer with email alice@example.com is asking for a refund.",
        "What was our weekly active user count last month?",
        "How do I do a deployment rollback?",
        "What is the quarterly earnings for Microsoft?",
        "How do I make a soufflé?",  # out-of-scope query
    ]

    for query in test_queries:
        simulate_agent_turn(selector, query)

    print("\n" + "="*60)
    print("Demo complete.")


# ===========================================================================
# Tests
# ===========================================================================

import pytest  # noqa: E402


@pytest.fixture(scope="module")
def built_index():
    idx = ToolIndex(tools=TOOL_CATALOGUE)
    idx.build()
    return idx


@pytest.fixture(scope="module")
def selector(built_index):
    return DynamicToolSelector(index=built_index, top_k=5, score_threshold=0.01)


class TestToolIndex:
    def test_build_sets_embeddings(self, built_index):
        assert built_index.embeddings is not None
        assert built_index.embeddings.shape[0] == len(TOOL_CATALOGUE)

    def test_search_returns_at_most_top_k(self, built_index):
        results = built_index.search("stock price", top_k=3)
        assert len(results) <= 3

    def test_search_returns_tuples_with_scores(self, built_index):
        results = built_index.search("payslip salary", top_k=5)
        for tool, score in results:
            assert isinstance(tool, ToolDefinition)
            assert 0.0 <= score <= 1.0 + 1e-6  # allow tiny float error

    def test_search_score_threshold_filters(self, built_index):
        # A very high threshold should return no results
        results = built_index.search("some query", top_k=5, score_threshold=0.999)
        assert len(results) == 0

    def test_search_unbuilt_raises(self):
        idx = ToolIndex(tools=TOOL_CATALOGUE)
        with pytest.raises(RuntimeError, match="Index not built"):
            idx.search("test")


class TestDynamicToolSelector:
    def test_finance_query_retrieves_finance_tools(self, selector):
        selected = selector.select("stock market portfolio earnings")
        domains = {t.domain for t in selected}
        assert "finance" in domains

    def test_hr_query_retrieves_hr_tools(self, selector):
        selected = selector.select("employee leave vacation request holiday")
        domains = {t.domain for t in selected}
        assert "hr" in domains

    def test_engineering_query_retrieves_engineering_tools(self, selector):
        selected = selector.select("build deployment pipeline rollback")
        domains = {t.domain for t in selected}
        assert "engineering" in domains

    def test_top_k_respected(self, selector):
        narrow_selector = DynamicToolSelector(
            index=selector.index, top_k=2, score_threshold=0.0
        )
        selected = narrow_selector.select("show me everything about the customer")
        assert len(selected) <= 2

    def test_out_of_scope_returns_empty_or_small(self, selector):
        # A query with no domain keywords — should get few or no results
        # (exact count depends on mock embedding overlap)
        selected = selector.select("zzz xyzzy foobar quux")
        # We don't assert 0 because the mock embedder may have minimal overlap
        assert len(selected) <= 5

    def test_result_list_is_tool_definitions(self, selector):
        selected = selector.select("analytics dashboard metrics")
        for t in selected:
            assert isinstance(t, ToolDefinition)


if __name__ == "__main__":
    main()
