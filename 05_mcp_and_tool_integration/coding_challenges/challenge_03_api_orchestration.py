"""
Challenge 03: API Orchestration with LangGraph
===============================================
Difficulty: Advanced

Problem Statement
-----------------
Build a LangGraph agent that orchestrates multiple dependent API calls to
complete a customer service task:

Given a customer email address:
1. Look up the customer profile (name, plan, account status).
2. Fetch their most recent orders (order IDs, status, amounts).
3. Check for any open support tickets.
4. Generate a concise account summary that an agent can use to help the customer.

Requirements:
- Use LangGraph StateGraph with typed state.
- Tools use mock APIs that simulate realistic latency and occasional errors.
- Independent API calls (orders + tickets) run in parallel using a fan-out node.
- Partial failures are handled gracefully: if one API fails, the summary is
  produced from available data, with a note about missing information.
- The full graph is tested with pytest.

Architecture:
    START
      ↓
    lookup_customer          (tool call: requires email)
      ↓
    fetch_parallel           (fan-out: orders + tickets simultaneously)
      ↓
    generate_summary         (LLM synthesises the collected data)
      ↓
    END

Run:
    python challenge_03_api_orchestration.py

Dependencies:
    pip install langgraph langchain langchain-openai pytest pytest-asyncio
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
from dataclasses import dataclass, field
from typing import Annotated, Any

# ---------------------------------------------------------------------------
# LangGraph / LangChain imports
# ---------------------------------------------------------------------------
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger(__name__)


# ===========================================================================
# Mock API layer
# ===========================================================================
# These simulate real APIs with realistic latency and occasional transient errors.

@dataclass
class MockAPIConfig:
    """Controls mock API behaviour for testing."""
    latency_min_ms: float = 50
    latency_max_ms: float = 200
    error_rate: float = 0.0  # 0.0 = never fail, 1.0 = always fail


_API_CONFIG = MockAPIConfig()


async def _simulate_latency() -> None:
    """Sleep for a random duration to simulate network latency."""
    delay = random.uniform(
        _API_CONFIG.latency_min_ms / 1000,
        _API_CONFIG.latency_max_ms / 1000,
    )
    await asyncio.sleep(delay)


async def _maybe_fail(api_name: str) -> None:
    """Raise a RuntimeError with the configured probability."""
    if random.random() < _API_CONFIG.error_rate:
        raise RuntimeError(f"Transient error from {api_name}: service unavailable (503)")


# Mock data stores
_CUSTOMERS: dict[str, dict[str, Any]] = {
    "alice@example.com": {
        "customer_id": "cust-001",
        "name": "Alice Smith",
        "plan": "Professional",
        "status": "active",
        "since": "2023-01-15",
    },
    "bob@example.com": {
        "customer_id": "cust-002",
        "name": "Bob Johnson",
        "plan": "Starter",
        "status": "past_due",
        "since": "2024-03-22",
    },
    "carol@example.com": {
        "customer_id": "cust-003",
        "name": "Carol Davis",
        "plan": "Enterprise",
        "status": "active",
        "since": "2022-07-01",
    },
}

_ORDERS: dict[str, list[dict[str, Any]]] = {
    "cust-001": [
        {"order_id": "ord-1001", "date": "2026-03-15", "amount": 49.99, "status": "delivered"},
        {"order_id": "ord-1002", "date": "2026-02-28", "amount": 149.00, "status": "delivered"},
        {"order_id": "ord-1003", "date": "2026-01-10", "amount": 49.99, "status": "refunded"},
    ],
    "cust-002": [
        {"order_id": "ord-2001", "date": "2026-03-20", "amount": 9.99, "status": "processing"},
    ],
    "cust-003": [
        {"order_id": "ord-3001", "date": "2026-03-28", "amount": 999.00, "status": "delivered"},
        {"order_id": "ord-3002", "date": "2026-03-01", "amount": 999.00, "status": "delivered"},
    ],
}

_TICKETS: dict[str, list[dict[str, Any]]] = {
    "cust-001": [],  # No open tickets
    "cust-002": [
        {
            "ticket_id": "TKT-555",
            "subject": "Cannot access billing portal",
            "status": "open",
            "created": "2026-03-18",
            "priority": "high",
        }
    ],
    "cust-003": [
        {
            "ticket_id": "TKT-556",
            "subject": "Feature request: bulk export",
            "status": "open",
            "created": "2026-03-25",
            "priority": "low",
        }
    ],
}


async def api_get_customer_profile(email: str) -> dict[str, Any]:
    """Look up a customer by email. Raises KeyError if not found."""
    await _simulate_latency()
    await _maybe_fail("crm_api")
    customer = _CUSTOMERS.get(email.lower())
    if customer is None:
        raise KeyError(f"No customer found with email: {email!r}")
    return customer


async def api_get_recent_orders(customer_id: str, limit: int = 5) -> list[dict[str, Any]]:
    """Fetch recent orders for a customer. Returns an empty list if none."""
    await _simulate_latency()
    await _maybe_fail("orders_api")
    return _ORDERS.get(customer_id, [])[:limit]


async def api_get_open_tickets(customer_id: str) -> list[dict[str, Any]]:
    """Fetch open support tickets for a customer. Returns an empty list if none."""
    await _simulate_latency()
    await _maybe_fail("support_api")
    return _TICKETS.get(customer_id, [])


# ===========================================================================
# Graph state
# ===========================================================================

class AgentState(dict):
    """
    Typed state for the orchestration graph.

    Keys:
        email:          Input — the customer's email address.
        customer:       Output of lookup_customer node.
        orders:         Output of fetch_orders (via fetch_parallel).
        tickets:        Output of fetch_tickets (via fetch_parallel).
        fetch_errors:   List of error messages from failed parallel fetches.
        summary:        Final synthesised account summary.
        error:          Top-level error (e.g., customer not found).
    """
    pass


def make_initial_state(email: str) -> AgentState:
    return AgentState(
        email=email,
        customer=None,
        orders=None,
        tickets=None,
        fetch_errors=[],
        summary=None,
        error=None,
    )


# ===========================================================================
# Graph nodes
# ===========================================================================

async def node_lookup_customer(state: AgentState) -> dict[str, Any]:
    """
    Node 1: Look up the customer profile by email.

    On failure, sets state["error"] which causes the graph to route to END
    without attempting further API calls.
    """
    email = state["email"]
    logger.info("Looking up customer: %s", email)

    try:
        customer = await api_get_customer_profile(email)
        logger.info("Customer found: %s (id=%s)", customer["name"], customer["customer_id"])
        return {"customer": customer}
    except KeyError as exc:
        logger.warning("Customer not found: %s", exc)
        return {"error": str(exc)}
    except RuntimeError as exc:
        logger.error("CRM API error: %s", exc)
        return {"error": f"Could not retrieve customer profile: {exc}"}


async def node_fetch_parallel(state: AgentState) -> dict[str, Any]:
    """
    Node 2: Fetch orders and support tickets concurrently.

    Uses asyncio.gather with return_exceptions=True so that a failure in
    one call does not cancel the other. Partial results are preserved.
    """
    customer_id = state["customer"]["customer_id"]
    logger.info("Fetching orders and tickets for customer_id=%s (parallel)", customer_id)

    orders_task = asyncio.create_task(api_get_recent_orders(customer_id))
    tickets_task = asyncio.create_task(api_get_open_tickets(customer_id))

    orders_result, tickets_result = await asyncio.gather(
        orders_task, tickets_task, return_exceptions=True
    )

    updates: dict[str, Any] = {"fetch_errors": list(state.get("fetch_errors", []))}

    if isinstance(orders_result, Exception):
        logger.error("Orders fetch failed: %s", orders_result)
        updates["orders"] = []
        updates["fetch_errors"].append(f"Orders unavailable: {orders_result}")
    else:
        updates["orders"] = orders_result
        logger.info("Orders retrieved: %d records", len(orders_result))

    if isinstance(tickets_result, Exception):
        logger.error("Tickets fetch failed: %s", tickets_result)
        updates["tickets"] = []
        updates["fetch_errors"].append(f"Support tickets unavailable: {tickets_result}")
    else:
        updates["tickets"] = tickets_result
        logger.info("Tickets retrieved: %d records", len(tickets_result))

    return updates


def node_generate_summary(state: AgentState) -> dict[str, Any]:
    """
    Node 3: Synthesise the collected data into a human-readable account summary.

    In production this would call an LLM. Here we use a template-based approach
    so the test suite does not require an API key.

    The summary explicitly notes any data that could not be retrieved due to
    API failures, so the agent doesn't present incomplete information as complete.
    """
    customer = state["customer"]
    orders: list[dict] = state.get("orders") or []
    tickets: list[dict] = state.get("tickets") or []
    errors: list[str] = state.get("fetch_errors") or []

    lines: list[str] = [
        "=== Customer Account Summary ===",
        f"Name:     {customer['name']}",
        f"Email:    {state['email']}",
        f"Plan:     {customer['plan']}",
        f"Status:   {customer['status'].upper()}",
        f"Member since: {customer['since']}",
        "",
    ]

    # Orders section
    if orders:
        lines.append("Recent Orders:")
        for order in orders[:3]:
            lines.append(
                f"  [{order['order_id']}]  {order['date']}  "
                f"${order['amount']:.2f}  ({order['status']})"
            )
    else:
        lines.append("Recent Orders: None on record.")

    lines.append("")

    # Tickets section
    if tickets:
        lines.append(f"Open Support Tickets ({len(tickets)}):")
        for ticket in tickets:
            lines.append(
                f"  [{ticket['ticket_id']}]  {ticket['priority'].upper()} priority  "
                f"— {ticket['subject']}"
            )
    else:
        lines.append("Open Support Tickets: None.")

    # Data quality warnings
    if errors:
        lines.append("")
        lines.append("DATA AVAILABILITY WARNINGS:")
        for err in errors:
            lines.append(f"  - {err}")
        lines.append("Note: summary may be incomplete due to the above errors.")

    summary = "\n".join(lines)
    logger.info("Summary generated (%d lines).", summary.count("\n") + 1)
    return {"summary": summary}


def node_customer_not_found(state: AgentState) -> dict[str, Any]:
    """
    Terminal error node: produce a summary explaining the customer was not found.
    """
    summary = (
        f"Could not generate account summary.\n"
        f"Reason: {state['error']}\n"
        f"Please verify the email address and try again."
    )
    return {"summary": summary}


# ===========================================================================
# Routing logic
# ===========================================================================

def route_after_lookup(state: AgentState) -> str:
    """
    After looking up the customer:
    - If an error occurred, route to the error node (→ END).
    - Otherwise, proceed to the parallel fetch.
    """
    if state.get("error"):
        return "customer_not_found"
    return "fetch_parallel"


# ===========================================================================
# Graph construction
# ===========================================================================

def build_graph() -> Any:
    """
    Construct and compile the customer account lookup graph.

    Graph topology:
        START → lookup_customer
                     ↓ (no error)                ↓ (error)
               fetch_parallel             customer_not_found
                     ↓                                ↓
             generate_summary                        END
                     ↓
                    END
    """
    graph = StateGraph(AgentState)

    graph.add_node("lookup_customer",    node_lookup_customer)
    graph.add_node("fetch_parallel",     node_fetch_parallel)
    graph.add_node("generate_summary",   node_generate_summary)
    graph.add_node("customer_not_found", node_customer_not_found)

    graph.add_edge(START, "lookup_customer")

    graph.add_conditional_edges(
        "lookup_customer",
        route_after_lookup,
        {
            "fetch_parallel":     "fetch_parallel",
            "customer_not_found": "customer_not_found",
        },
    )

    graph.add_edge("fetch_parallel",     "generate_summary")
    graph.add_edge("generate_summary",   END)
    graph.add_edge("customer_not_found", END)

    return graph.compile()


# ===========================================================================
# Main demo
# ===========================================================================

async def run_demo() -> None:
    """Run the agent for a set of test email addresses."""
    compiled_graph = build_graph()

    test_cases = [
        "alice@example.com",   # Active customer, no open tickets
        "bob@example.com",     # Past-due customer, open ticket
        "carol@example.com",   # Enterprise customer
        "ghost@example.com",   # Non-existent customer
    ]

    for email in test_cases:
        print(f"\n{'#'*60}")
        print(f"# Processing: {email}")
        print(f"{'#'*60}")

        initial_state = make_initial_state(email)
        final_state = await compiled_graph.ainvoke(initial_state)

        print()
        print(final_state.get("summary", "[no summary generated]"))


# ===========================================================================
# Tests
# ===========================================================================

import pytest  # noqa: E402


@pytest.fixture
def graph():
    return build_graph()


@pytest.fixture(autouse=True)
def zero_latency_and_no_errors():
    """Make all mock API calls instant and error-free during tests."""
    global _API_CONFIG
    original = _API_CONFIG
    _API_CONFIG = MockAPIConfig(latency_min_ms=0, latency_max_ms=0, error_rate=0.0)
    yield
    _API_CONFIG = original


class TestAPILayer:
    @pytest.mark.asyncio
    async def test_get_known_customer(self):
        result = await api_get_customer_profile("alice@example.com")
        assert result["name"] == "Alice Smith"
        assert result["customer_id"] == "cust-001"

    @pytest.mark.asyncio
    async def test_get_unknown_customer_raises(self):
        with pytest.raises(KeyError):
            await api_get_customer_profile("nobody@example.com")

    @pytest.mark.asyncio
    async def test_get_orders_returns_list(self):
        orders = await api_get_recent_orders("cust-001")
        assert isinstance(orders, list)
        assert len(orders) > 0

    @pytest.mark.asyncio
    async def test_get_orders_unknown_customer_returns_empty(self):
        orders = await api_get_recent_orders("cust-999")
        assert orders == []

    @pytest.mark.asyncio
    async def test_get_tickets_returns_list(self):
        tickets = await api_get_open_tickets("cust-002")
        assert len(tickets) == 1
        assert tickets[0]["ticket_id"] == "TKT-555"


class TestGraphNodes:
    @pytest.mark.asyncio
    async def test_lookup_customer_success(self):
        state = make_initial_state("alice@example.com")
        result = await node_lookup_customer(state)
        assert result["customer"]["name"] == "Alice Smith"
        assert "error" not in result or result.get("error") is None

    @pytest.mark.asyncio
    async def test_lookup_customer_not_found(self):
        state = make_initial_state("unknown@example.com")
        result = await node_lookup_customer(state)
        assert result.get("error") is not None
        assert "customer" not in result or result.get("customer") is None

    @pytest.mark.asyncio
    async def test_fetch_parallel_returns_orders_and_tickets(self):
        state = make_initial_state("bob@example.com")
        state["customer"] = {"customer_id": "cust-002"}
        result = await node_fetch_parallel(state)
        assert "orders" in result
        assert "tickets" in result
        assert isinstance(result["orders"], list)
        assert isinstance(result["tickets"], list)

    def test_generate_summary_includes_customer_name(self):
        state = make_initial_state("alice@example.com")
        state["customer"] = {
            "name": "Alice Smith", "plan": "Pro", "status": "active", "since": "2023-01-01"
        }
        state["orders"] = [{"order_id": "ord-1", "date": "2026-01-01", "amount": 9.99, "status": "delivered"}]
        state["tickets"] = []
        state["fetch_errors"] = []
        result = node_generate_summary(state)
        assert "Alice Smith" in result["summary"]

    def test_generate_summary_includes_error_warnings(self):
        state = make_initial_state("alice@example.com")
        state["customer"] = {
            "name": "Alice Smith", "plan": "Pro", "status": "active", "since": "2023-01-01"
        }
        state["orders"] = []
        state["tickets"] = []
        state["fetch_errors"] = ["Orders unavailable: 503"]
        result = node_generate_summary(state)
        assert "WARNINGS" in result["summary"] or "unavailable" in result["summary"].lower()


class TestFullGraph:
    @pytest.mark.asyncio
    async def test_known_customer_produces_summary(self, graph):
        state = make_initial_state("alice@example.com")
        result = await graph.ainvoke(state)
        assert result["summary"] is not None
        assert "Alice Smith" in result["summary"]
        assert result["error"] is None

    @pytest.mark.asyncio
    async def test_unknown_customer_produces_error_summary(self, graph):
        state = make_initial_state("nobody@example.com")
        result = await graph.ainvoke(state)
        assert result["summary"] is not None
        assert "Could not generate" in result["summary"] or "not found" in result["summary"].lower()

    @pytest.mark.asyncio
    async def test_past_due_customer_summary_shows_status(self, graph):
        state = make_initial_state("bob@example.com")
        result = await graph.ainvoke(state)
        assert "PAST_DUE" in result["summary"] or "past_due" in result["summary"].lower()

    @pytest.mark.asyncio
    async def test_customer_with_open_ticket_summary_includes_ticket(self, graph):
        state = make_initial_state("bob@example.com")
        result = await graph.ainvoke(state)
        assert "TKT-555" in result["summary"]

    @pytest.mark.asyncio
    async def test_partial_failure_still_produces_summary(self):
        """When one API fails, the graph should still produce a usable summary."""
        global _API_CONFIG

        class FailingOrdersConfig(MockAPIConfig):
            pass

        # Patch orders API to always fail
        original_orders_fn = api_get_recent_orders

        async def failing_orders(customer_id: str, limit: int = 5):
            raise RuntimeError("Orders API is down (simulated)")

        import challenge_03_api_orchestration as mod
        mod.api_get_recent_orders = failing_orders

        try:
            g = build_graph()
            state = make_initial_state("alice@example.com")
            result = await g.ainvoke(state)
            # Should still produce a summary
            assert result["summary"] is not None
            # Summary should note the missing data
            assert "unavailable" in result["summary"].lower() or "WARNINGS" in result["summary"]
        finally:
            mod.api_get_recent_orders = original_orders_fn


# ===========================================================================
# Entry point
# ===========================================================================

if __name__ == "__main__":
    asyncio.run(run_demo())
