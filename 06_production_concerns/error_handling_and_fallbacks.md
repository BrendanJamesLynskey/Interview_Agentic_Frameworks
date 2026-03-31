# Error Handling and Fallbacks — Interview Questions

## Overview

Agentic systems face a wider class of failures than traditional software: LLM API errors, tool execution failures, validation errors from malformed arguments, infinite loops, partial failures in multi-agent pipelines, and external API outages. Robust error handling determines whether these failures are invisible to the user or catastrophic.

---

## Tier 1 — Fundamentals

### Q1. What categories of errors can occur in an agentic system, and how should each be handled?

**Answer.**

| Category | Example | Recommended handling |
|----------|---------|---------------------|
| **Transient LLM API error** | `OpenAI 503`, rate limit (429), network timeout | Retry with exponential backoff (up to 3 attempts) |
| **Tool execution error** | DB connection refused, REST API returns 500 | Return error as tool result; let LLM retry or escalate |
| **Malformed tool arguments** | LLM passes `null` for a required field | Validate arguments before calling tool; return error message to LLM |
| **Tool not found** | LLM hallucinates a tool name that doesn't exist | Return `"Tool not found"` message; the LLM usually recovers on the next step |
| **Agent loop** | Agent calls the same tool 20 times in a row | Enforce a maximum iteration limit; return a graceful "I could not complete this task" |
| **Context window exhaustion** | Conversation + tool results exceed model's context limit | Truncate old messages; compress tool results; use a larger-context model |
| **Partial failure in multi-agent** | One sub-agent of four fails | Log the failure; return partial results with an explicit gap annotation |
| **Timeout** | User is waiting and the agent is taking too long | Set a wall-clock timeout; return a partial result with an apology |
| **Unrecoverable / fatal** | Infrastructure failure, persistent LLM provider outage | Fail gracefully with a user-friendly message; alert on-call |

**Key principle:** Errors should be designed to be recoverable when possible. Return structured error messages the LLM can reason about, rather than raising raw Python exceptions that terminate execution.

---

### Q2. How does `.with_fallbacks()` work in LangChain? Give a concrete example.

**Answer.**

`.with_fallbacks()` creates a `RunnableWithFallbacks` that wraps a primary runnable. If the primary raises an exception (optionally filtered by exception type), the next fallback is tried in order.

```python
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_core.runnables import RunnableLambda

# Primary: GPT-4o (most capable, but expensive and occasionally unavailable)
primary = ChatOpenAI(model="gpt-4o", temperature=0)

# Fallback 1: GPT-4o-mini (cheaper, almost always available)
fallback_cheap = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# Fallback 2: Claude Sonnet (different provider — avoids OpenAI outages)
fallback_claude = ChatAnthropic(model="claude-3-5-sonnet-20241022")

# Fallback 3: Static response — last resort
fallback_static = RunnableLambda(
    lambda _: "I'm currently unable to process your request. Please try again shortly."
)

# Compose the fallback chain
model_with_fallbacks = (
    primary
    .with_fallbacks(
        [fallback_cheap, fallback_claude, fallback_static],
        exceptions_to_handle=(Exception,),  # handle any exception
    )
)

# Usage — transparent to the caller
response = model_with_fallbacks.invoke("Summarise this document: ...")
```

**Filtering by exception type:**

```python
import openai

# Only fall back on rate limits and server errors, not on our own bugs
primary.with_fallbacks(
    [fallback_cheap],
    exceptions_to_handle=(
        openai.RateLimitError,
        openai.APIStatusError,
        openai.APIConnectionError,
    ),
)
```

**Common mistake:** Using `.with_fallbacks()` on a model that is part of a chain, then discovering the fallback model lacks the same tools or structured output setup. Ensure each fallback is configured identically (same tools bound, same output parser) or test that differences are handled gracefully.

---

### Q3. How do you implement retry logic for LLM calls? What backoff strategy should you use?

**Answer.**

The `tenacity` library integrates cleanly with both sync and async LangChain code.

```python
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential_jitter,
    retry_if_exception_type,
    before_sleep_log,
)
import openai
import logging

logger = logging.getLogger(__name__)

@retry(
    stop=stop_after_attempt(4),
    wait=wait_exponential_jitter(
        initial=1,    # wait at least 1 second
        max=60,       # never wait more than 60 seconds
        jitter=2,     # add up to 2 seconds of random jitter
    ),
    retry=retry_if_exception_type((
        openai.RateLimitError,
        openai.APIStatusError,
        openai.APIConnectionError,
    )),
    before_sleep=before_sleep_log(logger, logging.WARNING),
    reraise=True,
)
async def call_llm_with_retry(model, messages: list) -> str:
    response = await model.ainvoke(messages)
    return response.content
```

**Why exponential backoff with jitter?**
- **Exponential backoff** (1s → 2s → 4s → 8s): Prevents hammering a struggling service and increases the chance the server has recovered by the time you retry.
- **Jitter** (random offset): When many clients all hit a rate limit simultaneously, they would all retry at exactly the same interval without jitter, causing a "thundering herd" that continues to overwhelm the server. Jitter spreads the retry load.
- **Maximum bound** (60s): Prevents indefinite waiting that makes the user experience unacceptable. After 4 attempts, give up and trigger a fallback.

---

## Tier 2 — Intermediate

### Q4. How do you handle tool execution failures inside a LangGraph agent so that the agent can recover rather than crashing?

**Answer.**

In LangGraph, tool execution failures should be caught at the tool invocation node and returned as error-content messages rather than exceptions. The LLM can then read the error and decide how to proceed.

```python
from langgraph.prebuilt import ToolNode
from langchain_core.messages import ToolMessage

# LangGraph's built-in ToolNode already handles exceptions by default
# (it catches exceptions and returns them as ToolMessage with error=True).
# For custom error handling, you can subclass or wrap ToolNode:

class RobustToolNode:
    """
    A ToolNode that catches tool execution errors and returns structured
    error ToolMessages so the LLM can reason about failures.
    """
    def __init__(self, tools: list):
        self.tools_by_name = {t.name: t for t in tools}

    async def __call__(self, state: dict) -> dict:
        messages = state["messages"]
        last_message = messages[-1]

        tool_call = last_message.tool_calls[-1]  # handle one at a time
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]
        tool_call_id = tool_call["id"]

        if tool_name not in self.tools_by_name:
            return {"messages": [
                ToolMessage(
                    content=f"Error: tool '{tool_name}' does not exist. "
                            f"Available tools: {list(self.tools_by_name.keys())}",
                    tool_call_id=tool_call_id,
                )
            ]}

        tool = self.tools_by_name[tool_name]
        try:
            result = await tool.ainvoke(tool_args)
            return {"messages": [
                ToolMessage(content=str(result), tool_call_id=tool_call_id)
            ]}
        except ValueError as exc:
            # Validation error — the LLM passed bad arguments
            return {"messages": [
                ToolMessage(
                    content=f"Validation error: {exc}. "
                            "Please check the tool arguments and try again.",
                    tool_call_id=tool_call_id,
                )
            ]}
        except TimeoutError:
            return {"messages": [
                ToolMessage(
                    content=f"Tool '{tool_name}' timed out. "
                    "The external service may be slow. You can retry once or inform the user.",
                    tool_call_id=tool_call_id,
                )
            ]}
        except Exception as exc:
            logger.exception("Unexpected error in tool %s", tool_name)
            return {"messages": [
                ToolMessage(
                    content=f"An unexpected error occurred in '{tool_name}': {exc}. "
                    "Please do not retry this tool call.",
                    tool_call_id=tool_call_id,
                )
            ]}
```

**Why not just `raise`?**

If the tool node raises an unhandled exception, the LangGraph graph terminates with an error. The user gets a 500 response. No partial work is saved. The LLM had no chance to try an alternative approach. Returning an error ToolMessage keeps the LLM in the loop and gives it a chance to recover.

---

### Q5. What is graceful degradation in a multi-agent pipeline? How do you implement it?

**Answer.**

Graceful degradation means the pipeline returns the best possible result given partial failures, rather than returning nothing.

**Scenario:** A research agent uses three sub-agents (web search, database lookup, document retrieval) to compile a report. If the database lookup fails, the report should still be generated from web search and document results — with an explicit note that database information is missing.

```python
from dataclasses import dataclass, field
from typing import Any

@dataclass
class SubAgentResult:
    source: str
    data: Any = None
    error: str | None = None
    available: bool = True

async def run_research_pipeline(query: str) -> dict:
    """
    Fan out to three sub-agents, collect whatever succeeds,
    and synthesise a partial report from available data.
    """
    tasks = {
        "web_search":   asyncio.create_task(run_web_search_agent(query)),
        "database":     asyncio.create_task(run_database_agent(query)),
        "documents":    asyncio.create_task(run_document_agent(query)),
    }

    results: dict[str, SubAgentResult] = {}
    for source, task in tasks.items():
        try:
            data = await asyncio.wait_for(task, timeout=30.0)
            results[source] = SubAgentResult(source=source, data=data)
        except asyncio.TimeoutError:
            logger.warning("Sub-agent %s timed out", source)
            results[source] = SubAgentResult(
                source=source, error="timed out", available=False
            )
        except Exception as exc:
            logger.error("Sub-agent %s failed: %s", source, exc)
            results[source] = SubAgentResult(
                source=source, error=str(exc), available=False
            )

    available = [r for r in results.values() if r.available]
    unavailable = [r for r in results.values() if not r.available]

    if not available:
        return {
            "report": "Unable to compile report — all data sources failed.",
            "sources_used": [],
            "sources_failed": [r.source for r in unavailable],
        }

    # Synthesise from whatever succeeded
    report = await synthesise_report(
        query=query,
        sources={r.source: r.data for r in available},
    )

    # Append a data quality note
    if unavailable:
        note = (
            "\n\n---\n"
            "Note: this report was compiled without data from: "
            + ", ".join(r.source for r in unavailable)
            + ". Some information may be incomplete."
        )
        report += note

    return {
        "report": report,
        "sources_used": [r.source for r in available],
        "sources_failed": [r.source for r in unavailable],
    }
```

**Principles of graceful degradation:**

1. **Explicit gaps**: Always tell the user (or the LLM) what data is missing — never silently omit it.
2. **Partial is better than nothing**: A report with 2 of 3 sources is better than no report.
3. **Timeouts prevent cascade**: If one sub-agent is stuck, a timeout ensures the others can still complete.
4. **Structured results**: Return a structured object (sources_used, sources_failed) so the caller can decide how to present the situation.

---

### Q6. What is the circuit breaker pattern, and when should you apply it in an agentic system?

**Answer.**

The circuit breaker pattern prevents an agent from repeatedly calling a service that is persistently unavailable, wasting tokens, increasing latency, and potentially amplifying load on a struggling service.

**States:**

```
CLOSED  ──(threshold failures)──→  OPEN
  ↑                                   |
  └─(probe succeeds)──── HALF_OPEN ←──┘ (after timeout)
```

- **CLOSED**: Normal operation. Calls are allowed.
- **OPEN**: Service is considered down. Calls are rejected immediately (fast-fail). After a timeout, transitions to HALF_OPEN.
- **HALF_OPEN**: One probe call is allowed. If it succeeds, transitions back to CLOSED. If it fails, back to OPEN.

```python
import asyncio
import time
from enum import Enum

class CircuitState(Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:
    def __init__(
        self,
        failure_threshold: int = 5,
        recovery_timeout_seconds: float = 60.0,
        name: str = "unnamed",
    ):
        self.name = name
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout_seconds
        self._state = CircuitState.CLOSED
        self._failure_count = 0
        self._last_failure_time: float | None = None

    @property
    def state(self) -> CircuitState:
        if self._state == CircuitState.OPEN:
            if time.monotonic() - self._last_failure_time >= self.recovery_timeout:
                self._state = CircuitState.HALF_OPEN
                logger.info("Circuit %s → HALF_OPEN (probing)", self.name)
        return self._state

    async def call(self, fn, *args, **kwargs):
        state = self.state

        if state == CircuitState.OPEN:
            raise RuntimeError(
                f"Circuit breaker '{self.name}' is OPEN — "
                f"service is unavailable. Retry in "
                f"{self.recovery_timeout - (time.monotonic() - self._last_failure_time):.0f}s."
            )

        try:
            result = await fn(*args, **kwargs)
            self._on_success()
            return result
        except Exception as exc:
            self._on_failure()
            raise

    def _on_success(self) -> None:
        self._failure_count = 0
        if self._state == CircuitState.HALF_OPEN:
            self._state = CircuitState.CLOSED
            logger.info("Circuit %s → CLOSED (recovered)", self.name)

    def _on_failure(self) -> None:
        self._failure_count += 1
        self._last_failure_time = time.monotonic()
        if self._failure_count >= self.failure_threshold:
            self._state = CircuitState.OPEN
            logger.warning(
                "Circuit %s → OPEN after %d consecutive failures.",
                self.name, self._failure_count
            )


# Usage: wrap per-API breakers around tool calls
_crm_breaker = CircuitBreaker(failure_threshold=5, recovery_timeout_seconds=30, name="crm_api")

async def get_customer_safe(email: str) -> dict:
    try:
        return await _crm_breaker.call(api_get_customer, email)
    except RuntimeError as exc:
        # Circuit is open — return a canned error for the LLM
        return {"error": str(exc)}
```

**When to apply circuit breakers in agents:**
- Any external API with a history of transient outages.
- Any tool that calls a database or message broker.
- Inter-agent calls in a multi-agent system (prevent a downstream agent failure from cascading upstream).

**When NOT to apply them:**
- The LLM provider itself — use `.with_fallbacks()` to switch to a different provider instead.
- Idempotent read-only calls where retrying is always safe and cheap.

---

## Tier 3 — Advanced

### Q7. Design a timeout and partial-result strategy for a LangGraph agent that must complete within a strict 5-second SLA while potentially running multiple tool calls.

**Answer.**

A 5-second wall-clock limit requires budget-aware execution: track elapsed time at each step and cut off work that cannot complete within the remaining budget.

```python
import asyncio
import time
from typing import Any

class TimeBudget:
    """Track remaining time within an SLA deadline."""

    def __init__(self, total_seconds: float):
        self._deadline = time.monotonic() + total_seconds

    @property
    def remaining(self) -> float:
        return max(0.0, self._deadline - time.monotonic())

    @property
    def expired(self) -> bool:
        return time.monotonic() >= self._deadline

    def assert_remaining(self, minimum_seconds: float = 0.5) -> None:
        """Raise TimeoutError if less than minimum_seconds remain."""
        if self.remaining < minimum_seconds:
            raise asyncio.TimeoutError(
                f"Time budget exhausted: only {self.remaining:.2f}s remain."
            )


async def sla_bound_agent(query: str, sla_seconds: float = 5.0) -> dict:
    """
    Run a multi-step agent with a strict wall-clock time budget.
    Returns partial results if the budget is exhausted.
    """
    budget = TimeBudget(total_seconds=sla_seconds)
    collected_data: dict[str, Any] = {}
    partial: bool = False

    # Step 1: Customer lookup — required, non-optional
    try:
        budget.assert_remaining(minimum_seconds=1.0)
        customer = await asyncio.wait_for(
            lookup_customer(query),
            timeout=min(2.0, budget.remaining * 0.4),  # use at most 40% of budget
        )
        collected_data["customer"] = customer
    except asyncio.TimeoutError:
        return {
            "answer": "I could not complete your request within the time limit. "
                     "Please try again.",
            "partial": True,
            "data": {},
        }

    # Steps 2a + 2b: Orders and tickets — run in parallel, best-effort
    tool_budget = min(2.5, budget.remaining * 0.6)

    orders_task  = asyncio.create_task(fetch_orders(customer["id"]))
    tickets_task = asyncio.create_task(fetch_tickets(customer["id"]))

    done, pending = await asyncio.wait(
        {orders_task, tickets_task},
        timeout=tool_budget,
    )

    # Cancel anything that didn't finish in time
    for task in pending:
        task.cancel()
        partial = True

    if orders_task in done and not orders_task.cancelled():
        try:
            collected_data["orders"] = orders_task.result()
        except Exception:
            partial = True
    if tickets_task in done and not tickets_task.cancelled():
        try:
            collected_data["tickets"] = tickets_task.result()
        except Exception:
            partial = True

    # Step 3: Generate summary from whatever was collected
    summary_budget = budget.remaining - 0.2  # leave 200ms margin
    if summary_budget <= 0.1:
        return {
            "answer": "I retrieved partial information but ran out of time to summarise it.",
            "partial": True,
            "data": collected_data,
        }

    try:
        summary = await asyncio.wait_for(
            generate_summary(collected_data, partial=partial),
            timeout=summary_budget,
        )
    except asyncio.TimeoutError:
        summary = _template_summary(collected_data)  # fast, template-based fallback
        partial = True

    return {
        "answer": summary,
        "partial": partial,
        "elapsed_ms": int((sla_seconds - budget.remaining) * 1000),
    }


def _template_summary(data: dict) -> str:
    """Fast, template-based summary used when LLM generation times out."""
    customer = data.get("customer", {})
    orders = data.get("orders", [])
    lines = [f"Account summary for {customer.get('name', 'Unknown')}:"]
    if orders:
        lines.append(f"  Recent orders: {len(orders)} on record.")
    lines.append("(Partial result — full summary unavailable due to time constraint.)")
    return "\n".join(lines)
```

**Key design decisions:**

1. **Proportional budget allocation**: Each step gets a fraction of the remaining budget, not a fixed allocation. This prevents a slow step from stealing time from subsequent steps.

2. **Required vs. optional steps**: The customer lookup is required (we return early if it fails). The tool calls are best-effort (we proceed with whatever completes within the budget).

3. **`asyncio.wait` with timeout**: Unlike `asyncio.gather`, `asyncio.wait` lets you collect partial results from tasks that completed before the timeout, and explicitly cancel the rest.

4. **Template fallback for synthesis**: If the LLM summary itself is slow, a template-based fallback provides a response within microseconds rather than timing out entirely.

5. **`partial: True` in the response**: Callers know the response is incomplete and can decide whether to retry, cache, or inform the user.
