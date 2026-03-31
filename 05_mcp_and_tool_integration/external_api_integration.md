# External API Integration — Interview Questions

## Overview

Integrating external REST APIs into an agentic system requires more than wrapping a `requests.get()` call in a `@tool` decorator. Production API integration must handle authentication, rate limiting, retries, timeouts, response parsing, and error propagation — all while keeping the LLM's context clean and the agent's behaviour predictable.

---

## Tier 1 — Fundamentals

### Q1. What are the key concerns when wrapping an external REST API as an agent tool?

**Answer.**

Six concerns in priority order:

1. **Authentication**: The tool needs credentials (API key, OAuth token, service account). These must be stored securely (environment variables, secrets manager) and must never appear in logs or tool return values.

2. **Input validation**: Arguments from the LLM should be validated before sending to the API. Garbage-in from the LLM → garbage-out API calls waste quota and can trigger unintended side effects.

3. **Error handling**: APIs fail. The tool must handle HTTP errors (4xx, 5xx), network errors (timeout, DNS failure), and malformed responses. Errors must be returned to the LLM in a form it can reason about.

4. **Rate limiting**: APIs enforce rate limits. The tool must respect them. A naive agent can hit a rate limit within seconds if it issues tool calls in a loop.

5. **Response parsing**: API responses are often deeply nested JSON. The tool should extract only what the LLM needs and discard the rest — returning the full raw response wastes context tokens.

6. **Side effects and idempotency**: Distinguish read (safe to retry freely) from write (must not retry blindly). A payment API call must not be retried on a timeout without checking if the original call succeeded.

---

### Q2. How do you handle API authentication in an agent tool? What are the patterns for different auth types?

**Answer.**

**API key authentication:**
```python
import os
from functools import lru_cache

@lru_cache(maxsize=1)
def _get_api_key() -> str:
    """
    Load the API key once at startup. lru_cache prevents repeated
    env-var lookups and makes the key easy to mock in tests.
    """
    key = os.environ.get("WEATHER_API_KEY")
    if not key:
        raise EnvironmentError(
            "WEATHER_API_KEY environment variable is not set. "
            "Set it in your secrets manager or .env file."
        )
    return key

@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    response = httpx.get(
        "https://api.weather.example.com/current",
        params={"city": city},
        headers={"X-API-Key": _get_api_key()},
        timeout=10.0,
    )
    response.raise_for_status()
    data = response.json()
    return f"{data['city']}: {data['temp_c']}°C, {data['condition']}"
```

**OAuth 2.0 with token refresh:**
```python
import threading
import time

class OAuthClient:
    """Thread-safe OAuth client with automatic token refresh."""

    def __init__(self, client_id: str, client_secret: str, token_url: str):
        self._client_id = client_id
        self._client_secret = client_secret
        self._token_url = token_url
        self._token: str | None = None
        self._expires_at: float = 0.0
        self._lock = threading.Lock()

    def get_token(self) -> str:
        with self._lock:
            # Refresh 60 seconds before expiry to avoid races
            if self._token and time.time() < self._expires_at - 60:
                return self._token
            self._refresh()
            return self._token

    def _refresh(self) -> None:
        resp = httpx.post(
            self._token_url,
            data={
                "grant_type": "client_credentials",
                "client_id": self._client_id,
                "client_secret": self._client_secret,
            },
        )
        resp.raise_for_status()
        body = resp.json()
        self._token = body["access_token"]
        self._expires_at = time.time() + body["expires_in"]
```

**AWS Signature V4 (e.g., AWS services):**
Use the `boto3` SDK — never reimplement SigV4 manually. Credentials come from the standard AWS credential chain (IAM role, `~/.aws/credentials`, environment variables).

**Common mistake:** Hardcoding credentials in the tool function or returning them in error messages. Always load from environment or a secrets manager, and always scrub credentials from exception messages before returning them to the LLM.

---

### Q3. Explain the retry strategy for API calls in an agent tool. Why can't you simply retry on every failure?

**Answer.**

Not all failures are retryable, and retrying the wrong errors causes more harm than the original failure.

**Retryable conditions:**
- `429 Too Many Requests` — wait and retry after `Retry-After` header duration.
- `500 Internal Server Error` — transient server issue; retry with backoff.
- `502 Bad Gateway`, `503 Service Unavailable`, `504 Gateway Timeout` — infrastructure issues; retry with backoff.
- Network timeout, `ConnectionError` — transient network issue; retry with backoff.

**Non-retryable conditions:**
- `400 Bad Request` — the request is malformed; retrying won't help. Return the error to the LLM.
- `401 Unauthorized` — credentials are wrong or expired (handle separately with token refresh).
- `403 Forbidden` — permission denied; retrying won't change the outcome.
- `404 Not Found` — the resource doesn't exist; retrying won't create it.
- `409 Conflict` — a business-logic conflict; requires different input, not a retry.

**Non-idempotent write operations:**
A `POST /payments` that timed out may or may not have succeeded. Retrying it could double-charge the user. Before retrying, check if the original request completed (use idempotency keys if the API supports them).

```python
import httpx
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception

def is_retryable(exc: Exception) -> bool:
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in {429, 500, 502, 503, 504}
    if isinstance(exc, (httpx.TimeoutException, httpx.NetworkError)):
        return True
    return False

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=30),
    retry=retry_if_exception(is_retryable),
    reraise=True,
)
async def _call_api_with_retry(url: str, params: dict) -> dict:
    async with httpx.AsyncClient() as client:
        resp = await client.get(url, params=params, timeout=10.0)
        resp.raise_for_status()
        return resp.json()
```

---

## Tier 2 — Intermediate

### Q4. How do you implement rate limiting in an agent tool to avoid hitting API quotas?

**Answer.**

Rate limiting at the tool level means the tool enforces its own request rate before sending to the API — separate from the API's server-side enforcement.

**Token bucket implementation:**

```python
import asyncio
import time

class AsyncRateLimiter:
    """
    Token bucket rate limiter for async code.
    Allows `rate` requests per `period` seconds with bursting up to `burst`.
    """

    def __init__(self, rate: float, period: float = 1.0, burst: int | None = None):
        self._rate = rate          # tokens added per second
        self._period = period
        self._tokens = float(burst or rate)
        self._max_tokens = float(burst or rate)
        self._last_refill = time.monotonic()
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        async with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_refill
            self._tokens = min(
                self._max_tokens,
                self._tokens + elapsed * (self._rate / self._period),
            )
            self._last_refill = now

            if self._tokens < 1.0:
                wait_time = (1.0 - self._tokens) * (self._period / self._rate)
                await asyncio.sleep(wait_time)
                self._tokens = 0.0
            else:
                self._tokens -= 1.0


# Global limiter shared across all calls to this API (60 requests/minute)
_github_limiter = AsyncRateLimiter(rate=60, period=60)


async def call_github_api(endpoint: str, params: dict) -> dict:
    await _github_limiter.acquire()
    async with httpx.AsyncClient() as client:
        resp = await client.get(
            f"https://api.github.com{endpoint}",
            params=params,
            headers={"Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}"},
        )
        # Also respect server-side rate limit headers
        if resp.status_code == 429:
            retry_after = int(resp.headers.get("Retry-After", 60))
            await asyncio.sleep(retry_after)
            return await call_github_api(endpoint, params)  # single retry
        resp.raise_for_status()
        return resp.json()
```

**Client-side vs. server-side rate limiting:**
Client-side limiting (the code above) prevents 429s from occurring in the first place. Server-side limiting (handling 429 responses) is the fallback. Prefer client-side: it is faster (no wasted round-trips), cheaper (no quota consumed by rejected requests), and gentler on the upstream service.

---

### Q5. How do you parse and summarise API responses before returning them to the LLM? Why does this matter?

**Answer.**

Raw API responses are verbose, deeply nested, and full of fields the LLM doesn't need. Returning them in full wastes context tokens and can confuse the model with irrelevant data.

**Before (raw response returned — wasteful):**

```python
@tool
def get_user_details(user_id: str) -> str:
    resp = requests.get(f"https://api.example.com/users/{user_id}")
    return resp.text  # returns entire JSON blob, potentially thousands of tokens
```

**After (structured extraction):**

```python
from pydantic import BaseModel
from typing import Optional

class UserSummary(BaseModel):
    id: str
    name: str
    email: str
    plan: str
    account_status: str
    created_at: str
    outstanding_balance: Optional[float] = None

@tool
def get_user_details(user_id: str) -> str:
    """
    Return a concise summary of a user's account.
    Use this when you need the user's name, email, plan type, or account status.
    """
    resp = httpx.get(
        f"https://api.example.com/users/{user_id}",
        headers={"Authorization": f"Bearer {_get_api_key()}"},
        timeout=10.0,
    )

    if resp.status_code == 404:
        return f"User {user_id!r} not found."
    resp.raise_for_status()

    raw = resp.json()

    # Extract only what the LLM needs; validate with Pydantic
    summary = UserSummary(
        id=raw["id"],
        name=f"{raw['profile']['first_name']} {raw['profile']['last_name']}",
        email=raw["contact"]["primary_email"],
        plan=raw["subscription"]["plan_name"],
        account_status=raw["status"],
        created_at=raw["created_at"][:10],  # date only, not full ISO timestamp
        outstanding_balance=raw.get("billing", {}).get("outstanding_amount"),
    )

    return summary.model_dump_json(indent=2)
```

**Why Pydantic for parsing:**
- Validates the response structure — crashes with a clear error if the API changes its schema.
- Provides automatic type coercion (string "123.45" → float 123.45).
- Documents the exact fields the LLM will receive.
- Makes the parsing logic testable independently of the HTTP call.

---

### Q6. How do you chain multiple API calls to complete a multi-step task? What are the design patterns?

**Answer.**

Multi-step API orchestration has two main patterns:

**Pattern 1 — Sequential dependent calls (waterfall):**
Each call depends on the output of the previous one. The LLM decides the sequence.

```python
# Example: Look up a customer → fetch their orders → get order details
# The LLM calls these tools one at a time, passing outputs as inputs.

@tool
def get_customer(email: str) -> str:
    """Look up a customer by email address. Returns customer_id and name."""
    ...

@tool
def get_customer_orders(customer_id: str) -> str:
    """List all orders for a customer. Returns order IDs and statuses."""
    ...

@tool
def get_order_details(order_id: str) -> str:
    """Get full details for a specific order including line items."""
    ...
```

The LLM drives the orchestration: it calls `get_customer`, reads the `customer_id` from the result, calls `get_customer_orders` with it, reads the order IDs, and calls `get_order_details` for each.

**Pattern 2 — Parallel independent calls (fan-out):**
Multiple calls that don't depend on each other can run concurrently. Implement this inside a single composite tool, not as multiple LLM turns.

```python
@tool
async def get_dashboard_data(customer_id: str) -> str:
    """
    Fetch all data needed for the customer dashboard in a single call.
    Returns account summary, recent orders, and support tickets in parallel.
    """
    account_task = asyncio.create_task(fetch_account(customer_id))
    orders_task = asyncio.create_task(fetch_recent_orders(customer_id))
    tickets_task = asyncio.create_task(fetch_support_tickets(customer_id))

    account, orders, tickets = await asyncio.gather(
        account_task, orders_task, tickets_task,
        return_exceptions=True,  # don't fail all if one fails
    )

    result = {}
    result["account"] = account if not isinstance(account, Exception) else f"Error: {account}"
    result["orders"] = orders if not isinstance(orders, Exception) else f"Error: {orders}"
    result["tickets"] = tickets if not isinstance(tickets, Exception) else f"Error: {tickets}"

    return json.dumps(result, indent=2)
```

**When to use each pattern:**
- Waterfall: When step N requires data from step N-1. Let the LLM drive — it handles branching logic naturally.
- Fan-out: When calls are independent and latency matters. Implement as a single tool — don't ask the LLM to issue parallel calls, as most LLMs call tools sequentially by default.

---

## Tier 3 — Advanced

### Q7. Design an async tool execution framework that handles concurrent API calls, enforces per-API rate limits, and propagates partial failures gracefully to the LLM.

**Answer.**

```python
"""
async_tool_executor.py

A framework for executing multiple API-backed tools concurrently while
enforcing per-API rate limits and handling partial failures.
"""
import asyncio
import json
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Awaitable

logger = logging.getLogger(__name__)


@dataclass
class ToolResult:
    tool_name: str
    success: bool
    data: Any = None
    error: str | None = None

    def to_context_string(self) -> str:
        if self.success:
            return f"[{self.tool_name}]: {json.dumps(self.data, default=str)}"
        return f"[{self.tool_name}] FAILED: {self.error}"


@dataclass
class RateLimiter:
    requests_per_minute: int
    _semaphore: asyncio.Semaphore = field(init=False)
    _interval: float = field(init=False)

    def __post_init__(self):
        # Allow bursting up to min(10, rpm) concurrent requests
        self._semaphore = asyncio.Semaphore(min(10, self.requests_per_minute))
        self._interval = 60.0 / self.requests_per_minute

    async def __aenter__(self):
        await self._semaphore.acquire()
        return self

    async def __aexit__(self, *_):
        # Release after the minimum inter-request interval
        await asyncio.sleep(self._interval)
        self._semaphore.release()


# Per-API rate limiters — configured based on each API's documented limits
RATE_LIMITERS: dict[str, RateLimiter] = {
    "crm_api":     RateLimiter(requests_per_minute=100),
    "billing_api": RateLimiter(requests_per_minute=30),
    "email_api":   RateLimiter(requests_per_minute=10),
}


async def execute_tool_with_limits(
    tool_name: str,
    api_key: str,
    fn: Callable[..., Awaitable[Any]],
    timeout_seconds: float = 15.0,
    **kwargs,
) -> ToolResult:
    """Execute a single tool call with rate limiting and timeout."""
    limiter = RATE_LIMITERS.get(api_key)
    try:
        if limiter:
            async with limiter:
                data = await asyncio.wait_for(fn(**kwargs), timeout=timeout_seconds)
        else:
            data = await asyncio.wait_for(fn(**kwargs), timeout=timeout_seconds)
        return ToolResult(tool_name=tool_name, success=True, data=data)

    except asyncio.TimeoutError:
        msg = f"timed out after {timeout_seconds}s"
        logger.warning("Tool %s %s", tool_name, msg)
        return ToolResult(tool_name=tool_name, success=False, error=msg)

    except Exception as exc:
        logger.exception("Tool %s raised an unexpected error", tool_name)
        return ToolResult(tool_name=tool_name, success=False, error=str(exc))


async def execute_tools_parallel(
    tool_calls: list[dict],
) -> tuple[list[ToolResult], str]:
    """
    Execute a list of tool calls concurrently.
    Returns (results, llm_context_string).
    """
    tasks = [
        execute_tool_with_limits(
            tool_name=tc["tool_name"],
            api_key=tc["api_key"],
            fn=tc["fn"],
            timeout_seconds=tc.get("timeout_seconds", 15.0),
            **tc.get("kwargs", {}),
        )
        for tc in tool_calls
    ]

    results: list[ToolResult] = await asyncio.gather(*tasks)

    # Summarise for the LLM: include all results (successes and failures)
    context_parts = [r.to_context_string() for r in results]
    failed = [r for r in results if not r.success]

    if failed:
        context_parts.append(
            f"\nNote: {len(failed)} of {len(results)} tool calls failed. "
            "Base your response on the available data and inform the user of any gaps."
        )

    return results, "\n".join(context_parts)


# ---------------------------------------------------------------------------
# Usage example
# ---------------------------------------------------------------------------
async def handle_customer_query(customer_id: str) -> str:
    """Fetch customer data from multiple APIs concurrently."""
    tool_calls = [
        {
            "tool_name": "get_profile",
            "api_key":   "crm_api",
            "fn":        fetch_crm_profile,
            "kwargs":    {"customer_id": customer_id},
        },
        {
            "tool_name": "get_billing",
            "api_key":   "billing_api",
            "fn":        fetch_billing_summary,
            "kwargs":    {"customer_id": customer_id},
            "timeout_seconds": 10.0,
        },
        {
            "tool_name": "get_tickets",
            "api_key":   "crm_api",
            "fn":        fetch_support_tickets,
            "kwargs":    {"customer_id": customer_id},
        },
    ]

    results, context = await execute_tools_parallel(tool_calls)
    return context


# Mock implementations for illustration
async def fetch_crm_profile(customer_id: str) -> dict:
    await asyncio.sleep(0.1)  # simulated latency
    return {"id": customer_id, "name": "Alice Smith", "plan": "enterprise"}

async def fetch_billing_summary(customer_id: str) -> dict:
    await asyncio.sleep(0.2)
    return {"outstanding": 0.0, "next_invoice": "2026-04-01"}

async def fetch_support_tickets(customer_id: str) -> list:
    await asyncio.sleep(0.15)
    return [{"id": "T-1234", "status": "open", "subject": "Login issue"}]
```

**Key design decisions explained:**

1. **Per-API semaphores + sleep**: Controls both concurrent requests (burst) and sustained rate (inter-request interval). This is more accurate than a simple token bucket for HTTP APIs that enforce per-minute limits.

2. **`return_exceptions=False` in individual tasks**: Errors are caught inside `execute_tool_with_limits` and converted to `ToolResult(success=False, ...)`. This means `asyncio.gather` never sees an exception — partial failures don't cancel the other running tasks.

3. **Context string includes failures**: The LLM must know which data is missing so it can give an accurate, qualified response rather than making up data for failed calls.

4. **Timeouts per tool**: Billing APIs may be slower than CRM APIs. Per-tool timeouts prevent a slow dependency from blocking the entire response.
