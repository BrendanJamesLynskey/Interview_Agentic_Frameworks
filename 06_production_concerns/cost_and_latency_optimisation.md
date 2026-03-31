# Cost and Latency Optimisation — Interview Questions

## Overview

Agentic systems are significantly more expensive and slower than single LLM calls. A multi-step agent may make 5-10 LLM calls per user request, each consuming thousands of tokens. At scale, unoptimised agents are cost-prohibitive. Latency is equally critical: users tolerate 2-3 seconds for a simple query, not 30+ seconds for an unoptimised agent loop.

---

## Tier 1 — Fundamentals

### Q1. What are the primary drivers of cost and latency in an agentic system?

**Answer.**

**Cost drivers:**

| Driver | Impact | Example |
|--------|--------|---------|
| Input tokens per LLM call | Dominant cost for most agents | Long system prompt × 5 LLM calls = high repeated cost |
| Output tokens per LLM call | More expensive per-token than input on most models | Verbose reasoning steps, overly long tool arguments |
| Number of LLM calls | Each call has a floor cost | Agent loops, unnecessary reasoning steps |
| Model tier | GPT-4o is 10-60× the cost of GPT-4o-mini | Using a flagship model for every step |
| Embedding calls | Often overlooked | Re-embedding the same documents on every query |

**Latency drivers:**

| Driver | Impact | Example |
|--------|--------|---------|
| Time-to-first-token (TTFT) | Perceived latency | Long prompt = slow prefill |
| Model generation time | Correlated with output length | Requesting long CoT responses |
| Number of sequential LLM calls | Additive latency | 5 sequential calls × 1s each = 5s minimum |
| Tool call latency | Depends on external service | Slow database query blocks agent progress |
| Serial vs. parallel tool calls | Parallelism eliminates wait | Two 500ms calls in series = 1s; in parallel = 500ms |

**The key insight:** Cost and latency are often correlated (fewer, shorter LLM calls reduce both), but not always. Streaming reduces perceived latency without reducing cost. Batching reduces cost but increases latency.

---

### Q2. What is semantic caching and how does it work?

**Answer.**

Semantic caching stores LLM responses indexed by the semantic meaning of the query (not the exact text). On a future query, if a sufficiently similar query is found in the cache, the stored response is returned without calling the LLM.

**How it works:**

```
Query: "What is the capital of France?"
    ↓
Embed query → [0.12, -0.34, 0.87, ...]
    ↓
Vector similarity search against cache index
    ↓
Hit found: "What's France's capital city?" → "Paris" (similarity: 0.97)
    ↓
Return cached response "Paris" ← LLM call avoided
```

**Implementation with LangChain:**

```python
from langchain.globals import set_llm_cache
from langchain_community.cache import RedisSemanticCache
from langchain_openai import OpenAIEmbeddings

# Set a global semantic cache backed by Redis
set_llm_cache(
    RedisSemanticCache(
        redis_url="redis://localhost:6379",
        embedding=OpenAIEmbeddings(model="text-embedding-3-small"),
        score_threshold=0.95,   # only cache-hit if similarity >= 0.95
        ttl=3600,               # cache entries expire after 1 hour
    )
)

# All subsequent LangChain LLM calls automatically use the cache
from langchain_openai import ChatOpenAI
llm = ChatOpenAI(model="gpt-4o-mini")
response = llm.invoke("What is the capital of France?")  # hits cache on repeat queries
```

**When semantic caching is effective:**
- FAQ-style queries that users ask repeatedly with slight phrasing variation.
- RAG systems where the same document is summarised many times.
- Customer service agents where users ask the same questions ("how do I cancel?").

**When it is not effective:**
- Highly personalised queries that include user-specific context (order IDs, names).
- Time-sensitive queries where the correct answer changes frequently.
- Multi-turn conversations where context differs even if the latest message is similar.

**Pitfall:** A similarity threshold that is too low returns wrong cached answers for superficially similar but semantically different queries. Always tune the threshold on a representative query set.

---

### Q3. How does model selection across pipeline steps reduce cost without degrading quality?

**Answer.**

Not every step in an agent pipeline requires the most capable model. Using an expensive model (GPT-4o, Claude 3.5 Sonnet) only for the steps that need deep reasoning, and a cheaper model (GPT-4o-mini, Claude Haiku) for simpler steps, can reduce cost by 10-50× with minimal quality impact.

**Step-to-model mapping:**

| Step | Complexity | Appropriate model |
|------|-----------|------------------|
| Intent classification | Low — choose from ~10 categories | GPT-4o-mini or fine-tuned classifier |
| Tool argument extraction | Medium — structured JSON extraction | GPT-4o-mini |
| Multi-step reasoning | High — requires synthesis and judgment | GPT-4o or Claude 3.5 Sonnet |
| Response formatting | Low — template filling | GPT-4o-mini |
| Embedding | Deterministic | text-embedding-3-small (10× cheaper than large) |
| Document summarisation | Medium — depends on document complexity | GPT-4o-mini for short docs, GPT-4o for long complex docs |

**Implementation in LangGraph:**

```python
from langchain_openai import ChatOpenAI

# Pre-instantiate models once — avoid per-request instantiation overhead
_CHEAP_MODEL  = ChatOpenAI(model="gpt-4o-mini", temperature=0)
_POWER_MODEL  = ChatOpenAI(model="gpt-4o",      temperature=0)


def node_classify_intent(state: dict) -> dict:
    """Route queries with the cheap model — classification is low-risk."""
    response = _CHEAP_MODEL.invoke([
        SystemMessage("Classify this query: finance / hr / engineering / other"),
        HumanMessage(state["query"]),
    ])
    return {"intent": response.content.strip()}


def node_generate_analysis(state: dict) -> dict:
    """Use the power model for the step that requires nuanced reasoning."""
    response = _POWER_MODEL.invoke(
        build_analysis_prompt(state)
    )
    return {"analysis": response.content}
```

**Measurement:** Before changing model tiers, establish quality baselines on an evaluation dataset per step. Degrade the model tier, re-evaluate, and only deploy if quality loss is within your acceptable range (e.g., < 2% drop in step accuracy).

---

## Tier 2 — Intermediate

### Q4. How do you reduce token usage in a long-running multi-turn agent? What are the compression techniques?

**Answer.**

In a multi-turn agent, every message in the conversation is re-sent with each LLM call. After 10 turns, the context can contain thousands of tokens of historical tool results that the LLM no longer needs.

**Technique 1 — Message truncation (sliding window):**

```python
from langchain_core.messages import BaseMessage, SystemMessage

def truncate_messages(
    messages: list[BaseMessage],
    max_tokens: int = 8000,
    keep_system: bool = True,
) -> list[BaseMessage]:
    """
    Keep the most recent messages that fit within max_tokens.
    Always keeps the system message.
    """
    from tiktoken import encoding_for_model
    enc = encoding_for_model("gpt-4o")

    system_msgs = [m for m in messages if isinstance(m, SystemMessage)]
    non_system  = [m for m in messages if not isinstance(m, SystemMessage)]

    # Count system token usage first
    system_tokens = sum(len(enc.encode(m.content)) for m in system_msgs)
    budget = max_tokens - system_tokens

    # Add messages from the end until budget is exhausted
    kept: list[BaseMessage] = []
    for msg in reversed(non_system):
        tokens = len(enc.encode(str(msg.content)))
        if tokens > budget:
            break
        kept.insert(0, msg)
        budget -= tokens

    return system_msgs + kept
```

**Technique 2 — Tool result compression:**

Large tool results (e.g., a 200-row database result) should be compressed before being stored in state.

```python
def compress_tool_result(result: str, max_chars: int = 500) -> str:
    """
    Truncate a tool result and append a token count note so the LLM
    knows data was omitted.
    """
    if len(result) <= max_chars:
        return result
    truncated = result[:max_chars]
    omitted_chars = len(result) - max_chars
    return truncated + f"\n... [{omitted_chars} characters omitted]"
```

**Technique 3 — Conversation summarisation:**

When the conversation exceeds a token threshold, replace the oldest N messages with a summary:

```python
async def summarise_old_messages(
    messages: list[BaseMessage],
    summarise_count: int = 10,
) -> list[BaseMessage]:
    """
    Replace the oldest `summarise_count` non-system messages with
    a single summary message.
    """
    system_msgs  = [m for m in messages if isinstance(m, SystemMessage)]
    non_system   = [m for m in messages if not isinstance(m, SystemMessage)]

    if len(non_system) <= summarise_count:
        return messages

    to_summarise = non_system[:summarise_count]
    remaining    = non_system[summarise_count:]

    summary_text = await _cheap_model.ainvoke([
        SystemMessage("Summarise this conversation history in 3-5 sentences. "
                      "Preserve key facts, decisions, and tool results."),
        HumanMessage(str(to_summarise)),
    ])

    from langchain_core.messages import HumanMessage
    summary_msg = HumanMessage(
        content=f"[Conversation history summary]: {summary_text.content}"
    )

    return system_msgs + [summary_msg] + remaining
```

---

### Q5. How does parallel tool execution reduce latency? How do you implement it in LangGraph?

**Answer.**

When the LLM issues multiple tool calls simultaneously (parallel function calling, supported by GPT-4o and Claude), LangGraph's `ToolNode` executes them concurrently by default.

**Without parallelism:**
```
LLM call 1 (500ms) → tool A (300ms) → tool B (400ms) → LLM call 2 (600ms)
Total: ~1,800ms
```

**With parallelism (LLM issues A and B in the same response):**
```
LLM call 1 (500ms) → [tool A || tool B] (400ms max) → LLM call 2 (600ms)
Total: ~1,500ms  (saved 300ms)
```

**Explicit parallel fan-out in LangGraph:**

```python
from langgraph.graph import StateGraph, START, END
import asyncio

async def node_parallel_fetch(state: dict) -> dict:
    """
    Custom node that explicitly fans out to multiple data sources
    and collects results, even if the LLM didn't request parallel calls.
    """
    customer_id = state["customer_id"]

    # Launch all fetches concurrently
    results = await asyncio.gather(
        fetch_orders(customer_id),
        fetch_tickets(customer_id),
        fetch_account(customer_id),
        return_exceptions=True,  # partial failure tolerance
    )

    return {
        "orders":  results[0] if not isinstance(results[0], Exception) else [],
        "tickets": results[1] if not isinstance(results[1], Exception) else [],
        "account": results[2] if not isinstance(results[2], Exception) else {},
    }
```

**Prompting the LLM to use parallel tool calls:**

Add to your system prompt:
```
When you need information from multiple independent sources, call all relevant
tools simultaneously in a single response rather than one at a time.
```

---

### Q6. What is the role of streaming in perceived latency for agentic interfaces? How do you implement it?

**Answer.**

Streaming does not reduce actual latency — the agent still does the same work. It reduces perceived latency by showing the user something is happening. For agents with 3-5 second total latency, streaming the final response text can make the experience feel responsive.

**Where streaming helps:**
- Streaming the final LLM response text (the answer to the user) — most impactful.
- Streaming intermediate reasoning steps or tool call announcements — "Checking your account..."

**Where streaming does not help:**
- Tool execution (tools don't stream — you get the result when done).
- The waiting period between tool calls (the LLM is deciding what to do next).

**Implementation with `astream_events`:**

```python
from langchain_core.messages import HumanMessage

async def stream_agent_response(agent, query: str):
    """
    Stream agent execution events to the client, yielding:
    - Tool call announcements (e.g., "Looking up your account...")
    - Final response tokens as they are generated
    """
    async for event in agent.astream_events(
        {"messages": [HumanMessage(content=query)]},
        version="v2",
    ):
        kind = event["event"]
        name = event.get("name", "")
        data = event.get("data", {})

        if kind == "on_tool_start":
            # Announce tool use so the user knows something is happening
            tool_name = name
            friendly = _tool_friendly_name(tool_name)
            yield f"data: {json.dumps({'type': 'thinking', 'text': friendly})}\n\n"

        elif kind == "on_chat_model_stream":
            # Stream final response tokens
            chunk = data.get("chunk")
            if chunk and hasattr(chunk, "content") and chunk.content:
                yield f"data: {json.dumps({'type': 'token', 'text': chunk.content})}\n\n"

        elif kind == "on_chain_end" and name == "CustomerServiceAgent":
            yield f"data: {json.dumps({'type': 'done'})}\n\n"


def _tool_friendly_name(tool_name: str) -> str:
    return {
        "lookup_customer":   "Looking up your account...",
        "get_recent_orders": "Checking your recent orders...",
        "get_tickets":       "Reviewing your support history...",
        "issue_refund":      "Processing your refund...",
    }.get(tool_name, f"Using {tool_name}...")
```

**Server-Sent Events endpoint (FastAPI):**

```python
from fastapi import FastAPI
from fastapi.responses import StreamingResponse

app = FastAPI()

@app.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    return StreamingResponse(
        stream_agent_response(agent, request.message),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
```

---

## Tier 3 — Advanced

### Q7. Design a comprehensive token budget management system for a production agent that handles 1 million requests per day at a cost target of $0.005 per request.

**Answer.**

**Target arithmetic:**
- $0.005/request × 1,000,000 requests/day = $5,000/day budget
- At GPT-4o-mini pricing ($0.15/1M input, $0.60/1M output): $5,000 buys approximately:
  - 1M requests × ~30,000 input tokens + ~500 output tokens = 30B input + 500M output tokens
  - Cost: 30B × $0.15/1M + 0.5B × $0.60/1M = $4,500 + $300 = $4,800 — feasible with margin

**System design:**

```python
from dataclasses import dataclass
import tiktoken

@dataclass
class TokenBudget:
    """Per-request token allocation policy."""
    max_input_tokens: int    = 20_000
    max_output_tokens: int   = 500
    max_tool_result_chars: int = 2_000   # compress tool results above this
    max_messages: int        = 20        # truncate history above this count
    max_llm_calls: int       = 5        # abort after this many LLM calls


def build_token_budget_enforcer(budget: TokenBudget):
    """
    Return a LangChain runnable that enforces the token budget at each step.
    """
    enc = tiktoken.encoding_for_model("gpt-4o-mini")

    def count_tokens(messages: list) -> int:
        return sum(len(enc.encode(str(m.content))) for m in messages)

    def enforce(state: dict) -> dict:
        messages = state.get("messages", [])
        llm_call_count = state.get("llm_call_count", 0)

        # Abort if LLM call limit reached
        if llm_call_count >= budget.max_llm_calls:
            raise RuntimeError(
                f"Token budget exceeded: {budget.max_llm_calls} LLM calls reached. "
                "Returning partial result."
            )

        # Truncate tool results
        new_messages = []
        for msg in messages:
            if hasattr(msg, "content") and isinstance(msg.content, str):
                if len(msg.content) > budget.max_tool_result_chars:
                    msg = msg.copy(
                        update={"content": compress_tool_result(msg.content, budget.max_tool_result_chars)}
                    )
            new_messages.append(msg)

        # Truncate message history
        if len(new_messages) > budget.max_messages:
            system = [m for m in new_messages if m.type == "system"]
            non_system = [m for m in new_messages if m.type != "system"]
            non_system = non_system[-budget.max_messages:]
            new_messages = system + non_system

        # Verify total input tokens
        total_input = count_tokens(new_messages)
        if total_input > budget.max_input_tokens:
            # Emergency truncation: drop oldest non-system messages
            while total_input > budget.max_input_tokens and len(new_messages) > 2:
                new_messages.pop(1)  # remove oldest non-system
                total_input = count_tokens(new_messages)

        return {
            **state,
            "messages": new_messages,
            "llm_call_count": llm_call_count + 1,
            "estimated_input_tokens": total_input,
        }

    return enforce


# Model routing by query complexity (cost optimisation)
_ROUTER_MODEL  = ChatOpenAI(model="gpt-4o-mini", temperature=0, max_tokens=50)
_SIMPLE_MODEL  = ChatOpenAI(model="gpt-4o-mini", temperature=0, max_tokens=500)
_COMPLEX_MODEL = ChatOpenAI(model="gpt-4o",      temperature=0, max_tokens=500)


async def route_to_model(state: dict):
    """Classify the query complexity and route to the appropriate model."""
    query = state["messages"][-1].content
    classification = await _ROUTER_MODEL.ainvoke(
        f"Classify this query complexity: 'simple' or 'complex'. "
        f"Simple = factual lookup. Complex = reasoning, synthesis, or multi-step.\n"
        f"Query: {query}\nAnswer with one word:"
    )
    complexity = classification.content.strip().lower()
    model = _COMPLEX_MODEL if "complex" in complexity else _SIMPLE_MODEL
    return {"model": model, "complexity": complexity}
```

**Cost monitoring and auto-scaling policy:**

```python
# Prometheus metric: track daily spend
from prometheus_client import Counter, Gauge

DAILY_COST_USD = Gauge("agent_daily_cost_usd", "Estimated daily LLM spend in USD")
TOKENS_USED = Counter("agent_tokens_total", "Total tokens consumed", ["model", "type"])

def record_token_usage(model: str, input_tokens: int, output_tokens: int) -> float:
    pricing = MODEL_PRICING.get(model, {"input": 0, "output": 0})
    cost = input_tokens * pricing["input"] + output_tokens * pricing["output"]
    TOKENS_USED.labels(model=model, type="input").inc(input_tokens)
    TOKENS_USED.labels(model=model, type="output").inc(output_tokens)
    return cost
```

**If budget is exceeded:**
1. Alert on-call immediately.
2. Auto-degrade all new requests to GPT-4o-mini regardless of complexity classification.
3. Tighten token budget limits by 20% (max_tool_result_chars, max_messages).
4. If still over budget after 15 minutes, enable queue-based rate limiting at the API gateway (serve only N% of traffic, queue the rest).
