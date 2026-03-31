# Streaming and UX — Interview Questions

## Overview

Streaming transforms agent interfaces from "wait 10 seconds, then get an answer" to "watch the agent think and respond in real time." LangChain and LangGraph provide rich streaming APIs including token-by-token streaming, event-based streaming, and structured progress events. Designing good streaming UX requires understanding both the technical APIs and the user experience implications.

---

## Tier 1 — Fundamentals

### Q1. What is token-by-token streaming in LangChain, and how do you implement it?

**Answer.**

Token-by-token streaming means the LLM's response is delivered incrementally as each token is generated, rather than waiting for the complete response. This reduces time-to-first-token visible to the user from several seconds to a few hundred milliseconds.

**Synchronous streaming:**

```python
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage

llm = ChatOpenAI(model="gpt-4o-mini", streaming=True)

# .stream() yields AIMessageChunk objects one at a time
for chunk in llm.stream([HumanMessage(content="Explain neural networks in 3 sentences.")]):
    print(chunk.content, end="", flush=True)  # prints each token as it arrives
```

**Async streaming (preferred for web applications):**

```python
async def stream_to_client(query: str):
    llm = ChatOpenAI(model="gpt-4o-mini")
    async for chunk in llm.astream([HumanMessage(content=query)]):
        yield chunk.content  # yield each token to the caller
```

**Streaming with LCEL chains:**

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

chain = (
    ChatPromptTemplate.from_template("Summarise this document: {text}")
    | ChatOpenAI(model="gpt-4o-mini")
    | StrOutputParser()
)

# The chain propagates streaming automatically
async for token in chain.astream({"text": document_text}):
    print(token, end="", flush=True)
```

**Key limitation:** Structured output parsers (JSON, Pydantic) cannot stream individual tokens because they need the complete output to parse. If you need streaming AND structured output, stream tokens to the UI, then parse the complete response after accumulation.

---

### Q2. What is `astream_events` and how does it differ from `astream`?

**Answer.**

`astream` yields the final output chunks of a runnable — just the text tokens for an LLM call, just the final message for a chain.

`astream_events` yields granular lifecycle events for every component in the pipeline, including nested components. It is essential for agentic applications because it lets you observe intermediate steps, not just the final output.

**Event types in `astream_events`:**

| Event | Description |
|-------|-------------|
| `on_chain_start` | A chain/agent began executing |
| `on_chain_end` | A chain/agent finished |
| `on_chat_model_start` | LLM call began |
| `on_chat_model_stream` | An LLM token was generated |
| `on_chat_model_end` | LLM call finished |
| `on_tool_start` | A tool call began |
| `on_tool_end` | A tool call finished |
| `on_retriever_start` | A retriever call began |
| `on_retriever_end` | A retriever call finished |

**Usage example:**

```python
async def process_events(agent, query: str):
    async for event in agent.astream_events(
        {"messages": [HumanMessage(content=query)]},
        version="v2",
    ):
        event_type = event["event"]
        name = event.get("name", "")
        data = event.get("data", {})

        if event_type == "on_tool_start":
            print(f"[TOOL START] {name}({data.get('input', '')})")

        elif event_type == "on_tool_end":
            print(f"[TOOL END]   {name} → {str(data.get('output', ''))[:100]}")

        elif event_type == "on_chat_model_stream":
            chunk = data.get("chunk")
            if chunk and chunk.content:
                print(chunk.content, end="", flush=True)  # stream final response

        elif event_type == "on_chat_model_end":
            print()  # newline after streamed response
            usage = data.get("output", {}).get("usage_metadata", {})
            print(f"[TOKENS] input={usage.get('input_tokens', '?')} output={usage.get('output_tokens', '?')}")
```

**When to use `astream_events` instead of `astream`:**
- Any time you want to display intermediate steps to the user.
- Any time you need to log tool call details for observability.
- Any time you need to differentiate between an LLM reasoning step and the final user-facing response.

---

## Tier 2 — Intermediate

### Q3. How do you implement streaming in a LangGraph agent? What are the available streaming modes?

**Answer.**

LangGraph supports four streaming modes, each providing different granularity:

**Mode 1: `values` — emit the full state after each node**

```python
# Suitable for: knowing when each step completes and what state it produced
async for state_snapshot in graph.astream(
    initial_state,
    stream_mode="values",
):
    print(f"State keys: {list(state_snapshot.keys())}")
    if "summary" in state_snapshot:
        print(f"Summary ready: {state_snapshot['summary'][:100]}...")
```

**Mode 2: `updates` — emit only the state delta after each node**

```python
# Suitable for: incremental UI updates (more efficient than "values")
async for update in graph.astream(
    initial_state,
    stream_mode="updates",
):
    for node_name, node_output in update.items():
        print(f"Node '{node_name}' produced: {list(node_output.keys())}")
```

**Mode 3: `messages` — emit individual message chunks (enables token streaming)**

```python
# Suitable for: displaying the agent's text response token by token
async for msg_chunk, metadata in graph.astream(
    initial_state,
    stream_mode="messages",
):
    if hasattr(msg_chunk, "content") and msg_chunk.content:
        print(msg_chunk.content, end="", flush=True)
    # metadata contains: {"langgraph_node": "generate_response", "langgraph_step": 3}
```

**Mode 4: `debug` — emit all internal events (most verbose)**

```python
# Suitable for: debugging graph execution; not for production streaming
async for event in graph.astream(initial_state, stream_mode="debug"):
    print(event["type"], event.get("step"))
```

**Combining multiple modes:**

```python
# Get both token-level streaming and node-level updates simultaneously
async for event in graph.astream(
    initial_state,
    stream_mode=["messages", "updates"],
):
    event_type, data = event
    if event_type == "messages":
        msg_chunk, meta = data
        if msg_chunk.content:
            yield {"type": "token", "text": msg_chunk.content, "node": meta["langgraph_node"]}
    elif event_type == "updates":
        for node, output in data.items():
            yield {"type": "step_complete", "node": node}
```

---

### Q4. What are the UX patterns for streaming agentic interfaces? How do you design a good real-time user experience?

**Answer.**

A naive streaming implementation just streams tokens and provides no feedback about what the agent is doing. Good agentic UX requires intentional design.

**Pattern 1 — Progress announcements:**

Show the user what the agent is doing before the answer appears.

```python
TOOL_DESCRIPTIONS = {
    "lookup_customer":    "Looking up your account...",
    "get_recent_orders":  "Checking your recent orders...",
    "search_knowledge":   "Searching knowledge base...",
    "run_sql_query":      "Running database query...",
    "issue_refund":       "Processing refund...",
}

async def stream_with_progress(agent, query: str):
    """Yield progress events and then stream the final response."""
    async for event in agent.astream_events({"messages": [HumanMessage(query)]}, version="v2"):
        if event["event"] == "on_tool_start":
            tool_name = event["name"]
            msg = TOOL_DESCRIPTIONS.get(tool_name, f"Using {tool_name}...")
            yield {"type": "progress", "message": msg}

        elif event["event"] == "on_chat_model_stream":
            chunk = event["data"].get("chunk")
            if chunk and chunk.content:
                yield {"type": "token", "text": chunk.content}
```

**Pattern 2 — Differentiate reasoning from response:**

In some UX patterns, showing the agent's "thinking" (reasoning steps, tool decisions) separately from the final answer helps users understand and trust the agent.

```python
# Tag the final response node so you can distinguish it
async for event in agent.astream_events({...}, version="v2"):
    meta = event.get("metadata", {})
    if event["event"] == "on_chat_model_stream":
        is_final = meta.get("langgraph_node") == "generate_final_response"
        yield {
            "type": "final_token" if is_final else "thinking_token",
            "text": event["data"]["chunk"].content,
        }
```

**Pattern 3 — Skeleton / placeholder UI:**

Before any streaming begins, render placeholder UI elements so the page doesn't appear to be loading a blank state.

```
User: "What's my account status?"
[Immediately rendered]:
  ┌─────────────────────────┐
  │  Checking your account  │   ← placeholder, rendered before first event
  │  ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓  │   ← animated loading bar
  └─────────────────────────┘
[After tool call completes]:
  ┌─────────────────────────────────────────────────┐
  │  Your account is active on the Professional     │  ← token-streamed response
  │  plan. Your last payment...                     │
  └─────────────────────────────────────────────────┘
```

**Pattern 4 — Interruptible streaming:**

Allow users to cancel a slow agent mid-stream.

```python
# FastAPI with cancellation support
@app.post("/chat/stream")
async def chat_stream(request: Request, chat_request: ChatRequest):
    async def generate():
        try:
            async for event in stream_with_progress(agent, chat_request.message):
                if await request.is_disconnected():
                    # Client cancelled — stop generating
                    break
                yield f"data: {json.dumps(event)}\n\n"
        except asyncio.CancelledError:
            pass  # Client disconnected — clean exit

    return StreamingResponse(generate(), media_type="text/event-stream")
```

**Pattern 5 — Streaming intermediate data, not just text:**

For dashboard-style agents, stream structured data cards rather than raw text.

```python
# Instead of streaming "Here are your orders: Order 1001, $49.99..."
# Stream the structured data for the UI to render as cards
yield {"type": "orders_data", "orders": orders}
# The frontend renders these as styled cards, not raw text
```

---

### Q5. How does streaming interact with tool calls? What are the limitations?

**Answer.**

Tool calls complicate streaming in two ways:

1. **Tool call arguments must be accumulated before execution**: When the LLM is streaming a tool call, the arguments arrive as partial JSON fragments. You cannot execute the tool until all the arguments have been received and assembled.

```python
# During streaming, tool calls arrive incrementally:
# Chunk 1: AIMessageChunk(tool_call_chunks=[{"name": "get_cust", "args": '{"em'}])
# Chunk 2: AIMessageChunk(tool_call_chunks=[{"args": 'ail": "alice@'}])
# Chunk 3: AIMessageChunk(tool_call_chunks=[{"args": 'example.com"}'])
# → Only after chunk 3 can you execute the tool

# LangGraph handles this automatically: tool calls are executed after
# the full AIMessage is assembled, not per-chunk.
```

2. **Tool execution does not stream**: Most tools return a complete result when finished — there is no "partial result" mid-execution. The user sees nothing while the tool runs.

**Strategies for the tool-call waiting period:**

```python
# Strategy A: Show a progress indicator with elapsed time
async for event in agent.astream_events({...}, version="v2"):
    if event["event"] == "on_tool_start":
        yield {"type": "tool_start", "tool": event["name"], "started_at": time.time()}
    elif event["event"] == "on_tool_end":
        yield {"type": "tool_end", "tool": event["name"]}

# Strategy B: For long-running tools, implement the tool itself as a streaming tool
# (returns intermediate progress as a series of ToolMessages)
# This is non-standard and requires custom tooling

# Strategy C: Run tools in the background and show other useful information
# while waiting — e.g., partial results from already-completed parallel calls
```

**Streaming tool results that are themselves long:**

If a tool returns a large amount of text (e.g., a document), you can stream the final LLM synthesis of that text even though the tool result arrived all at once:

```python
# The tool execution completes instantly (from streaming perspective)
# but the LLM synthesises the result token-by-token as it streams
# So: tool_end → [500ms LLM processing] → first token streamed
```

---

## Tier 3 — Advanced

### Q6. Design a production streaming API for an agentic assistant that supports both SSE and WebSocket clients, handles reconnection, and provides replay of missed events.

**Answer.**

**Event envelope design:**

Every event has a monotonically increasing sequence number so clients can detect gaps and request replays.

```python
from dataclasses import dataclass, field
import time
import uuid

@dataclass
class StreamEvent:
    sequence: int          # monotonically increasing per session
    event_type: str        # "token" | "progress" | "tool_start" | "tool_end" | "done" | "error"
    session_id: str
    data: dict
    timestamp: float = field(default_factory=time.time)

    def to_sse(self) -> str:
        return (
            f"id: {self.sequence}\n"
            f"event: {self.event_type}\n"
            f"data: {json.dumps(self.data)}\n\n"
        )
```

**Event buffer for replay:**

```python
import asyncio
from collections import deque

class SessionEventBuffer:
    """
    Stores recent events so a reconnecting client can catch up.
    Events are kept for TTL_SECONDS after they are produced.
    """
    TTL_SECONDS = 60

    def __init__(self):
        self._events: deque[StreamEvent] = deque(maxlen=200)  # max 200 events
        self._lock = asyncio.Lock()

    async def add(self, event: StreamEvent) -> None:
        async with self._lock:
            self._events.append(event)

    async def events_since(self, sequence: int) -> list[StreamEvent]:
        """Return all events with sequence > `sequence`."""
        async with self._lock:
            cutoff_time = time.time() - self.TTL_SECONDS
            return [
                e for e in self._events
                if e.sequence > sequence and e.timestamp >= cutoff_time
            ]
```

**FastAPI SSE endpoint with reconnection support:**

```python
from fastapi import FastAPI, Request, Response
from fastapi.responses import StreamingResponse

app = FastAPI()
session_buffers: dict[str, SessionEventBuffer] = {}

@app.post("/chat/stream/{session_id}")
async def chat_stream(
    session_id: str,
    chat_request: ChatRequest,
    request: Request,
    last_event_id: str | None = Header(default=None),  # standard SSE reconnect header
):
    """
    SSE endpoint. If Last-Event-ID header is present, replay missed events
    before resuming live streaming.
    """
    buffer = session_buffers.setdefault(session_id, SessionEventBuffer())
    sequence_counter = 0

    async def generate():
        nonlocal sequence_counter

        # Replay missed events if client is reconnecting
        if last_event_id is not None:
            try:
                last_seq = int(last_event_id)
                missed = await buffer.events_since(last_seq)
                for event in missed:
                    yield event.to_sse()
                if missed:
                    sequence_counter = missed[-1].sequence
            except ValueError:
                pass  # Invalid Last-Event-ID — start fresh

        # Stream new events from the agent
        try:
            async for raw_event in stream_with_progress(agent, chat_request.message):
                if await request.is_disconnected():
                    break

                sequence_counter += 1
                stream_event = StreamEvent(
                    sequence=sequence_counter,
                    event_type=raw_event["type"],
                    session_id=session_id,
                    data=raw_event,
                )
                await buffer.add(stream_event)
                yield stream_event.to_sse()

        except Exception as exc:
            error_event = StreamEvent(
                sequence=sequence_counter + 1,
                event_type="error",
                session_id=session_id,
                data={"message": "An error occurred. Please try again."},
            )
            await buffer.add(error_event)
            yield error_event.to_sse()

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",      # disable nginx buffering
            "Connection": "keep-alive",
        },
    )
```

**WebSocket support for bidirectional communication:**

```python
from fastapi import WebSocket, WebSocketDisconnect

@app.websocket("/chat/ws/{session_id}")
async def chat_websocket(websocket: WebSocket, session_id: str):
    """
    WebSocket endpoint: client can send messages AND receive streaming events.
    Useful for multi-turn conversations with interruption support.
    """
    await websocket.accept()
    buffer = session_buffers.setdefault(session_id, SessionEventBuffer())

    try:
        while True:
            # Receive user message
            message = await websocket.receive_text()
            data = json.loads(message)

            if data.get("type") == "cancel":
                # Client can cancel an in-progress response
                break

            query = data.get("query", "")
            sequence_counter = 0

            # Stream agent response back over the WebSocket
            async for raw_event in stream_with_progress(agent, query):
                sequence_counter += 1
                event = StreamEvent(
                    sequence=sequence_counter,
                    event_type=raw_event["type"],
                    session_id=session_id,
                    data=raw_event,
                )
                await buffer.add(event)
                await websocket.send_text(event.to_sse())

    except WebSocketDisconnect:
        pass  # Client disconnected — clean exit
```

**Choosing SSE vs. WebSocket:**

| Aspect | SSE | WebSocket |
|--------|-----|-----------|
| Direction | Server → Client only | Bidirectional |
| Reconnection | Built-in (Last-Event-ID) | Must implement manually |
| Proxies/firewalls | Works through most (standard HTTP) | May need special config |
| Multi-turn | Requires new request per turn | Single connection for whole session |
| Use when | Simple query → stream response | Interactive multi-turn agent |
