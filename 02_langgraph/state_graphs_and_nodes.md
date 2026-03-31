# State Graphs and Nodes — Interview Questions

LangGraph is a library built on top of LangChain for constructing stateful, multi-step agent applications as graphs. Its core abstraction is the `StateGraph`: a directed graph where nodes are Python functions that read and write a shared state dict. This is the foundational topic for all LangGraph interviews.

---

## Fundamentals

### Q1. What is a `StateGraph` and what problem does it solve over plain LCEL?

**Question:** Explain `StateGraph`. What capabilities does it add over an LCEL `RunnableSequence`?

**Answer:**

A `StateGraph` is a directed graph of `(node_function, edge)` pairs where all nodes share a common typed state. Unlike `RunnableSequence` (which is always linear), `StateGraph` supports:

1. **Cycles:** Nodes can loop back to previous nodes — essential for agents that retry or iterate
2. **Conditional branching:** The next node to execute can be chosen at runtime based on the current state
3. **Persistent state:** The entire state can be checkpointed to a database between steps, enabling pause/resume
4. **Human-in-the-loop:** Execution can be paused before specific nodes for human approval
5. **Parallel subgraphs:** Multiple independent node branches can be defined

```python
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

# 1. Define the state schema
class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    step_count: int

# 2. Define node functions
def node_a(state: AgentState) -> dict:
    return {"step_count": state["step_count"] + 1}

def node_b(state: AgentState) -> dict:
    return {"step_count": state["step_count"] + 1}

# 3. Build the graph
graph = StateGraph(AgentState)
graph.add_node("a", node_a)
graph.add_node("b", node_b)
graph.add_edge(START, "a")
graph.add_edge("a", "b")
graph.add_edge("b", END)

# 4. Compile to a runnable
app = graph.compile()

# 5. Invoke
result = app.invoke({"messages": [], "step_count": 0})
print(result["step_count"])  # 2
```

**LCEL comparison:** In LCEL, `prompt | llm | parser` is a fixed sequence with no cycles. If the LLM output needs to be re-evaluated, you must restructure the entire chain. In LangGraph, adding a loop is a single `add_edge` call.

---

### Q2. What is a TypedDict state schema and what are the rules for defining one?

**Question:** Explain the role of the TypedDict in `StateGraph`. What constraints apply to state fields?

**Answer:**

The TypedDict passed to `StateGraph(schema)` defines the shape of the shared state dict. It specifies:

- What keys exist in the state
- The type of each value
- How updates to each key are merged (via `Annotated` reducer functions)

**Default merge behaviour (no reducer):** If a node returns `{"key": new_value}`, the key is **replaced** with `new_value`:

```python
class SimpleState(TypedDict):
    query: str           # replaced on every update
    result: str          # replaced on every update
    attempt_count: int   # replaced on every update
```

**Reducer behaviour (with `Annotated`):** The reducer function is called with `(current_value, new_value)` and its return value becomes the new state:

```python
from typing import Annotated
from operator import add

class ReducerState(TypedDict):
    messages: Annotated[list, add_messages]   # append new messages
    scores: Annotated[list[float], add]       # extend list with operator.add
    step_count: Annotated[int, lambda a, b: a + b]  # custom accumulator
```

**Rules:**
1. All keys must have a type annotation. Unannotated keys will cause a runtime error.
2. Reducers must be commutative-safe — they are called once per update, not batched.
3. State values must be serialisable to JSON if you are using a database checkpointer.
4. You cannot have nested mutable defaults directly — use `Annotated[list, ...]` with a reducer instead.
5. The state TypedDict is the **single source of truth** — nodes communicate exclusively through it.

---

### Q3. What are `START` and `END` and why are they needed?

**Question:** Explain the `START` and `END` sentinel nodes. What happens if you omit them?

**Answer:**

`START` and `END` are special sentinel string constants (`"__start__"` and `"__end__"`) that serve as virtual entry and exit points for the graph:

- `START` marks where `invoke` / `stream` begins injecting input into the graph
- `END` marks a terminal state — when the graph transitions to `END`, execution stops

```python
from langgraph.graph import StateGraph, START, END

graph = StateGraph(MyState)
graph.add_node("process", process_fn)
graph.add_node("finalise", finalise_fn)

graph.add_edge(START, "process")        # define entry point
graph.add_edge("process", "finalise")
graph.add_edge("finalise", END)         # define exit point

app = graph.compile()
```

**Note**: The older methods `set_entry_point()` and `set_finish_point()` were removed in LangGraph 0.2.
Always use `add_edge(START, ...)` and `add_edge(..., END)` instead.

**What happens without them:**
- Without an edge from `START`, `compile()` raises `GraphRecursionError` or the graph never executes
- Without any edge to `END`, the graph runs until `recursion_limit` is hit and raises `GraphRecursionError`

**Multiple entry points:** A graph can have multiple edges from `START`, which runs all target nodes in parallel as the first step. This is the pattern for fan-out architectures.

---

### Q4. How do node functions update state?

**Question:** What is the contract for a node function's return value? What happens to keys that are not returned?

**Answer:**

A node function in LangGraph must:
1. Accept the current state as its first argument (typed as the state TypedDict)
2. Return a **dict** containing only the keys it wants to update

```python
from typing import TypedDict

class State(TypedDict):
    query: str
    context: list[str]
    answer: str
    step: int

def retrieval_node(state: State) -> dict:
    # Only update 'context' and 'step'
    docs = retrieve(state["query"])
    return {
        "context": [d.page_content for d in docs],
        "step": state["step"] + 1,
        # 'query' and 'answer' are NOT in this dict — they are unchanged
    }
```

**Key rule:** Keys not present in the return dict are **not touched**. They keep their current state values. This partial update semantics is fundamental — nodes should only return the keys they are responsible for.

**Returning `None` or empty dict:** Returning `{}` or `None` from a node makes no state changes. This is valid and sometimes intentional (e.g., a logging node that has side effects but no state changes).

**Type safety:** LangGraph does not enforce that the returned dict keys match the state schema at runtime (as of 2025), but using type annotations on the function signature helps with IDE tooling and explicit contracts.

---

### Q5. What does `graph.compile()` do and what configuration does it accept?

**Question:** What does `compile()` produce and what are its most important parameters?

**Answer:**

`compile()` validates the graph structure (checks for unreachable nodes, missing edges) and returns a `CompiledGraph` object that implements the `Runnable` interface. It accepts:

```python
from langgraph.checkpoint.memory import MemorySaver

checkpointer = MemorySaver()

app = graph.compile(
    checkpointer=checkpointer,       # enables persistence; required for HITL
    interrupt_before=["human_node"], # pause BEFORE these nodes (HITL)
    interrupt_after=["llm_node"],    # pause AFTER these nodes
    debug=True,                      # print detailed execution trace to stdout
    store=shared_store,              # cross-thread shared state store
)
```

**What compile does internally:**
1. Validates that every `add_edge` target node has been `add_node`'d
2. Validates that there is at least one path from `START` to `END`
3. Detects unreachable nodes (warning, not error)
4. Builds the internal execution plan (topological sort for linear paths)
5. Wraps the graph in a `Pregel`-style execution engine

**The compiled app is a Runnable:**
```python
# All Runnable methods are available
result = app.invoke({"messages": [], "step": 0})
result = await app.ainvoke(...)
for chunk in app.stream(...):
    ...
```

**Recompilation:** You can call `compile()` multiple times on the same `StateGraph` with different parameters (e.g., different checkpointers for test vs. production) without modifying the graph definition.

---

## Intermediate

### Q6. How does `Annotated` with `operator.add` work for message accumulation?

**Question:** Explain why `messages: Annotated[list[BaseMessage], add_messages]` is used instead of a plain `list[BaseMessage]`. What would break without it?

**Answer:**

Without `Annotated`, every node that returns `{"messages": [...]}` would **replace** the entire message list. This means:

```python
# WITHOUT add_messages reducer:
class BrokenState(TypedDict):
    messages: list[BaseMessage]

def node_a(state):
    return {"messages": [AIMessage("Hello")]}  # replaces all messages

def node_b(state):
    return {"messages": [AIMessage("World")]}  # replaces all messages — "Hello" is gone!
```

With `add_messages`, each node's returned messages are **appended** to the existing list:

```python
from typing import Annotated
from langgraph.graph.message import add_messages

class CorrectState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

def node_a(state):
    return {"messages": [AIMessage("Hello")]}  # appends "Hello"

def node_b(state):
    return {"messages": [AIMessage("World")]}  # appends "World"
    # messages is now [AIMessage("Hello"), AIMessage("World")]
```

**Additional behaviour of `add_messages`:**
- **Deduplication by ID:** If a returned message has the same `id` as an existing message, it replaces that message in place. This supports streaming updates (e.g., building up a message incrementally).
- **`RemoveMessage`:** Returning `RemoveMessage(id=x)` removes the message with that ID. This is how you implement message trimming within the graph.

**Why not use `operator.add` directly?** `operator.add` on lists concatenates them (`[1] + [2] = [1, 2]`). `add_messages` has the same basic behaviour but adds the ID-based deduplication and removal semantics needed for chat message management.

---

### Q7. How do you build a graph with multiple nodes that share work on a common state?

**Question:** Design a three-node document processing pipeline: a fetch node, a summarise node, and a classify node, all sharing a common state. Show the full graph definition.

**Answer:**

```python
from typing import TypedDict, Optional
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langgraph.graph import StateGraph, START, END


class DocumentState(TypedDict):
    document_url: str
    raw_content: Optional[str]
    summary: Optional[str]
    category: Optional[str]
    confidence: Optional[float]
    processing_error: Optional[str]


def fetch_node(state: DocumentState) -> dict:
    """Fetch document content from URL."""
    url = state["document_url"]
    try:
        # In production: use httpx or requests
        content = f"Mock content fetched from {url}. This is sample text about AI systems."
        return {"raw_content": content, "processing_error": None}
    except Exception as e:
        return {"processing_error": f"Fetch failed: {e}", "raw_content": None}


def summarise_node(state: DocumentState, llm: BaseChatModel) -> dict:
    """Summarise the document content."""
    if state.get("processing_error") or not state.get("raw_content"):
        return {}  # skip — upstream failed

    content = state["raw_content"]
    # In production: call llm.invoke(...)
    summary = f"Summary of {len(content)} characters: {content[:50]}..."
    return {"summary": summary}


def classify_node(state: DocumentState, llm: BaseChatModel) -> dict:
    """Classify the document into a category."""
    if state.get("processing_error") or not state.get("summary"):
        return {}  # skip — upstream failed

    summary = state["summary"]
    # In production: call llm.invoke(...)
    category = "technology" if "AI" in summary else "general"
    return {"category": category, "confidence": 0.92}


def build_pipeline(llm: BaseChatModel) -> object:
    """Build and compile the document processing graph."""
    from functools import partial

    # Bind the LLM to nodes that need it
    bound_summarise = partial(summarise_node, llm=llm)
    bound_classify = partial(classify_node, llm=llm)

    graph = StateGraph(DocumentState)
    graph.add_node("fetch", fetch_node)
    graph.add_node("summarise", bound_summarise)
    graph.add_node("classify", bound_classify)

    # Linear pipeline: fetch -> summarise -> classify
    graph.add_edge(START, "fetch")
    graph.add_edge("fetch", "summarise")
    graph.add_edge("summarise", "classify")
    graph.add_edge("classify", END)

    return graph.compile()


if __name__ == "__main__":
    # Mock LLM — replace with real LLM for production
    class MockLLM:
        pass

    app = build_pipeline(MockLLM())
    initial_state: DocumentState = {
        "document_url": "https://example.com/article.pdf",
        "raw_content": None,
        "summary": None,
        "category": None,
        "confidence": None,
        "processing_error": None,
    }
    result = app.invoke(initial_state)
    print(f"Category: {result['category']} (confidence: {result['confidence']})")
    print(f"Summary: {result['summary']}")
```

**Design principles demonstrated:**
- Each node only updates the keys it owns
- Nodes skip gracefully if upstream produced an error (checked via `processing_error`)
- The LLM is injected via `partial()` rather than being a global variable
- The state TypedDict uses `Optional` for fields that start unset

---

### Q8. How do you stream the output of a LangGraph agent?

**Question:** Show how to stream updates from a LangGraph graph. What does `stream` yield compared to `invoke`?

**Answer:**

`app.stream()` yields one dict per node execution, where the dict maps the node name to its state update:

```python
from langgraph.graph import StateGraph, START, END
from typing import TypedDict

class State(TypedDict):
    input: str
    step_1_output: str
    step_2_output: str

def node_1(state: State) -> dict:
    return {"step_1_output": f"Processed: {state['input']}"}

def node_2(state: State) -> dict:
    return {"step_2_output": f"Finalised: {state['step_1_output']}"}

graph = StateGraph(State)
graph.add_node("node_1", node_1)
graph.add_node("node_2", node_2)
graph.add_edge(START, "node_1")
graph.add_edge("node_1", "node_2")
graph.add_edge("node_2", END)
app = graph.compile()

# stream() yields one event per node
for event in app.stream({"input": "hello", "step_1_output": "", "step_2_output": ""}):
    print(event)
# Output:
# {"node_1": {"step_1_output": "Processed: hello"}}
# {"node_2": {"step_2_output": "Finalised: Processed: hello"}}
```

**Streaming modes:**
```python
# Default: "updates" mode — one dict per node, containing only state changes
for chunk in app.stream(state, stream_mode="updates"):
    node_name = list(chunk.keys())[0]
    update = list(chunk.values())[0]
    print(f"Node '{node_name}' updated: {update}")

# "values" mode — full state snapshot after each node
for snapshot in app.stream(state, stream_mode="values"):
    print(f"Full state: {snapshot}")

# "messages" mode — individual message tokens for chat agents
for chunk in app.stream(state, stream_mode="messages"):
    if hasattr(chunk, "content"):
        print(chunk.content, end="", flush=True)
```

**Async streaming for production web servers:**
```python
async def handle_request(user_input: str):
    async for event in app.astream(
        {"messages": [HumanMessage(user_input)]},
        stream_mode="messages"
    ):
        if hasattr(event, "content") and event.content:
            yield event.content  # stream to client via SSE or WebSocket
```

---

## Advanced

### Q9. What happens when a node raises an exception?

**Question:** A node calls an LLM and it raises a `RateLimitError`. What does LangGraph do by default, and how do you implement retry logic within the graph?

**Answer:**

**Default behaviour:** An unhandled exception in a node propagates up through `invoke`/`stream`, terminating graph execution. If a checkpointer is configured, the state up to the last successful node IS saved (since checkpointing happens after each node completes successfully). You can resume from the last checkpoint manually.

**Node-level retry with `retry` parameter:**
```python
from langgraph.graph import StateGraph
from langgraph.types import RetryPolicy

graph = StateGraph(State)

# Retry this node up to 3 times on RateLimitError with exponential backoff
graph.add_node(
    "llm_call",
    llm_node_function,
    retry=RetryPolicy(
        retry_on=Exception,       # or a specific exception type
        max_attempts=3,
        backoff_factor=2.0,       # multiplier for wait time between attempts
        initial_interval=1.0,     # seconds to wait before first retry
        jitter=True,              # add random jitter to prevent thundering herd
    )
)
```

**Graph-level recovery pattern:** Route to an error handling node when a node fails:
```python
from typing import TypedDict, Optional

class State(TypedDict):
    query: str
    result: Optional[str]
    error: Optional[str]

def llm_node(state: State) -> dict:
    try:
        result = llm.invoke(state["query"])
        return {"result": result.content, "error": None}
    except Exception as e:
        return {"result": None, "error": str(e)}

def error_node(state: State) -> dict:
    """Handle errors: log, notify, or use fallback."""
    print(f"Error encountered: {state['error']}")
    return {"result": "I encountered an error. Please try again."}

def route_after_llm(state: State) -> str:
    if state.get("error"):
        return "error_handler"
    return END

graph = StateGraph(State)
graph.add_node("llm", llm_node)
graph.add_node("error_handler", error_node)
graph.add_edge(START, "llm")
graph.add_conditional_edges("llm", route_after_llm, {"error_handler": "error_handler", END: END})
graph.add_edge("error_handler", END)
```

---

### Q10. How do you use `get_state` and `update_state` for graph introspection and correction?

**Question:** How can you inspect and modify a paused graph's state externally? Show how to correct a bad LLM output before resuming.

**Answer:**

`get_state` and `update_state` allow external inspection and modification of the graph's persisted state between invocations:

```python
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, START, END

checkpointer = MemorySaver()
app = graph.compile(checkpointer=checkpointer, interrupt_before=["review_node"])

config = {"configurable": {"thread_id": "session-001"}}

# Run until the interrupt
result = app.invoke(initial_state, config=config)

# Inspect the current state
snapshot = app.get_state(config)
print(snapshot.values)           # current state dict
print(snapshot.next)             # which node will run next: ('review_node',)
print(snapshot.config)           # the config (includes checkpoint_id)

# Correct a bad LLM output before resuming
if snapshot.values.get("draft_answer") == "WRONG_ANSWER":
    app.update_state(
        config,
        {"draft_answer": "CORRECTED_ANSWER"},
        as_node="llm_node"  # attribute the update to this node for history purposes
    )

# Resume execution
final_result = app.invoke(None, config=config)
```

**`get_state_history` for time-travel:**
```python
# List all checkpoints for this thread
for state_snapshot in app.get_state_history(config):
    print(f"Checkpoint: {state_snapshot.config['configurable']['checkpoint_id']}")
    print(f"  Step: {state_snapshot.metadata.get('step', 0)}")
    print(f"  State: {state_snapshot.values}")

# Replay from a specific earlier checkpoint
old_config = {
    "configurable": {
        "thread_id": "session-001",
        "checkpoint_id": "some-earlier-checkpoint-id"
    }
}
replayed_result = app.invoke(None, config=old_config)
```

This time-travel capability is unique to LangGraph and has no equivalent in LCEL — it allows debugging agent failures by re-running from any previous state.
