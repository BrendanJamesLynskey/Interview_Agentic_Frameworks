# Persistence and Checkpointing — Interview Questions

Checkpointing is how LangGraph persists state between graph invocations, enabling multi-turn conversations, human-in-the-loop workflows, and time-travel debugging. Understanding checkpointers — their architecture, backends, and implications — is essential for building production LangGraph applications.

---

## Fundamentals

### Q1. What is a checkpointer and what does it store?

**Question:** Explain what a LangGraph checkpointer is and what data it persists.

**Answer:**

A checkpointer is a storage backend that LangGraph uses to save and restore graph state. After every node execution, LangGraph writes a checkpoint to the configured checkpointer. This checkpoint contains:

1. **The full state dict** — all values in the state TypedDict at that moment
2. **Metadata** — step number, run ID, parent checkpoint ID, which node just ran
3. **The pending sends** — any queued `Send` operations not yet executed
4. **The next nodes** — which nodes will execute in the next step

This data is keyed by `thread_id` (and optionally `checkpoint_ns` for subgraphs), allowing complete reconstruction of any past state.

```python
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph

checkpointer = MemorySaver()
app = graph.compile(checkpointer=checkpointer)

config = {"configurable": {"thread_id": "session-001"}}
result = app.invoke(initial_state, config=config)

# Access the checkpoint directly
snapshot = app.get_state(config)
print(snapshot.values)           # full state dict
print(snapshot.metadata)         # {"step": 3, "source": "loop", ...}
print(snapshot.next)             # () — empty tuple means graph is complete
print(snapshot.config)           # contains checkpoint_id for this snapshot
```

---

### Q2. What checkpointer backends are available and when would you use each?

**Question:** Describe `MemorySaver`, `SqliteSaver`, and `PostgresSaver`. What are the trade-offs?

**Answer:**

**`MemorySaver` (in-memory):**
```python
from langgraph.checkpoint.memory import MemorySaver

checkpointer = MemorySaver()
```
- Stores checkpoints in a Python dict in process memory
- Zero setup — no external dependencies
- Data is lost when the process restarts
- Not thread-safe across multiple processes
- Use for: local development, unit tests, short-lived demos

**`SqliteSaver` (SQLite file):**
```python
from langgraph.checkpoint.sqlite import SqliteSaver

# Persistent file — survives process restarts
with SqliteSaver.from_conn_string("checkpoints.db") as checkpointer:
    app = graph.compile(checkpointer=checkpointer)

# Or keep connection open
checkpointer = SqliteSaver.from_conn_string(":memory:")  # in-memory SQLite
checkpointer = SqliteSaver.from_conn_string("./agent_state.db")  # file-based
```
- Persists to a SQLite file (or in-memory SQLite for fast tests)
- Single-process only (SQLite's write locking prevents multi-process use)
- No external server needed
- Use for: single-server deployments, CLI tools, local persistence, staging environments

**`AsyncSqliteSaver` (async SQLite):**
```python
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

async with AsyncSqliteSaver.from_conn_string("agent.db") as checkpointer:
    app = graph.compile(checkpointer=checkpointer)
```
- Async-safe SQLite for use with `asyncio` event loops
- Use for: async web frameworks (FastAPI, Starlette) with single-server deployment

**`PostgresSaver` / `AsyncPostgresSaver` (PostgreSQL):**
```python
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
import psycopg

# Sync
with PostgresSaver.from_conn_string("postgresql://user:pass@host:5432/db") as checkpointer:
    app = graph.compile(checkpointer=checkpointer)

# Async
async with await AsyncPostgresSaver.from_conn_string("postgresql://...") as checkpointer:
    app = graph.compile(checkpointer=checkpointer)
```
- Full ACID persistence across multiple processes and servers
- Horizontal scaling — multiple API server instances share the same checkpoint store
- Connection pooling via `psycopg_pool`
- Use for: production multi-server deployments

**Summary table:**

| Checkpointer | Persistence | Multi-process | Setup required | Typical use |
|---|---|---|---|---|
| `MemorySaver` | No | No | None | Dev / tests |
| `SqliteSaver` | Yes | No | File path | Single server / CLI |
| `PostgresSaver` | Yes | Yes | PostgreSQL server | Production |

---

### Q3. How does `thread_id` work and why is it important?

**Question:** Explain the role of `thread_id` in LangGraph checkpointing. What happens if two different users share the same `thread_id`?

**Answer:**

`thread_id` is the primary key for isolating conversation histories. All checkpoints for a given `thread_id` are stored and retrieved together, forming a complete conversation history for that thread.

```python
# User Alice's session
alice_config = {"configurable": {"thread_id": "alice-session-1"}}

# User Bob's session
bob_config = {"configurable": {"thread_id": "bob-session-2"}}

# These threads are completely independent
await app.ainvoke({"messages": [HumanMessage("My name is Alice")]}, config=alice_config)
await app.ainvoke({"messages": [HumanMessage("My name is Bob")]}, config=bob_config)

# Alice's thread only contains Alice's messages
alice_snapshot = app.get_state(alice_config)
# Bob's thread only contains Bob's messages
bob_snapshot = app.get_state(bob_config)
```

**What happens if two users share a `thread_id`:**
- Both users' messages are written to the same checkpoint sequence
- The graph state accumulates messages from both users in a single `messages` list
- The LLM will see interleaved messages from two different people and may produce confused or context-inappropriate responses
- This is a data privacy violation — both users can see each other's conversation history

**Thread ID generation best practices:**
```python
import uuid

# Per-session: new conversation on every page load
session_id = str(uuid.uuid4())

# Per-user: persistent conversation history across sessions
user_id = "user-alice-123"

# Per-user-per-feature: separate histories for different features
thread_id = f"user-{user_id}-feature-rag"
thread_id = f"user-{user_id}-feature-codegen"
```

---

### Q4. How do you load conversation history from a checkpoint?

**Question:** A user returns to a chat application after a week. How does LangGraph restore the full conversation history?

**Answer:**

When you call `app.invoke()` with a `thread_id` that already has checkpoints, LangGraph automatically loads the most recent checkpoint and merges the new input with the existing state before running:

```python
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver

checkpointer = SqliteSaver.from_conn_string("conversations.db")
app = graph.compile(checkpointer=checkpointer)

user_config = {"configurable": {"thread_id": "user-alice"}}

# Session 1: First conversation (Monday)
app.invoke(
    {"messages": [HumanMessage("I'm working on a RAG pipeline using LangChain.")]},
    config=user_config
)

# ... days pass ...

# Session 2: User returns (Friday) — no need to re-send history
# LangGraph loads the checkpoint automatically
result = app.invoke(
    {"messages": [HumanMessage("Can you remind me what I was working on?")]},
    config=user_config
)
# The agent has access to Monday's message in state["messages"] and will reply correctly
```

**How the merge works:**
1. LangGraph fetches the latest checkpoint for `thread_id="user-alice"` from the checkpointer
2. It constructs the state from the checkpoint
3. The new input dict is merged using the state's reducer functions (e.g., `add_messages` appends the new `HumanMessage`)
4. The graph runs from the entry point with this merged state

**Explicitly loading state for inspection:**
```python
# Get the current state without invoking
snapshot = app.get_state(user_config)
all_messages = snapshot.values["messages"]
print(f"Conversation has {len(all_messages)} messages")
for msg in all_messages:
    print(f"  {msg.__class__.__name__}: {msg.content[:50]}...")
```

---

## Intermediate

### Q5. What is the checkpoint schema and how is it structured internally?

**Question:** What fields does a LangGraph checkpoint contain? How do you access checkpoint metadata?

**Answer:**

Each checkpoint is a `CheckpointTuple` object with the following structure:

```python
from langgraph.checkpoint.base import CheckpointTuple

# Retrieve a specific checkpoint
snapshot = app.get_state(config)

# The snapshot has these attributes:
print(snapshot.config)
# {
#   "configurable": {
#     "thread_id": "session-001",
#     "checkpoint_ns": "",
#     "checkpoint_id": "1ef8f4b0-abcd-1234-efgh-ijklmnopqrst"
#   }
# }

print(snapshot.values)
# {"messages": [...], "step_count": 5, ...}  — the full state dict

print(snapshot.next)
# () — empty: graph is complete; or ('node_name',) — next node to run

print(snapshot.metadata)
# {
#   "source": "loop",          # "input", "loop", or "update"
#   "step": 7,                 # execution step number (counts node runs)
#   "writes": {"agent": {...}},  # what the last node wrote to state
#   "parents": {}
# }

print(snapshot.created_at)
# "2025-03-15T14:30:00.123456+00:00"
```

**Programmatic access to checkpoint IDs:**
```python
# Get the checkpoint ID from the config after an invoke
result = app.invoke(state, config=config)
post_invoke_config = app.get_state(config).config
checkpoint_id = post_invoke_config["configurable"]["checkpoint_id"]
print(f"Checkpoint saved: {checkpoint_id}")
```

---

### Q6. How do you implement time-travel debugging with `get_state_history`?

**Question:** Explain LangGraph's time-travel capability. How do you list all checkpoints for a thread and replay from an earlier one?

**Answer:**

`get_state_history` returns all checkpoints for a `thread_id` in reverse chronological order (most recent first):

```python
config = {"configurable": {"thread_id": "debug-session-001"}}

# Run the agent through several steps
app.invoke(initial_state, config=config)

# List all checkpoints
print("=== Checkpoint history ===")
for i, checkpoint_snapshot in enumerate(app.get_state_history(config)):
    print(f"\nCheckpoint {i}:")
    print(f"  ID: {checkpoint_snapshot.config['configurable']['checkpoint_id']}")
    print(f"  Step: {checkpoint_snapshot.metadata.get('step', 0)}")
    print(f"  Next: {checkpoint_snapshot.next}")
    print(f"  Created: {checkpoint_snapshot.created_at}")
    # Show a summary of state
    msgs = checkpoint_snapshot.values.get("messages", [])
    print(f"  Messages: {len(msgs)}")
```

**Replaying from an earlier checkpoint:**
```python
history = list(app.get_state_history(config))

# history[0] = most recent; history[-1] = initial state
# Let's say step 3 had a bug. Replay from step 2.
target_snapshot = None
for snapshot in history:
    if snapshot.metadata.get("step") == 2:
        target_snapshot = snapshot
        break

if target_snapshot:
    # The config includes the checkpoint_id — this tells LangGraph where to resume from
    replay_config = target_snapshot.config
    print(f"Replaying from checkpoint: {replay_config['configurable']['checkpoint_id']}")

    # Optional: modify state before replaying
    app.update_state(
        replay_config,
        {"some_key": "corrected_value"},
        as_node="some_node"
    )

    # Run from the earlier checkpoint — creates a new branch
    result = app.invoke(None, config=replay_config)
```

**Important:** Replaying from an earlier checkpoint creates a **new branch** in the checkpoint history. The original checkpoints are not modified. LangGraph tracks parent checkpoint IDs, forming a tree of possible execution paths.

---

### Q7. How do you manage checkpoint storage growth in long-running applications?

**Question:** A production chatbot has been running for months and the checkpoint database is growing large. What strategies exist for managing storage?

**Answer:**

LangGraph does not currently include built-in checkpoint eviction or TTL — storage management is the application's responsibility. Common strategies:

**1. Periodic cleanup job (time-based TTL):**
```python
from datetime import datetime, timedelta
import sqlite3

def cleanup_old_checkpoints(db_path: str, max_age_days: int = 30) -> int:
    """Delete checkpoints older than max_age_days. Returns count deleted."""
    cutoff = datetime.now() - timedelta(days=max_age_days)
    cutoff_str = cutoff.isoformat()

    conn = sqlite3.connect(db_path)
    # LangGraph's SQLite checkpointer uses 'checkpoints' and 'writes' tables
    cursor = conn.execute(
        "DELETE FROM checkpoints WHERE created_at < ?",
        (cutoff_str,)
    )
    deleted = cursor.rowcount
    conn.commit()
    conn.close()
    return deleted

# Run daily via cron or a scheduled task
deleted = cleanup_old_checkpoints("agent.db", max_age_days=7)
print(f"Cleaned up {deleted} old checkpoints")
```

**2. Keep only the latest N checkpoints per thread:**
```python
def trim_thread_history(checkpointer, config: dict, keep_last: int = 10) -> None:
    """Retain only the most recent N checkpoints for a thread."""
    history = list(app.get_state_history(config))
    to_delete = history[keep_last:]  # everything after the Nth most recent

    for snapshot in to_delete:
        checkpoint_id = snapshot.config["configurable"]["checkpoint_id"]
        checkpointer.delete_checkpoint(config, checkpoint_id)  # if supported by backend
```

**3. Summarise and compact messages before checkpointing:**
```python
from langchain_core.messages import trim_messages, RemoveMessage

def compact_state_node(state: State) -> dict:
    """Trim messages to control checkpoint size."""
    if len(state["messages"]) > 20:
        # Keep last 10 messages
        to_remove = state["messages"][:-10]
        return {"messages": [RemoveMessage(id=m.id) for m in to_remove]}
    return {}
```

**4. PostgreSQL partitioning (production-scale):**
```sql
-- Partition checkpoints table by thread creation date
CREATE TABLE checkpoints_2025_01 PARTITION OF checkpoints
    FOR VALUES FROM ('2025-01-01') TO ('2025-02-01');

-- Drop old partitions monthly
DROP TABLE IF EXISTS checkpoints_2024_06;
```

**5. Separate hot and cold storage:**
- Keep recent checkpoints (< 7 days) in fast storage (Redis, in-process)
- Archive older checkpoints to cheaper storage (S3, Azure Blob)
- Implement a custom checkpointer that reads from both tiers

---

## Advanced

### Q8. How do you implement a custom checkpointer for a non-standard storage backend?

**Question:** You need to store checkpoints in Redis. Explain the interface you need to implement and show a minimal Redis checkpointer.

**Answer:**

A custom checkpointer must subclass `BaseCheckpointSaver` (from `langgraph.checkpoint.base`) and implement:
- `get(config)` — retrieve the latest checkpoint for a thread
- `get_tuple(config)` — retrieve a `CheckpointTuple` (includes metadata and parent config)
- `list(config, ...)` — list all checkpoints for a thread (for `get_state_history`)
- `put(config, checkpoint, metadata, new_versions)` — save a new checkpoint
- `put_writes(config, writes, task_id)` — save intermediate writes (for fault tolerance)

```python
from typing import Any, Iterator, Optional
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    BaseCheckpointSaver,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    get_checkpoint_id,
)
import json
import redis


class RedisCheckpointSaver(BaseCheckpointSaver):
    """Minimal Redis-backed checkpoint saver for demonstration."""

    def __init__(self, redis_client: redis.Redis, ttl_seconds: int = 86400 * 7):
        super().__init__()
        self.redis = redis_client
        self.ttl = ttl_seconds

    def _thread_key(self, thread_id: str) -> str:
        return f"langgraph:thread:{thread_id}:checkpoints"

    def _checkpoint_key(self, thread_id: str, checkpoint_id: str) -> str:
        return f"langgraph:checkpoint:{thread_id}:{checkpoint_id}"

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: dict,
    ) -> RunnableConfig:
        thread_id = config["configurable"]["thread_id"]
        checkpoint_id = checkpoint["id"]

        # Serialise checkpoint data
        data = {
            "checkpoint": json.dumps(checkpoint, default=str),
            "metadata": json.dumps(metadata, default=str),
            "config": json.dumps(config, default=str),
            "parent_checkpoint_id": config["configurable"].get("checkpoint_id"),
        }

        # Store checkpoint with TTL
        key = self._checkpoint_key(thread_id, checkpoint_id)
        self.redis.hset(key, mapping=data)
        self.redis.expire(key, self.ttl)

        # Add to thread's ordered list (score = step number for ordering)
        step = metadata.get("step", 0)
        self.redis.zadd(self._thread_key(thread_id), {checkpoint_id: step})
        self.redis.expire(self._thread_key(thread_id), self.ttl)

        return {
            **config,
            "configurable": {
                **config["configurable"],
                "checkpoint_id": checkpoint_id,
            }
        }

    def get_tuple(self, config: RunnableConfig) -> Optional[CheckpointTuple]:
        thread_id = config["configurable"]["thread_id"]
        checkpoint_id = config["configurable"].get("checkpoint_id")

        if not checkpoint_id:
            # Get the most recent checkpoint (highest score)
            ids = self.redis.zrevrange(self._thread_key(thread_id), 0, 0)
            if not ids:
                return None
            checkpoint_id = ids[0].decode()

        key = self._checkpoint_key(thread_id, checkpoint_id)
        data = self.redis.hgetall(key)
        if not data:
            return None

        checkpoint = json.loads(data[b"checkpoint"])
        metadata = json.loads(data[b"metadata"])
        parent_id = data.get(b"parent_checkpoint_id", b"").decode() or None

        parent_config = None
        if parent_id:
            parent_config = {
                "configurable": {"thread_id": thread_id, "checkpoint_id": parent_id}
            }

        return CheckpointTuple(
            config={**config, "configurable": {**config["configurable"], "checkpoint_id": checkpoint_id}},
            checkpoint=checkpoint,
            metadata=metadata,
            parent_config=parent_config,
        )

    def list(
        self,
        config: RunnableConfig,
        *,
        filter: Optional[dict] = None,
        before: Optional[RunnableConfig] = None,
        limit: Optional[int] = None,
    ) -> Iterator[CheckpointTuple]:
        thread_id = config["configurable"]["thread_id"]
        all_ids = self.redis.zrevrange(self._thread_key(thread_id), 0, -1)

        count = 0
        for checkpoint_id_bytes in all_ids:
            if limit and count >= limit:
                break
            checkpoint_id = checkpoint_id_bytes.decode()
            tuple_config = {
                "configurable": {"thread_id": thread_id, "checkpoint_id": checkpoint_id}
            }
            result = self.get_tuple(tuple_config)
            if result:
                yield result
                count += 1

    def put_writes(self, config: RunnableConfig, writes: list, task_id: str) -> None:
        # Simplified: store intermediate writes for fault tolerance
        thread_id = config["configurable"]["thread_id"]
        checkpoint_id = config["configurable"].get("checkpoint_id", "unknown")
        key = f"langgraph:writes:{thread_id}:{checkpoint_id}:{task_id}"
        self.redis.setex(key, self.ttl, json.dumps(writes, default=str))


# Usage
if __name__ == "__main__":
    r = redis.Redis(host="localhost", port=6379, decode_responses=False)
    checkpointer = RedisCheckpointSaver(r, ttl_seconds=3600)
    # app = graph.compile(checkpointer=checkpointer)
    print("RedisCheckpointSaver defined successfully")
```

---

### Q9. How does `checkpoint_ns` support subgraph isolation?

**Question:** When a LangGraph graph contains a subgraph (a compiled graph invoked as a node), how does checkpointing work? What is `checkpoint_ns`?

**Answer:**

When a node invokes a compiled subgraph, LangGraph uses `checkpoint_ns` (checkpoint namespace) to isolate the subgraph's checkpoints from the parent graph's checkpoints within the same `thread_id`:

```python
from langgraph.graph import StateGraph, START, END

# Parent graph
parent_graph = StateGraph(ParentState)

# Subgraph — has its own state schema and checkpoint sequence
child_graph = StateGraph(ChildState)
# ... define child nodes ...
child_app = child_graph.compile()  # NOT compiled with checkpointer

def invoke_subgraph(state: ParentState) -> dict:
    # Subgraph inherits the parent's checkpointer via config
    result = child_app.invoke(
        {"sub_input": state["parent_data"]}
        # config is automatically threaded through
    )
    return {"sub_result": result["sub_output"]}

parent_graph.add_node("child", invoke_subgraph)
# ...

checkpointer = MemorySaver()
parent_app = parent_graph.compile(checkpointer=checkpointer)

# Checkpoint keys:
# Parent graph: thread_id="t1", checkpoint_ns=""
# Child subgraph: thread_id="t1", checkpoint_ns="child"
# If child has a child: checkpoint_ns="child:grandchild"
```

**Accessing subgraph state:**
```python
# Get parent state
parent_snapshot = parent_app.get_state(config)

# Get subgraph state — pass checkpoint_ns
subgraph_config = {
    "configurable": {
        "thread_id": config["configurable"]["thread_id"],
        "checkpoint_ns": "child",
    }
}
child_snapshot = parent_app.get_state(subgraph_config)
```

**Why this matters:** Without namespace isolation, a parent graph and its subgraph would write to the same checkpoint key, overwriting each other's state. `checkpoint_ns` creates a hierarchical key space that maps exactly to the graph's nesting structure.
