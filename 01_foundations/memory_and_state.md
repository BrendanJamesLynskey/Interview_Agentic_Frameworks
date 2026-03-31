# Memory and State — Interview Questions

Conversational memory is how LLM applications maintain context across multiple turns. This is a rapidly evolving area: LangChain's original `Memory` classes are effectively deprecated in favour of explicit state management via LangGraph. Understanding both the old API (for legacy codebases) and the new approach (for new development) is expected in senior interviews.

---

## Fundamentals

### Q1. Why do LLMs require external memory at all?

**Question:** LLMs are stateless. Explain what that means in practice and what approaches exist to give a chatbot memory.

**Answer:**

Every call to an LLM is independent. The model has no persistent state between API calls — it does not "remember" previous conversations. Its behaviour is determined entirely by the tokens in the current context window.

**Practical implication:** If a user says "My name is Alice" in turn 1 and asks "What is my name?" in turn 2, the model will say it does not know unless turn 1's messages are included in turn 2's API call.

**Approaches to memory:**

| Approach | Mechanism | Trade-off |
|----------|-----------|-----------|
| **In-context (full history)** | Send all previous messages in every call | Simple, lossless — limited by context window size and cost |
| **In-context (windowed)** | Send only the last N turns | Caps cost — loses older context |
| **Summarisation** | Periodically summarise older turns; send summary + recent turns | Compresses history — loses detail in summarisation |
| **External retrieval (episodic memory)** | Store turns in a vector store; retrieve semantically relevant past turns | Scales to unlimited history — only retrieves relevant context |
| **Entity memory** | Extract and store key entities (names, preferences) separately | Targeted — misses unstructured context |

**LangGraph's approach:** Use explicit state — the agent's full message history is stored in a `messages` field in the graph state and persisted by a checkpointer. The approach is transparent, inspectable, and does not hide memory management in opaque objects.

---

### Q2. What is `ConversationBufferMemory` and how was it used?

**Question:** Explain `ConversationBufferMemory`. How did it integrate with chains in the legacy LangChain API?

**Answer:**

`ConversationBufferMemory` (from `langchain.memory`) stored the full conversation history as a list of `HumanMessage`/`AIMessage` objects or as a formatted string. It was injected into chains via `ConversationChain` or `LLMChain` with a memory parameter.

```python
# LEGACY API — shown for reference; prefer LangGraph for new code
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationChain
from langchain_openai import ChatOpenAI

memory = ConversationBufferMemory(return_messages=True)
llm = ChatOpenAI(model="gpt-4o-mini")

conversation = ConversationChain(
    llm=llm,
    memory=memory,
    verbose=True
)

response1 = conversation.predict(input="My name is Alice.")
response2 = conversation.predict(input="What is my name?")
# response2 will correctly say "Alice" because memory is included
```

**How it worked internally:**
1. Before each LLM call, `memory.load_memory_variables({})` was called to retrieve `{"history": [messages...]}`
2. The chain injected these messages into the prompt at `MessagesPlaceholder(variable_name="history")`
3. After each LLM call, `memory.save_context(inputs, outputs)` persisted the new turn

**Key parameters:**
- `return_messages=True` — return a list of `BaseMessage` objects (for `ChatPromptTemplate`)
- `return_messages=False` — return a formatted string (for `PromptTemplate`)
- `memory_key` — the key name used in the prompt template (default: `"history"`)
- `human_prefix` / `ai_prefix` — prefixes for string formatting mode

---

### Q3. What is `ConversationSummaryMemory` and when would you choose it?

**Question:** Explain `ConversationSummaryMemory`. What are the trade-offs vs. `ConversationBufferMemory`?

**Answer:**

`ConversationSummaryMemory` calls an LLM to progressively summarise older conversation turns, keeping the context window manageable for very long conversations:

```python
# LEGACY API — shown for reference
from langchain.memory import ConversationSummaryMemory
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4o-mini")

memory = ConversationSummaryMemory(
    llm=llm,  # used to generate summaries
    return_messages=False
)

# As turns accumulate, older turns are summarised
memory.save_context(
    {"input": "I'm building a RAG pipeline for legal documents."},
    {"output": "I can help with that. What retrieval strategy are you considering?"}
)
memory.save_context(
    {"input": "I'm thinking about using hybrid search."},
    {"output": "Good choice. Hybrid combines dense and sparse retrieval."}
)

print(memory.load_memory_variables({}))
# {"history": "The user is building a RAG pipeline for legal documents..."}
```

**Trade-offs:**

| Aspect | `ConversationBufferMemory` | `ConversationSummaryMemory` |
|--------|--------------------------|---------------------------|
| Fidelity | Lossless — all details preserved | Lossy — details may be dropped in summarisation |
| Context length | Grows unboundedly | Stays bounded by summary length |
| Extra LLM calls | None | One summarisation call per batch of turns |
| Short conversations | Ideal | Overkill — overhead not justified |
| Long conversations | Hits context limit | Handles gracefully |

**When to choose summary memory:** Conversations expected to exceed 10+ turns or 5,000 tokens of history. For most applications, the LangGraph approach (windowed messages with automatic trimming) is now preferred.

---

### Q4. What is `ConversationBufferWindowMemory`?

**Question:** How does `ConversationBufferWindowMemory` differ from `ConversationBufferMemory`? What are the edge cases?

**Answer:**

`ConversationBufferWindowMemory` keeps only the last `k` **conversation turns** (human + AI pairs), discarding older turns as new ones arrive:

```python
# LEGACY API — shown for reference
from langchain.memory import ConversationBufferWindowMemory

memory = ConversationBufferWindowMemory(
    k=3,              # keep only the last 3 human+AI pairs
    return_messages=True
)
```

**Edge cases:**

1. **Off-by-one on `k`:** `k=3` keeps the last 3 complete turns (6 messages total — 3 human, 3 AI). The 4th-oldest turn is dropped when turn 4 arrives.

2. **Mid-conversation context loss:** If a user references turn 1 in turn 10 and `k=5`, the agent has no memory of turn 1. This is a hard failure mode — the agent will hallucinate or say it has no information.

3. **Not the same as token windowing:** `k` counts turns, not tokens. A single turn with a very long document may consume more context than 5 short turns. Consider token-based trimming (see the LangGraph approach) for more precise control.

4. **No summarisation bridge:** Unlike `ConversationSummaryBufferMemory`, dropped turns are simply discarded with no summary. Consider `ConversationSummaryBufferMemory` for a hybrid approach.

---

## Intermediate

### Q5. Why are LangChain memory classes considered deprecated and what replaces them?

**Question:** Explain the deprecation status of LangChain's memory classes. What is the architectural reason for the deprecation and what is the recommended replacement?

**Answer:**

As of LangChain 0.3.x, the memory classes in `langchain.memory` are in maintenance mode (effectively deprecated for new development). The LangChain team recommends LangGraph for any stateful conversation management.

**Architectural reasons for deprecation:**

1. **Hidden state mutation:** Memory objects mutate internal state as a side effect of chain invocation. This makes testing, debugging, and parallelism difficult — you cannot easily inspect or modify the state without going through the memory object's API.

2. **Not composable with LCEL:** LCEL runnables are designed to be pure functions (input → output). Memory objects break this contract by maintaining side effects.

3. **Thread safety issues:** A single `ConversationBufferMemory` instance shared across concurrent requests creates race conditions.

4. **No persistence story:** Memory objects are in-memory by default. Adding persistence (database, Redis) required custom subclassing.

5. **LangGraph solves all of these:** State is explicit (a TypedDict), immutable between steps, persisted by pluggable checkpointers, and inspectable at any point.

**Modern replacement — LangGraph state:**
```python
from typing import Annotated
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from langchain_openai import ChatOpenAI

from typing import TypedDict

class ChatState(TypedDict):
    # add_messages reducer appends new messages rather than replacing
    messages: Annotated[list[BaseMessage], add_messages]

llm = ChatOpenAI(model="gpt-4o-mini")

def chat_node(state: ChatState) -> dict:
    response = llm.invoke(state["messages"])
    return {"messages": [response]}

graph = StateGraph(ChatState)
graph.add_node("chat", chat_node)
graph.add_edge(START, "chat")
graph.add_edge("chat", END)

from langgraph.checkpoint.memory import MemorySaver
checkpointer = MemorySaver()
app = graph.compile(checkpointer=checkpointer)

config = {"configurable": {"thread_id": "user-123"}}

# Turn 1
result = app.invoke(
    {"messages": [HumanMessage(content="My name is Alice.")]},
    config=config
)

# Turn 2 — previous messages are loaded from the checkpointer automatically
result = app.invoke(
    {"messages": [HumanMessage(content="What is my name?")]},
    config=config
)
print(result["messages"][-1].content)  # "Your name is Alice."
```

---

### Q6. How does the `add_messages` reducer work in LangGraph state?

**Question:** Explain the `add_messages` reducer used with `Annotated` in LangGraph state schemas. What behaviour does it implement?

**Answer:**

In LangGraph, state updates are performed by **returning a dict from a node function**. By default, a returned dict replaces the corresponding state key entirely. The `Annotated[..., reducer]` pattern specifies a custom merge function instead:

```python
from typing import Annotated
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage

class State(TypedDict):
    # Without annotation: messages would be REPLACED each step
    # With add_messages: new messages are APPENDED to existing list
    messages: Annotated[list[BaseMessage], add_messages]
```

**What `add_messages` does:**

1. **Appends new messages** to the existing list rather than replacing it
2. **Deduplicates by `id`:** If a returned message has the same `id` as an existing message, it replaces that message (update semantics). This is used for streaming tool call updates.
3. **Handles `RemoveMessage`:** If you return a `RemoveMessage(id=...)`, it removes the message with that id from the list — this is how you implement message trimming within a graph.

```python
from langchain_core.messages import RemoveMessage

def trim_node(state: State) -> dict:
    """Keep only the last 10 messages."""
    messages = state["messages"]
    if len(messages) > 10:
        to_remove = messages[:-10]
        return {"messages": [RemoveMessage(id=m.id) for m in to_remove]}
    return {}
```

**Why this matters:** The `add_messages` reducer is what makes LangGraph's message history work naturally. Without it, every node would need to manually read the current list, append, and return the full new list — verbose and error-prone.

---

### Q7. How do you implement windowed/summarised memory in LangGraph?

**Question:** Show how to implement a conversation that keeps only the last N messages (windowed memory) in LangGraph. Then show how to add summarisation for older messages.

**Answer:**

**Windowed memory — trim messages before the LLM call:**
```python
from typing import Annotated, TypedDict
from langchain_core.messages import BaseMessage, SystemMessage, trim_messages
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver

class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

llm = ChatOpenAI(model="gpt-4o-mini")

def chat_with_trimming(state: State) -> dict:
    # Keep only the last 2000 tokens (LangChain utility)
    trimmed = trim_messages(
        state["messages"],
        max_tokens=2000,
        strategy="last",           # keep last N tokens
        token_counter=llm,         # uses the model's tokeniser
        include_system=True,       # never trim the system message
        allow_partial=False,       # never split a message mid-way
        start_on="human",          # always start the window on a human turn
    )
    response = llm.invoke(trimmed)
    return {"messages": [response]}
```

**Summarisation memory — summarise and replace old messages:**
```python
from langchain_core.messages import RemoveMessage, AIMessage

SUMMARISE_AFTER = 10  # summarise when history exceeds this many messages

def maybe_summarise(state: State) -> dict:
    messages = state["messages"]
    if len(messages) < SUMMARISE_AFTER:
        return {}

    # Summarise everything except the last 4 messages
    to_summarise = messages[:-4]
    recent = messages[-4:]

    summary_prompt = (
        "Summarise the following conversation concisely, preserving key facts:\n\n"
        + "\n".join(f"{m.type}: {m.content}" for m in to_summarise)
    )
    summary_response = llm.invoke(summary_prompt)

    # Remove summarised messages and add summary as first system-like message
    removals = [RemoveMessage(id=m.id) for m in to_summarise]
    summary_message = AIMessage(
        content=f"[Conversation summary: {summary_response.content}]",
        id="summary"  # fixed id so subsequent summaries replace this one
    )
    return {"messages": removals + [summary_message]}
```

---

### Q8. How do you share memory across different threads or users in LangGraph?

**Question:** How does LangGraph use `thread_id` for memory isolation? Can you share state across threads?

**Answer:**

LangGraph's checkpointers use `thread_id` (and optionally `checkpoint_ns`) as the key for storing and retrieving conversation state. Each `thread_id` is fully isolated:

```python
from langgraph.checkpoint.memory import MemorySaver

checkpointer = MemorySaver()
app = graph.compile(checkpointer=checkpointer)

# User A's session — all turns share this thread_id
user_a_config = {"configurable": {"thread_id": "user-alice-session-1"}}

# User B's session — completely separate state
user_b_config = {"configurable": {"thread_id": "user-bob-session-1"}}

await app.ainvoke(
    {"messages": [HumanMessage("I prefer Python.")]},
    config=user_a_config
)
await app.ainvoke(
    {"messages": [HumanMessage("I prefer Rust.")]},
    config=user_b_config
)

# These sessions never interfere
```

**Cross-thread state sharing (intentional):** LangGraph supports a separate `store` parameter for shared state that persists across threads (e.g., user profile, organisation-wide preferences):

```python
from langgraph.store.memory import InMemoryStore

# Shared store — not isolated by thread
shared_store = InMemoryStore()

app = graph.compile(
    checkpointer=checkpointer,
    store=shared_store
)

# Nodes can access shared_store via the `store` parameter
def node_with_shared_memory(state: State, store) -> dict:
    # Read shared data (e.g., user profile from a user management system)
    user_profile = store.get(("users",), "alice")
    ...
```

---

## Advanced

### Q9. How would you implement semantic (episodic) memory that retrieves relevant past conversations?

**Question:** `ConversationBufferMemory` keeps all history; windowed memory discards old turns. Neither scales to thousands of past interactions. Describe an episodic memory architecture using a vector store within LangGraph.

**Answer:**

Episodic memory stores past conversation episodes as embeddings and retrieves the most semantically relevant episodes for each new query:

```python
from typing import Annotated, TypedDict
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.documents import Document
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver

# In production, use a persistent vector store (Chroma, Pinecone, pgvector)
from langchain_community.vectorstores import FAISS

embeddings = OpenAIEmbeddings()
episode_store = FAISS.from_texts(["placeholder"], embeddings)  # initialise empty

class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    retrieved_episodes: list[str]

llm = ChatOpenAI(model="gpt-4o-mini")

def retrieve_episodes(state: State) -> dict:
    """Retrieve relevant past conversation snippets."""
    last_human = next(
        (m.content for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
        ""
    )
    if not last_human:
        return {"retrieved_episodes": []}

    docs = episode_store.similarity_search(last_human, k=3)
    episodes = [doc.page_content for doc in docs]
    return {"retrieved_episodes": episodes}

def chat(state: State) -> dict:
    """Generate response using current messages + retrieved episodes."""
    system_parts = ["You are a helpful assistant."]
    if state.get("retrieved_episodes"):
        episode_context = "\n".join(f"- {ep}" for ep in state["retrieved_episodes"])
        system_parts.append(
            f"\nRelevant past context:\n{episode_context}"
        )

    messages = [SystemMessage(content="\n".join(system_parts))] + state["messages"]
    response = llm.invoke(messages)
    return {"messages": [response]}

def store_episode(state: State) -> dict:
    """After each turn, store the interaction as an episode."""
    messages = state["messages"]
    # Find the last human+AI pair
    ai_messages = [m for m in messages if isinstance(m, AIMessage)]
    human_messages = [m for m in messages if isinstance(m, HumanMessage)]
    if ai_messages and human_messages:
        episode_text = (
            f"User: {human_messages[-1].content}\n"
            f"Assistant: {ai_messages[-1].content}"
        )
        episode_store.add_texts([episode_text])
    return {}

# Build graph
graph = StateGraph(State)
graph.add_node("retrieve", retrieve_episodes)
graph.add_node("chat", chat)
graph.add_node("store", store_episode)
graph.add_edge(START, "retrieve")
graph.add_edge("retrieve", "chat")
graph.add_edge("chat", "store")
graph.add_edge("store", END)

app = graph.compile(checkpointer=MemorySaver())
```

**Architecture considerations:**
- Episode granularity: store full turns, or extract only salient facts? Fine-grained extraction (entities, decisions) produces more targeted retrieval.
- Deduplication: avoid re-storing the same episode on every graph run.
- Time decay: weight recent episodes higher using timestamp metadata in the vector store filter.

---

### Q10. How does memory work differently in multi-agent LangGraph systems?

**Question:** You have a supervisor agent that delegates to sub-agents. How does memory/state flow between them? What are the isolation considerations?

**Answer:**

In LangGraph multi-agent systems, there are two distinct memory scopes:

**1. Shared graph state (intra-graph):** All nodes in a single graph share the same `State` TypedDict. A supervisor node and its sub-agent nodes all read from and write to this shared state. This is the default for subgraphs invoked as nodes.

```python
from langgraph.graph import StateGraph

class SupervisorState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    task: str
    result: str
    assigned_agent: str

# Sub-agent receives and updates the shared state
def research_agent(state: SupervisorState) -> dict:
    # Reads shared state
    task = state["task"]
    # Writes back to shared state
    return {"result": "research findings...", "messages": [AIMessage("Research complete.")]}
```

**2. Subgraph isolation:** When a sub-agent is compiled as its own `StateGraph`, it has its own state schema. You must explicitly map between parent state and subgraph state:

```python
from langgraph.graph import StateGraph

# Sub-agent has its own minimal state
class ResearchState(TypedDict):
    query: str
    findings: str

research_graph = StateGraph(ResearchState)
# ... add nodes ...
research_app = research_graph.compile()

# In the parent graph, invoke the subgraph and map state
def run_research_agent(state: SupervisorState) -> dict:
    sub_result = research_app.invoke({"query": state["task"]})
    return {"result": sub_result["findings"]}
```

**Memory isolation pattern:** Use separate `thread_id` namespaces for sub-agents to prevent their checkpointed state from colliding with the parent's:

```python
def run_sub_agent(state: SupervisorState, config: RunnableConfig) -> dict:
    parent_thread = config["configurable"]["thread_id"]
    sub_config = {
        "configurable": {
            "thread_id": f"{parent_thread}:research-agent"
        }
    }
    result = research_app.invoke({"query": state["task"]}, config=sub_config)
    return {"result": result["findings"]}
```

**Key decision:** Use shared state when sub-agents need to see each other's outputs (collaborative). Use isolated subgraph state when sub-agents are independent and their internal working memory should not pollute the parent's state.
