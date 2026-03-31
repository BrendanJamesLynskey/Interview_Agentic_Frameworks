# Conditional Edges and Routing — Interview Questions

Conditional edges are what transform a static pipeline into a dynamic agent. They allow the graph to choose its next node based on the current state, enabling branching, routing, and the creation of loops. This is a core concept tested in any LangGraph interview.

---

## Fundamentals

### Q1. What is a conditional edge and how does it differ from a regular edge?

**Question:** Explain the difference between `add_edge` and `add_conditional_edges`. When is each used?

**Answer:**

A **regular edge** (`add_edge`) creates an unconditional transition: every time node A finishes, the graph always goes to node B.

A **conditional edge** (`add_conditional_edges`) creates a dynamic transition: when node A finishes, a router function examines the current state and returns a string specifying which node to go to next.

```python
from langgraph.graph import StateGraph, START, END
from typing import TypedDict

class State(TypedDict):
    value: int
    result: str

# Regular edge: always goes from "double" to "stringify"
graph.add_edge("double", "stringify")

# Conditional edge: router decides which node based on state
def route_by_value(state: State) -> str:
    if state["value"] > 100:
        return "high_value_handler"
    elif state["value"] > 10:
        return "medium_value_handler"
    else:
        return "low_value_handler"

graph.add_conditional_edges(
    "entry_node",           # source node
    route_by_value,         # router function
    {                       # mapping: router return value -> node name
        "high_value_handler": "high_value_handler",
        "medium_value_handler": "medium_value_handler",
        "low_value_handler": "low_value_handler",
    }
)
```

**The mapping argument is optional** when the router returns the exact node names (or `END`):
```python
# If router returns node names directly, the mapping dict is not needed
graph.add_conditional_edges("entry_node", route_by_value)
```

However, explicit mappings are recommended in production: they document all possible routes and LangGraph validates that each mapped target node exists, catching typos at compile time.

---

### Q2. What is the contract for a router function?

**Question:** What can a router function return? What are the allowed return types?

**Answer:**

A router function receives the current state and must return one of:

1. **A string** — the name of the next node, or the `END` constant (which equals `"__end__"`)
2. **A list of strings** — to fan out to multiple nodes simultaneously (send-to-multiple)
3. **A `Send` object** (advanced) — to route to a node with a custom state payload
4. **A list of `Send` objects** — multiple sends with different payloads

```python
from langgraph.graph import END
from langgraph.types import Send

# Return type 1: simple string
def simple_router(state: State) -> str:
    return "node_a" if state["condition"] else END

# Return type 2: fan-out to multiple nodes
def fanout_router(state: State) -> list[str]:
    nodes = ["node_a"]
    if state.get("needs_validation"):
        nodes.append("validator")
    return nodes

# Return type 3: Send with custom payload
def send_router(state: State) -> list[Send]:
    # Each Send routes to a node with a specific sub-state
    return [
        Send("worker", {"task": task, "worker_id": i})
        for i, task in enumerate(state["tasks"])
    ]
```

**Important constraint:** The router function is called with the **post-execution state** of the source node. It must be a **pure function** — no side effects, no API calls. Router functions should only inspect state and return a routing decision.

---

### Q3. How does the tool/no-tool routing pattern work in an agent graph?

**Question:** The standard ReAct agent routes to tools if the LLM produced tool calls, otherwise to END. Show this pattern in full.

**Answer:**

This is the most common conditional edge pattern in LangGraph. The router inspects the last message in state and checks for `tool_calls`:

```python
from typing import Annotated, TypedDict, Literal
from langchain_core.messages import BaseMessage, AIMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

@tool
def search(query: str) -> str:
    """Search the internet."""
    return f"Mock result for: {query}"

tools = [search]

class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

llm = ChatOpenAI(model="gpt-4o-mini")
llm_with_tools = llm.bind_tools(tools)

def agent(state: AgentState) -> dict:
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}

def should_continue(state: AgentState) -> Literal["tools", "__end__"]:
    """Route based on whether the LLM issued tool calls."""
    last_message = state["messages"][-1]
    # AIMessage with tool_calls -> continue to tool execution
    if isinstance(last_message, AIMessage) and last_message.tool_calls:
        return "tools"
    # No tool calls -> final answer reached
    return END

graph = StateGraph(AgentState)
graph.add_node("agent", agent)
graph.add_node("tools", ToolNode(tools))

graph.add_edge(START, "agent")
graph.add_conditional_edges(
    "agent",
    should_continue,
    {"tools": "tools", END: END}
)
graph.add_edge("tools", "agent")  # loop: after tools, go back to agent

app = graph.compile()
```

**Why this creates a loop:** The `add_edge("tools", "agent")` sends execution back to the agent after every tool execution. The conditional edge on "agent" then decides: call more tools, or return the final answer to the user. This continues until the LLM stops issuing tool calls.

---

## Intermediate

### Q4. How do you implement multi-path routing with more than two destinations?

**Question:** Show a routing pattern where the LLM classifies a user query into one of four categories, each handled by a specialised agent sub-graph.

**Answer:**

```python
from typing import Annotated, TypedDict, Literal
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

class RouterState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    query_type: str  # set by classifier node

llm = ChatOpenAI(model="gpt-4o-mini")

# Classifier node — determines which specialist to route to
def classify_query(state: RouterState) -> dict:
    last_message = state["messages"][-1].content
    classification_prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Classify the user query into exactly one category. "
         "Reply with only the category name.\n"
         "Categories: code_help, math_problem, general_knowledge, creative_writing"),
        ("human", "{query}"),
    ])
    chain = classification_prompt | llm | StrOutputParser()
    category = chain.invoke({"query": last_message}).strip().lower()

    # Normalise to known categories
    valid = {"code_help", "math_problem", "general_knowledge", "creative_writing"}
    if category not in valid:
        category = "general_knowledge"
    return {"query_type": category}

# Specialised handler nodes
def code_assistant(state: RouterState) -> dict:
    response = llm.invoke([
        ("system", "You are an expert programmer. Provide detailed code solutions."),
        *state["messages"],
    ])
    return {"messages": [response]}

def math_solver(state: RouterState) -> dict:
    response = llm.invoke([
        ("system", "You are a maths expert. Show step-by-step working."),
        *state["messages"],
    ])
    return {"messages": [response]}

def knowledge_base(state: RouterState) -> dict:
    response = llm.invoke([
        ("system", "You are a knowledgeable assistant. Be factual and comprehensive."),
        *state["messages"],
    ])
    return {"messages": [response]}

def creative_writer(state: RouterState) -> dict:
    response = llm.invoke([
        ("system", "You are a creative writer. Be imaginative and expressive."),
        *state["messages"],
    ])
    return {"messages": [response]}

# Router function reads the query_type set by the classifier
def route_to_specialist(state: RouterState) -> str:
    return {
        "code_help": "code_assistant",
        "math_problem": "math_solver",
        "general_knowledge": "knowledge_base",
        "creative_writing": "creative_writer",
    }.get(state["query_type"], "knowledge_base")

# Build the graph
graph = StateGraph(RouterState)
graph.add_node("classify", classify_query)
graph.add_node("code_assistant", code_assistant)
graph.add_node("math_solver", math_solver)
graph.add_node("knowledge_base", knowledge_base)
graph.add_node("creative_writer", creative_writer)

graph.add_edge(START, "classify")
graph.add_conditional_edges(
    "classify",
    route_to_specialist,
    {
        "code_assistant": "code_assistant",
        "math_solver": "math_solver",
        "knowledge_base": "knowledge_base",
        "creative_writer": "creative_writer",
    }
)
# All specialists flow to END
for node in ["code_assistant", "math_solver", "knowledge_base", "creative_writer"]:
    graph.add_edge(node, END)

app = graph.compile()
```

---

### Q5. How do you use `Command` for routing instead of returning strings?

**Question:** Explain `Command` as an alternative routing mechanism. What does it enable that router functions cannot do?

**Answer:**

`Command` (from `langgraph.types`) allows a **node function** (not just a router function) to control routing by returning a `Command` object instead of a plain dict. This combines state updates and routing decisions in one return value:

```python
from langgraph.types import Command
from langgraph.graph import END
from typing import TypedDict

class State(TypedDict):
    query: str
    result: str
    needs_retry: bool

def processing_node(state: State) -> Command:
    try:
        result = some_external_call(state["query"])
        # Success: update state and route to "finalise"
        return Command(
            update={"result": result, "needs_retry": False},
            goto="finalise"
        )
    except Exception:
        # Failure: update state and route to "retry"
        return Command(
            update={"result": "", "needs_retry": True},
            goto="retry_node"
        )

# With Command, you don't need add_conditional_edges for this node
graph.add_node("processing", processing_node)
graph.add_node("finalise", finalise_node)
graph.add_node("retry_node", retry_node)
graph.add_edge(START, "processing")
# No conditional edge needed — Command handles routing internally
graph.add_edge("finalise", END)
graph.add_edge("retry_node", END)
```

**What `Command` enables beyond router functions:**
1. **Routing based on execution results** — the node ran the computation; it has the result and can route on it directly without re-reading state
2. **Atomic update + route** — the state update and the routing decision are coupled in one operation, reducing the chance of inconsistency
3. **Routing to dynamic node names** — `goto` can be any string computed at runtime, not just a fixed mapping
4. **HITL resumption** — `Command(resume=value)` is used to inject human input and resume a paused graph (see human-in-the-loop topic)

**When to prefer `Command` over router functions:**
- The routing decision depends on data computed inside the node (not just state that was already set)
- You want to keep routing logic co-located with the node's processing logic
- You are implementing human-in-the-loop workflows

---

### Q6. How do you implement parallel fan-out and fan-in with conditional edges?

**Question:** You want to send a document to three different analysis nodes simultaneously and then merge their results. Show how to fan-out and fan-in using LangGraph.

**Answer:**

```python
from typing import Annotated, TypedDict
from operator import add
from langgraph.graph import StateGraph, START, END

class AnalysisState(TypedDict):
    document: str
    sentiment_score: float | None
    topic_labels: list[str]
    language: str | None
    analysis_results: Annotated[list[str], add]  # accumulate results

def sentiment_analysis(state: AnalysisState) -> dict:
    doc = state["document"]
    # Mock: positive if "good" in text
    score = 0.8 if "good" in doc.lower() else 0.3
    return {
        "sentiment_score": score,
        "analysis_results": [f"Sentiment: {score:.2f}"]
    }

def topic_extraction(state: AnalysisState) -> dict:
    doc = state["document"]
    topics = ["technology", "AI"] if "AI" in doc else ["general"]
    return {
        "topic_labels": topics,
        "analysis_results": [f"Topics: {topics}"]
    }

def language_detection(state: AnalysisState) -> dict:
    # Mock: always English for this example
    return {
        "language": "English",
        "analysis_results": ["Language: English"]
    }

def merge_results(state: AnalysisState) -> dict:
    """Synthesise all analysis results into a summary."""
    summary = " | ".join(state["analysis_results"])
    return {"analysis_results": [f"SUMMARY: {summary}"]}

# Fan-out: START -> multiple parallel nodes
# Fan-in: all parallel nodes -> merge
graph = StateGraph(AnalysisState)
graph.add_node("sentiment", sentiment_analysis)
graph.add_node("topics", topic_extraction)
graph.add_node("language", language_detection)
graph.add_node("merge", merge_results)

# Fan-out: all three nodes start simultaneously from START
graph.add_edge(START, "sentiment")
graph.add_edge(START, "topics")
graph.add_edge(START, "language")

# Fan-in: all three nodes must complete before "merge" runs
graph.add_edge("sentiment", "merge")
graph.add_edge("topics", "merge")
graph.add_edge("language", "merge")
graph.add_edge("merge", END)

app = graph.compile()

result = app.invoke({
    "document": "This AI system is good at language processing.",
    "sentiment_score": None,
    "topic_labels": [],
    "language": None,
    "analysis_results": [],
})
print(result["sentiment_score"])    # 0.8
print(result["topic_labels"])       # ["technology", "AI"]
print(result["analysis_results"])   # accumulated results from all nodes
```

**Key insight:** When multiple nodes have edges pointing to the same destination node ("merge"), LangGraph waits for ALL of them to complete before executing "merge". This is the **implicit fan-in barrier**.

**Important:** The `analysis_results` field uses `Annotated[list[str], add]` so that each parallel node's partial result is appended rather than overwriting others.

---

## Advanced

### Q7. How does `Send` enable dynamic fan-out to variable numbers of workers?

**Question:** You have a list of tasks in state, and you want to process each task in parallel using the same worker node. The number of tasks is not known until runtime. Show how to implement this with `Send`.

**Answer:**

`Send` (from `langgraph.types`) routes execution to a node with a custom state payload, enabling dynamic fan-out:

```python
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import Send

class WorkerState(TypedDict):
    """State for individual worker — receives a single task."""
    task: str
    worker_id: int
    task_result: str

class OrchestratorState(TypedDict):
    """State for the orchestrator — holds all tasks and results."""
    tasks: list[str]
    results: Annotated[list[str], list.__add__]  # collect results from all workers

def orchestrator(state: OrchestratorState) -> dict:
    """Generate the task list — in practice, this might call an LLM to plan."""
    tasks = [f"Analyse aspect {i}: {state['tasks'][i]}" for i in range(len(state["tasks"]))]
    return {}  # tasks already in state; no update needed here

def fan_out_to_workers(state: OrchestratorState) -> list[Send]:
    """Route each task to a worker node with its own isolated state."""
    return [
        Send(
            "worker",                   # target node name
            {                           # custom state for this worker
                "task": task,
                "worker_id": i,
                "task_result": "",
            }
        )
        for i, task in enumerate(state["tasks"])
    ]

def worker(state: WorkerState) -> dict:
    """Process a single task."""
    result = f"[Worker {state['worker_id']}] Completed: {state['task'][:30]}..."
    return {"task_result": result}

def collect_results(state: OrchestratorState) -> dict:
    """Called after all workers finish."""
    print(f"All {len(state['results'])} worker results collected.")
    return {}

# Note: worker outputs need to flow back to OrchestratorState
# This requires a custom reducer or a shared results list
# For simplicity here, workers return to END individually
graph = StateGraph(OrchestratorState)
graph.add_node("orchestrator", orchestrator)
graph.add_node("worker", worker)
graph.add_node("collect", collect_results)

graph.add_edge(START, "orchestrator")
# Conditional edge using Send — creates one edge per task at runtime
graph.add_conditional_edges("orchestrator", fan_out_to_workers, ["worker"])
graph.add_edge("worker", "collect")
graph.add_edge("collect", END)

app = graph.compile()
```

**Key distinction from `RunnableParallel`:** `Send` creates genuinely separate graph executions for each worker. Each worker has its own isolated state slice, avoiding the coordination complexity of shared mutable state.

**Production pattern:** Use `Send` when:
- The number of parallel units is unknown at graph definition time
- Each parallel unit needs private state
- Workers can produce different types/quantities of output

---

### Q8. What are the performance and correctness implications of conditional edge routing?

**Question:** You have a conditional edge where the router function makes an LLM call to decide routing. What are the trade-offs and how would you mitigate the performance cost?

**Answer:**

Making an LLM call inside a router function is an anti-pattern for several reasons:

**Problems with LLM-in-router:**
1. **Performance:** Every routing decision adds a full LLM round-trip (100-500ms). For N routing decisions, this adds O(N) LLM calls to the critical path.
2. **State inconsistency:** Router functions receive a read-only view of state. If the router makes an LLM call to classify, that classification is not stored in state and cannot be observed, debugged, or replayed.
3. **No checkpointing:** Work done inside a router is not checkpointed. If the graph is interrupted, the router classification is lost.
4. **Non-determinism in replay:** Time-travel debugging replays from checkpoints, but router decisions are not checkpointed, leading to potential inconsistency during replay.

**Correct pattern — do classification in a dedicated node, then route on the result:**

```python
# WRONG: LLM call inside router
def bad_router(state: State) -> str:
    classification = llm.invoke(...)  # expensive, uncheckpointed
    return classification.content

# CORRECT: LLM classification in a node, pure routing in the router
def classify_node(state: State) -> dict:
    classification = llm.invoke(...)  # checkpointed, observable
    return {"query_type": classification.content.strip()}

def pure_router(state: State) -> str:
    # Pure function — just reads state, no side effects
    return state["query_type"]

graph.add_node("classify", classify_node)
graph.add_conditional_edges("classify", pure_router, {...})
```

**When a "quick" LLM call is acceptable:** For very cheap routing decisions (e.g., a binary choice using a tiny model), you might accept the overhead. Even then, storing the result in state is recommended for observability.

**Caching routing decisions:** If the same input will always produce the same route, cache the LLM classification in state and skip the classify node on subsequent passes through the loop:

```python
def classify_node(state: State) -> dict:
    # Only classify if not already classified
    if state.get("query_type"):
        return {}
    classification = llm.invoke(...)
    return {"query_type": classification.content.strip()}
```
