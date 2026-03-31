# Cycles and Loops — Interview Questions

The ability to create cycles is what distinguishes LangGraph from a simple DAG pipeline. Cycles enable agents to retry, self-correct, gather more information, or iterate toward a quality threshold. Understanding how to design safe, terminating loops is a central LangGraph interview topic.

---

## Fundamentals

### Q1. How do you create a loop in a LangGraph graph?

**Question:** Explain how cycles are created in LangGraph. What is the structural requirement?

**Answer:**

A cycle is created by adding an edge (regular or conditional) from a downstream node back to an upstream node. LangGraph's `StateGraph` explicitly supports cycles, unlike an LCEL `RunnableSequence` which is always a DAG.

```python
from typing import Annotated, TypedDict
from langchain_core.messages import BaseMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    iteration: int

def agent_node(state: AgentState) -> dict:
    # ... call LLM ...
    return {"messages": [...], "iteration": state["iteration"] + 1}

def tool_node(state: AgentState) -> dict:
    # ... execute tools ...
    return {"messages": [...]}

def should_continue(state: AgentState) -> str:
    # Routing decision that creates the cycle
    last_msg = state["messages"][-1]
    if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
        return "tools"  # -> tool_node -> back to agent_node
    return END          # -> terminate

graph = StateGraph(AgentState)
graph.add_node("agent", agent_node)
graph.add_node("tools", tool_node)

graph.add_edge(START, "agent")
graph.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
graph.add_edge("tools", "agent")   # <-- this edge creates the cycle
```

**What LangGraph does:** It uses a Pregel-style execution engine that processes nodes in topological order where possible, and handles cycles by tracking which nodes have been executed in the current "super-step". A cycle is detected not as an error but as an intentional loop.

---

### Q2. What prevents a loop from running forever?

**Question:** LangGraph loops can theoretically run indefinitely. What are the built-in and custom mechanisms to prevent infinite loops?

**Answer:**

**Built-in mechanism — `recursion_limit`:**

LangGraph tracks the total number of node executions (not graph invocations). When this count exceeds `recursion_limit`, it raises `GraphRecursionError`:

```python
# Default recursion_limit is 25 — suitable for short agent loops
result = app.invoke(state, config={"recursion_limit": 100})

# For long-running agents with many tool calls
result = app.invoke(state, config={"recursion_limit": 500})
```

**Custom termination — counter in state:**
```python
class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    iteration_count: int
    max_iterations: int

def router(state: State) -> str:
    if state["iteration_count"] >= state["max_iterations"]:
        return END  # forced termination
    last = state["messages"][-1]
    if hasattr(last, "tool_calls") and last.tool_calls:
        return "tools"
    return END
```

**Custom termination — quality threshold:**
```python
class ResearchState(TypedDict):
    query: str
    findings: list[str]
    quality_score: float
    max_refinements: int
    refinement_count: int

def should_refine(state: ResearchState) -> str:
    if state["refinement_count"] >= state["max_refinements"]:
        return END  # budget exhausted
    if state["quality_score"] >= 0.9:
        return END  # quality achieved
    return "refine"  # continue refining
```

**Custom termination — sentinel value in state:**
```python
class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    done: bool

def agent_node(state: State) -> dict:
    response = llm.invoke(state["messages"])
    is_done = "FINAL_ANSWER:" in response.content
    return {"messages": [response], "done": is_done}

def router(state: State) -> str:
    return END if state["done"] else "agent"
```

---

### Q3. What is `GraphRecursionError` and how do you handle it?

**Question:** A user runs an agent and gets `GraphRecursionError`. What caused it and how do you fix it?

**Answer:**

`GraphRecursionError` is raised when the total number of node executions exceeds `recursion_limit` (default: 25). It means the graph executed too many steps — either:

1. The termination condition is never reached (bug in the router logic)
2. The task legitimately requires more iterations than the default limit

```python
from langgraph.errors import GraphRecursionError

try:
    result = app.invoke(state, config={"recursion_limit": 25})
except GraphRecursionError as e:
    print(f"Agent took too many steps: {e}")
    # At this point, the checkpointed state contains everything up to the last step
    # You can inspect it to debug
    if checkpointer:
        final_state = app.get_state(config)
        print(f"Last state: {final_state.values}")
```

**Diagnosing the cause:**

```python
# Stream events to see which nodes are executing and in what order
for event in app.stream(state, config={"recursion_limit": 10}):
    node_name = list(event.keys())[0]
    print(f"Executed: {node_name}")
    # If you see the same sequence of nodes repeating, your termination
    # condition is not being triggered
```

**Common causes:**
1. **Router always returns a non-END value:** Check that your router can actually reach `END` — add a `print` statement temporarily.
2. **Tool results not updating state:** The LLM keeps calling the same tool because previous results are not in the message history — check your `ToolMessage` handling.
3. **Incorrect state key:** The router checks `state["done"]` but the node sets `state["is_done"]` (typo) — the check always sees `None`/`False`.

**Setting the right limit:**
- Simple agents with 3-5 tool calls: `recursion_limit=25` is sufficient
- Research agents with many search iterations: `recursion_limit=100-200`
- Never set to unlimited — always bound the maximum

---

## Intermediate

### Q4. How do you implement a self-correcting agent that loops until output quality is sufficient?

**Question:** Design a LangGraph agent that generates a response, evaluates it with a second LLM call, and loops to regenerate if quality is below a threshold.

**Answer:**

```python
from typing import Annotated, TypedDict, Optional
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
import json

class SelfCorrectingState(TypedDict):
    original_query: str
    messages: Annotated[list[BaseMessage], add_messages]
    current_draft: Optional[str]
    quality_score: float
    quality_feedback: str
    attempt_number: int
    max_attempts: int

llm = ChatOpenAI(model="gpt-4o-mini")

GENERATE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a technical writer. Generate a clear, accurate response.\n"
     "Previous feedback (if any): {feedback}"),
    ("human", "{query}"),
])

EVALUATE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a quality evaluator. Rate the response on a scale 0.0-1.0 "
     "and provide feedback. Return JSON: {\"score\": 0.8, \"feedback\": \"...\"}"),
    ("human",
     "Query: {query}\n\nResponse to evaluate:\n{response}"),
])

def generate_node(state: SelfCorrectingState) -> dict:
    """Generate or regenerate a response."""
    chain = GENERATE_PROMPT | llm | StrOutputParser()
    draft = chain.invoke({
        "query": state["original_query"],
        "feedback": state.get("quality_feedback", "No previous feedback."),
    })
    return {
        "current_draft": draft,
        "attempt_number": state["attempt_number"] + 1,
        "messages": [AIMessage(content=f"[Draft {state['attempt_number'] + 1}]: {draft}")],
    }

def evaluate_node(state: SelfCorrectingState) -> dict:
    """Evaluate the quality of the current draft."""
    chain = EVALUATE_PROMPT | llm | StrOutputParser()
    evaluation_text = chain.invoke({
        "query": state["original_query"],
        "response": state["current_draft"],
    })

    # Parse the evaluation JSON
    try:
        # Strip markdown code fences if present
        clean = evaluation_text.strip().strip("```json").strip("```").strip()
        evaluation = json.loads(clean)
        score = float(evaluation.get("score", 0.0))
        feedback = evaluation.get("feedback", "No feedback provided.")
    except (json.JSONDecodeError, ValueError):
        # Fallback if LLM doesn't return valid JSON
        score = 0.5
        feedback = evaluation_text[:200]

    return {
        "quality_score": score,
        "quality_feedback": feedback,
        "messages": [AIMessage(content=f"[Evaluation] Score: {score:.2f} — {feedback}")],
    }

def should_regenerate(state: SelfCorrectingState) -> str:
    """Route: regenerate if quality is too low and budget remains."""
    if state["attempt_number"] >= state["max_attempts"]:
        return END  # budget exhausted — use best draft so far
    if state["quality_score"] >= 0.85:
        return END  # quality threshold met
    return "generate"  # regenerate with feedback

# Build the graph
graph = StateGraph(SelfCorrectingState)
graph.add_node("generate", generate_node)
graph.add_node("evaluate", evaluate_node)
graph.add_edge(START, "generate")
graph.add_edge("generate", "evaluate")
graph.add_conditional_edges(
    "evaluate",
    should_regenerate,
    {"generate": "generate", END: END}
)

app = graph.compile()

# Run
result = app.invoke({
    "original_query": "Explain the difference between TCP and UDP.",
    "messages": [],
    "current_draft": None,
    "quality_score": 0.0,
    "quality_feedback": "",
    "attempt_number": 0,
    "max_attempts": 3,
})
print(f"Final answer (attempt {result['attempt_number']}, "
      f"score {result['quality_score']:.2f}):")
print(result["current_draft"])
```

---

### Q5. How do you track and limit iterations within a loop without relying solely on `recursion_limit`?

**Question:** Explain why you should maintain your own iteration counter in state rather than relying on `recursion_limit` for loop control.

**Answer:**

**`recursion_limit` limitations:**
1. It counts **node executions**, not loop iterations. A 3-node loop (`agent -> tools -> agent`) uses 3 recursion steps per iteration, so `recursion_limit=25` allows only ~8 full loops.
2. It does not distinguish between different loops within the same graph (a graph with two separate loops shares the same recursion counter).
3. It raises an exception on overflow — you cannot gracefully terminate and return a partial result.

**Custom iteration counter — the correct approach:**

```python
from typing import Annotated, TypedDict
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

class ResearchState(TypedDict):
    query: str
    messages: Annotated[list[BaseMessage], add_messages]
    search_results: list[str]
    synthesis: str
    # Explicit loop tracking
    search_iterations: int
    max_search_iterations: int
    refinement_iterations: int
    max_refinement_iterations: int

def search_node(state: ResearchState) -> dict:
    results = perform_search(state["query"])
    return {
        "search_results": state["search_results"] + [results],
        "search_iterations": state["search_iterations"] + 1,
    }

def should_search_more(state: ResearchState) -> str:
    if state["search_iterations"] >= state["max_search_iterations"]:
        return "synthesise"  # hard cap
    if is_sufficient(state["search_results"]):
        return "synthesise"  # quality cap
    return "search"  # continue

def synthesise_node(state: ResearchState) -> dict:
    synthesis = create_synthesis(state["search_results"])
    return {"synthesis": synthesis}

def should_refine(state: ResearchState) -> str:
    if state["refinement_iterations"] >= state["max_refinement_iterations"]:
        return END
    if quality_score(state["synthesis"]) >= 0.9:
        return END
    return "refine"
```

**Budget pattern — total tokens or cost:**
```python
class BudgetedState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    tokens_used: int
    token_budget: int

def agent_node(state: BudgetedState) -> dict:
    response = llm.invoke(state["messages"])
    # Track token usage
    tokens = response.usage_metadata.get("total_tokens", 0) if hasattr(response, "usage_metadata") else 100
    return {
        "messages": [response],
        "tokens_used": state["tokens_used"] + tokens,
    }

def should_continue(state: BudgetedState) -> str:
    if state["tokens_used"] >= state["token_budget"]:
        return END  # budget exhausted
    last = state["messages"][-1]
    if hasattr(last, "tool_calls") and last.tool_calls:
        return "tools"
    return END
```

---

### Q6. How do you implement exponential backoff in a retry loop?

**Question:** Your agent calls an external API that sometimes rate-limits. Show how to implement a retry loop with exponential backoff inside the graph.

**Answer:**

```python
import asyncio
import time
from typing import Annotated, TypedDict, Optional
from langgraph.graph import StateGraph, START, END

class APICallState(TypedDict):
    query: str
    api_result: Optional[str]
    error_message: Optional[str]
    retry_count: int
    max_retries: int
    wait_seconds: float  # current backoff duration

def api_call_node(state: APICallState) -> dict:
    """Attempt the API call."""
    try:
        # Simulate API call — replace with real implementation
        if state["retry_count"] < 2:
            raise ConnectionError("Rate limit exceeded (mock)")
        result = f"API result for: {state['query']}"
        return {
            "api_result": result,
            "error_message": None,
        }
    except ConnectionError as e:
        return {
            "api_result": None,
            "error_message": str(e),
        }

def backoff_node(state: APICallState) -> dict:
    """Wait before the next retry, with exponential backoff."""
    wait = state["wait_seconds"]
    print(f"[Backoff] Waiting {wait:.1f}s before retry {state['retry_count'] + 1}...")
    time.sleep(wait)
    return {
        "retry_count": state["retry_count"] + 1,
        "wait_seconds": min(wait * 2, 60.0),  # cap at 60 seconds
    }

def route_after_call(state: APICallState) -> str:
    if state["api_result"] is not None:
        return END  # success
    if state["retry_count"] >= state["max_retries"]:
        return END  # give up
    return "backoff"  # wait and retry

graph = StateGraph(APICallState)
graph.add_node("api_call", api_call_node)
graph.add_node("backoff", backoff_node)

graph.add_edge(START, "api_call")
graph.add_conditional_edges(
    "api_call",
    route_after_call,
    {"backoff": "backoff", END: END}
)
graph.add_edge("backoff", "api_call")  # the retry loop

app = graph.compile()

result = app.invoke({
    "query": "get data",
    "api_result": None,
    "error_message": None,
    "retry_count": 0,
    "max_retries": 3,
    "wait_seconds": 1.0,
})
print(f"Result: {result['api_result']}")
print(f"Retries needed: {result['retry_count']}")
```

---

## Advanced

### Q7. How do nested loops work in LangGraph?

**Question:** You have an outer planning loop and an inner execution loop. Show how to compose two loops within the same graph.

**Answer:**

```python
from typing import Annotated, TypedDict, Optional
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage

class PlanExecuteState(TypedDict):
    goal: str
    messages: Annotated[list[BaseMessage], add_messages]
    plan: list[str]            # list of sub-tasks
    current_task_index: int    # which task we are executing
    task_results: list[str]    # completed results
    execution_attempts: int    # inner loop counter
    max_execution_attempts: int
    plan_revisions: int        # outer loop counter
    max_plan_revisions: int
    final_answer: Optional[str]

def plan_node(state: PlanExecuteState) -> dict:
    """Outer loop: create or revise the plan."""
    # In production: call LLM to create plan
    plan = [f"Step {i+1} for: {state['goal']}" for i in range(3)]
    return {
        "plan": plan,
        "current_task_index": 0,
        "task_results": [],
        "execution_attempts": 0,
        "plan_revisions": state["plan_revisions"] + 1,
    }

def execute_node(state: PlanExecuteState) -> dict:
    """Inner loop: execute the current task."""
    task = state["plan"][state["current_task_index"]]
    # In production: call LLM or tools to execute the task
    result = f"Executed: {task}"
    return {
        "task_results": state["task_results"] + [result],
        "current_task_index": state["current_task_index"] + 1,
        "execution_attempts": state["execution_attempts"] + 1,
    }

def synthesise_node(state: PlanExecuteState) -> dict:
    """Combine all task results into a final answer."""
    answer = "Final answer based on: " + "; ".join(state["task_results"])
    return {"final_answer": answer}

# Inner loop router: continue executing tasks in the plan, or move to synthesis
def inner_loop_router(state: PlanExecuteState) -> str:
    if state["execution_attempts"] >= state["max_execution_attempts"]:
        return "plan"  # inner budget hit — replan
    if state["current_task_index"] >= len(state["plan"]):
        return "synthesise"  # all tasks done
    return "execute"  # continue executing

# Outer loop router: decide whether to accept the synthesis or replan
def outer_loop_router(state: PlanExecuteState) -> str:
    if state["plan_revisions"] >= state["max_plan_revisions"]:
        return END  # outer budget hit — accept what we have
    # In production: evaluate final_answer quality
    if state["final_answer"] and len(state["final_answer"]) > 50:
        return END  # quality threshold met
    return "plan"  # revise the plan

graph = StateGraph(PlanExecuteState)
graph.add_node("plan", plan_node)
graph.add_node("execute", execute_node)
graph.add_node("synthesise", synthesise_node)

graph.add_edge(START, "plan")
graph.add_edge("plan", "execute")
graph.add_conditional_edges(
    "execute",
    inner_loop_router,
    {"execute": "execute", "synthesise": "synthesise", "plan": "plan"}
)
graph.add_conditional_edges(
    "synthesise",
    outer_loop_router,
    {"plan": "plan", END: END}
)

app = graph.compile()

result = app.invoke({
    "goal": "Write a technical blog post about LangGraph",
    "messages": [],
    "plan": [],
    "current_task_index": 0,
    "task_results": [],
    "execution_attempts": 0,
    "max_execution_attempts": 10,
    "plan_revisions": 0,
    "max_plan_revisions": 2,
    "final_answer": None,
})
print(result["final_answer"])
```

**Recursion limit calculation for nested loops:** With 3 tasks per plan, 2 plan revisions, and a synthesise step, the minimum node executions is `2 * (1 plan + 3 execute + 1 synthesise) = 10`. Set `recursion_limit` to at least 3x the expected maximum to avoid spurious errors.

---

### Q8. How do you debug a loop that terminates prematurely or runs too many times?

**Question:** Your self-correcting loop exits after one iteration even though the quality threshold is not met. How do you diagnose this?

**Answer:**

**Systematic debugging steps:**

**Step 1: Stream events to trace node execution order:**
```python
print("=== Execution trace ===")
for event in app.stream(initial_state, config={"recursion_limit": 50}):
    for node_name, update in event.items():
        print(f"NODE: {node_name}")
        # Print only relevant state keys
        for key in ["quality_score", "attempt_number", "quality_feedback"]:
            if key in update:
                print(f"  {key}: {update[key]}")
```

**Step 2: Add logging to the router function:**
```python
def should_regenerate(state: SelfCorrectingState) -> str:
    score = state["quality_score"]
    attempts = state["attempt_number"]
    max_att = state["max_attempts"]

    print(f"[Router] score={score:.2f}, attempts={attempts}/{max_att}")

    if attempts >= max_att:
        print("[Router] -> END (budget exhausted)")
        return END
    if score >= 0.85:
        print("[Router] -> END (quality threshold met)")
        return END
    print("[Router] -> generate (regenerating)")
    return "generate"
```

**Step 3: Check for state key mismatches:**
```python
# Print the full state after the evaluate node
def evaluate_node(state):
    ...
    result = {"quality_score": score, "quality_feedback": feedback}
    print(f"[evaluate_node returning] {result}")
    return result

# Then check what the router actually sees
def router(state):
    print(f"[router sees] quality_score={state.get('quality_score')}")
```

**Common root causes of premature exit:**
1. **Router checking wrong key:** `state["quality"]` but node writes `state["quality_score"]` — `state["quality"]` is `None`, which is falsy
2. **Float comparison:** `0.85 >= 0.85` is True, so a score of exactly 0.85 exits. Use `>` if you want to require exceeding the threshold.
3. **State initialisation:** `quality_score` initialised to a value >= threshold — first router call exits immediately. Initialise to `0.0`.
4. **Edge direction:** `add_edge("evaluate", "generate")` was added instead of `add_conditional_edges("evaluate", ...)` — the loop always goes to "generate" regardless of quality.
