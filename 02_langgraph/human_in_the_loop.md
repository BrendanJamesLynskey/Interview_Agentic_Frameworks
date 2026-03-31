# Human-in-the-Loop — Interview Questions

Human-in-the-loop (HITL) is the ability to pause a LangGraph agent's execution at a defined point, allow a human to review or modify state, and then resume from where it stopped. It is one of LangGraph's most distinctive features and is frequently tested in interviews for agentic AI roles.

---

## Fundamentals

### Q1. What is human-in-the-loop in LangGraph and why does it require a checkpointer?

**Question:** Explain what human-in-the-loop means in LangGraph. Why can you NOT implement it without a checkpointer?

**Answer:**

Human-in-the-loop (HITL) is the ability to:
1. **Pause** graph execution before or after a specific node
2. **Allow a human** to inspect the current state, approve or reject an action, or modify the state
3. **Resume** execution from the exact point where it paused

**Why a checkpointer is required:**

When a graph is "paused", the current execution context (full state, which node is next, the checkpoint ID) must be persisted to storage. Without persistence:
- The graph object has no memory of the paused execution
- A web server handling many concurrent users cannot hold all paused graphs in memory
- The human review might happen minutes or hours later — far longer than any in-memory state would survive

```python
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph

# A checkpointer is REQUIRED for HITL
checkpointer = MemorySaver()  # in-memory; use SqliteSaver or PostgresSaver for production

app = graph.compile(
    checkpointer=checkpointer,
    interrupt_before=["approval_node"]  # pause BEFORE this node runs
)
```

Without `checkpointer=checkpointer`, the `interrupt_before` parameter is accepted by `compile()` but will raise an error at runtime because there is nowhere to save the paused state.

---

### Q2. What is `interrupt_before` and `interrupt_after`?

**Question:** Explain the difference between `interrupt_before` and `interrupt_after`. Give a use case for each.

**Answer:**

Both parameters accept a list of node names and cause the graph to pause — the difference is whether the named node has executed before the pause:

**`interrupt_before=["node_name"]`:** The graph pauses BEFORE `node_name` executes. The state at the pause point reflects everything up to but not including that node's execution.

Use case: **Approval before a destructive action** (e.g., sending an email, deleting a record, executing a trade).

```python
app = graph.compile(
    checkpointer=checkpointer,
    interrupt_before=["send_email"]  # human must approve before email is sent
)
```

**`interrupt_after=["node_name"]`:** The graph pauses AFTER `node_name` executes. The state includes that node's outputs.

Use case: **Review of generated content** (e.g., a human reviews an LLM-drafted response before it is sent to the user; the draft is in state).

```python
app = graph.compile(
    checkpointer=checkpointer,
    interrupt_after=["draft_response"]  # human reviews the draft, which is in state
)
```

**Practical difference:**

```python
# interrupt_before: state.next == ("send_email",) — node has NOT run
# interrupt_after:  state.next == ("notify_user",) — "draft_response" HAS run

snapshot = app.get_state(config)
print(snapshot.next)  # which node will run when you resume
```

---

### Q3. How do you resume a paused graph?

**Question:** Show the complete pattern for pausing a graph and resuming it. What value do you pass to `invoke` when resuming?

**Answer:**

The key insight: to resume, you call `invoke` (or `astream`) with `None` as the input and the same `config` (same `thread_id`):

```python
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph.message import add_messages

class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    action: str
    approved: bool

def prepare_action(state: State) -> dict:
    return {"action": "Delete all records from table 'users'"}

def execute_action(state: State) -> dict:
    if not state["approved"]:
        return {"messages": [("ai", "Action was not approved — aborting.")]}
    # Execute the potentially dangerous action
    return {"messages": [("ai", f"Action executed: {state['action']}")]}

graph = StateGraph(State)
graph.add_node("prepare", prepare_action)
graph.add_node("execute", execute_action)
graph.add_edge(START, "prepare")
graph.add_edge("prepare", "execute")
graph.add_edge("execute", END)

checkpointer = MemorySaver()
app = graph.compile(checkpointer=checkpointer, interrupt_before=["execute"])

config = {"configurable": {"thread_id": "approval-workflow-001"}}

# ---- STEP 1: Run until the interrupt ----
result = app.invoke(
    {"messages": [HumanMessage("Delete all old user records")], "action": "", "approved": False},
    config=config
)
# Execution pauses BEFORE "execute" runs

# ---- STEP 2: Human inspects state ----
snapshot = app.get_state(config)
print(f"Paused before: {snapshot.next}")             # ('execute',)
print(f"Pending action: {snapshot.values['action']}") # "Delete all records..."
print(f"Approved: {snapshot.values['approved']}")     # False

# ---- STEP 3: Human approves and updates state ----
app.update_state(config, {"approved": True})

# ---- STEP 4: Resume by passing None as input ----
final_result = app.invoke(None, config=config)
print(final_result["messages"][-1].content)
# "Action executed: Delete all records from table 'users'"
```

**Why `None` as input:** Passing `None` tells LangGraph "do not update the input state — just resume from the checkpoint". The graph picks up exactly where it left off.

---

### Q4. How does the `interrupt()` function work within a node?

**Question:** LangGraph provides an `interrupt()` function that can be called from INSIDE a node. How does it differ from `interrupt_before`?

**Answer:**

`interrupt()` (from `langgraph.types`) allows you to pause execution at any point within a node's logic — not just before or after the whole node. It also allows the node to send a value to the human (a question or prompt for input) and receive a response:

```python
from langgraph.types import interrupt
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from typing import TypedDict

class State(TypedDict):
    task: str
    human_input: str
    result: str

def interactive_node(state: State) -> dict:
    # First part of the node's logic
    analysis = f"Analysed: {state['task']}"
    print(f"Analysis complete: {analysis}")

    # Pause mid-node and ask the human a question
    # The graph freezes here; the return value is sent back in Command(resume=...)
    human_response = interrupt({
        "question": "Should I proceed with this task?",
        "context": analysis,
        "options": ["proceed", "abort", "modify"],
    })

    # Execution resumes here after the human responds
    if human_response == "abort":
        return {"result": "Task aborted by human."}
    elif human_response == "modify":
        return {"result": f"Modified: {state['task']}"}
    else:
        return {"result": f"Completed: {state['task']}"}

graph = StateGraph(State)
graph.add_node("interactive", interactive_node)
graph.add_edge(START, "interactive")
graph.add_edge("interactive", END)

app = graph.compile(checkpointer=MemorySaver())
config = {"configurable": {"thread_id": "interactive-001"}}

# First invoke — runs until interrupt()
result = app.invoke({"task": "deploy to production", "human_input": "", "result": ""}, config=config)

# Inspect what the node sent us
snapshot = app.get_state(config)
print(snapshot.tasks)  # contains the interrupt payload: {"question": ..., "options": ...}

# Resume with human's response using Command
from langgraph.types import Command

final = app.invoke(Command(resume="proceed"), config=config)
print(final["result"])  # "Completed: deploy to production"
```

**Key differences from `interrupt_before`:**

| Aspect | `interrupt_before` | `interrupt()` |
|--------|--------------------|---------------|
| Location | Before an entire node | Mid-node, at any point |
| Message to human | None — human inspects state | Custom payload sent via interrupt |
| Receiving human input | Via `update_state()` | Via `Command(resume=value)` |
| Multiple pauses per node | No | Yes (call `interrupt()` multiple times) |

---

## Intermediate

### Q5. What is `Command(resume=...)` and when do you use it?

**Question:** Explain `Command(resume=value)`. How does it differ from `app.update_state()` + `app.invoke(None, ...)`?

**Answer:**

`Command(resume=value)` is passed to `app.invoke()` as the input when resuming from an `interrupt()` call within a node. It delivers the human's response directly to the `interrupt()` function in the node:

```python
from langgraph.types import Command

# Resuming from an interrupt() call inside a node
final = app.invoke(Command(resume="user's choice"), config=config)
```

**`update_state` + `invoke(None)` vs. `Command(resume)`:**

| Mechanism | Use case | How state is updated |
|-----------|----------|---------------------|
| `update_state(config, {...})` + `invoke(None, config)` | HITL via `interrupt_before/after` — human edits the state directly | Directly modifies the checkpointed state |
| `invoke(Command(resume=value), config)` | HITL via `interrupt()` — node asked a question, human answers | The `interrupt()` call returns `value` inside the node |

**They are complementary, not interchangeable:**

```python
# Pattern 1: interrupt_before + update_state
snapshot = app.get_state(config)
# Human edits state directly
app.update_state(config, {"approved": True, "comment": "LGTM"})
app.invoke(None, config=config)  # resume with updated state

# Pattern 2: interrupt() + Command(resume)
# Node called interrupt({"question": "Approve?"})
# Human types "yes"
app.invoke(Command(resume="yes"), config=config)
# Inside the node: human_response = "yes"
```

---

### Q6. How do you build an approval workflow with branching based on human decision?

**Question:** Design a content moderation workflow where a human reviews AI-generated content and can approve, reject, or request revision. Show the LangGraph implementation.

**Answer:**

```python
from typing import Annotated, TypedDict, Literal, Optional
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver

class ModerationState(TypedDict):
    user_request: str
    messages: Annotated[list[BaseMessage], add_messages]
    generated_content: Optional[str]
    moderation_decision: Optional[str]  # "approve", "reject", "revise"
    revision_notes: Optional[str]
    revision_count: int
    final_content: Optional[str]

llm = ChatOpenAI(model="gpt-4o-mini")

def generate_content(state: ModerationState) -> dict:
    """Generate content, incorporating any revision notes."""
    system = "You are a content writer."
    if state.get("revision_notes"):
        system += f"\n\nRevision notes: {state['revision_notes']}"

    response = llm.invoke([
        ("system", system),
        ("human", f"Write content for: {state['user_request']}"),
    ])
    return {
        "generated_content": response.content,
        "messages": [AIMessage(content=f"[Draft {state['revision_count'] + 1}]: {response.content[:100]}...")],
    }

def request_approval(state: ModerationState) -> dict:
    """Node that triggers human review (interrupt_before will pause here)."""
    # This node just surfaces the content for review
    # The actual pause is via interrupt_before
    return {}

def process_decision(state: ModerationState) -> dict:
    """Process the moderation decision."""
    decision = state.get("moderation_decision", "").lower()
    if decision == "approve":
        return {
            "final_content": state["generated_content"],
            "messages": [AIMessage("Content approved and published.")],
        }
    elif decision == "reject":
        return {
            "final_content": None,
            "messages": [AIMessage("Content rejected.")],
        }
    else:  # revise
        return {
            "revision_count": state["revision_count"] + 1,
            "messages": [AIMessage(f"Revision requested: {state.get('revision_notes', '')}")],
        }

def route_after_decision(state: ModerationState) -> str:
    decision = state.get("moderation_decision", "").lower()
    if decision == "approve":
        return END
    elif decision == "reject":
        return END
    elif state["revision_count"] >= 3:
        return END  # max revisions hit — give up
    return "generate"  # revise and regenerate

# Build graph
graph = StateGraph(ModerationState)
graph.add_node("generate", generate_content)
graph.add_node("review", request_approval)
graph.add_node("decide", process_decision)

graph.add_edge(START, "generate")
graph.add_edge("generate", "review")
graph.add_edge("review", "decide")
graph.add_conditional_edges("decide", route_after_decision, {"generate": "generate", END: END})

checkpointer = MemorySaver()
app = graph.compile(
    checkpointer=checkpointer,
    interrupt_before=["review"]  # pause before the review node
)

config = {"configurable": {"thread_id": "moderation-001"}}

# --- Run until pause ---
app.invoke(
    {
        "user_request": "Blog post about AI safety",
        "messages": [],
        "generated_content": None,
        "moderation_decision": None,
        "revision_notes": None,
        "revision_count": 0,
        "final_content": None,
    },
    config=config
)

# --- Human reviews ---
snapshot = app.get_state(config)
print("Content for review:")
print(snapshot.values["generated_content"])
print(f"Next node: {snapshot.next}")  # ('review',)

# --- Human decides: request revision ---
app.update_state(
    config,
    {
        "moderation_decision": "revise",
        "revision_notes": "Add more concrete examples of AI safety techniques."
    }
)
app.invoke(None, config=config)  # resume

# --- Human reviews again ---
snapshot2 = app.get_state(config)
print("\nRevised content:")
print(snapshot2.values["generated_content"])

# --- Human approves ---
app.update_state(config, {"moderation_decision": "approve"})
final = app.invoke(None, config=config)
print(f"\nFinal content published: {final['final_content'][:100]}...")
```

---

### Q7. How do you implement HITL for a multi-step agentic process where the human approves each tool call?

**Question:** Your agent uses tools that make real-world changes (API calls, database writes). Show how to require human approval before each tool execution.

**Answer:**

```python
from typing import Annotated, TypedDict
from langchain_core.messages import BaseMessage, AIMessage, ToolMessage, HumanMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt

@tool
def send_email(to: str, subject: str, body: str) -> str:
    """Send an email. This is a real-world action."""
    print(f"[EMAIL SENT] To: {to}, Subject: {subject}")
    return f"Email sent to {to}"

@tool
def update_database(table: str, record_id: str, data: dict) -> str:
    """Update a database record. This is a real-world action."""
    print(f"[DB UPDATE] {table}[{record_id}] = {data}")
    return f"Updated {table}[{record_id}]"

tools = [send_email, update_database]
TOOL_MAP = {t.name: t for t in tools}

class ApprovedAgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

llm = ChatOpenAI(model="gpt-4o-mini").bind_tools(tools)

def agent_node(state: ApprovedAgentState) -> dict:
    response = llm.invoke(state["messages"])
    return {"messages": [response]}

def human_approval_node(state: ApprovedAgentState) -> dict:
    """For each pending tool call, ask the human for approval."""
    last_message = state["messages"][-1]
    if not isinstance(last_message, AIMessage) or not last_message.tool_calls:
        return {}

    approved_tool_messages = []
    rejected_tool_calls = []

    for tool_call in last_message.tool_calls:
        # Pause execution and ask human
        decision = interrupt({
            "type": "tool_approval_request",
            "tool_name": tool_call["name"],
            "tool_args": tool_call["args"],
            "message": f"Approve calling {tool_call['name']} with {tool_call['args']}?",
        })

        if decision.get("approved", False):
            # Execute the approved tool call
            result = str(TOOL_MAP[tool_call["name"]].invoke(tool_call["args"]))
            approved_tool_messages.append(
                ToolMessage(
                    content=result,
                    tool_call_id=tool_call["id"],
                    name=tool_call["name"]
                )
            )
        else:
            # Inject a rejection message
            approved_tool_messages.append(
                ToolMessage(
                    content=f"Tool call rejected by human. Reason: {decision.get('reason', 'Not provided')}",
                    tool_call_id=tool_call["id"],
                    name=tool_call["name"]
                )
            )

    return {"messages": approved_tool_messages}

def route_agent(state: ApprovedAgentState) -> str:
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        return "human_approval"
    return END

graph = StateGraph(ApprovedAgentState)
graph.add_node("agent", agent_node)
graph.add_node("human_approval", human_approval_node)
graph.add_edge(START, "agent")
graph.add_conditional_edges("agent", route_agent, {"human_approval": "human_approval", END: END})
graph.add_edge("human_approval", "agent")

app = graph.compile(checkpointer=MemorySaver())
config = {"configurable": {"thread_id": "approved-agent-001"}}

# Run until first tool approval request
result = app.invoke(
    {"messages": [HumanMessage("Send an email to alice@example.com about the meeting.")]},
    config=config
)

# Check what interrupt payload was sent
snapshot = app.get_state(config)
print("Interrupt payload:", snapshot.tasks)

# Approve the tool call
from langgraph.types import Command
final = app.invoke(Command(resume={"approved": True}), config=config)
print("Final:", final["messages"][-1].content)
```

---

## Advanced

### Q8. How do you handle timeouts for human approval steps?

**Question:** A human approval might never come (the reviewer is away). How do you implement a timeout that falls back to auto-approve or auto-reject after a time limit?

**Answer:**

LangGraph itself does not have built-in interrupt timeouts — the graph will wait indefinitely. Timeout handling must be implemented at the application layer that drives the graph:

```python
import asyncio
from datetime import datetime, timedelta
from langgraph.checkpoint.memory import MemorySaver

APPROVAL_TIMEOUT_SECONDS = 3600  # 1 hour

async def run_with_timeout(
    app,
    initial_state: dict,
    config: dict,
    timeout_decision: dict,
    poll_interval: float = 5.0,
) -> dict:
    """
    Run the graph and monitor for pending approvals.
    If approval does not arrive within APPROVAL_TIMEOUT_SECONDS,
    automatically apply timeout_decision.
    """
    deadline = datetime.now() + timedelta(seconds=APPROVAL_TIMEOUT_SECONDS)

    # Start the graph
    result = await app.ainvoke(initial_state, config=config)

    # Check if paused for approval
    while True:
        snapshot = app.get_state(config)
        if not snapshot.next:  # graph is complete
            return snapshot.values

        if datetime.now() > deadline:
            print(f"[TIMEOUT] Approval timeout — applying default: {timeout_decision}")
            from langgraph.types import Command
            result = await app.ainvoke(Command(resume=timeout_decision), config=config)
            break

        # Still waiting — poll again
        await asyncio.sleep(poll_interval)

    return app.get_state(config).values


# Production alternative: scheduled job / message queue
# Rather than polling, register the thread_id with a scheduler that:
# 1. Sends a notification to the reviewer
# 2. Schedules a deadline job that calls app.invoke(Command(resume=default_decision))
# 3. On reviewer action (via API endpoint), calls app.invoke(Command(resume=decision))
```

**Queue-based approach (more scalable):**

```python
# Application layer (FastAPI example — pseudocode)
from fastapi import FastAPI
from langgraph.types import Command

app_server = FastAPI()

@app_server.post("/approvals/{thread_id}")
async def handle_approval(thread_id: str, body: dict):
    """Reviewer submits their decision via HTTP."""
    config = {"configurable": {"thread_id": thread_id}}
    decision = {"approved": body["approved"], "reason": body.get("reason", "")}
    # Resume the paused graph with the human's decision
    result = await langgraph_app.ainvoke(Command(resume=decision), config=config)
    return {"status": "resumed", "complete": not bool(app.get_state(config).next)}
```

---

### Q9. How do you implement multi-reviewer workflows where all reviewers must approve?

**Question:** A legal review workflow requires approval from both a compliance officer and a senior manager. Show how to implement parallel approval collection.

**Answer:**

```python
from typing import Annotated, TypedDict, Optional
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt

class MultiReviewState(TypedDict):
    document: str
    compliance_decision: Optional[str]  # "approved" | "rejected" | None
    manager_decision: Optional[str]
    compliance_notes: str
    manager_notes: str
    final_decision: Optional[str]

def draft_node(state: MultiReviewState) -> dict:
    """Generate the document to be reviewed."""
    return {"document": f"Legal document content: {state.get('request', 'contract')}"}

def compliance_review_node(state: MultiReviewState) -> dict:
    """Pause for compliance officer review."""
    decision_payload = interrupt({
        "reviewer_role": "compliance_officer",
        "document": state["document"],
        "prompt": "Please review for regulatory compliance. Respond with: "
                  "{'decision': 'approved'|'rejected', 'notes': '...'}",
    })
    return {
        "compliance_decision": decision_payload.get("decision"),
        "compliance_notes": decision_payload.get("notes", ""),
    }

def manager_review_node(state: MultiReviewState) -> dict:
    """Pause for senior manager review."""
    decision_payload = interrupt({
        "reviewer_role": "senior_manager",
        "document": state["document"],
        "compliance_status": state.get("compliance_decision"),
        "prompt": "Please review for business approval. Respond with: "
                  "{'decision': 'approved'|'rejected', 'notes': '...'}",
    })
    return {
        "manager_decision": decision_payload.get("decision"),
        "manager_notes": decision_payload.get("notes", ""),
    }

def final_decision_node(state: MultiReviewState) -> dict:
    """Compute the final decision based on all reviews."""
    compliance = state.get("compliance_decision", "pending")
    manager = state.get("manager_decision", "pending")

    if compliance == "approved" and manager == "approved":
        final = "approved"
    elif "rejected" in [compliance, manager]:
        final = "rejected"
    else:
        final = "pending"

    return {"final_decision": final}

def all_reviews_complete(state: MultiReviewState) -> str:
    comp = state.get("compliance_decision")
    mgr = state.get("manager_decision")
    if comp and mgr:
        return "finalise"
    return END  # still waiting for more reviews

# Sequential review (simpler — each reviewer sees the previous one's notes)
graph = StateGraph(MultiReviewState)
graph.add_node("draft", draft_node)
graph.add_node("compliance_review", compliance_review_node)
graph.add_node("manager_review", manager_review_node)
graph.add_node("finalise", final_decision_node)

graph.add_edge(START, "draft")
graph.add_edge("draft", "compliance_review")      # compliance reviews first
graph.add_edge("compliance_review", "manager_review")  # then manager
graph.add_edge("manager_review", "finalise")
graph.add_edge("finalise", END)

app = graph.compile(checkpointer=MemorySaver())

config = {"configurable": {"thread_id": "multi-review-001"}}
from langgraph.types import Command

# Start
app.invoke({"document": "", "compliance_decision": None, "manager_decision": None,
            "compliance_notes": "", "manager_notes": "", "final_decision": None,
            "request": "vendor contract"}, config=config)

# Compliance officer reviews
app.invoke(Command(resume={"decision": "approved", "notes": "Meets GDPR requirements."}), config=config)

# Manager reviews
app.invoke(Command(resume={"decision": "approved", "notes": "Budget approved."}), config=config)

final = app.get_state(config)
print(f"Final decision: {final.values['final_decision']}")
# "approved"
```

**Note:** For truly parallel reviews (both reviewers get the document simultaneously), you would use two separate graph threads or a notification system that sends both reviewers the same interrupt payload and accepts whichever responds first. The sequential approach shown here is simpler and sufficient when ordering is desirable (compliance before business approval).
