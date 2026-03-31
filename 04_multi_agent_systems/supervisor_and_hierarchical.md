# Supervisor and Hierarchical Agent Patterns

The supervisor pattern is the most commonly discussed multi-agent architecture in interviews. It is the reference implementation in the LangGraph documentation and appears in most production multi-agent deployments. Understanding both the design rationale and the implementation details is essential.

---

## Fundamentals

### Q1. What is the supervisor agent pattern and what problem does it solve?

**Answer:**

**The core problem:** In a multi-agent system, work needs to be distributed among specialist agents. Who decides which agent to use, in what order, and when the task is complete?

**Naive approach:** Hard-code a graph where every agent knows about every other agent and routes to the next one. This creates tight coupling — adding a new agent requires modifying every other agent.

**Supervisor pattern:** Introduce a single orchestrating agent (the supervisor) whose only job is routing. Specialist agents have no knowledge of each other — they only receive work from and report back to the supervisor.

```
                   [Supervisor Agent]
                  /    |    |    \
                 /     |    |     \
        [Research] [Write] [Edit] [Review]
           Agent   Agent   Agent   Agent
```

**How it works:**
1. User request arrives at the supervisor
2. Supervisor assesses the task and routes to the appropriate specialist
3. Specialist completes its work and returns the result to the supervisor
4. Supervisor evaluates the result and decides: route to another specialist, loop back, or return final answer

**What the supervisor decides:**
- Which agent to invoke next
- Whether the task requires multiple agent invocations in sequence
- Whether the current result is satisfactory or needs further work
- When the overall task is complete

**Key design principle:** The supervisor is an LLM-powered router, not a rigid state machine. It can handle unexpected situations by reasoning about them. This is the core advantage over a fixed pipeline.

---

### Q2. What is the structural difference between a supervisor pattern and a sequential pipeline?

**Answer:**

**Sequential pipeline:**
```
A -> B -> C -> D -> END
```
- Fixed execution order defined at build time
- Each node always executes (unless explicitly skipped via conditionals)
- No routing intelligence — the graph topology is the routing logic
- Adding a new agent requires modifying the graph topology

**Supervisor pattern:**
```
       +--------+
       |        |
IN -> SUP -> Agent_A
       |  <- Agent_A
       +-> Agent_B
       |  <- Agent_B
       +-> Agent_C
       |  <- Agent_C
       +-> END
```
- Dynamic routing: supervisor decides at runtime which agent to call
- The same agent can be called multiple times (e.g., writer called, editor gives feedback, writer called again)
- Agents that are not needed for a particular task are never invoked
- Adding a new agent only requires registering it with the supervisor — no topology changes

**Concretely in LangGraph:**
```python
# Sequential pipeline — topology encodes routing
graph.add_edge("research", "write")
graph.add_edge("write", "edit")

# Supervisor pattern — LLM encodes routing
graph.add_conditional_edges(
    "supervisor",
    lambda state: state["next"],  # supervisor's output determines routing
    {
        "research": "research_agent",
        "write":    "write_agent",
        "edit":     "edit_agent",
        "FINISH":   END
    }
)
# All agents route back to supervisor
for agent in ["research_agent", "write_agent", "edit_agent"]:
    graph.add_edge(agent, "supervisor")
```

---

### Q3. Quiz — Multiple Choice

**A supervisor agent system has three specialist agents: Researcher, Writer, and Editor. The user asks "Write a 500-word blog post about climate change". Which execution sequence is the supervisor most likely to produce?**

A) Writer -> Editor -> Researcher (alphabetical order for consistency)
B) Researcher -> Writer -> Editor -> FINISH (logical task order)
C) All three agents run in parallel simultaneously
D) Editor -> Researcher -> Writer (reverse order to check requirements first)

**Correct answer: B**

A well-implemented supervisor will reason that: to write a post you need research first; to finalise a post you need editing after writing. The logical sequence is Researcher -> Writer -> Editor. This is not hard-coded — the supervisor LLM infers this order from the task description and the agents' capabilities.

- A is wrong: alphabetical ordering is meaningless for task routing.
- C is wrong: a standard supervisor (using a single LLM call to route) selects ONE agent per step and routes to it; it does not fan out in parallel unless explicitly designed to do so.
- D is wrong: editing before writing does not produce a coherent result.

---

## Intermediate

### Q4. Walk through a LangGraph supervisor implementation. What does the state look like, and how does the supervisor node make routing decisions?

**Answer:**

**State definition:**
```python
from typing import Annotated, Sequence
import operator
from typing_extensions import TypedDict
from langchain_core.messages import BaseMessage, HumanMessage

class AgentState(TypedDict):
    # Accumulates all messages from all agents (append-only)
    messages: Annotated[Sequence[BaseMessage], operator.add]
    # The supervisor sets this to route to the next agent or END
    next: str
```

**Supervisor node:**
The supervisor receives the full message history and outputs a routing decision. Using structured output is the most reliable approach:

```python
from langchain_core.pydantic_v1 import BaseModel
from typing import Literal

class RouteDecision(BaseModel):
    next: Literal["research_agent", "write_agent", "edit_agent", "FINISH"]
    reasoning: str  # optional but useful for debugging

def supervisor_node(state: AgentState) -> dict:
    system_prompt = """You are a supervisor managing a team of agents:
    - research_agent: finds information and gathers data
    - write_agent: drafts content based on research
    - edit_agent: refines and polishes written content

    Given the conversation history, decide which agent should act next.
    If the task is complete and satisfactory, respond with FINISH."""

    messages = [SystemMessage(content=system_prompt)] + list(state["messages"])
    response = llm.with_structured_output(RouteDecision).invoke(messages)
    return {"next": response.next}
```

**Specialist agent node (example):**
```python
def research_agent_node(state: AgentState) -> dict:
    # Agent receives the full message history for context
    response = research_agent.invoke(state["messages"])
    # Wraps response as a HumanMessage with the agent name for tracking
    return {
        "messages": [HumanMessage(content=response, name="research_agent")]
    }
```

**Graph assembly:**
```python
from langgraph.graph import StateGraph, END

workflow = StateGraph(AgentState)
workflow.add_node("supervisor", supervisor_node)
workflow.add_node("research_agent", research_agent_node)
workflow.add_node("write_agent", write_agent_node)
workflow.add_node("edit_agent", edit_agent_node)

workflow.set_entry_point("supervisor")

# Supervisor dynamically routes
workflow.add_conditional_edges(
    "supervisor",
    lambda state: state["next"],
    {
        "research_agent": "research_agent",
        "write_agent":    "write_agent",
        "edit_agent":     "edit_agent",
        "FINISH":         END,
    }
)

# All agents return to supervisor
for agent_name in ["research_agent", "write_agent", "edit_agent"]:
    workflow.add_edge(agent_name, "supervisor")

app = workflow.compile()
```

---

### Q5. What is hierarchical agent teams and when is a single-supervisor architecture insufficient?

**Answer:**

**Single supervisor limitations:**
- As the number of specialist agents grows (10, 20+), the supervisor's routing decision becomes complex. A single LLM call to route among 20 agents means the supervisor prompt includes descriptions of all 20, consuming tokens and increasing the chance of routing errors.
- Specialist agents within a domain may need their own coordination logic that the top-level supervisor should not need to understand.
- Different domains may have different supervision strategies (e.g., financial agents need stricter validation than marketing agents).

**Hierarchical agent teams** nest supervisors within supervisors:

```
[Top-level Supervisor]
    |
    +-- [Research Team Supervisor]
    |       |-- Web Search Agent
    |       |-- Document Retrieval Agent
    |       |-- Data Analysis Agent
    |
    +-- [Content Team Supervisor]
    |       |-- Writer Agent
    |       |-- Editor Agent
    |       |-- SEO Agent
    |
    +-- [Quality Team Supervisor]
            |-- Fact Checker Agent
            |-- Reviewer Agent
```

**How it works:**
- The top-level supervisor treats each team supervisor as a single agent
- When the top-level supervisor routes to "Research Team", the Research Team Supervisor takes over and coordinates its own specialist agents
- The Research Team Supervisor returns a single consolidated result to the top-level supervisor

**Benefits:**
- Each supervisor only needs to know about a small number of agents (typically 3–7)
- Domain-specific routing logic is encapsulated within each team
- Teams can be developed and tested independently
- Adding a new team is a single routing addition to the top-level supervisor

**Implementation:** Each team is its own compiled LangGraph subgraph. The top-level graph treats the subgraph as a node. LangGraph supports this via `add_node("research_team", research_team_app.invoke)`.

---

### Q6. When is a peer-to-peer pattern preferable to a supervisor pattern? What are the risks of peer-to-peer?

**Answer:**

**Supervisor:**
- Centralised control: one agent makes all routing decisions
- Bottleneck: every agent interaction passes through the supervisor (2x LLM calls per action)
- Single point of failure: supervisor failure halts everything
- Easier to debug: routing decisions are concentrated in one place
- Scales poorly: supervisor prompt grows with agent count

**Peer-to-peer:**
- Agents communicate directly, handing off to each other based on their own judgment
- Each agent can pass work directly to the next without going back to a central coordinator
- Example: Research Agent, when done, directly invokes the Writer Agent

```python
# Peer-to-peer: agent decides who goes next
def research_agent_node(state):
    result = do_research(state)
    # Agent itself decides: if results are sufficient, route to writer
    next_agent = "write_agent" if len(result) > 100 else "search_more_agent"
    return {"results": result, "next": next_agent}
```

**When peer-to-peer is preferable:**
- Well-defined, stable workflows where routing logic is simple and unlikely to change
- Performance-critical paths where the extra supervisor round-trip is unacceptable
- Simple two-agent patterns (e.g., Generator → Critic cycles)

**Risks of peer-to-peer:**
1. **Spaghetti topology:** As the number of agents grows, the routing logic is distributed across all agents. Understanding the system requires reading all agent code.
2. **Circular routing:** Agent A routes to Agent B, which routes back to Agent A — infinite loop with no central governor to detect it.
3. **Inconsistent decisions:** Each agent makes routing decisions independently, which may be inconsistent (Agent A thinks the task is done; Agent B thinks it needs more work).
4. **Hard to modify:** Adding a new agent requires updating the routing logic in every agent that might want to invoke it.

**Rule of thumb:** Use supervisor for anything with more than 3 agents or non-trivial routing logic. Use peer-to-peer only for simple, well-understood two or three-agent flows.

---

### Q7. Quiz — Multiple Choice

**A LangGraph supervisor system has been running for 1 hour and you notice it has made 847 LLM calls for what should have been a simple 3-step task. What is the most likely cause?**

A) The specialist agents are making too many tool calls
B) The supervisor is caught in an infinite routing loop — it keeps routing to agents and back without ever reaching FINISH
C) The state is too large and the supervisor is retrying due to token limits
D) The LangGraph graph was not compiled correctly

**Correct answer: B**

The supervisor pattern relies on the supervisor LLM eventually routing to `FINISH`. If the supervisor never decides the task is complete — perhaps because its prompt lacks a clear completion criterion, or the agents keep returning results that the supervisor judges as "not done" — it will loop indefinitely. This is the most common failure mode of supervisor systems.

Fix: add a max_iterations guard, provide explicit completion criteria in the supervisor prompt, and add a `step_count` to the state with a forced-exit conditional.

- A: specialist tool calls would not cause the supervisor node to be called 847 times unless they are looping back through the supervisor.
- C: token limit errors would cause exceptions, not silent looping.
- D: compilation errors would fail at startup, not after an hour of operation.

---

## Advanced

### Q8. How do you prevent infinite loops in a supervisor pattern and implement graceful degradation when the iteration budget is exceeded?

**Answer:**

**The looping risk:**
A supervisor that keeps routing to agents without reaching FINISH will run indefinitely (and expensively). There is no built-in circuit breaker in LangGraph by default.

**Solution 1: Iteration counter in state**
```python
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], operator.add]
    next: str
    step_count: int   # incremented each time supervisor runs

def supervisor_node(state: AgentState) -> dict:
    # Force termination if budget exceeded
    if state["step_count"] >= MAX_STEPS:
        return {"next": "FINISH", "step_count": state["step_count"] + 1}

    # Normal supervisor logic
    response = llm.with_structured_output(RouteDecision).invoke(...)
    return {"next": response.next, "step_count": state["step_count"] + 1}
```

**Solution 2: Conditional exit based on step count**
```python
def should_continue(state: AgentState) -> str:
    if state["step_count"] >= MAX_STEPS:
        return "forced_finish"
    return state["next"]

workflow.add_conditional_edges(
    "supervisor",
    should_continue,
    {
        "research_agent": "research_agent",
        "write_agent":    "write_agent",
        "FINISH":         END,
        "forced_finish":  "error_handler",  # graceful degradation path
    }
)
```

**Graceful degradation when budget exceeded:**
Rather than simply stopping, route to an error handler that:
1. Inspects the current state to see what has been completed
2. Generates a partial answer from whatever work was done: "I was able to complete research but ran out of time to write the full article. Here is a summary of what I found..."
3. Logs the truncation event for monitoring

**Solution 3: Supervisor prompt with explicit completion criteria**
```
You are a supervisor. The task is complete when:
1. Research has been gathered (research_agent has run at least once)
2. A draft has been written (write_agent has run at least once)
3. The draft has been reviewed (edit_agent has run at least once)
Once all three criteria are met, respond with FINISH.
DO NOT route to an agent that has already completed its contribution unless feedback specifically requires revision.
```

Explicit criteria in the prompt dramatically reduces the incidence of unnecessary loops.

**Monitoring in production:** Track `step_count` distribution. If p95 step count > 2x the expected count, alert. Review cases with step_count > MAX_STEPS/2 for prompt improvement opportunities.

---

### Q9. Design a hierarchical supervisor system for a software engineering assistant that handles code generation, code review, test writing, and documentation. Define the team structure, state, and routing logic.

**Answer:**

**Team structure:**

```
[Orchestrator Supervisor]
    |
    +-- [Development Team Supervisor]
    |       |-- Architect Agent: designs the solution approach
    |       |-- Coder Agent: writes the implementation
    |       |-- Debugger Agent: fixes errors from test failures
    |
    +-- [Quality Team Supervisor]
    |       |-- Test Writer Agent: writes unit tests
    |       |-- Reviewer Agent: performs code review
    |       |-- Security Agent: checks for vulnerabilities
    |
    +-- [Documentation Team Supervisor]
            |-- Docstring Agent: writes inline documentation
            |-- README Agent: writes module/project documentation
```

**Shared state (top-level):**
```python
class EngineeringState(TypedDict):
    # User request
    task_description: str
    # Artifacts produced by agents
    design_document: str
    code: str
    test_code: str
    test_results: str
    review_feedback: list[str]
    documentation: str
    # Routing and control
    messages: Annotated[list[BaseMessage], operator.add]
    next: str
    iteration: int
    status: Literal["in_progress", "needs_revision", "complete", "failed"]
```

**Top-level orchestrator routing logic:**
```
Task received
    |
    v
Development Team (architect -> coder) -> code produced
    |
    v
Quality Team (test writer -> run tests -> reviewer -> security)
    |
    +-- Tests pass + review OK -> Documentation Team -> FINISH
    |
    +-- Tests fail -> Development Team (debugger) -> back to Quality Team
    |
    +-- Review fails -> Development Team (coder revision) -> back to Quality
    |
    +-- Security issues -> Development Team -> back to Security only
```

**Orchestrator supervisor prompt key elements:**
```
You manage three teams:
- development_team: Use for initial code generation, revisions after test failures or review feedback
- quality_team: Use after code is produced or revised; runs tests, review, security check
- documentation_team: Use only when quality_team has approved the code
- FINISH: Use when documentation is complete and code is approved

Current status fields to consider:
- code: {state.code[:100]}... (present/absent)
- test_results: {state.test_results} (pass/fail/absent)
- review_feedback: {len(state.review_feedback)} items pending
```

**Iteration guard:** Cap at 10 top-level orchestrator iterations. If code still fails after 10 cycles, return a partial result with the last known state and a message explaining what was not completed.

**Key architectural benefit:** The Orchestrator only reasons at the team level ("does code need revision?"). The Development Team Supervisor handles the details of whether to call Architect, Coder, or Debugger. The two levels of reasoning are cleanly separated.

---

### Q10. Quiz — Multiple Choice

**In a hierarchical supervisor system, the top-level supervisor delegates to a Research Team subgraph. The Research Team completes its work and needs to return results to the top-level supervisor. In LangGraph, what is the correct way to pass results from a subgraph back to the parent graph?**

A) The subgraph writes to a global variable that the parent graph reads
B) The subgraph's output state is automatically merged into the parent graph's state when the subgraph node completes execution
C) The subgraph must explicitly call the parent supervisor's API endpoint
D) Results are passed via the messages field using LangChain message objects

**Correct answer: B**

In LangGraph, when a compiled subgraph is used as a node in a parent graph, the subgraph's output state is returned as the node's output. The parent graph applies its normal reducer functions to merge the subgraph's output into the parent state. No explicit return call or global variables are needed — it follows the same pattern as any other node's output.

- A (global variables) is a threading anti-pattern that creates race conditions in concurrent execution.
- C (explicit API calls) would make the system distributed, adding unnecessary complexity for what can be a function call.
- D is partially correct — using the messages field is one way to communicate results, but it is not the only or required mechanism. The full subgraph state is merged, not just messages.
