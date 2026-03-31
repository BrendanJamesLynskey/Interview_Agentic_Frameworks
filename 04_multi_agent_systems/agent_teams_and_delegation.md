# Agent Teams and Delegation

Building an effective agent team requires more than running multiple LLMs in sequence. Task decomposition, agent specialisation, handoff protocols, shared memory, and error recovery are all engineering problems with real trade-offs. This topic separates candidates who have built production multi-agent systems from those who have only read about them.

---

## Fundamentals

### Q1. What is task decomposition in multi-agent systems and what makes a good decomposition?

**Answer:**

**Task decomposition** is the process of breaking a complex, high-level task into smaller sub-tasks that can be handled independently by specialist agents.

**Why decompose:**
- Large tasks exceed an individual agent's effective working scope (too many concerns, too much context)
- Different sub-tasks require different expertise (researching vs. writing vs. reviewing)
- Sub-tasks may be parallelisable, reducing total wall-clock time
- Smaller tasks have more predictable and testable outputs

**Properties of a good decomposition:**

1. **Independent sub-tasks where possible:** Sub-task A's execution should not depend on the current state of sub-task B. Independence enables parallelism.

2. **Clear output specification:** Each sub-task should have a well-defined expected output. Vague outputs ("do some research") lead to variable-quality agent behaviour.

3. **Right granularity:** Sub-tasks should be neither too small (trivial, high coordination overhead) nor too large (exceeds a single agent's effective scope). A good heuristic: a sub-task should take 1–10 LLM calls to complete.

4. **Aligned with agent capabilities:** Sub-tasks should match the tools and knowledge available to the agent assigned to them. Don't assign a "database lookup" task to an agent with only web search tools.

5. **Clear handoff points:** Where sub-task A's output is input to sub-task B, the output format should be explicitly defined so the consuming agent can process it without ambiguity.

**Example — poor decomposition:**
```
Task: "Handle the customer complaint"
Sub-tasks:
  1. "Deal with the customer" (vague, what does this mean?)
  2. "Fix things" (extremely vague)
```

**Example — good decomposition:**
```
Task: "Handle the customer complaint about order #1234"
Sub-tasks:
  1. Lookup Agent: Retrieve order #1234 status from database. Output: structured order record.
  2. Analysis Agent: Given order record, identify what went wrong. Output: root cause analysis (1-2 sentences).
  3. Resolution Agent: Given root cause, generate resolution offer per policy document section 3.2. Output: resolution offer text.
  4. Communication Agent: Given resolution offer, draft customer-facing email. Output: email body ready to send.
```

---

### Q2. What is agent specialisation and what are the trade-offs between broad generalist agents and narrow specialist agents?

**Answer:**

**Agent specialisation** means configuring an agent with a specific role, tools, system prompt, and knowledge focused on a narrow domain — so it performs that domain's tasks better than a generalist agent would.

**Generalist agents:**
```python
generalist = Agent(
    role="AI Assistant",
    goal="Help with any task",
    tools=[search, calculator, code_executor, file_reader, database_query],
    # generic system prompt
)
```

**Specialist agents:**
```python
data_analyst = Agent(
    role="Senior Data Analyst",
    goal="Analyse datasets and produce statistical insights",
    tools=[database_query, calculator, pandas_executor],
    backstory="You are a PhD-level statistician with 15 years of experience...",
    # system prompt focused on data analysis patterns, output formats
)

report_writer = Agent(
    role="Technical Report Writer",
    goal="Transform data analysis findings into clear reports for executives",
    tools=[file_writer],
    backstory="You write precise executive reports. You never include raw numbers without context...",
)
```

**Trade-offs:**

| Dimension | Generalist | Specialist |
|---|---|---|
| Task performance | Lower (context spread thin) | Higher (focused system prompt, tools) |
| Flexibility | High (can handle unexpected tasks) | Low (poorly handles out-of-scope tasks) |
| Number of agents | Fewer | More |
| Coordination complexity | Lower | Higher (more handoffs) |
| Debugging | Harder (many concerns in one agent) | Easier (one concern per agent) |
| Token usage | Lower (fewer agents) | Higher (each handoff adds context) |
| Tool security | Higher risk (agent has many tools) | Lower risk (principle of least privilege) |

**Principle of least privilege:** Specialist agents with only the tools they need for their task reduce the blast radius of prompt injection attacks. A writing agent with only `file_writer` cannot accidentally query a database or execute code.

**Practical guidance:** Start with generalist agents for prototyping. Introduce specialisation when you observe consistent quality degradation on specific sub-tasks, when you need better security isolation, or when performance profiling shows one agent is doing most of the work.

---

### Q3. What information should be included in an agent handoff and what are the consequences of a poor handoff?

**Answer:**

A **handoff** is the transfer of work from one agent to another. The receiving agent needs enough context to continue work without starting from scratch, but not so much context that its prompt overflows.

**Minimum handoff payload:**
```python
@dataclass
class Handoff:
    task_description: str       # what the receiving agent should do
    completed_work: str         # what the sending agent produced
    relevant_context: str       # background needed to understand the completed work
    constraints: list[str]      # rules or requirements the receiving agent must respect
    output_format: str          # what the receiving agent should produce
```

**Example — Research to Writer handoff:**
```python
Handoff(
    task_description="Write a 600-word blog post based on the provided research",
    completed_work=research_notes,        # full research output
    relevant_context="Target audience: software engineers. Tone: technical but accessible.",
    constraints=["Do not make claims not supported by the research",
                 "Include at least 3 of the 5 statistics from the research"],
    output_format="Markdown with H2 headers, no more than 600 words",
)
```

**Consequences of poor handoffs:**

1. **Information loss:** The Writer receives only "research was done" without the actual research. It invents content.

2. **Context loss:** The Editor receives the draft but not the style guidelines given to the Writer. It edits in a different direction.

3. **Contradiction:** The Reviewer receives the final draft but not the original task requirements. It cannot evaluate whether the output meets the requirements.

4. **Prompt overflow:** The handoff includes the complete history of all previous agent interactions (15,000 tokens). The receiving agent's effective context window is exhausted before it processes the actual task.

**Balancing completeness vs. conciseness:**
- Pass structured outputs (JSON, markdown with headers) rather than raw LLM prose when possible
- Summarise large intermediate artifacts rather than passing them in full
- Identify the minimum information the next agent needs and pass only that

---

### Q4. Quiz — Multiple Choice

**Agent A (Researcher) produces a 3,000-word research report and passes the full text to Agent B (Writer). Agent B's context window is 8,000 tokens. The system prompt for Agent B is 500 tokens, and the task instruction is 200 tokens. How much context window space is left for Agent B's own generation?**

A) 8,000 - 3,000 - 500 - 200 = 4,300 tokens (enough for a long article)
B) The context window is for input only; output generation has a separate output token limit
C) The calculation assumes 1 word ≈ 0.75 tokens, so 3,000 words ≈ 4,000 tokens; 8,000 - 4,000 - 500 - 200 = 3,300 tokens input remaining, but output tokens are separately limited
D) The context window applies to the combined input+output; with 3,000 words (~4,000 tokens) of research plus 700 tokens of system/task prompt, only 3,300 tokens remain for the full conversation including generation

**Correct answer: D**

Most LLM context windows refer to the combined input and output tokens. With ~4,000 tokens of research, 700 tokens of system/task prompts, and whatever preceding conversation history exists, the model has limited tokens for generation. The 3,000-word raw number is deceptive — words and tokens are not 1:1 (English prose averages ~0.75 tokens per word), and the concern is whether the generation budget is sufficient for a quality article.

The practical lesson: summarise or chunk long intermediate artifacts rather than passing raw text in full. A 300-token structured summary of the research preserves the key facts while using 13x fewer tokens.

---

## Intermediate

### Q5. Describe three types of shared memory in multi-agent systems and when each is appropriate.

**Answer:**

**Type 1: In-context memory (shared state)**
All agents operate on a shared state object (TypedDict in LangGraph). Any agent can read and write fields. Updates are visible to all subsequent agents in the same execution run.

```python
class SharedState(TypedDict):
    research: str
    draft: str
    feedback: list[str]
    messages: Annotated[list[BaseMessage], operator.add]
```

- Scope: single execution run (ephemeral)
- Capacity: limited by context window
- Access: all agents in the same graph run
- Best for: passing artifacts between agents within a single task execution

**Type 2: External persistent memory (vector store / database)**
Agents read from and write to an external store that persists across runs and is accessible to all agents in any run.

```python
# Agent saves a research finding to shared memory
memory_store.add_texts(
    texts=["ACME Corp Q4 revenue: $2.1B"],
    metadatas=[{"source": "annual_report_2024", "agent": "researcher", "date": "2025-03-31"}]
)

# Different agent in a different run retrieves it
relevant = memory_store.similarity_search("ACME Corp revenue", k=3)
```

- Scope: persistent, cross-run
- Capacity: unlimited (external database)
- Access: any agent with the correct connection credentials
- Best for: accumulated knowledge, avoiding re-work across multiple task runs, long-term memory

**Type 3: Episodic/scratchpad memory (per-agent)**
Each agent maintains its own working notes — a scratchpad that accumulates context within a single agent's lifetime. Used to track chain-of-thought without polluting the shared state.

```python
# Internal to the agent node function
def research_agent(state: SharedState) -> dict:
    scratchpad = []
    # Multi-step reasoning stored in local scratchpad
    step1 = search_tool.run("ACME Corp")
    scratchpad.append(f"Search result: {step1}")
    step2 = search_tool.run("ACME Corp revenue 2024")
    scratchpad.append(f"Revenue search: {step2}")
    # Only the final synthesis is written to shared state
    return {"research": synthesise(scratchpad)}
```

- Scope: single agent invocation (ephemeral)
- Capacity: limited by context window of the agent's LLM
- Access: single agent only
- Best for: multi-step reasoning within a single agent, chain-of-thought that should not be exposed to other agents

---

### Q6. How do you implement error recovery in a multi-agent pipeline? Describe at least three strategies.

**Answer:**

Error recovery in multi-agent systems is complex because a failure in one agent can cascade downstream, and the system must decide whether to retry, reroute, or degrade gracefully.

**Strategy 1: Local retry with backoff**
The simplest strategy: if an agent node fails (LLM API error, tool timeout), retry the node up to N times with exponential backoff.

```python
import time

def agent_node_with_retry(state: AgentState, max_retries: int = 3) -> dict:
    last_error = None
    for attempt in range(max_retries):
        try:
            return run_agent(state)
        except Exception as e:
            last_error = e
            wait = 2 ** attempt  # 1s, 2s, 4s
            time.sleep(wait)
    # All retries exhausted
    return {"error": str(last_error), "next": "error_handler"}
```

Appropriate for: transient failures (API rate limits, network timeouts). Not appropriate for: semantic failures (agent returned wrong content).

**Strategy 2: Fallback agent / degraded path**
If a high-quality agent fails, route to a simpler fallback:

```python
workflow.add_conditional_edges(
    "primary_research_agent",
    lambda s: "fallback" if s.get("error") else "write_agent",
    {
        "fallback": "basic_search_agent",  # simpler, more reliable agent
        "write_agent": "write_agent",
    }
)
```

Appropriate for: when the primary agent uses an expensive model or external service that may be unavailable. The fallback produces lower-quality results but the system remains functional.

**Strategy 3: Checkpoint and resume**
Save the state after each successful agent node. If the pipeline fails mid-way, resume from the last checkpoint instead of starting over.

LangGraph supports this natively with SQLite or Postgres checkpointers:
```python
from langgraph.checkpoint.sqlite import SqliteSaver

memory = SqliteSaver.from_conn_string(":memory:")
app = workflow.compile(checkpointer=memory)

# If step 3 fails, resume from step 2's checkpoint:
config = {"configurable": {"thread_id": "run-123"}}
app.invoke({"messages": [...]}, config=config)
```

Appropriate for: long-running multi-step workflows where re-running from the beginning is expensive. Critical for user-facing systems where resuming a failed task is better than asking the user to start over.

**Strategy 4: Graceful output degradation**
When a non-critical agent fails, continue with a reduced output rather than failing the whole pipeline:

```python
def handle_editor_failure(state: AgentState) -> dict:
    # Editor failed — return the unedited draft with a warning
    return {
        "final_output": state["draft"],
        "warnings": ["Editor step skipped due to error. Content may need manual review."]
    }
```

Appropriate for: non-critical quality-enhancement steps (editing, formatting). Not appropriate for: critical steps (validation, compliance checks) where skipping is unsafe.

---

### Q7. What is the "context window accumulation" problem in multi-agent conversations and how do you mitigate it?

**Answer:**

**The problem:**
In message-passing architectures (AutoGen conversations, LangGraph with accumulated messages), each agent adds its output to a growing message history. By agent 5 or 6 in a long pipeline, the accumulated conversation may contain:
- Original user query: 100 tokens
- Research agent output: 2,000 tokens
- Writer agent output: 1,500 tokens
- Editor feedback: 500 tokens
- Writer revision: 1,800 tokens
- Reviewer comments: 400 tokens
Total: ~6,300 tokens just in the message history, before the current agent's system prompt.

At this rate, the pipeline will hit the context limit within a few more turns, and the LLM at the end of the chain will be working with a truncated history.

**Mitigation strategies:**

**1. Selective context passing:** Instead of passing the full message history, each agent receives only what it specifically needs:
```python
def editor_node(state: AgentState) -> dict:
    # Editor only needs the draft, not the research or earlier messages
    editor_input = [
        SystemMessage(content=editor_system_prompt),
        HumanMessage(content=f"Please edit the following draft:\n\n{state['draft']}")
    ]
    response = llm.invoke(editor_input)
    return {"edited_draft": response.content}
```

**2. Periodic summarisation:** After N turns, summarise the conversation history to a compact representation:
```python
def summarise_history(messages: list[BaseMessage], llm) -> str:
    summarise_prompt = "Summarise the key decisions and outputs from this agent conversation in 200 words:"
    return llm.invoke([HumanMessage(content=summarise_prompt + str(messages))]).content
```

**3. Structured state instead of message history:** Store artifacts in typed state fields rather than in the message list:
```python
class AgentState(TypedDict):
    research: str      # replaces research agent's message
    draft: str         # replaces writer agent's message
    feedback: str      # replaces editor's message
    # Only the current agent's messages need to be in messages
    messages: list[BaseMessage]
```

**4. Message windowing:** Only pass the last N messages to each agent:
```python
WINDOW_SIZE = 5
recent_messages = state["messages"][-WINDOW_SIZE:]
```

---

### Q8. Quiz — Multiple Choice

**You have a 6-agent pipeline. A new requirement states that the "Compliance Agent" (step 4) must approve the output before steps 5 and 6 execute. If compliance fails, the output from step 3 must be revised and re-submitted. The loop can repeat at most 3 times before the pipeline returns a failure. How should this be implemented?**

A) Add a simple conditional edge after the Compliance Agent that routes to step 5 on pass or step 3 on fail
B) Add a conditional edge after the Compliance Agent that routes to step 5 on pass, step 3 on fail, and tracks a retry counter in the state — after 3 failures, route to a terminal error node
C) Use try/except around steps 3 and 4 and retry automatically 3 times
D) Remove the compliance check and run it manually after the pipeline completes

**Correct answer: B**

The requirement has three parts: (1) conditional routing based on compliance result, (2) retry loop, (3) bounded retries with failure state. Answer B captures all three. The retry counter must be in the shared state so the routing function can check it. A conditional edge that routes based on `state["compliance_attempts"] >= 3` to an error terminal node implements the bounded retry correctly.

- A implements the loop but has no bound on retries — the pipeline could loop indefinitely.
- C uses Python exception handling, which is appropriate for transient technical errors but not for semantic evaluation outcomes (compliance fail is not an exception, it is an expected result requiring routing logic).
- D removes the automation requirement entirely.

---

## Advanced

### Q9. Design an agent team for automating a legal document review process. Define the agents, their specialisations, the handoff protocol, shared memory design, and error recovery strategy.

**Answer:**

**Requirements:** Given a contract PDF, identify non-standard clauses, flag potential risks, and produce a review summary suitable for a senior partner.

**Agent team design:**

```
[Intake Agent]
    - Tool: PDF parser, OCR
    - Input: raw PDF
    - Output: structured document (sections, clauses, metadata)
    - Specialisation: document preprocessing, structure extraction

[Clause Classifier Agent]
    - Tool: vector store lookup (standard clause library), LLM
    - Input: structured document from Intake Agent
    - Output: each clause labelled "standard" | "non-standard" | "missing"
    - Specialisation: contract clause taxonomy

[Risk Analysis Agent]
    - Tool: precedent database (vector store of previous risk flags), LLM
    - Input: non-standard clauses from Classifier Agent
    - Output: per-clause risk assessment (severity: LOW/MEDIUM/HIGH, explanation)
    - Specialisation: legal risk identification

[Playbook Agent]
    - Tool: negotiation playbook vector store
    - Input: HIGH and MEDIUM risk clauses from Risk Analysis Agent
    - Output: recommended negotiating positions per flagged clause
    - Specialisation: litigation and negotiation strategy

[Summary Agent]
    - Tool: none (pure LLM)
    - Input: all previous outputs
    - Output: 2-page executive summary for senior partner
    - Specialisation: senior partner communication style
```

**Shared state design:**
```python
class LegalReviewState(TypedDict):
    # Input
    document_path: str
    contract_metadata: dict          # parties, date, jurisdiction

    # Intake output
    structured_document: dict        # {section: [clauses]}

    # Classification output
    clause_classifications: list[dict]  # [{clause_id, text, label, confidence}]

    # Risk output
    risk_assessments: list[dict]        # [{clause_id, severity, explanation, precedents}]

    # Playbook output
    negotiation_positions: list[dict]   # [{clause_id, recommended_position, rationale}]

    # Final output
    executive_summary: str

    # Control
    errors: Annotated[list[str], operator.add]
    retry_counts: dict[str, int]        # {agent_name: retry_count}
    status: str
```

**Handoff protocol:**
Each agent receives only the fields it needs (not the full state) and writes to its designated output field. This prevents context bloat:

```python
def risk_analysis_node(state: LegalReviewState) -> dict:
    # Only pass non-standard clauses — not the full document
    non_standard = [c for c in state["clause_classifications"]
                    if c["label"] == "non-standard"]
    # Process and write to designated field
    return {"risk_assessments": analyse_risks(non_standard)}
```

**External shared memory (persistent):**
- Standard clause library: vector store indexed from 10,000 market-standard contracts
- Precedent database: vector store of historical risk flags from past reviews
- Negotiation playbook: vector store of firm's preferred positions by clause type

These stores are read-only for most agents. Only a "learning" background process writes new entries when senior partners approve a review as exemplary.

**Error recovery:**
- Intake failure (bad PDF): return error immediately, no partial processing
- Classifier failure: retry up to 2 times; if still failing, flag all clauses as "non-standard" (conservative fallback — better to over-flag than to miss risks)
- Risk Analysis failure: retry up to 2 times; if failing, mark flagged clauses as "REVIEW MANUALLY" with an explanation that automated analysis failed
- Summary Agent failure: retry 1 time; if failing, return the structured intermediate outputs (clause list + risk list) without the executive summary — the data is there, just unformatted

**Compliance consideration:** All LLM inputs and outputs are logged to an audit trail (with timestamps, model version, agent name). Legal document processing requires full auditability.

---

### Q10. How would you evaluate the performance of an agent team in production? What metrics would you track and what would trigger an alert?

**Answer:**

**Evaluation framework: three layers**

**Layer 1: Operational metrics (track always)**

| Metric | Description | Alert threshold |
|---|---|---|
| End-to-end latency | Total wall-clock time from input to final output | p95 > SLA |
| Per-agent latency | Time spent in each agent node | p95 > 2x baseline |
| Total LLM cost per run | Sum of input + output tokens * price | > budget per run |
| Success rate | % of runs completing without errors | < 95% |
| Error rate by agent | Which agent is failing most | > 2% for any agent |
| Retry rate | % of runs that required at least one retry | > 10% |

**Layer 2: Output quality metrics (sample-based)**

For a legal review system, sampling 5% of runs for quality evaluation:

| Metric | Measurement method |
|---|---|
| Clause classification accuracy | Random sample: human lawyer verifies 20 classifications |
| Risk identification recall | Does the agent flag all risks that a lawyer would flag? |
| False positive rate | What % of flagged clauses are actually low-risk? |
| Summary quality | Partner satisfaction score (1–5) on sampled summaries |
| Hallucination rate | Do cited precedents actually exist in the precedent database? |

**Layer 3: System health metrics**

| Metric | Description |
|---|---|
| Vector store query latency | Retrieval performance degradation |
| Context window utilisation | Average % of context window used per agent (approaching limit is a warning) |
| State size | Growing state objects indicate a context accumulation problem |
| Loop iteration count | Distribution of how many times the retry loop executes |

**Alert triggers (immediate investigation):**
- End-to-end success rate drops below 90% (system reliability issue)
- Any agent's error rate exceeds 5% (agent-specific failure)
- Quality evaluation sample shows risk recall below 80% (agents missing critical findings)
- Any run exceeds 20 loop iterations (likely infinite loop or pathological input)
- Cost per run exceeds 2x baseline (prompt engineering regression or input size change)

**Feedback loop:** Quality metric regressions should trigger a review of recent prompt changes, model updates, or changes to the input document types. Maintain a changelog of all prompt and configuration changes alongside quality metric history.
