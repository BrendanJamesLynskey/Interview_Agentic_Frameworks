# Agent Communication Patterns

How agents share information and coordinate is one of the most architecturally important decisions in a multi-agent system. Interviewers test whether you can reason about trade-offs between patterns, not just name them.

---

## Fundamentals

### Q1. What is the fundamental challenge of multi-agent communication, and why does it not exist in single-agent systems?

**Answer:**

In a single-agent system, state is internal to one process. The agent reads its context, takes an action, updates its own state, and continues. There is no coordination problem because there is only one actor.

In a multi-agent system, multiple agents must act on a shared problem. This introduces:

1. **State consistency:** If two agents both read and modify shared state, they may conflict (write-write conflict) or read stale data (read-write conflict).
2. **Ordering:** Some agents depend on the outputs of other agents. Executing them out of order produces incorrect results.
3. **Information loss:** When one agent passes a result to another, it must decide how much context to include. Too little context causes the downstream agent to make wrong assumptions; too much wastes tokens and may violate context limits.
4. **Failure propagation:** If one agent fails, does the whole system fail? Does the next agent receive a partial result? How does the error propagate?

**Analogy:** This is the distributed systems problem applied to LLM agents. The same CAP theorem trade-offs apply: you can have consistency (agents always see up-to-date state), availability (agents can always act), and partition tolerance (agents continue when communication fails) — but not all three simultaneously.

---

### Q2. Describe the sequential pipeline pattern and identify its key trade-off.

**Answer:**

**Sequential pipeline:** Agents are arranged in a fixed linear sequence. Each agent receives the output of the previous agent and passes its output to the next.

```
[Agent A] --> output_A --> [Agent B] --> output_B --> [Agent C] --> final_output
```

**Characteristics:**
- Simple to reason about — execution order is deterministic
- Each agent has a single clear responsibility (separation of concerns)
- Output of each stage can be logged and inspected independently

**Example:**
```
[Researcher Agent] --> research_notes
      |
      v
[Writer Agent] --> draft_article
      |
      v
[Editor Agent] --> final_article
```

**The key trade-off — latency vs. simplicity:**
- Agents execute serially: total time = sum of all agent times
- No parallelism possible — Agent B cannot start until Agent A is completely done
- If Agent A takes 10 seconds and Agent B takes 10 seconds, the pipeline takes 20+ seconds minimum
- If any agent fails, all downstream agents are blocked

**When to use:**
- When each stage's output is strictly needed by the next stage
- When the order of operations is semantically required
- When simplicity and debuggability are prioritised over throughput

---

### Q3. Compare message passing and shared state as communication patterns. When does each break down?

**Answer:**

**Message passing:** Agents communicate by sending explicit messages to each other. Each agent has its own private state; all inter-agent communication goes through the message channel.

```
Agent A --[message: "Here is the research I found"]-->  Agent B
Agent B --[message: "Here is the draft I wrote"]-->     Agent C
```

**Advantages:**
- Explicit, auditable: all communication is visible in the message log
- Decoupled: agents do not need to know about each other's internal state
- Asynchronous: messages can be queued; agents do not need to run simultaneously

**Breaks down when:**
- Agents need to share large, complex state (sending a 50,000 word document as a message is unwieldy)
- State must be updated by multiple agents (who sends the authoritative message?)
- Communication overhead dominates computation (chatty agents)

---

**Shared state:** All agents read and write to a common state object (a dictionary, a typed TypedDict in LangGraph, or a database).

```python
class SharedState(TypedDict):
    documents: list[str]
    research_notes: str
    draft: str
    feedback: list[str]
    final_output: str
```

**Advantages:**
- No serialisation overhead for large data
- Any agent can inspect or update any field
- Natural representation for accumulating data (appending to lists, updating fields)

**Breaks down when:**
- Multiple agents write to the same field simultaneously (write conflict)
- An agent reads a field that another agent is in the middle of updating (dirty read)
- The state schema becomes a "god object" that all agents are coupled to

**LangGraph's approach:** Uses typed `TypedDict` as shared state with explicit `Annotated` field reducers (e.g., `Annotated[list[str], operator.add]` for append-only fields). This prevents write conflicts by defining how simultaneous writes are merged.

---

### Q4. Quiz — Multiple Choice

**Three agents are processing a document in parallel: Agent A extracts entities, Agent B extracts sentiment, and Agent C extracts key themes. All three write their results to a shared list called `analysis_results`. What communication problem does this create?**

A) A deadlock — each agent waits for the others to finish
B) A race condition / write conflict — simultaneous appends may overwrite each other's results
C) A livelock — agents keep retrying because they cannot acquire a lock
D) A context window overflow — the shared list will be too large

**Correct answer: B**

When three agents write to the same list simultaneously without coordination, writes can be lost. For example, both Agent A and Agent B may read an empty list, append their result, and write back — one overwriting the other. In LangGraph, this is handled by declaring the field as `Annotated[list, operator.add]`, which uses a reduce function to merge concurrent writes correctly.

- A (deadlock) requires circular dependencies — no agent here is waiting for another.
- C (livelock) requires agents to be actively retrying — not described here.
- D (context overflow) is possible with very large data but is not the communication problem created by parallel writes to a shared list.

---

## Intermediate

### Q5. Explain the Blackboard Architecture and how it differs from a simple shared state pattern.

**Answer:**

**Blackboard Architecture** is a coordination pattern from classical AI where:
1. A central shared data structure (the "blackboard") holds the current state of the problem
2. Multiple specialised agents ("knowledge sources") independently monitor the blackboard
3. Each agent acts when it sees data that it can contribute to
4. A controller/scheduler decides which agent should act next based on the current blackboard state

**Differences from simple shared state:**

| Aspect | Shared State | Blackboard |
|---|---|---|
| Who writes next | Determined by graph topology (LangGraph) | Determined by a controller/scheduler |
| Agent awareness | Agents know their position in a graph | Agents declare what data they need and produce |
| Coordination | Graph routing | Dynamic scheduling by controller |
| Complexity | Lower | Higher |
| Flexibility | Fixed execution graph | Dynamic: any agent can fire when conditions match |

**Classic example — document analysis blackboard:**
```
Blackboard:
  raw_text: "The quarterly revenue grew 15%..."
  entities: []         <- Entity extractor will fire when raw_text is set
  sentiment: None      <- Sentiment analyser will fire when raw_text is set
  financial_metrics: []  <- Finance agent will fire when entities is non-empty
  summary: None        <- Summariser fires when all other fields are filled
```

**Controller logic:**
```python
while not blackboard["summary"]:
    for agent in agents:
        if agent.preconditions_met(blackboard):
            agent.execute(blackboard)
            break  # or execute all eligible agents in parallel
```

**When blackboard is valuable:** Complex analysis tasks where the order of operations is not known in advance, and different agents may be applicable depending on what has been discovered so far. It is flexible but harder to debug than a fixed graph.

---

### Q6. Describe the publish-subscribe pattern in multi-agent systems and contrast it with request-response.

**Answer:**

**Request-Response:**
- One agent (requester) explicitly sends a request to another specific agent (responder)
- The requester waits for the response before continuing
- Tight coupling: requester must know about the responder
- Synchronous by nature (though can be implemented asynchronously)

```
Orchestrator -> [request: "research topic X"] -> ResearchAgent
Orchestrator <- [response: "research results"]  <- ResearchAgent
```

**Publish-Subscribe (pub/sub):**
- Agents publish events to named topics/channels without knowing who will receive them
- Other agents subscribe to topics they are interested in and react when events arrive
- Loose coupling: publishers and subscribers do not know about each other
- Naturally asynchronous

```
ResearchAgent publishes to topic "research_complete": {"data": ...}
    |
    +-- WriterAgent (subscribed to "research_complete") receives event and starts
    +-- LoggingAgent (subscribed to all events) logs the event
    +-- MonitoringAgent (subscribed to "research_complete") updates progress

(ResearchAgent does not know which agents received the event)
```

**When pub/sub suits multi-agent systems:**
- When multiple downstream agents should react to the same event
- When agents need to be added or removed without modifying existing agents
- When event-driven, reactive behaviour is needed (e.g., "whenever new data is available, run analysis")

**When request-response suits multi-agent systems:**
- When only one specific agent should handle a request
- When the result is needed immediately before proceeding
- When ordering is critical

**Practical note for LLM agents:** Most LangGraph-based systems use shared state (close to pub/sub via reducers) for loose coupling, and explicit node edges for request-response patterns. True pub/sub with message brokers (Kafka, Redis Streams) appears in enterprise multi-agent deployments where agents run as separate services.

---

### Q7. What is the parallel fan-out pattern and what problems must be addressed when using it?

**Answer:**

**Parallel fan-out:** A single agent dispatches work to multiple agents simultaneously, then a join step aggregates the results.

```
[Orchestrator]
    |
    +-------+-------+-------+
    |       |       |       |
[A1]    [A2]    [A3]    [A4]    <- run in parallel
    |       |       |       |
    +-------+-------+-------+
            |
       [Aggregator]
```

**LangGraph parallel fan-out:**
```python
# All branches execute simultaneously
graph.add_edge("orchestrator", "agent_1")
graph.add_edge("orchestrator", "agent_2")
graph.add_edge("orchestrator", "agent_3")
graph.add_edge("agent_1", "aggregator")
graph.add_edge("agent_2", "aggregator")
graph.add_edge("agent_3", "aggregator")
# The aggregator node receives the merged state after all branches complete
```

**Problems to address:**

**1. Write conflicts (covered in Q3):**
All parallel agents write to the same state. Use reducer functions:
```python
class State(TypedDict):
    results: Annotated[list[str], operator.add]  # safe parallel append
```

**2. Partial failure handling:**
If Agent 2 fails, should the aggregator still proceed with the results from Agents 1 and 3? Or should the whole fan-out fail? This must be an explicit design decision.

**3. Straggler latency:**
The fan-out is only as fast as the slowest agent. One slow LLM call (e.g., 15 seconds) blocks all results even if others completed in 2 seconds. Set per-agent timeouts and define what happens when a timeout occurs.

**4. Context explosion:**
If each parallel agent retrieves documents independently, the aggregator may receive too many documents to fit in the LLM context. Define how results are summarised before aggregation.

**5. Idempotency:**
If the fan-out is retried (due to a network failure), agents may execute twice. Ensure agent actions are idempotent or implement exactly-once semantics.

---

### Q8. Quiz — Multiple Choice

**You have a multi-agent system where Agent A generates a research report and Agent B writes a blog post based on it. Both agents are implemented as async functions and you want to execute them as quickly as possible. Which statement correctly describes the execution constraint?**

A) Both agents can run in parallel because they are implemented as async functions
B) Agent B must wait for Agent A to complete, because Agent B's input is Agent A's output — they are sequentially dependent regardless of async implementation
C) Using async functions automatically parallelises the agents through the event loop
D) Agent A and Agent B can run in parallel if they share a state object

**Correct answer: B**

Agent B requires Agent A's research report as its input. This is a data dependency — you cannot generate a blog post about research that does not yet exist. Async implementation changes the I/O efficiency (Agent A can make async LLM calls without blocking the thread), but it cannot eliminate the logical ordering constraint. Agent B cannot start until Agent A's output is available.

- A is wrong: `async` enables concurrent I/O operations but does not remove data dependencies.
- C is wrong: the event loop enables concurrency within a single agent's I/O operations, not between sequentially dependent agents.
- D is wrong: sharing a state object does not create independence where a logical dependency exists.

---

## Advanced

### Q9. You are building a multi-agent pipeline that runs 5 agents in parallel, each making LLM calls. At peak load you have 100 concurrent user requests. Describe the concurrency and rate-limit challenges this creates and how you would address them.

**Answer:**

**The arithmetic:**
100 user requests * 5 parallel agents = 500 simultaneous LLM calls at peak.

If using the OpenAI API, typical tier limits might be 500–10,000 RPM (requests per minute) and 1,000,000 TPM (tokens per minute). At 500 simultaneous calls, each averaging 2 seconds, that is 500 * 30 = 15,000 RPM equivalent. This will hit rate limits immediately.

**Strategies:**

**1. Semaphore / concurrency limiting:**
```python
import asyncio

semaphore = asyncio.Semaphore(50)  # max 50 simultaneous LLM calls

async def agent_with_limit(state):
    async with semaphore:
        return await run_agent(state)
```

**2. Rate limiter with token bucket:**
Track tokens consumed per minute. Before each LLM call, check if enough tokens remain in the current window. If not, wait until the window resets.

**3. Request queuing and prioritisation:**
Use a message queue (Redis, AWS SQS) between the request intake and the agent pool. Agents pull work from the queue at a controlled rate. High-priority requests can jump the queue.

**4. Multiple API keys / accounts (where permitted):**
Distribute load across multiple API credentials. Note: most providers prohibit this in ToS; check before implementing.

**5. Tier management:**
For enterprise deployments, negotiate higher rate limits or use provisioned throughput (Azure OpenAI PTU, Anthropic provisioned capacity).

**6. Local model deployment:**
For the cheapest/fastest agents in the pipeline (e.g., a classification or grading step), deploy a local model (Llama 3, Mistral) to handle the high-volume low-complexity steps. Reserve expensive API calls for the steps that genuinely need GPT-4 quality.

**7. Caching:**
Semantic caching of LLM responses (embed the prompt, check similarity to cached prompts) can serve repeated or near-identical agent calls instantly. Helpful when many users ask similar questions.

**Monitoring:**
Track p50/p95/p99 latency per agent node, rate limit error rate, and queue depth. Alert when queue depth exceeds 2 minutes of throughput.

---

### Q10. Design a communication protocol for a multi-agent system where agents may be running on separate machines (microservices). What guarantees must the protocol provide?

**Answer:**

**The distributed challenge:**
When agents are separate processes or services (not co-located), all shared state communication involves network calls. Network calls can fail, be delayed, or arrive out of order. The guarantees that LangGraph provides within a single process must be implemented explicitly for distributed agents.

**Required guarantees:**

**1. Delivery guarantee:**
- At-most-once: message may be lost but never duplicated (fire and forget)
- At-least-once: message will be delivered but may be duplicated (retry on failure)
- Exactly-once: message delivered precisely once (requires idempotency keys or two-phase commit)

For agent state updates: at-least-once with idempotent state updates is the practical choice. The state update operation must be idempotent (applying it twice has the same effect as applying it once).

**2. Ordering guarantee:**
If Agent A sends two messages to Agent B, must they arrive in order? For sequential pipelines: yes. For parallel fan-out to a single aggregator: not necessarily, but the aggregator must handle out-of-order arrival.

**3. State consistency:**
If Agent A reads state version 5 and Agent B reads state version 5 simultaneously, and both write updates, the state store must apply a conflict resolution strategy. Options:
- Last write wins (simple but lossy)
- Reducer-based merge (safe for accumulate-only operations)
- Optimistic locking with retry (read version number, write only if unchanged)

**Practical implementation:**

```
[Agent A service] -> publish to [Message Broker (Kafka / Redis Streams)]
                                    |
                              [Agent B service] subscribes, processes, updates
                                    |
                          [Shared State Store (Redis / DynamoDB)]
```

**Message envelope:**
```python
@dataclass
class AgentMessage:
    message_id: str       # UUID for idempotency
    correlation_id: str   # ties all messages in one user request together
    source_agent: str
    target_agent: str     # or topic name for pub/sub
    payload: dict
    timestamp: datetime
    version: int          # optimistic locking: expected current state version
```

**Idempotency key pattern:** Each agent message carries a `message_id`. The receiving agent checks whether it has already processed this `message_id` (stored in a processed-IDs set in Redis). If yes, acknowledge and discard. This achieves exactly-once processing semantics on top of at-least-once delivery.

---

### Q11. Quiz — Multiple Choice

**In a distributed multi-agent system, Agent A completes first and writes `{"status": "research_done", "data": [...]}` to the shared state. Agent B completes 2 seconds later and writes `{"status": "draft_done", "draft": "..."}`. Both agents write to the same state object using a "last write wins" strategy. What data will be in the state after both agents complete?**

A) Both agents' data, merged together: `{"status": "draft_done", "data": [...], "draft": "..."}`
B) Only Agent A's data, because it wrote first
C) Only Agent B's data, because last write wins — B's write overwrites A's entire state object
D) An error, because two agents cannot write to the same state simultaneously

**Correct answer: C**

"Last write wins" applied to the entire state object means Agent B's write replaces Agent A's entire contribution. `"data": [...]` from Agent A is lost. This is why last-write-wins on whole objects is dangerous in multi-agent systems. The correct pattern is field-level reducers: Agent A writes to the `research_data` field, Agent B writes to the `draft` field, and the state store merges them without conflict because they are different fields.

- A describes the desired behaviour achievable with field-level merge strategies, not last-write-wins.
- B is wrong: last-write-wins means the LATER write wins, not the earlier one.
- D is wrong: simultaneous writes are handled by the serialisation in the state store; they do not cause an error, they cause one write to overwrite the other.
