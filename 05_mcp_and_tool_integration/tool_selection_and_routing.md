# Tool Selection and Routing — Interview Questions

## Overview

When an agent has access to many tools, deciding which tool to invoke — and when — is a non-trivial problem. Poor tool selection degrades task completion rates, wastes tokens, and confuses users. This section covers the mechanisms agents use to select tools, the failure modes of naive approaches, and production strategies for routing at scale.

---

## Tier 1 — Fundamentals

### Q1. How does an LLM decide which tool to call? What information does it use?

**Answer.**

When tool use is enabled, the LLM receives a list of tool definitions (name, description, inputSchema) alongside the conversation. At inference time the model uses this information to decide:

1. **Whether to call a tool at all** — or whether the question can be answered from parametric knowledge alone.
2. **Which tool to call** — based on the alignment between the user's intent and each tool's `name` and `description`.
3. **What arguments to provide** — guided by the `inputSchema` and the description of each field.

The tool description is the primary signal. If the description is vague ("does stuff with data"), the model will either skip the tool or use it incorrectly. If the description is precise ("search the internal employee directory by name, email, or department"), the model can match it to queries accurately.

**The model does not have access to the tool's implementation.** It reasons purely from the description and schema, much like a developer using an API from its documentation without seeing the source code.

---

### Q2. Why is a good tool description more important than a good tool implementation?

**Answer.**

The implementation only matters once the tool is called. The description determines whether the tool is called at all, and whether the arguments are correct.

A well-implemented tool with a poor description will be:
- Ignored when it should be used.
- Called when it should not be (because the name matches but the description doesn't clarify constraints).
- Called with wrong arguments because fields are unclear.

**Elements of a good tool description:**

| Element | Bad example | Good example |
|---------|-------------|--------------|
| What it does | "Gets data" | "Retrieves the current stock price for a given ticker symbol from the NYSE/NASDAQ feed." |
| When to use it | (absent) | "Use this when the user asks about a stock price, portfolio value, or market data." |
| When NOT to use it | (absent) | "Do not use for historical prices — use `get_historical_prices` instead." |
| Side effects | (absent) | "Read-only. Does not place orders or modify positions." |
| Limitations | (absent) | "Only covers US equities. Returns null for OTC or international stocks." |

**Practical rule:** Write the description as if you are writing documentation for a human developer who cannot see the code. Anything ambiguous in the docs will be misinterpreted by the model.

---

### Q3. What is the "too many tools" problem?

**Answer.**

When an agent is given a large number of tool definitions, performance degrades in several ways:

1. **Context window consumption**: Each tool definition (name + description + schema) consumes tokens. With 50+ tools, the definitions alone can consume thousands of tokens, crowding out conversation context and increasing cost.

2. **Selection confusion**: The LLM must choose from a larger option space. With many similar-sounding tools, the model may select the wrong one or become uncertain and fail to select any.

3. **Distraction**: Studies and empirical observation show that irrelevant tools increase the rate of hallucinated arguments and incorrect tool selection, even when the correct tool is present.

4. **Latency**: More tokens in the prompt mean slower prefill time.

**Threshold:** In practice, performance starts degrading noticeably around 20-30 tools, though this depends on how semantically distinct the tools are. Five near-identical tools are harder to choose between than twenty clearly different ones.

**Solutions:** Tool categorisation (present only the relevant category), dynamic tool loading (embed-and-retrieve the relevant tools), and tool description tuning (make each tool clearly distinct from its neighbors).

---

## Tier 2 — Intermediate

### Q4. Describe the embedding-based dynamic tool selection pattern. What are its components and failure modes?

**Answer.**

**Pattern overview:**

Instead of presenting all tools to the LLM on every turn, maintain an index of all tools and retrieve only the most relevant ones for each query.

```
Query → Embedding model → Query vector
                          ↓
               Vector similarity search over tool descriptions
                          ↓
               Top-K tool definitions retrieved
                          ↓
               LLM receives query + top-K tools only
```

**Components:**

1. **Tool index**: Each tool's name, description, and inputSchema are concatenated into a text block and embedded at startup (or whenever the tool list changes). Stored in a vector store (FAISS, Pinecone, Chroma, etc.).

2. **Query embedding**: At runtime, the user's query (and possibly the recent conversation context) is embedded using the same model.

3. **Retrieval**: Top-K nearest tools are retrieved by cosine similarity.

4. **Presentation**: Only the retrieved tools are included in the LLM prompt.

**Failure modes:**

| Failure mode | Description | Mitigation |
|--------------|-------------|-----------|
| Vocabulary mismatch | User says "balance" but tool is described with "account funds" | Include synonyms and common phrasings in descriptions; fine-tune retrieval model on domain data |
| Retrieval misses | Correct tool not in top-K because description is too generic | Increase K; add a fallback "I don't have a tool for this" path; log misses for description improvement |
| Context poisoning | Retrieved tools are irrelevant and confuse the LLM | Set a similarity score threshold; only include tools above the threshold |
| Stale index | Tool descriptions updated but index not refreshed | Trigger re-indexing on every tool definition change |
| Multi-tool queries | User needs tools A and B but query only retrieves A | Expand K; run a second retrieval pass on the LLM's plan, not just the original query |

---

### Q5. What is tool categorisation, and how does it differ from embedding-based selection?

**Answer.**

Tool categorisation is a deterministic approach: tools are grouped into named categories, and a first-stage classifier or router sends the query to the right category before the LLM sees any tools.

```
Query
  ↓
Classifier: "This is a CRM query"
  ↓
CRM tools presented to LLM: [get_contact, update_contact, log_call, ...]
  ↓
LLM selects specific tool
```

**Comparison:**

| Dimension | Categorisation | Embedding Retrieval |
|-----------|---------------|---------------------|
| Precision | High for clearly scoped domains | Variable — depends on description quality |
| Recall | Misses cross-category tools | Can retrieve across categories |
| Explainability | "Query was classified as CRM" | "Tool similarity score: 0.87" |
| Maintenance | Requires explicit taxonomy | Self-organising — descriptions drive retrieval |
| Latency | Low (classifier is fast) | Slightly higher (embedding + search) |
| Cross-category queries | Poor — must multi-classify | Handles naturally |

**When to use categorisation:** When your tools have clear, non-overlapping domains (finance tools vs. HR tools vs. engineering tools). It is deterministic and auditable — useful in regulated environments.

**When to use embedding retrieval:** When tool domains overlap, when you have many tools in the same category, or when users phrase queries unpredictably.

**Combining both:** Use categorisation as a coarse filter, then embedding retrieval within the category. This gives the benefits of both approaches.

---

### Q6. How would you build a tool recommendation system that learns from user interactions to improve tool selection over time?

**Answer.**

A learning system has three components: signal collection, model update, and serving.

**Signal collection:**

```python
# After each tool call, log whether it was helpful
class ToolCallRecord:
    query: str
    query_embedding: list[float]
    tool_selected: str
    tool_arguments: dict
    outcome: str  # "success" | "user_corrected" | "user_abandoned"
    timestamp: datetime
```

Signals:
- **Explicit**: User thumbs-up/down on the response.
- **Implicit**: Did the conversation continue productively after the tool call, or did the user immediately re-ask? Did the user manually specify a different tool?
- **Automatic**: Did the tool return an error? Did the LLM retry with a different tool?

**Using signals to improve descriptions:**

1. **Identify misrouted queries**: Find queries where the wrong tool was selected (user corrected, or tool returned an error and LLM retried). These are candidates for description improvement.
2. **Find coverage gaps**: Queries where no tool was retrieved (or the LLM declined to use tools). These may indicate missing tools or description vocabulary mismatches.
3. **A/B test description changes**: Deploy improved descriptions to a subset of traffic and measure tool call accuracy.

**Using signals to improve retrieval:**

```python
# Fine-tune the retrieval model using positive/negative pairs
training_pairs = [
    # (query, tool_description, label)
    ("show me Q4 revenue",       "get_financial_report(...)",   1),  # correct
    ("show me Q4 revenue",       "get_employee_directory(...)", 0),  # incorrect
    ("who owns the EMEA account", "get_crm_contact(...)",       1),
]
# Fine-tune a bi-encoder (e.g., sentence-transformers) on these pairs
```

**Production architecture:**

```
Tool calls → Event bus (Kafka/Pub-Sub)
                  ↓
         Signal processor (labels outcomes)
                  ↓
         Training data store
                  ↓
         Nightly fine-tuning job
                  ↓
         Updated embedding model deployed to retrieval service
```

---

## Tier 3 — Advanced

### Q7. You are building a customer-facing AI assistant for a bank with 200+ tools (account lookups, transaction history, loan applications, wire transfers, fraud reporting, etc.). Design a multi-stage tool routing pipeline that is accurate, auditable, and safe.

**Answer.**

With 200+ tools, a flat retrieval approach will produce unacceptable error rates — especially in a regulated financial context where a wrong tool call (e.g., initiating a transfer when the user asked for a balance) has real consequences.

**Proposed multi-stage pipeline:**

```
Stage 1: Intent classification
    ↓
Stage 2: Risk classification
    ↓
Stage 3: Category-scoped tool retrieval
    ↓
Stage 4: Tool call with human confirmation for high-risk operations
    ↓
Stage 5: Audit logging
```

**Stage 1 — Intent classification:**

Use a fine-tuned classifier (not the main LLM — too slow and expensive for every query) to assign one or more intents:
- `read_only` (balance inquiry, transaction history)
- `write_low_risk` (update contact info, set notification preferences)
- `write_high_risk` (wire transfer, loan application, close account)
- `support` (dispute transaction, report fraud)
- `out_of_scope` (route to human agent)

**Stage 2 — Risk classification:**

Apply a rule-based risk score on top of intent. High-risk operations require step-up authentication before tool execution (user must confirm with OTP or biometric). This is enforced at the pipeline level, not at the LLM level — the LLM cannot override it.

**Stage 3 — Category-scoped tool retrieval:**

Each intent maps to a tool category. Retrieve top-5 tools from that category using embeddings. Present only those 5 tools to the LLM.

```python
INTENT_TO_CATEGORY = {
    "read_only":      ["account_tools", "transaction_tools"],
    "write_low_risk": ["profile_tools"],
    "write_high_risk":["transfer_tools", "loan_tools"],
    "support":        ["dispute_tools", "fraud_tools"],
}
```

**Stage 4 — Confirmation gate:**

```python
async def execute_tool_with_gate(tool_name: str, arguments: dict, risk_level: str):
    if risk_level == "high":
        # Pause execution — send confirmation request to user
        confirmation = await request_user_confirmation(
            f"Confirm: {describe_action(tool_name, arguments)}"
        )
        if not confirmation:
            return "Action cancelled by user."
    return await execute_tool(tool_name, arguments)
```

**Stage 5 — Audit log:**

Every tool call — including those that were rejected, cancelled, or failed — is written to an immutable audit log with: user ID, session ID, intent classification, tool name, arguments, outcome, and timestamp. This is a compliance requirement in banking and is non-negotiable.

**Why not just use one powerful LLM to do all of this?**
- The classifier and rule engine are faster, cheaper, and more deterministic than the LLM.
- Compliance auditors need deterministic, explainable routing decisions — not "the model chose this."
- The risk classification and confirmation gate must be LLM-proof: even if the LLM is manipulated via prompt injection, the gate still enforces safety rules.

---

### Q8. How would you handle the case where the correct tool for a query does not exist yet, and you want the system to surface this gap to developers?

**Answer.**

This is a tool coverage gap problem. The goal is to distinguish between:
1. The tool exists but wasn't retrieved (retrieval failure — tunable).
2. The tool exists but the LLM chose not to use it (selection failure — tunable).
3. No tool exists for this query type (coverage gap — requires new tool development).

**Detection strategy:**

```python
class ToolCoverageMonitor:

    async def analyse_no_tool_call(
        self,
        query: str,
        tool_results: list,
        llm_response: str,
    ) -> None:
        """
        Called when the LLM generates a response without calling any tool,
        or when the LLM explicitly states it cannot complete the task.
        """
        # Heuristics for coverage gap vs. intentional no-call
        coverage_gap_signals = [
            "I don't have access to",
            "I'm unable to look up",
            "I don't have a tool to",
            "that capability isn't available",
        ]
        is_gap = any(sig in llm_response.lower() for sig in coverage_gap_signals)

        if is_gap:
            # Embed the query and check if it clusters with known gap queries
            embedding = await embed(query)
            similar_gaps = self.gap_index.search(embedding, k=3)

            if similar_gaps and similar_gaps[0].score > 0.92:
                # This query is similar to an already-known gap — increment its count
                self.gap_index.increment(similar_gaps[0].id)
            else:
                # New gap — add to the index and alert
                gap_id = self.gap_index.add(query, embedding)
                await self.alert_developer_slack(
                    f"New tool coverage gap detected.\n"
                    f"Query: {query}\n"
                    f"Gap ID: {gap_id}"
                )
```

**Reporting pipeline:**
- Weekly report of top-N gaps by frequency, sent to the team responsible for tool development.
- Each gap entry includes: representative queries, frequency, first/last seen, and a suggested tool name/description generated by the LLM.
- Prioritise gaps by: frequency × user frustration signal (did the user abandon the session?).

**Closing the loop:** Once a new tool is deployed, mark the gap as resolved, re-embed the gap queries, and verify they now route to the new tool correctly before declaring it fixed.
