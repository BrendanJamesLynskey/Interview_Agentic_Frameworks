# Observability with LangSmith — Interview Questions

## Overview

LangSmith is LangChain's observability and evaluation platform. It provides tracing, run tree visualisation, dataset management, evaluators, feedback collection, and monitoring dashboards. Production agentic systems cannot be debugged without observability — understanding why an agent made a specific decision requires inspecting every step of its execution.

---

## Tier 1 — Fundamentals

### Q1. What is LangSmith tracing, and what does a trace capture?

**Answer.**

LangSmith tracing instruments your LangChain / LangGraph code and records every execution event to the LangSmith backend. A trace is a hierarchical tree of "runs" that represents one complete invocation of your chain or agent.

**What a trace captures:**

| Field | Description |
|-------|-------------|
| Run ID | Unique identifier for each run in the tree |
| Run type | `chain`, `llm`, `tool`, `retriever`, `embedding` |
| Name | The component's name (e.g., `ChatOpenAI`, `lookup_customer`) |
| Inputs | Exact inputs passed to the component |
| Outputs | Exact outputs returned |
| Start/end time | Enables latency profiling per component |
| Error | Any exception raised, with stack trace |
| Tags & metadata | Custom annotations you attach at runtime |
| Parent run ID | Establishes the tree structure |
| Tokens used | Input, output, and total token counts (for LLM runs) |

**Enabling tracing (environment variables):**

```bash
export LANGCHAIN_TRACING_V2=true
export LANGCHAIN_API_KEY=ls_...
export LANGCHAIN_PROJECT=my-production-agent
```

With these set, every LangChain component automatically sends traces — no code changes required.

**Manual instrumentation for custom code:**

```python
from langsmith import traceable

@traceable(name="fetch_customer_data", run_type="tool", tags=["crm"])
async def fetch_customer(email: str) -> dict:
    """This function will appear as a 'tool' run in the trace tree."""
    return await api_get_customer(email)
```

---

### Q2. What is a run tree in LangSmith? How does it help debug multi-step agents?

**Answer.**

A run tree is the hierarchical representation of a single trace. Each node is one "run" (one component invocation). The parent-child relationships reflect how components call each other.

**Example run tree for a customer service agent:**

```
[chain]  CustomerServiceAgent         0ms – 3,420ms
    ├── [llm]  ChatOpenAI              0ms – 890ms      (initial reasoning)
    ├── [tool] lookup_customer         895ms – 1,100ms
    ├── [llm]  ChatOpenAI              1,105ms – 1,980ms (decides to call orders)
    ├── [tool] get_recent_orders       1,985ms – 2,300ms
    ├── [llm]  ChatOpenAI              2,305ms – 3,150ms (generates summary)
    └── [chain] ResponseFormatter      3,155ms – 3,420ms
```

**How this helps debugging:**

1. **Find slow components**: The tree shows start/end time for each node. You can immediately see that `ChatOpenAI` at step 1 took 890ms while the tool calls were much faster — the LLM is the bottleneck.

2. **Inspect wrong decisions**: If the agent called the wrong tool, you can click on the preceding LLM run and see exactly what prompt it received, what the model output was, and why it chose that tool.

3. **See the exact tool arguments**: If `get_recent_orders` returned an error, you can click its run and see exactly what `customer_id` was passed — was it malformed? Was it null?

4. **Identify missing context**: If the LLM hallucinated, you can verify that the correct data was (or was not) present in the tool results. If it was present and the LLM ignored it, that's a prompt engineering issue.

5. **Token counts per LLM call**: Each LLM run shows input/output tokens. You can identify which step is most expensive and optimise it.

---

### Q3. How do you add custom metadata and tags to LangSmith traces? Why is this important?

**Answer.**

Custom metadata allows you to filter and slice traces by dimensions that matter to your business, not just by technical run type.

```python
from langchain_core.callbacks import LangChainTracer
from langsmith import Client

# Method 1: Via run_on_dataset or invoke metadata parameter
result = agent.invoke(
    {"query": "What is my balance?"},
    config={
        "callbacks": [LangChainTracer()],
        "tags": ["v1.2.0", "prod", "user_tier:premium"],
        "metadata": {
            "user_id": "usr-12345",
            "session_id": "sess-abc",
            "feature_flag": "new_router_v2",
            "request_id": "req-xyz",
        },
    },
)

# Method 2: Via the @traceable decorator
from langsmith import traceable

@traceable(
    name="process_billing_query",
    tags=["billing", "prod"],
    metadata={"component_version": "2.1"},
)
async def process_billing_query(query: str, user_id: str) -> str:
    ...
```

**Why this is important:**

1. **Filtering in the UI**: You can filter all traces by `user_tier:premium` to understand whether premium users experience better or worse performance.

2. **Attribution**: Tag traces with `feature_flag` values to compare A/B variants. Filter by `feature_flag:new_router_v2` to see exactly which traces were served the new routing logic.

3. **Incident investigation**: When a user reports a problem, search by `user_id` or `session_id` to find the exact traces for their session.

4. **Cost attribution**: Tag traces by team or product feature and compute token costs per tag in the dashboard.

5. **Regression linkage**: Store the git commit hash in metadata so you can correlate performance changes with code changes.

---

## Tier 2 — Intermediate

### Q4. Describe LangSmith's feedback mechanism. How do you collect and use feedback to improve your agent?

**Answer.**

LangSmith feedback associates a score or label with a specific run, enabling you to build a ground-truth signal over time.

**Types of feedback:**

| Type | Example | Use case |
|------|---------|---------|
| Continuous score | `thumbs_up = 1`, `thumbs_down = 0` | Aggregate satisfaction over time |
| Categorical label | `"correct"` / `"incorrect"` | Binary correctness labelling |
| Freeform text | `"The agent forgot to check the order status"` | Qualitative debugging |
| Automated | LLM-judge score, tool call accuracy | Scalable evaluation without humans |

**Collecting feedback programmatically:**

```python
from langsmith import Client

client = Client()

# After serving a response, record user feedback
def record_feedback(run_id: str, helpful: bool, comment: str | None = None) -> None:
    client.create_feedback(
        run_id=run_id,
        key="user_helpfulness",
        score=1.0 if helpful else 0.0,
        comment=comment,
        source_type="human",
    )

# In your API handler:
@app.post("/feedback")
async def submit_feedback(request: FeedbackRequest):
    record_feedback(
        run_id=request.run_id,
        helpful=request.helpful,
        comment=request.comment,
    )
```

**Collecting feedback via annotation queues:**

LangSmith annotation queues route specific runs to human annotators. Configure criteria for which runs should be queued:
- Runs where the automated judge score is below 0.7 (borderline cases need human review).
- Runs flagged by users as unhelpful.
- A random 5% sample for ongoing quality monitoring.

**Using feedback to improve the agent:**

1. **Direct fine-tuning**: Export runs with positive feedback as training examples for fine-tuning the model.
2. **Prompt improvement**: Filter runs with low scores, identify common patterns in the system prompt or few-shot examples that correlate with failure, and revise them.
3. **Dataset expansion**: Runs flagged as failures become new evaluation dataset examples, preventing regressions.
4. **Routing improvement**: If low-scoring runs cluster around a specific intent (e.g., billing queries always get low scores), diagnose and fix that specific workflow.

---

### Q5. How do you use LangSmith for online evaluation — evaluating production traffic in real time rather than just offline datasets?

**Answer.**

Online evaluation runs evaluators against live production traces, providing continuous quality monitoring without waiting for a manual evaluation cycle.

**Architecture:**

```
Production agent → traces → LangSmith backend
                                    ↓
                        Online evaluator (runs on each trace)
                                    ↓
                         Aggregated dashboard metrics
                                    ↓
                     Alert if metric drops below threshold
```

**Setting up online evaluators:**

```python
from langsmith.evaluation import EvaluationResult
from langsmith import Client

client = Client()

# Define an online evaluator that runs on every trace in the project
def online_hallucination_detector(run, example=None) -> EvaluationResult:
    """
    Check whether the agent's response contains any facts not supported
    by the tool results in the trace.
    """
    tool_results = _collect_tool_results(run)
    final_response = run.outputs.get("output", "")

    # Use an LLM judge to check for grounding
    score = _check_grounding(final_response, tool_results)

    return EvaluationResult(
        key="grounded_response",
        score=score,
        comment="Response is grounded in tool results" if score > 0.8 else "Potential hallucination",
    )

# Register as an online evaluator in LangSmith project settings
# (This is done via the LangSmith UI or API, not in code)
```

**Monitoring dashboards:**

LangSmith provides time-series charts for:
- **Latency percentiles** (p50, p90, p95, p99) per component
- **Token usage** (total, per LLM call)
- **Error rate** (fraction of runs that raised exceptions)
- **Feedback scores** (rolling average of human/automated scores)
- **Run volume** (requests per minute/hour)

**Alerting:**
Configure alerts in LangSmith (or export metrics to Datadog/Grafana via the LangSmith API) that fire when:
- Error rate exceeds 5%
- p95 latency exceeds 5 seconds
- Average feedback score drops below 0.7
- Token usage spikes beyond expected range (may indicate a prompt injection or loop)

---

### Q6. How do you use LangSmith to track and optimise cost?

**Answer.**

LangSmith captures token counts for every LLM run. Combined with per-model pricing, you can attribute cost to every component of your agent.

**Viewing cost in the UI:**
Each trace shows input tokens, output tokens, and (if pricing is configured) estimated cost. The project dashboard aggregates cost over time.

**Programmatic cost analysis:**

```python
from langsmith import Client
from datetime import datetime, timedelta

client = Client()

# Fetch all runs from the last 24 hours
runs = client.list_runs(
    project_name="production-agent",
    run_type="llm",
    start_time=datetime.utcnow() - timedelta(days=1),
)

# Compute cost per model
MODEL_PRICING = {
    "gpt-4o":               {"input": 2.50 / 1e6, "output": 10.00 / 1e6},  # $/token
    "gpt-4o-mini":          {"input": 0.15 / 1e6, "output":  0.60 / 1e6},
    "claude-3-5-sonnet":    {"input": 3.00 / 1e6, "output": 15.00 / 1e6},
}

cost_by_model: dict[str, float] = {}
for run in runs:
    model = run.extra.get("invocation_params", {}).get("model_name", "unknown")
    usage = run.extra.get("usage", {})
    pricing = MODEL_PRICING.get(model, {"input": 0, "output": 0})
    cost = (
        usage.get("prompt_tokens", 0) * pricing["input"] +
        usage.get("completion_tokens", 0) * pricing["output"]
    )
    cost_by_model[model] = cost_by_model.get(model, 0) + cost

for model, cost in sorted(cost_by_model.items(), key=lambda x: -x[1]):
    print(f"{model:40s}  ${cost:.4f}")
```

**Cost optimisation workflow using LangSmith data:**

1. Identify the top 3 most expensive chains/nodes by daily token cost.
2. Inspect those traces — are the prompts unnecessarily long? Are there redundant LLM calls?
3. For the most expensive node, try replacing it with a cheaper model. Re-run the evaluation dataset to check if quality drops.
4. If quality is acceptable, deploy the cheaper model and measure the cost reduction.
5. Repeat for the next most expensive node.

---

## Tier 3 — Advanced

### Q7. Describe how you would build a comprehensive LangSmith observability stack for a multi-agent system with 5 specialised sub-agents serving 100,000 daily users.

**Answer.**

At this scale, observability must be systematic — you cannot inspect individual traces manually.

**Instrumentation layer:**

Every sub-agent and shared component is tagged with:
- `agent_id`: which sub-agent handled the request
- `user_segment`: free/pro/enterprise
- `intent`: classified intent bucket
- `experiment_id`: any active A/B test
- `version`: code version of each sub-agent

```python
from langchain_core.runnables import RunnableConfig

def build_agent_config(user_id: str, agent_id: str, intent: str) -> RunnableConfig:
    return {
        "tags": [f"agent:{agent_id}", f"intent:{intent}", "prod"],
        "metadata": {
            "user_id": user_id,
            "agent_id": agent_id,
            "intent": intent,
            "version": os.environ["DEPLOY_VERSION"],
            "experiment_id": get_user_experiment(user_id),
        },
    }
```

**Sampling strategy:**

At 100,000 daily traces, storing everything is expensive. Use stratified sampling:
- Store 100% of traces that contain errors.
- Store 100% of traces flagged by users as unhelpful.
- Store 10% of successful traces (random sample for baseline monitoring).
- Store 100% of traces from A/B experiment variants.

```python
def should_trace(run_context: dict) -> bool:
    if run_context.get("has_error"):
        return True
    if run_context.get("user_feedback") == "negative":
        return True
    if run_context.get("experiment_id"):
        return True
    return random.random() < 0.10  # 10% baseline sample
```

**Metric dashboards (one per sub-agent + one aggregate):**

| Dashboard | Key metrics |
|-----------|------------|
| Per sub-agent | Latency p50/p95, error rate, tool call accuracy, cost/request |
| Aggregate | Total daily cost, DAU served, overall task completion rate |
| User segment | Quality and latency broken down by free/pro/enterprise |
| A/B experiments | Statistical significance, conversion delta, cost delta |

**Alert policies:**

| Alert | Threshold | Severity |
|-------|-----------|---------|
| Agent error rate | > 5% over 5 min | Critical (page on-call) |
| p95 latency | > 8s over 10 min | High (Slack alert) |
| Daily cost | > 20% above 7-day rolling avg | Medium (review next day) |
| Task completion rate | < 80% over 1 hour | Critical (page on-call) |
| LLM API error rate | > 10% over 2 min | Critical (likely provider outage) |

**Feedback pipeline:**

At this scale, pure human annotation is not feasible. Use a tiered approach:
- LLM-judge runs on 100% of stored traces (automated, cheap).
- Human annotators review 500 traces per week (stratified sample: 200 low-LLM-score, 200 medium, 100 random).
- Inter-annotator agreement measured weekly to validate LLM-judge calibration.
- Fine-tune the LLM judge quarterly on the human-annotated cases to prevent judge drift.

**Data retention:**
- Full trace data: 30 days.
- Aggregated metrics: 2 years.
- Traces flagged as failures or A/B variants: 90 days.
- User-reported issues: indefinite (for compliance).
