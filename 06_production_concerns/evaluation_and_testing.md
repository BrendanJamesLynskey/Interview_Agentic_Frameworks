# Evaluation and Testing of Agentic Systems — Interview Questions

## Overview

Evaluating agentic systems is fundamentally harder than evaluating traditional software or even simple LLM chains. An agent's correctness depends on whether it took the right sequence of actions, not just whether its final output matches a string. This section covers the full spectrum: unit testing individual components, trajectory evaluation, LangSmith-based evaluation pipelines, and regression testing.

---

## Tier 1 — Fundamentals

### Q1. Why is evaluating an agentic system harder than evaluating a simple LLM call?

**Answer.**

A simple LLM call has one input and one output. Evaluation is a function of whether the output matches expectations.

An agent introduces several new dimensions of complexity:

1. **Multi-step trajectories**: The agent takes a sequence of actions (tool calls, LLM reasoning steps). Even if the final answer is correct, the agent may have taken a needlessly long path, called the wrong tools first, or gotten lucky through error recovery. You must evaluate the trajectory, not just the endpoint.

2. **Non-determinism at multiple levels**: Randomness in LLM outputs, tool call argument variation, loop counts. Two runs of the same agent on the same input may produce different trajectories and different (but both "correct") outputs.

3. **Partial credit**: An agent that retrieved the right data but formatted the summary poorly has done more right than one that hallucinated the entire answer. Binary pass/fail misses this.

4. **Tool call correctness**: Did the agent call the right tool? With the right arguments? In the right order? These are independent of the final answer quality.

5. **Side effects**: If the agent calls `send_email` or `place_order`, incorrect evaluation that lets bad calls through has real-world consequences.

6. **Latency and cost as quality dimensions**: A correct answer that took 10 tool calls and 50,000 tokens is worse than one that took 3 tool calls and 5,000 tokens.

---

### Q2. What is trajectory evaluation? What metrics does it use?

**Answer.**

Trajectory evaluation assesses the sequence of steps an agent took to reach its final answer — not just the answer itself.

**A trajectory includes:**
- Each LLM reasoning step (the "thought")
- Each tool call (name + arguments)
- Each tool result
- The final response

**Key trajectory metrics:**

| Metric | Definition | How measured |
|--------|-----------|--------------|
| **Tool call accuracy** | Fraction of tool calls that used the correct tool | Compare to ground-truth tool name in reference trajectory |
| **Argument correctness** | Fraction of tool calls with correct arguments | Exact match or schema-level validation against reference |
| **Step efficiency** | Ratio of reference trajectory length to actual trajectory length | `len(reference_steps) / len(actual_steps)` — penalises unnecessary steps |
| **Redundant calls** | Number of duplicate or unnecessary tool calls | Count repeated calls with same arguments |
| **Trajectory similarity** | Semantic or structural similarity to a reference trajectory | Edit distance on step sequences |
| **Task completion** | Binary: did the agent ultimately accomplish the goal? | Human or LLM judge on final state |

**Example:**

```python
from dataclasses import dataclass

@dataclass
class TrajectoryMetrics:
    task_completed: bool
    tool_call_accuracy: float      # 0.0 to 1.0
    argument_correctness: float    # 0.0 to 1.0
    step_efficiency: float         # 1.0 = optimal, <1.0 = too many steps
    redundant_calls: int

def evaluate_trajectory(
    actual_steps: list[dict],
    reference_steps: list[dict],
    task_completed: bool,
) -> TrajectoryMetrics:
    """Compare an actual agent trajectory against a reference trajectory."""
    if not reference_steps:
        return TrajectoryMetrics(task_completed, 0.0, 0.0, 0.0, 0)

    # Tool call accuracy: fraction of reference tool calls correctly used
    ref_tool_names = [s["tool"] for s in reference_steps if s.get("tool")]
    actual_tool_names = [s["tool"] for s in actual_steps if s.get("tool")]

    correct_tools = sum(
        1 for ref, act in zip(ref_tool_names, actual_tool_names)
        if ref == act
    )
    tool_accuracy = correct_tools / len(ref_tool_names) if ref_tool_names else 1.0

    # Step efficiency
    efficiency = len(reference_steps) / len(actual_steps) if actual_steps else 0.0

    # Redundant calls: tool calls with identical (tool, args) pairs
    seen: set[tuple] = set()
    redundant = 0
    for step in actual_steps:
        key = (step.get("tool"), str(step.get("args", {})))
        if key in seen:
            redundant += 1
        seen.add(key)

    return TrajectoryMetrics(
        task_completed=task_completed,
        tool_call_accuracy=tool_accuracy,
        argument_correctness=0.0,  # left as exercise: compare arg dicts
        step_efficiency=min(efficiency, 1.0),
        redundant_calls=redundant,
    )
```

---

### Q3. What is the difference between unit testing agents and end-to-end testing?

**Answer.**

**Unit testing** isolates individual components and tests them with controlled inputs:

```python
# Unit test: test the tool function independently
def test_customer_lookup_returns_correct_fields():
    result = lookup_customer_tool.invoke({"email": "alice@example.com"})
    parsed = json.loads(result)
    assert "customer_id" in parsed
    assert "name" in parsed
    assert "plan" in parsed

# Unit test: test the LLM prompt independently using a mock LLM
def test_router_classifies_billing_query():
    mock_llm = FakeChatModel(responses=["billing"])
    router = build_router_chain(mock_llm)
    result = router.invoke({"query": "I have a question about my invoice"})
    assert result == "billing"

# Unit test: test a LangGraph node independently
async def test_summarise_node_handles_empty_orders():
    state = {"customer": {...}, "orders": [], "tickets": []}
    result = await node_generate_summary(state)
    assert "No recent orders" in result["summary"]
```

**End-to-end testing** runs the full agent against realistic inputs and evaluates the final output and/or trajectory:

```python
# End-to-end test: full graph invocation
async def test_full_agent_handles_refund_request():
    agent = build_agent()
    result = await agent.ainvoke({
        "messages": [HumanMessage(content="I want a refund for order ORD-123")]
    })
    # Evaluate final state — did the agent attempt the refund?
    assert any("issue_refund" in str(msg) for msg in result["messages"])
```

**When to use each:**

| Approach | Scope | Speed | Isolation | Best for |
|----------|-------|-------|-----------|---------|
| Unit | One component | Fast (ms) | High | Tool logic, prompt chains, routing logic |
| Integration | 2-3 components | Medium | Medium | Node interactions, state transitions |
| End-to-end | Full agent | Slow (seconds) | Low | Task completion, regression, release gates |

The recommended ratio: many unit tests, some integration tests, fewer but critical E2E tests. Use E2E tests for the top 10-20 user scenarios, not exhaustive coverage.

---

## Tier 2 — Intermediate

### Q4. How do you create a LangSmith evaluation dataset? Walk through the process.

**Answer.**

A LangSmith evaluation dataset is a collection of (input, expected output) pairs used to benchmark an agent or chain systematically.

**Step 1: Define the task**

Clarify what you are measuring: final answer quality? tool selection accuracy? trajectory efficiency? Each concern may need a separate dataset.

**Step 2: Collect examples**

Sources:
- Hand-crafted examples covering happy paths, edge cases, and adversarial inputs.
- Production conversations (with PII removed) that represent real user behaviour.
- Failure cases discovered during debugging.

**Step 3: Create the dataset in LangSmith**

```python
from langsmith import Client

client = Client()

dataset = client.create_dataset(
    dataset_name="customer_service_agent_v1",
    description="Evaluation set for the customer service agent. "
                "Covers account lookups, order status, refund requests, and billing queries.",
)

examples = [
    {
        "inputs": {"query": "What is my current plan?", "user_email": "alice@example.com"},
        "outputs": {
            "expected_tools_called": ["get_customer_profile"],
            "expected_plan_in_response": "Professional",
        },
    },
    {
        "inputs": {"query": "I want a refund for my last order", "user_email": "bob@example.com"},
        "outputs": {
            "expected_tools_called": ["get_recent_orders", "issue_refund"],
            "expected_outcome": "refund_initiated",
        },
    },
    # Add 20-50 more examples for statistical significance
]

client.create_examples(
    inputs=[e["inputs"] for e in examples],
    outputs=[e["outputs"] for e in examples],
    dataset_id=dataset.id,
)
```

**Step 4: Run evaluation**

```python
from langsmith.evaluation import evaluate

results = evaluate(
    lambda inputs: run_agent(inputs),
    data=dataset.name,
    evaluators=[tool_call_accuracy_evaluator, response_quality_evaluator],
    experiment_prefix="v1.2.0",
    num_repetitions=3,  # run each example 3 times to measure consistency
)
```

**Step 5: Interpret results**

LangSmith aggregates scores per evaluator across all examples. Review:
- Which examples have the lowest scores (systematic failures)?
- Which evaluators disagree (where is quality ambiguous)?
- How does this run compare to the previous experiment (regression)?

---

### Q5. How do you write an evaluator for tool call accuracy? Give a concrete implementation.

**Answer.**

An evaluator is a function that takes (run, example) and returns a score between 0 and 1 (and optionally a comment).

```python
from langsmith.schemas import Example, Run
from langsmith.evaluation import EvaluationResult

def tool_call_accuracy_evaluator(run: Run, example: Example) -> EvaluationResult:
    """
    Score the fraction of expected tool calls that were actually made.

    Expects example.outputs to contain "expected_tools_called": list[str].
    Inspects run.outputs for tool call events.
    """
    expected_tools: list[str] = example.outputs.get("expected_tools_called", [])

    if not expected_tools:
        # No tool calls expected — check that no tools were called
        actual_tools = _extract_tool_names(run)
        score = 1.0 if not actual_tools else 0.0
        return EvaluationResult(
            key="tool_call_accuracy",
            score=score,
            comment="No tools expected; " + ("none called" if not actual_tools else f"unexpectedly called: {actual_tools}"),
        )

    actual_tools = _extract_tool_names(run)

    # Order-insensitive: were all expected tools called at least once?
    expected_set = set(expected_tools)
    actual_set = set(actual_tools)
    hits = expected_set & actual_set
    score = len(hits) / len(expected_set)

    comment = (
        f"Expected: {sorted(expected_set)} | "
        f"Got: {sorted(actual_set)} | "
        f"Matched: {sorted(hits)}"
    )
    return EvaluationResult(key="tool_call_accuracy", score=score, comment=comment)


def _extract_tool_names(run: Run) -> list[str]:
    """
    Traverse a LangSmith run tree and collect all tool names that were called.
    Tool calls appear as child runs with run_type == "tool".
    """
    tool_names: list[str] = []
    for child in run.child_runs or []:
        if child.run_type == "tool":
            tool_names.append(child.name)
        # Recurse into nested agents / sub-graphs
        tool_names.extend(_extract_tool_names(child))
    return tool_names
```

**LLM-as-judge evaluator for response quality:**

```python
from langchain_openai import ChatOpenAI

_judge_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

def response_quality_evaluator(run: Run, example: Example) -> EvaluationResult:
    """Use an LLM to judge whether the response correctly addresses the user's query."""
    query = example.inputs.get("query", "")
    response = run.outputs.get("output", "")

    prompt = f"""You are evaluating a customer service AI agent response.

User query: {query}
Agent response: {response}

Score the response from 0 to 10 on: accuracy, completeness, and helpfulness.
Respond with only a JSON object: {{"score": <0-10>, "reason": "<one sentence>"}}"""

    result = _judge_llm.invoke(prompt)
    import json
    parsed = json.loads(result.content)

    return EvaluationResult(
        key="response_quality",
        score=parsed["score"] / 10.0,  # normalise to 0-1
        comment=parsed["reason"],
    )
```

---

### Q6. How do you set up regression testing for an agent so that a new model version does not silently degrade performance?

**Answer.**

Regression testing for agents requires a baseline, a consistent evaluation harness, and an automated comparison.

**Step 1: Establish a versioned baseline**

Tag the current experiment in LangSmith as the baseline for comparison:
```python
# Store the baseline experiment ID in your CI configuration
BASELINE_EXPERIMENT_ID = "exp_abc123_v1.1.0"
```

**Step 2: Define pass/fail thresholds**

```python
REGRESSION_THRESHOLDS = {
    "tool_call_accuracy":  0.85,   # must be >= 85%
    "response_quality":    0.75,   # must be >= 75%
    "task_completion":     0.90,   # must be >= 90%
    "p95_latency_ms":      5000,   # must be <= 5s at p95
}
```

**Step 3: Run evaluation in CI**

```yaml
# .github/workflows/agent_regression.yml
name: Agent Regression Test
on:
  pull_request:
    branches: [main]

jobs:
  evaluate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - run: pip install -r requirements.txt
      - run: python scripts/run_regression_eval.py
        env:
          LANGCHAIN_API_KEY: ${{ secrets.LANGCHAIN_API_KEY }}
          OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}
```

**Step 4: Compare and fail the build on regression**

```python
# scripts/run_regression_eval.py
from langsmith import Client
from langsmith.evaluation import evaluate

client = Client()

new_results = evaluate(
    run_agent,
    data="customer_service_agent_v1",
    evaluators=[tool_call_accuracy_evaluator, response_quality_evaluator],
    experiment_prefix="ci_pr_",
)

# Compare to baseline
baseline = client.read_project(BASELINE_EXPERIMENT_ID)

for metric, threshold in REGRESSION_THRESHOLDS.items():
    new_score = new_results.aggregate_metrics.get(metric, 0)
    if new_score < threshold:
        print(f"REGRESSION: {metric} = {new_score:.3f} (threshold: {threshold})")
        sys.exit(1)  # fail the CI build

print("All metrics pass regression thresholds.")
```

**Best practices:**
- Pin the evaluation model version (e.g., `gpt-4o-mini-2024-07-18`) so judge scores don't drift when OpenAI releases a new version.
- Run each example with multiple seeds (`num_repetitions=3`) and use the mean score — individual runs are noisy.
- Alert on absolute threshold violations AND on relative regressions (> 5% drop from baseline) separately.

---

## Tier 3 — Advanced

### Q7. Your agent's end-to-end task completion rate is 82%. Describe a systematic approach to diagnosing what is failing and improving this to 90%+.

**Answer.**

**Step 1: Failure taxonomy**

Classify every failed run from the evaluation set into categories:

| Category | Description | Diagnostic signal |
|----------|-------------|------------------|
| Wrong tool selected | Agent called a different tool than expected | Tool call accuracy < 1.0 |
| Correct tool, wrong arguments | Tool was called but arguments were malformed | Tool returned an error result |
| Tool called correctly but response wrong | Tools worked but LLM summarised incorrectly | Response quality low despite accurate tool calls |
| Agent looped or gave up | Agent hit max iterations or said "I can't" | Trajectory length = max_steps or explicit refusal |
| Hallucination | Agent generated information not from any tool | Response contains facts not in tool results |

**Step 2: Quantify each category**

```python
def classify_failure(run: Run, example: Example) -> str:
    tools_correct = tool_call_accuracy_evaluator(run, example).score >= 0.9
    response_correct = response_quality_evaluator(run, example).score >= 0.7
    trajectory = _get_trajectory(run)

    if len(trajectory) >= MAX_STEPS:
        return "looped_or_gave_up"
    if not tools_correct:
        return "wrong_tool"
    if tools_correct and not response_correct:
        return "correct_tools_bad_response"
    return "unknown"
```

**Step 3: Prioritise by frequency and fix category**

If 60% of failures are "wrong tool": improve tool descriptions, add disambiguating examples to the tool descriptions, or add a routing step.

If 25% are "correct tools bad response": improve the system prompt, add few-shot examples showing how to format answers from tool results.

If 15% are "looped or gave up": add a fallback node, reduce the complexity of sub-tasks, or break the task into smaller sub-agents.

**Step 4: Fix and re-evaluate**

For each category, make one targeted change at a time and re-run the full evaluation set. Track the effect of each change separately so you know what worked.

**Step 5: Expand the evaluation set**

If fixing the top failure categories gets you to 88% but further progress is slow, the evaluation set itself may be too small or not representative. Collect more real failure cases from production, add them to the dataset, and re-evaluate.

**Why 90% may be a ceiling for some tasks:** If the task inherently requires judgment calls (e.g., "should I escalate this customer complaint?"), there may be genuine disagreement even between human annotators. Check inter-annotator agreement before setting a 90% target.
