# Chains and Runnables (LCEL) — Interview Questions

LangChain Expression Language (LCEL) is the primary composition system in modern LangChain. It provides a declarative, lazy-evaluation pipeline model built around the `Runnable` interface. This topic appears frequently in interviews for roles involving LLM application engineering.

---

## Fundamentals

### Q1. What is the Runnable interface and why does it exist?

**Question:** Explain the `Runnable` interface in LangChain. What contract does it define, and why was it introduced?

**Answer:**

The `Runnable` interface (from `langchain_core.runnables`) defines a common contract for any component that can participate in an LCEL pipeline. Every component that implements `Runnable` exposes the same set of execution methods:

- `invoke(input, config)` — synchronous single-call execution
- `ainvoke(input, config)` — async single-call execution
- `batch(inputs, config)` — synchronous parallel execution over a list
- `abatch(inputs, config)` — async parallel execution over a list
- `stream(input, config)` — synchronous streaming (yields chunks)
- `astream(input, config)` — async streaming

**Why it was introduced:** Prior to LCEL, LangChain used `Chain` subclasses with inconsistent interfaces that were difficult to compose and did not support streaming or async execution uniformly. The `Runnable` protocol solves this by:

1. Making every component interchangeable — any `Runnable` can be connected to any other `Runnable` via the pipe operator `|`
2. Propagating streaming automatically through the pipeline
3. Enabling built-in parallelism via `batch()`
4. Providing a single integration point for tracing, callbacks, and retries

**Common mistake:** Candidates sometimes confuse `Runnable` with the older `Chain` classes (`LLMChain`, `SequentialChain`). These still exist but are considered legacy. LCEL runnables are the current standard.

---

### Q2. What does the pipe operator `|` do in LCEL?

**Question:** What does `chain = prompt | llm | parser` mean? What is actually happening at definition time versus execution time?

**Answer:**

The `|` operator calls `__or__` on the left-hand `Runnable` and returns a `RunnableSequence`. At **definition time**, no computation occurs — the pipeline is constructed as a data structure (an ordered list of runnables). This is lazy evaluation.

At **execution time** (when `invoke`, `stream`, or `batch` is called), the output of each step becomes the input to the next step:

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

prompt = ChatPromptTemplate.from_template("Tell me a joke about {topic}")
llm = ChatOpenAI(model="gpt-4o-mini")
parser = StrOutputParser()

# Definition time: builds a RunnableSequence([prompt, llm, parser])
chain = prompt | llm | parser

# Execution time: prompt.invoke -> llm.invoke -> parser.invoke
result = chain.invoke({"topic": "programmers"})
```

The `RunnableSequence` also composes streaming behaviour: if `parser` supports streaming, the chain streams token-by-token from the LLM through the parser.

**Key insight:** The pipe operator is syntactic sugar. `prompt | llm` is equivalent to `RunnableSequence(first=prompt, last=llm)`, which itself implements `Runnable`, so you can keep chaining indefinitely.

---

### Q3. What are `invoke`, `batch`, and `stream`? When would you use each?

**Question:** Describe the three primary execution methods on a Runnable. Give a concrete use case for each.

**Answer:**

| Method   | Description                                      | Use case                                                     |
|----------|--------------------------------------------------|--------------------------------------------------------------|
| `invoke` | Synchronous, single input, returns single output | Single user query in a request/response API endpoint         |
| `batch`  | Synchronous, list of inputs, returns list        | Processing a dataset of documents offline                    |
| `stream` | Synchronous, single input, yields output chunks  | Chat UI where tokens must appear incrementally               |

```python
# invoke — single query
answer = chain.invoke({"topic": "Python"})

# batch — process multiple inputs, optionally in parallel
answers = chain.batch(
    [{"topic": "Python"}, {"topic": "Rust"}, {"topic": "Go"}],
    config={"max_concurrency": 3}
)

# stream — get tokens as they arrive
for chunk in chain.stream({"topic": "async programming"}):
    print(chunk, end="", flush=True)
```

**batch internals:** `batch` calls each input's pipeline concurrently using a thread pool (for sync runnables) or `asyncio.gather` (for async). The `max_concurrency` config key controls parallelism.

**stream internals:** Each `Runnable` in the sequence implements `transform` (or uses the default which buffers and re-emits). LLMs stream tokens natively; parsers like `StrOutputParser` pass chunks through; `JsonOutputParser` uses partial JSON parsing to emit incrementally.

---

### Q4. What is `RunnablePassthrough` and when is it useful?

**Question:** Explain `RunnablePassthrough`. Give an example where it is necessary.

**Answer:**

`RunnablePassthrough` is a no-op `Runnable` that returns its input unchanged. Its two primary uses are:

**1. Passing input through to the next step unchanged:**
```python
from langchain_core.runnables import RunnablePassthrough

chain = RunnablePassthrough() | some_transform | llm
```

**2. The critical use case — preserving original input alongside transformed output:**

When building a RAG chain, you need both the original question AND the retrieved documents to fill the prompt. `RunnablePassthrough.assign()` adds new keys to the input dict without losing the originals:

```python
from langchain_core.runnables import RunnablePassthrough

rag_chain = (
    RunnablePassthrough.assign(context=retriever)
    | prompt   # prompt uses {context} and {question}
    | llm
    | StrOutputParser()
)

# Input:  {"question": "What is LCEL?"}
# After assign: {"question": "What is LCEL?", "context": [doc1, doc2]}
result = rag_chain.invoke({"question": "What is LCEL?"})
```

Without `RunnablePassthrough.assign`, passing the input through the retriever would discard the original `question` key.

**Common mistake:** Using a plain `lambda x: x` instead of `RunnablePassthrough`. The lambda works for `invoke` but does not support streaming or batching correctly because it is not a proper `Runnable`. Always wrap lambdas in `RunnableLambda`.

---

### Q5. What is `RunnableLambda`?

**Question:** What problem does `RunnableLambda` solve? What is the difference between wrapping a function in `RunnableLambda` vs. using it directly?

**Answer:**

`RunnableLambda` wraps any Python callable (function, lambda, or async function) in the `Runnable` interface, making it a first-class pipeline component:

```python
from langchain_core.runnables import RunnableLambda

def format_docs(docs: list) -> str:
    return "\n\n".join(doc.page_content for doc in docs)

# Wrapping makes it a Runnable
format_runnable = RunnableLambda(format_docs)

# Can now be composed with | operator
chain = retriever | format_runnable | prompt | llm
```

**Differences from bare callables:**
- A bare callable cannot be used with `|` — LCEL only composes `Runnable` instances
- `RunnableLambda` inherits `batch`, `stream`, and `ainvoke` methods automatically
- If you pass an async function, `ainvoke` will call it with `await`; if you pass a sync function, `ainvoke` runs it in a thread pool (non-blocking)
- It participates in LangSmith tracing as a named step

```python
# Async lambda example
import asyncio
from langchain_core.runnables import RunnableLambda

async def async_lookup(input: dict) -> dict:
    await asyncio.sleep(0)  # placeholder for I/O
    return {**input, "extra": "value"}

chain = RunnableLambda(async_lookup) | prompt | llm
result = await chain.ainvoke({"question": "hello"})
```

---

## Intermediate

### Q6. How does `RunnableParallel` work and what are its performance characteristics?

**Question:** Explain `RunnableParallel`. When does it improve performance and when does it not? Show how to use it in a RAG pipeline.

**Answer:**

`RunnableParallel` executes multiple runnables on the **same input simultaneously** and returns a dict mapping keys to their respective outputs:

```python
from langchain_core.runnables import RunnableParallel, RunnablePassthrough

# Both retriever and passthrough run on the same input at the same time
setup = RunnableParallel(
    context=retriever,
    question=RunnablePassthrough()
)

rag_chain = setup | prompt | llm | StrOutputParser()

# Input: "What is LCEL?"
# After RunnableParallel:
#   {"context": [doc1, doc2], "question": "What is LCEL?"}
```

**Performance characteristics:**

- For I/O-bound operations (LLM calls, vector DB queries, HTTP requests), `RunnableParallel` provides genuine parallelism via threads (sync) or `asyncio.gather` (async). Two LLM calls in parallel can reduce latency by approximately 50%.
- For CPU-bound Python operations, the GIL limits true parallelism in the thread-based sync path. The async path avoids this for network I/O.
- There is a small threading overhead, so for trivially fast operations, parallelism may be slower than sequential execution.

**Multi-LLM evaluation example:**
```python
from langchain_core.runnables import RunnableParallel
from langchain_openai import ChatOpenAI

# Run two LLMs in parallel to get two perspectives
parallel_eval = RunnableParallel(
    gpt_answer=(prompt | ChatOpenAI(model="gpt-4o")),
    mini_answer=(prompt | ChatOpenAI(model="gpt-4o-mini")),
)
results = parallel_eval.invoke({"question": "Explain transformers"})
# results = {"gpt_answer": AIMessage(...), "mini_answer": AIMessage(...)}
```

**Alternative dict syntax:** LCEL accepts a plain dict as shorthand for `RunnableParallel`:
```python
# These are equivalent
chain = {"context": retriever, "question": RunnablePassthrough()} | prompt | llm
chain = RunnableParallel(context=retriever, question=RunnablePassthrough()) | prompt | llm
```

---

### Q7. How do you add retries and fallbacks to a Runnable?

**Question:** A production chain sometimes fails due to rate limits. How do you add retry logic and fallback models without restructuring your entire pipeline?

**Answer:**

LCEL provides `.with_retry()` and `.with_fallbacks()` as methods on any `Runnable`:

**Retries:**
```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4o")

# Retry up to 3 times with exponential backoff
resilient_llm = llm.with_retry(
    retry_if_exception_type=(Exception,),
    stop_after_attempt=3,
    wait_exponential_jitter=True
)

chain = prompt | resilient_llm | parser
```

**Fallbacks:**
```python
primary_llm = ChatOpenAI(model="gpt-4o")
fallback_llm = ChatOpenAI(model="gpt-4o-mini")

# If primary fails (any exception), try fallback
llm_with_fallback = primary_llm.with_fallbacks([fallback_llm])

chain = prompt | llm_with_fallback | parser
```

**Combined strategy:**
```python
llm = (
    ChatOpenAI(model="gpt-4o")
    .with_retry(stop_after_attempt=2)
    .with_fallbacks([ChatOpenAI(model="gpt-4o-mini").with_retry(stop_after_attempt=2)])
)
```

**Configuration at invocation time:**
```python
# Override configurable fields at runtime without rebuilding the chain
result = chain.invoke(
    {"topic": "AI"},
    config={"configurable": {"temperature": 0.0}}
)
```

---

### Q8. What is `RunnableConfig` and how does it affect chain execution?

**Question:** What can you control through `RunnableConfig`? Give examples of three different configuration options.

**Answer:**

`RunnableConfig` is a TypedDict (from `langchain_core.runnables`) passed as the second argument to `invoke`/`stream`/`batch`. It controls cross-cutting concerns without coupling them to business logic:

```python
from langchain_core.runnables import RunnableConfig

config: RunnableConfig = {
    "callbacks": [...],           # LangSmith tracer, custom callbacks
    "tags": ["prod", "v2"],       # Labels visible in traces
    "metadata": {"user_id": "abc123"},  # Arbitrary metadata in traces
    "run_name": "my-rag-chain",   # Human-readable name in LangSmith
    "max_concurrency": 5,         # For batch() parallelism
    "recursion_limit": 25,        # For LangGraph (max graph steps)
    "configurable": {             # Passed to .configurable_fields()
        "model_name": "gpt-4o-mini"
    }
}

result = chain.invoke({"question": "hello"}, config=config)
```

**Practical example — making a chain configurable at runtime:**
```python
from langchain_core.runnables import ConfigurableField
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4o").configurable_fields(
    model_name=ConfigurableField(
        id="model_name",
        name="Model Name",
        description="The OpenAI model to use"
    )
)

chain = prompt | llm | parser

# Switch models at runtime without rebuilding the chain
fast_result = chain.invoke(
    {"topic": "Python"},
    config={"configurable": {"model_name": "gpt-4o-mini"}}
)
```

---

### Q9. How does streaming propagate through an LCEL chain?

**Question:** Explain how token-level streaming works when you call `chain.stream()` on `prompt | llm | parser`. What happens at each step?

**Answer:**

Streaming in LCEL is based on a generator protocol. Each `Runnable` in a `RunnableSequence` implements `transform(input_stream, config)`, which accepts an iterable of input chunks and yields output chunks.

**Step-by-step for `prompt | llm | parser`:**

1. **prompt.transform:** The prompt template receives the input dict as a single chunk (it cannot be partial), formats it into a `ChatPromptValue`, and yields it as one unit.

2. **llm.transform:** The LLM receives the `ChatPromptValue` and opens a streaming connection to the API. It yields `AIMessageChunk` objects as tokens arrive — each with a partial `content` string.

3. **parser.transform:** `StrOutputParser` receives each `AIMessageChunk` and yields `chunk.content` — the string content of the partial message.

**Result:** The caller's `for chunk in chain.stream(input)` loop receives individual token strings as they are produced by the LLM, with no additional buffering.

```python
chain = prompt | llm | StrOutputParser()

full_text = ""
for chunk in chain.stream({"topic": "quantum computing"}):
    print(chunk, end="", flush=True)
    full_text += chunk
```

**What breaks streaming:**
- A `RunnableLambda` that accumulates its entire input before returning will stall streaming — downstream sees output only after upstream fully completes
- `RunnableParallel` does not stream in the typical sense — it waits for all parallel branches to complete before yielding the combined dict
- `JsonOutputParser` emits incrementally parsed partial dicts, not raw tokens, which requires accumulation before emitting each partial update

---

### Q10. How do you implement branching logic in LCEL?

**Question:** You need to route a user query to different chains based on its category. How do you implement this in LCEL?

**Answer:**

LCEL provides `RunnableBranch` for explicit conditional routing:

```python
from langchain_core.runnables import RunnableBranch, RunnableLambda, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Define specialised chains
technical_chain = technical_prompt | llm | StrOutputParser()
casual_chain = casual_prompt | llm | StrOutputParser()
default_chain = default_prompt | llm | StrOutputParser()

# Classification step
classifier = classification_prompt | llm | StrOutputParser()

# RunnableBranch: list of (condition_fn, runnable) pairs + default
branch = RunnableBranch(
    (lambda x: x["category"] == "technical", technical_chain),
    (lambda x: x["category"] == "casual", casual_chain),
    default_chain  # fallback if no condition matches
)

# Full pipeline: classify first, then branch
full_chain = (
    RunnablePassthrough.assign(category=classifier)
    | branch
)

result = full_chain.invoke({"question": "How does backpropagation work?"})
```

**Alternative — function-based routing (often more readable):**
```python
from langchain_core.runnables import RunnableLambda

def route(input: dict):
    category = input.get("category", "default")
    if category == "technical":
        return technical_chain
    elif category == "casual":
        return casual_chain
    return default_chain

# A RunnableLambda returning a Runnable will invoke that Runnable on the input
full_chain = (
    RunnablePassthrough.assign(category=classifier)
    | RunnableLambda(route)
)
```

---

## Advanced

### Q11. What does `astream_events` provide that `astream` does not?

**Question:** Explain the difference between `astream` and `astream_events`. When would you use `astream_events` in a production application?

**Answer:**

`astream` (or `stream`) yields only the **final output** of the last step in the chain, token by token. `astream_events` yields structured event objects for **every step** in the chain, enabling observation of intermediate outputs.

```python
import asyncio
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser

async def observe_chain():
    chain = ChatPromptTemplate.from_template("Explain {topic}") | ChatOpenAI() | StrOutputParser()

    async for event in chain.astream_events(
        {"topic": "LCEL"},
        version="v2"  # v2 is current as of LangChain 0.2+
    ):
        event_type = event["event"]
        name = event["name"]

        if event_type == "on_chat_model_stream":
            # Individual token from the LLM
            chunk = event["data"]["chunk"]
            print(f"TOKEN: {chunk.content!r}")

        elif event_type == "on_chain_end":
            output = event["data"]["output"]
            print(f"STEP DONE [{name}]: {output!r}")
```

**Event types in v2:**
- `on_chain_start` / `on_chain_end` / `on_chain_stream`
- `on_chat_model_start` / `on_chat_model_end` / `on_chat_model_stream`
- `on_tool_start` / `on_tool_end`
- `on_retriever_start` / `on_retriever_end`

**Production use cases:**
- Streaming intermediate results to a UI — show "Retrieving documents..." before the LLM starts generating
- Real-time observability dashboards without a full APM solution
- Building chat UIs that display tool use status ("Searching the web...")

---

### Q12. How do you implement a custom Runnable class?

**Question:** When would you subclass `Runnable` directly? Implement one that caches results based on input hash.

**Answer:**

Subclassing `Runnable` is appropriate when you need persistent state, complex configuration, or behaviour that cannot be expressed as a simple function. The minimal interface requires implementing `invoke`:

```python
from typing import Any, Optional, Type
import hashlib
import json

from langchain_core.runnables import Runnable, RunnableConfig
from langchain_core.runnables.utils import Input, Output


class CachingRunnable(Runnable):
    """Wraps another Runnable and caches results keyed by input hash."""

    def __init__(self, runnable: Runnable, cache: Optional[dict] = None) -> None:
        self.runnable = runnable
        self._cache: dict[str, Any] = cache if cache is not None else {}

    def _hash_input(self, input: Any) -> str:
        try:
            serialised = json.dumps(input, sort_keys=True, default=str)
        except (TypeError, ValueError):
            serialised = str(input)
        return hashlib.sha256(serialised.encode()).hexdigest()[:16]

    def invoke(self, input: Input, config: Optional[RunnableConfig] = None) -> Output:
        key = self._hash_input(input)
        if key in self._cache:
            print(f"[Cache HIT]  key={key}")
            return self._cache[key]

        print(f"[Cache MISS] key={key} — calling underlying runnable")
        result = self.runnable.invoke(input, config)
        self._cache[key] = result
        return result

    async def ainvoke(self, input: Input, config: Optional[RunnableConfig] = None) -> Output:
        key = self._hash_input(input)
        if key in self._cache:
            return self._cache[key]
        result = await self.runnable.ainvoke(input, config)
        self._cache[key] = result
        return result


# Usage
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser

base_chain = ChatPromptTemplate.from_template("Explain {topic}") | ChatOpenAI() | StrOutputParser()
cached_chain = CachingRunnable(base_chain)

r1 = cached_chain.invoke({"topic": "Python"})  # Cache miss — LLM called
r2 = cached_chain.invoke({"topic": "Python"})  # Cache hit — no LLM call
```

**Production note:** Replace the in-memory dict with Redis or a disk-backed store and add TTL expiry. Also implement `stream` / `transform` if streaming support is required.

---

### Q13. What are the performance implications of `batch` at high concurrency?

**Question:** You need to process 10,000 documents through a chain that calls an LLM. How do you configure `batch` optimally, and what are the failure modes?

**Answer:**

`batch` uses a thread pool (for synchronous runnables) bounded by `max_concurrency`:

```python
results = chain.batch(
    documents,
    config={"max_concurrency": 20},
    return_exceptions=True   # critical for large batches
)
```

**Tuning `max_concurrency`:**
- Too low (e.g., 1): sequential processing, no throughput benefit
- Too high (e.g., 100): exceeds API rate limits, triggers 429 errors
- Optimal: align with your API tier's requests-per-minute limit divided by average request duration in seconds

**Failure modes and mitigations:**

1. **Rate limit errors (429):** Use `.with_retry()` with exponential backoff on the LLM before batching.

2. **Partial failures:** Without `return_exceptions=True`, a single failure raises and aborts the batch. With it, failed inputs return `Exception` objects:
   ```python
   results = chain.batch(inputs, return_exceptions=True)
   errors = [(i, r) for i, r in enumerate(results) if isinstance(r, Exception)]
   successes = [r for r in results if not isinstance(r, Exception)]
   print(f"{len(successes)} succeeded, {len(errors)} failed")
   ```

3. **Memory pressure for very large batches:** Chunk the input list to avoid holding all results in memory at once:
   ```python
   import itertools

   def chunked(iterable, n):
       it = iter(iterable)
       while chunk := list(itertools.islice(it, n)):
           yield chunk

   all_results = []
   for chunk in chunked(documents, 500):
       chunk_results = chain.batch(
           chunk,
           config={"max_concurrency": 20},
           return_exceptions=True
       )
       all_results.extend(chunk_results)
   ```

4. **Context window overflows:** Long documents may exceed the LLM's context limit. Pre-filter or pre-split before batching.

**Async alternative for maximum throughput:**
```python
results = await chain.abatch(
    documents,
    config={"max_concurrency": 50}  # asyncio manages concurrency more efficiently
)
```

---

### Q14. How does LCEL handle schema validation and type introspection?

**Question:** How do you introspect or enforce the input and output schemas of an LCEL chain? Why does this matter for testing?

**Answer:**

Every `Runnable` exposes `.input_schema` and `.output_schema` as Pydantic model classes derived from the first and last components in the chain:

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser

prompt = ChatPromptTemplate.from_template("Explain {concept} in simple terms.")
chain = prompt | ChatOpenAI() | StrOutputParser()

# Introspect schemas
print(chain.input_schema.model_json_schema())
# {"properties": {"concept": {"title": "Concept", "type": "string"}}, ...}

print(chain.output_schema.model_json_schema())
# {"title": "StrOutputParserOutput", "type": "string", ...}
```

**Why it matters for testing — validate inputs without calling the LLM:**
```python
from pydantic import ValidationError

try:
    chain.input_schema(concept="transformers")  # Valid — no error
    chain.input_schema(wrong_key="x")           # Raises ValidationError
except ValidationError as e:
    print(f"Invalid input schema: {e}")
```

**Enforcing schemas at chain entry points:**
```python
from pydantic import BaseModel
from langchain_core.runnables import RunnableLambda

class QueryInput(BaseModel):
    question: str
    language: str = "English"

def validate_input(raw: dict) -> dict:
    validated = QueryInput(**raw)
    return {"question": validated.question, "language": validated.language}

validated_chain = RunnableLambda(validate_input) | prompt | llm
```

**Limitation:** Schema introspection is best-effort. A `RunnableLambda` wrapping an untyped function reports `Any` for its types. Adding Python type annotations to the wrapped function improves schema inference.
