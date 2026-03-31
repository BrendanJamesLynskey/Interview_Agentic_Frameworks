# Prompts and Output Parsers — Interview Questions

Prompt templates and output parsers are the input and output boundary of every LLM call. Understanding how to structure prompts for consistency, inject dynamic content, and reliably parse structured outputs is essential for building production-grade LLM applications.

---

## Fundamentals

### Q1. What is a `ChatPromptTemplate` and how does it differ from `PromptTemplate`?

**Question:** Explain the difference between `PromptTemplate` and `ChatPromptTemplate`. When would you use each?

**Answer:**

`PromptTemplate` produces a single plain-text string. `ChatPromptTemplate` produces a list of typed messages (`SystemMessage`, `HumanMessage`, `AIMessage`). The distinction matters because modern chat models (GPT-4, Claude, Gemini) use the messages API, not a single text prompt.

```python
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate

# PromptTemplate — single text string (for older completion models)
pt = PromptTemplate.from_template("Tell me about {topic}")
result = pt.invoke({"topic": "Python"})
# result = StringPromptValue(text="Tell me about Python")

# ChatPromptTemplate — structured message list (for chat models)
cpt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant specialising in {domain}."),
    ("human", "Explain {topic} in simple terms."),
])
result = cpt.invoke({"domain": "software engineering", "topic": "closures"})
# result = ChatPromptValue with [SystemMessage(...), HumanMessage(...)]
```

**Practical rule:** Always use `ChatPromptTemplate` when your LLM is a chat model. Use `PromptTemplate` only for older instruct-style models or when composing text for non-LLM steps (e.g., formatting a search query string).

**Template variable syntax:** Both use `{variable_name}` for substitution. Double braces `{{` and `}}` are literal braces (escaping).

---

### Q2. What is `MessagesPlaceholder` and when is it required?

**Question:** Explain `MessagesPlaceholder`. Why can't you just use a string variable for inserting conversation history?

**Answer:**

`MessagesPlaceholder` is a special template element that accepts a **list of `BaseMessage` objects** and inserts them verbatim into the message list at that position. A plain string variable `{history}` would insert a string, which is not a valid message type for chat models.

```python
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    MessagesPlaceholder(variable_name="history"),  # inserts message list here
    ("human", "{question}"),
])

history = [
    HumanMessage(content="What is Python?"),
    AIMessage(content="Python is a high-level programming language."),
]

result = prompt.invoke({
    "history": history,
    "question": "What about JavaScript?"
})
# Produces: [SystemMessage, HumanMessage("What is Python?"),
#            AIMessage("Python is..."), HumanMessage("What about JavaScript?")]
```

**Optional placeholder:** Use `optional=True` to allow the history key to be absent:
```python
MessagesPlaceholder(variable_name="history", optional=True)
```

This is useful when the same prompt template is used for both the first turn (no history) and subsequent turns (with history).

---

### Q3. What are the main output parsers and when would you use each?

**Question:** Compare `StrOutputParser`, `JsonOutputParser`, and `PydanticOutputParser`. What does each parse and what are the failure modes?

**Answer:**

| Parser | Input | Output | Use case |
|--------|-------|--------|----------|
| `StrOutputParser` | `AIMessage` or str | `str` | Any text output; streaming-friendly |
| `JsonOutputParser` | str containing JSON | `dict` | Free-form JSON from the LLM |
| `PydanticOutputParser` | str containing JSON | Pydantic model instance | Structured extraction with validation |

**`StrOutputParser`** — simplest, just extracts `.content` from an `AIMessage`:
```python
from langchain_core.output_parsers import StrOutputParser

parser = StrOutputParser()
chain = prompt | llm | parser
result: str = chain.invoke({"topic": "Python"})
```

**`JsonOutputParser`** — instructs the LLM to output JSON and parses it:
```python
from langchain_core.output_parsers import JsonOutputParser

parser = JsonOutputParser()
# The parser injects format instructions into the prompt
chain = prompt | llm | parser
result: dict = chain.invoke({"topic": "Python"})
```

**Failure mode:** The LLM may include markdown fences (` ```json `). `JsonOutputParser` handles this with regex stripping. If the LLM produces invalid JSON, it raises `OutputParserException`.

**`PydanticOutputParser`** — strongest guarantees via Pydantic validation:
```python
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field

class BookInfo(BaseModel):
    title: str = Field(description="The book's title")
    author: str = Field(description="The author's full name")
    year: int = Field(description="Year of publication")

parser = PydanticOutputParser(pydantic_object=BookInfo)

prompt = ChatPromptTemplate.from_messages([
    ("system", "Extract book information.\n{format_instructions}"),
    ("human", "{text}"),
]).partial(format_instructions=parser.get_format_instructions())

chain = prompt | llm | parser
book: BookInfo = chain.invoke({"text": "Dune was written by Frank Herbert in 1965."})
print(book.title)   # "Dune"
print(book.year)    # 1965
```

**Failure mode:** `PydanticOutputParser` raises `OutputParserException` if validation fails. Always pair with `.with_retry()` or use `with_structured_output()` (see Q6) for production reliability.

---

### Q4. What are few-shot prompt templates and when do they matter?

**Question:** Explain few-shot prompting. How do you implement it using `FewShotChatMessagePromptTemplate`? When does it meaningfully improve output quality?

**Answer:**

Few-shot prompting provides the LLM with example input/output pairs before the actual query, guiding it toward the desired format or reasoning style. It is most effective when:

- The desired output format is non-standard or complex
- The task requires consistent style across many runs
- Zero-shot prompting produces inconsistent results
- You cannot fine-tune the model

```python
from langchain_core.prompts import (
    ChatPromptTemplate,
    FewShotChatMessagePromptTemplate,
)

# 1. Define the per-example prompt structure
example_prompt = ChatPromptTemplate.from_messages([
    ("human", "{input}"),
    ("ai", "{output}"),
])

# 2. Provide examples
examples = [
    {
        "input": "The sky is blue.",
        "output": '{"sentiment": "neutral", "subject": "sky", "attribute": "blue"}'
    },
    {
        "input": "I love this product!",
        "output": '{"sentiment": "positive", "subject": "product", "attribute": "loved"}'
    },
    {
        "input": "This is terrible.",
        "output": '{"sentiment": "negative", "subject": "unspecified", "attribute": "terrible"}'
    },
]

# 3. Compose the few-shot template
few_shot = FewShotChatMessagePromptTemplate(
    example_prompt=example_prompt,
    examples=examples,
)

# 4. Wrap in the full prompt
full_prompt = ChatPromptTemplate.from_messages([
    ("system", "Extract sentiment and key information as JSON."),
    few_shot,
    ("human", "{input}"),
])

chain = full_prompt | llm | JsonOutputParser()
result = chain.invoke({"input": "The movie was surprisingly good."})
```

**Dynamic example selection:** For large example sets, use `SemanticSimilarityExampleSelector` to pick the most relevant examples for each query, avoiding context window waste:

```python
from langchain_community.example_selectors import SemanticSimilarityExampleSelector

selector = SemanticSimilarityExampleSelector.from_examples(
    examples,
    embeddings,
    vectorstore_cls,
    k=3  # select 3 most relevant examples
)

few_shot = FewShotChatMessagePromptTemplate(
    example_selector=selector,
    example_prompt=example_prompt,
)
```

---

### Q5. What format instructions does `PydanticOutputParser.get_format_instructions()` generate?

**Question:** What does `get_format_instructions()` actually produce? What are the limitations of this approach?

**Answer:**

`get_format_instructions()` generates a text string instructing the LLM to produce JSON matching the Pydantic model's schema. It includes the JSON schema of the model and explicit instructions to output only valid JSON:

```python
from pydantic import BaseModel, Field
from langchain_core.output_parsers import PydanticOutputParser

class Person(BaseModel):
    name: str = Field(description="Full name of the person")
    age: int = Field(description="Age in years")
    occupation: str = Field(description="Current job title")

parser = PydanticOutputParser(pydantic_object=Person)
print(parser.get_format_instructions())
```

Output (approximately):
```
The output should be formatted as a JSON instance that conforms to the JSON schema below.

As an example, for the schema {"properties": {"foo": {"title": "Foo", "description": "a list of strings", "type": "array", "items": {"type": "string"}}}, "required": ["foo"]}
the object {"foo": ["bar", "baz"]} is a well-formatted instance of the schema. The object {"properties": {"foo": ["bar", "baz"]}} is not well-formatted.

Here is the output schema:
{"properties": {"name": {"description": "Full name...", "title": "Name", "type": "string"}, ...}, "required": ["name", "age", "occupation"]}
```

**Limitations:**
1. **Reliability:** The LLM may still produce invalid JSON, especially with complex nested schemas. This approach relies on in-context instruction following rather than constrained decoding.
2. **Context window consumption:** The schema and instructions consume tokens. For large schemas, this is significant.
3. **Not universally reliable:** Weaker models (small open-source LLMs) may ignore the instructions entirely.
4. **Better alternative:** `with_structured_output()` (see Q6) uses the model's native tool-calling or JSON mode for higher reliability with no format instruction overhead.

---

## Intermediate

### Q6. How does `.with_structured_output()` work and when should you use it over `PydanticOutputParser`?

**Question:** Explain `with_structured_output()`. What are the underlying mechanisms and when does it fail?

**Answer:**

`with_structured_output()` binds a schema to the LLM and uses the model's **native structured output capability** (tool calling or JSON mode) rather than post-hoc text parsing:

```python
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI

class ExtractedData(BaseModel):
    company_name: str = Field(description="Name of the company")
    revenue: float = Field(description="Annual revenue in USD millions")
    founded_year: int = Field(description="Year the company was founded")

llm = ChatOpenAI(model="gpt-4o")

# Binds the schema — the LLM must produce structured output matching it
structured_llm = llm.with_structured_output(ExtractedData)

result: ExtractedData = structured_llm.invoke(
    "OpenAI was founded in 2015 and reported $1.6B revenue in 2023."
)
print(result.company_name)    # "OpenAI"
print(result.founded_year)    # 2015
```

**Underlying mechanisms (in order of preference):**

1. **Tool calling (default for OpenAI, Anthropic, Gemini):** The schema is converted to a tool definition. The LLM is instructed to call this tool. The response is a structured tool call, not free text. Most reliable method.

2. **JSON mode:** Some models support `response_format={"type": "json_object"}`. The LLM is instructed to output valid JSON. Less reliable than tool calling as it does not enforce the exact schema.

3. **Text parsing fallback:** Same as `PydanticOutputParser` — used when the model does not support tool calling or JSON mode.

```python
# Force a specific method
structured_llm = llm.with_structured_output(ExtractedData, method="json_mode")
```

**`include_raw=True` for debugging:**
```python
structured_llm = llm.with_structured_output(ExtractedData, include_raw=True)
result = structured_llm.invoke("Extract from: ...")
# result = {"raw": AIMessage(...), "parsed": ExtractedData(...), "parsing_error": None}
```

**When `with_structured_output()` fails:**
- The model does not support tool calling (use `PydanticOutputParser` as fallback)
- The schema is too complex or contains Python-specific types that do not serialise to JSON Schema
- The LLM refuses to use tool calling for certain content types

**Summary comparison:**

| Feature | `PydanticOutputParser` | `with_structured_output()` |
|---------|----------------------|--------------------------|
| Mechanism | Text → JSON parsing | Native tool calling / JSON mode |
| Reliability | Moderate | High |
| Streaming | Full text streaming | No (waits for complete JSON) |
| Context overhead | High (schema in prompt) | Low |
| Model requirement | Any | Tool-calling capable |

---

### Q7. How do you build a prompt that injects retrieved documents for RAG?

**Question:** Show how to construct a RAG prompt template that correctly formats a list of retrieved documents and includes the user question. What are the design considerations?

**Answer:**

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document

# System message establishes the grounding instruction
RAG_SYSTEM = """You are an assistant for question-answering tasks.
Use ONLY the following pieces of retrieved context to answer the question.
If you don't know the answer based on the context, say so.
Do not make up information.

Context:
{context}"""

rag_prompt = ChatPromptTemplate.from_messages([
    ("system", RAG_SYSTEM),
    ("human", "{question}"),
])

def format_docs(docs: list[Document]) -> str:
    """Format retrieved documents with source metadata."""
    formatted = []
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source", "unknown")
        formatted.append(f"[{i}] Source: {source}\n{doc.page_content}")
    return "\n\n".join(formatted)

# Wire into a RAG chain
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

rag_chain = (
    RunnablePassthrough.assign(
        context=lambda x: format_docs(retriever.invoke(x["question"]))
    )
    | rag_prompt
    | llm
    | StrOutputParser()
)

answer = rag_chain.invoke({"question": "What is LCEL?"})
```

**Design considerations:**

1. **Document numbering:** Numbering documents (`[1]`, `[2]`) enables the LLM to cite sources. Ask for citations explicitly in the system message.
2. **Source metadata:** Including the source URL or document title improves answer quality and traceability.
3. **Context length:** Monitor total context length. For many/long documents, truncate or use `MMR` (maximum marginal relevance) retrieval for diversity.
4. **Hallucination prevention:** "Use ONLY the provided context" is a well-established instruction pattern. Without it, models will supplement with parametric knowledge.
5. **Chunk separator:** Use a clear delimiter between documents so the model understands boundaries.

---

### Q8. How do you partially fill a prompt template?

**Question:** What is `prompt.partial()` and when is it useful?

**Answer:**

`partial()` pre-fills one or more template variables with fixed values, returning a new prompt template with fewer required variables. This is useful when some variables are known at application startup while others are known only at request time:

```python
from langchain_core.prompts import ChatPromptTemplate
from datetime import date

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Today's date is {date}. Language: {language}."),
    ("human", "{question}"),
])

# Pre-fill date and language at startup
runtime_prompt = prompt.partial(
    date=str(date.today()),
    language="English"
)

# Now only {question} is required at invocation time
chain = runtime_prompt | llm | StrOutputParser()
answer = chain.invoke({"question": "What happened this week?"})
```

**Callable partials:** The value can be a callable, evaluated at invocation time:
```python
from datetime import date

# date is evaluated fresh on every invoke call
prompt_with_live_date = prompt.partial(date=lambda: str(date.today()))
```

**Common use case:** Injecting format instructions from an output parser:
```python
parser = PydanticOutputParser(pydantic_object=MyModel)

prompt = ChatPromptTemplate.from_messages([
    ("system", "Extract information.\n{format_instructions}"),
    ("human", "{text}"),
]).partial(format_instructions=parser.get_format_instructions())

# Callers only provide {text}
chain = prompt | llm | parser
```

---

### Q9. How do you handle output parser failures gracefully?

**Question:** Your output parser occasionally fails because the LLM produces malformed JSON. What strategies exist to handle this in production?

**Answer:**

Several strategies address output parser failures at different levels:

**1. `OutputFixingParser` — ask the LLM to fix its own output:**
```python
from langchain.output_parsers import OutputFixingParser
from langchain_core.output_parsers import PydanticOutputParser

base_parser = PydanticOutputParser(pydantic_object=MyModel)

# Wraps the parser; on failure, calls the LLM again with the error and bad output
fixing_parser = OutputFixingParser.from_llm(parser=base_parser, llm=llm)

chain = prompt | llm | fixing_parser
```

**2. `RetryOutputParser` — retry the full LLM call with the error context:**
```python
from langchain.output_parsers import RetryOutputParser

retry_parser = RetryOutputParser.from_llm(parser=base_parser, llm=llm, max_retries=3)
# Retries the entire prompt+parse loop with error feedback
```

**3. `.with_retry()` on the chain — brute-force retry:**
```python
chain = (prompt | llm | base_parser).with_retry(
    retry_if_exception_type=(Exception,),
    stop_after_attempt=3
)
```

**4. Use `with_structured_output()` instead:**
The most robust solution is to avoid text-based output parsing entirely. Native tool calling from `with_structured_output()` eliminates most parsing failures.

**5. Fallback to a default value:**
```python
from langchain_core.runnables import RunnableLambda

def safe_parse(text: str) -> dict:
    try:
        return base_parser.parse(text)
    except Exception:
        return {"error": True, "raw": text}

chain = prompt | llm | StrOutputParser() | RunnableLambda(safe_parse)
```

**Production recommendation:** Use `with_structured_output()` as the primary approach. For models that do not support it, use `PydanticOutputParser` with `OutputFixingParser` as a fallback, and log parsing failures for monitoring.

---

## Advanced

### Q10. How do you implement a dynamic system prompt that adapts based on user context?

**Question:** You need a system prompt that changes its instructions based on the user's subscription tier and language preference, both resolved at runtime. Show the implementation.

**Answer:**

```python
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.messages import BaseMessage
from typing import Literal

TIER_INSTRUCTIONS = {
    "free": "Provide concise answers. Direct the user to documentation for detailed queries.",
    "pro": "Provide detailed, comprehensive answers with code examples where relevant.",
    "enterprise": "Provide detailed answers with enterprise architecture considerations, security notes, and scalability guidance.",
}

def build_system_prompt(context: dict) -> str:
    tier = context.get("tier", "free")
    language = context.get("language", "English")
    tier_instruction = TIER_INSTRUCTIONS.get(tier, TIER_INSTRUCTIONS["free"])
    return (
        f"You are a helpful assistant. {tier_instruction} "
        f"Always respond in {language}."
    )

def build_messages(context: dict) -> list[BaseMessage]:
    """Construct the full message list dynamically."""
    from langchain_core.messages import SystemMessage, HumanMessage
    system_content = build_system_prompt(context)
    messages = [SystemMessage(content=system_content)]
    messages.extend(context.get("history", []))
    messages.append(HumanMessage(content=context["question"]))
    return messages

from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser

llm = ChatOpenAI(model="gpt-4o-mini")

dynamic_chain = (
    RunnableLambda(build_messages)
    | llm
    | StrOutputParser()
)

result = dynamic_chain.invoke({
    "question": "How do I use async/await in Python?",
    "tier": "pro",
    "language": "English",
    "history": [],
})
```

**Why `RunnableLambda` rather than `ChatPromptTemplate`:** When the system prompt requires non-trivial Python logic (lookups, conditionals, database queries), a function is more flexible than a template. The trade-off is losing automatic schema introspection for the `system` field.

---

### Q11. How do structured outputs work with complex nested Pydantic models?

**Question:** Show how to extract a complex nested data structure from text using `with_structured_output()`. What are the limitations with deeply nested schemas?

**Answer:**

```python
from pydantic import BaseModel, Field
from typing import Optional
from langchain_openai import ChatOpenAI

class Address(BaseModel):
    street: str
    city: str
    country: str
    postal_code: Optional[str] = None

class ContactInfo(BaseModel):
    email: Optional[str] = None
    phone: Optional[str] = None

class Person(BaseModel):
    full_name: str = Field(description="Full legal name")
    age: Optional[int] = Field(default=None, description="Age in years if mentioned")
    address: Optional[Address] = Field(default=None, description="Physical address if mentioned")
    contact: Optional[ContactInfo] = Field(default=None, description="Contact information if mentioned")
    skills: list[str] = Field(default_factory=list, description="List of professional skills")

llm = ChatOpenAI(model="gpt-4o")
structured_llm = llm.with_structured_output(Person)

text = """
John Smith, 34, lives at 123 Main St, Boston, MA 02101, USA.
He can be reached at john@example.com or +1-555-0100.
He is skilled in Python, machine learning, and distributed systems.
"""

person: Person = structured_llm.invoke(f"Extract person information from: {text}")
print(person.full_name)         # "John Smith"
print(person.address.city)      # "Boston"
print(person.skills)            # ["Python", "machine learning", "distributed systems"]
```

**Limitations with nested schemas:**

1. **JSON Schema depth:** OpenAI's tool calling has a maximum schema depth. Schemas with more than ~5 levels of nesting may fail or be silently truncated.

2. **Optional fields with no defaults:** The LLM may omit optional fields or set them to `null`. Always use `Optional[T]` with `default=None` for genuinely optional information.

3. **List of complex objects:** Extracting `list[Address]` is generally reliable, but lists of deeply nested objects increase the risk of schema validation failures.

4. **Recursive schemas:** Pydantic models that reference themselves (tree structures) are not supported by `with_structured_output()` because they cannot be serialised to a finite JSON Schema.

5. **Union types:** `Union[str, int]` works for simple cases, but complex unions (discriminated unions) may confuse the model. Prefer separate schema paths.

**Mitigation for complex schemas:** Break extraction into multiple steps — extract the outer structure first, then extract nested fields in separate calls. This trades latency for reliability.
