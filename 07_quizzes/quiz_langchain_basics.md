# Quiz: LangChain Fundamentals

20 multiple-choice questions covering LCEL, Runnables, prompts, output parsers, and tools.
Each question has four options (A–D). Answers and explanations are at the bottom.

---

## Questions

**Q1.** What does the `|` operator do when used between two LangChain `Runnable` objects?

A) Performs a bitwise OR on their outputs  
B) Chains them so the output of the left runnable becomes the input of the right  
C) Runs them in parallel and merges outputs  
D) Creates a fallback: if the left runnable fails, use the right  

---

**Q2.** Which of the following is NOT a valid way to invoke a LangChain `Runnable`?

A) `runnable.invoke(input)`  
B) `runnable.stream(input)`  
C) `runnable.execute(input)`  
D) `await runnable.ainvoke(input)`  

---

**Q3.** You write `chain = prompt | llm | StrOutputParser()`. What does `chain.invoke({"topic": "AI"})` return?

A) A `ChatPromptValue` object  
B) An `AIMessage` object  
C) A plain Python string  
D) A list of `AIMessageChunk` objects  

---

**Q4.** What is `RunnablePassthrough` used for?

A) Skipping a runnable if the input is empty  
B) Passing the input through unchanged, often used to preserve original input alongside transformed data  
C) Passing output to a fallback runnable when the primary fails  
D) Streaming results through without buffering  

---

**Q5.** In LCEL, `RunnableParallel({"a": chain_a, "b": chain_b})` will:

A) Run `chain_a` first, pass its output to `chain_b`, and return both  
B) Run `chain_a` and `chain_b` concurrently on the same input and return a dict with both results  
C) Run `chain_a` or `chain_b` depending on which is faster  
D) Return the output of `chain_a` only, with `chain_b` as fallback  

---

**Q6.** You want a `ChatPromptTemplate` where the system message is fixed but the human message uses a variable `{question}`. Which is correct?

A) `ChatPromptTemplate.from_template("{question}")`  
B) `ChatPromptTemplate.from_messages([("system", "You are a helpful assistant."), ("human", "{question}")])`  
C) `PromptTemplate.from_template("{question}") + SystemMessage("You are helpful.")`  
D) `ChatPromptTemplate.from_messages([HumanMessage("{question}")])`  

---

**Q7.** `PydanticOutputParser` requires that you pass `pydantic_object=MyModel`. What does it actually do to the LLM's text output?

A) It calls `MyModel(**json.loads(llm_output))` to validate and deserialise the response  
B) It injects the Pydantic schema into the prompt via `get_format_instructions()` and parses the LLM's text output into a `MyModel` instance  
C) It makes the LLM generate a Python object directly without text parsing  
D) It uses the Pydantic model only for type hints; actual parsing is done by a regex  

---

**Q8.** What is the primary purpose of `with_structured_output()` on a chat model?

A) To stream structured data rather than text tokens  
B) To constrain the LLM to produce output conforming to a given JSON schema or Pydantic model, using provider-native function calling where available  
C) To format the LLM's output as a Markdown table  
D) To cache the output in a structured format for faster subsequent calls  

---

**Q9.** You define a LangChain `@tool` function. Which part of the function most strongly influences whether the LLM calls it correctly?

A) The return type annotation  
B) The function name  
C) The docstring  
D) The argument names  

---

**Q10.** What happens when you call `model.bind_tools(tools)` and then invoke the model?

A) The tools are executed automatically and their results are injected into the response  
B) The model may return an `AIMessage` with `tool_calls` populated; the caller is responsible for executing those tools and passing results back  
C) The tools are appended as examples in the system prompt  
D) Each tool is called in sequence before the LLM generates a final response  

---

**Q11.** In a LangChain agent using LCEL, what is the purpose of the `AgentExecutor`?

A) To compile LCEL chains into executable Python bytecode  
B) To run the agent loop: parse the LLM's output into an action, execute the tool, feed the result back, and repeat until the agent produces a final answer  
C) To manage memory between agent invocations  
D) To route requests to different LLM providers based on availability  

---

**Q12.** Which statement about `ChatMessageHistory` and `RunnableWithMessageHistory` is correct?

A) `RunnableWithMessageHistory` automatically persists message history to a database  
B) `RunnableWithMessageHistory` wraps any chain and injects historical messages into the input and saves the new exchange to the history store  
C) `ChatMessageHistory` is required to be backed by Redis or another external store  
D) `RunnableWithMessageHistory` replaces the system prompt with the conversation history  

---

**Q13.** What does `.with_fallbacks([fallback_chain])` do if the primary chain raises an exception?

A) Logs the exception and returns `None`  
B) Retries the primary chain up to 3 times, then calls the fallback  
C) Calls `fallback_chain` with the same original input  
D) Calls `fallback_chain` with the exception as the input  

---

**Q14.** You have a chain `chain = llm | parser`. If `parser` raises a `OutputParserException`, which of the following correctly retries with error context?

A) `chain.with_retry(stop_after_attempt=3)`  
B) `OutputFixingParser.from_llm(parser=parser, llm=llm)`  
C) `chain.with_fallbacks([parser])`  
D) `RetryOutputParser.from_llm(parser=parser, llm=llm)`  

---

**Q15.** What is the `itemgetter` pattern `(lambda x: x["key"])` commonly used for in LCEL chains?

A) Filtering items from a list in the input  
B) Extracting a specific key from a dict input to pass as input to the next runnable  
C) Sorting output items by a key  
D) Validating that a required key is present before proceeding  

---

**Q16.** Which LangChain component is responsible for converting an `AIMessage` with `tool_calls` into actual tool executions and returning `ToolMessage` results?

A) `ToolOutputParser`  
B) `AgentAction`  
C) `ToolNode` (LangGraph) or `AgentExecutor` (legacy)  
D) `ChatMessageHistory`  

---

**Q17.** What is the key difference between `PromptTemplate` and `ChatPromptTemplate`?

A) `PromptTemplate` supports variables; `ChatPromptTemplate` does not  
B) `PromptTemplate` produces a single formatted string; `ChatPromptTemplate` produces a list of `BaseMessage` objects  
C) `ChatPromptTemplate` is for streaming only  
D) `PromptTemplate` is deprecated; `ChatPromptTemplate` should always be used  

---

**Q18.** When using `langchain_core.runnables.RunnableLambda`, which of the following is true?

A) It only accepts synchronous functions; async functions require `RunnableAsync`  
B) It wraps any callable (sync or async) as a `Runnable`, enabling it to be composed in LCEL chains  
C) It executes its function in a separate thread pool to avoid blocking the event loop  
D) It caches the output of its function across invocations with the same input  

---

**Q19.** You want to batch 100 LLM calls efficiently. Which method should you prefer?

A) `asyncio.gather(*[chain.ainvoke(inp) for inp in inputs])`  
B) `chain.batch(inputs, config={"max_concurrency": 10})`  
C) `[chain.invoke(inp) for inp in inputs]` in a list comprehension  
D) `chain.stream(inputs)` with `inputs` as a list  

---

**Q20.** What is the difference between `AIMessage.content` and `AIMessage.tool_calls` in a response from a tool-enabled model?

A) `content` contains the text the model generated; `tool_calls` contains a list of tool invocations the model wants to make — they are mutually exclusive  
B) `content` is always empty when `tool_calls` is populated  
C) `content` may contain reasoning text (or be empty) and `tool_calls` is a list of structured tool invocation requests; both can be non-empty simultaneously  
D) `tool_calls` is only populated for Anthropic models, not OpenAI models  

---

## Answers

**A1. B** — The `|` operator in LCEL creates a `RunnableSequence`. The left runnable's output is passed as input to the right runnable. This is purely a chaining operation.
- A is wrong: `|` has nothing to do with bitwise operations.
- C is wrong: parallel execution uses `RunnableParallel`, not `|`.
- D is wrong: fallbacks use `.with_fallbacks()`, not `|`.

**A2. C** — `execute()` is not a method on `Runnable`. The standard interface is `invoke` (sync), `ainvoke` (async), `stream` (sync streaming), `astream` (async streaming), and `batch`.
- A, B, D are all valid `Runnable` methods.

**A3. C** — `StrOutputParser` converts an `AIMessage` to a plain Python `str`. The `|` operator pipes through: prompt → LLM → parser, so the final output is a string.
- A is wrong: `ChatPromptValue` is the output of the prompt template before the LLM.
- B is wrong: that is the output of the LLM before the parser.
- D is wrong: that is what `.stream()` yields, not `.invoke()`.

**A4. B** — `RunnablePassthrough` passes its input to its output unchanged. It is used in `RunnableParallel` to forward the original input alongside a transformed version, e.g., `{"context": retriever, "question": RunnablePassthrough()}`.
- A, C, D describe functionality that does not exist in `RunnablePassthrough`.

**A5. B** — `RunnableParallel` runs all named runnables concurrently on the same input (via threads when using `invoke`, or `asyncio.gather` when using `ainvoke`), and returns a dict with the results.
- A is wrong: that describes a sequential chain.
- C is wrong: `RunnableParallel` always runs all branches regardless of speed.
- D is wrong: that describes a fallback pattern.

**A6. B** — `ChatPromptTemplate.from_messages()` accepts a list of (role, template_string) tuples. The system message is a fixed string; the human message uses the `{question}` variable.
- A is wrong: `from_template` creates a single human message; it doesn't set a system message.
- C is wrong: you cannot add a `SystemMessage` to a `PromptTemplate` with `+`.
- D is wrong: you should not pass a `HumanMessage` instance — you should pass a tuple `("human", "{question}")`.

**A7. B** — `PydanticOutputParser` works in two parts: `get_format_instructions()` injects the schema into the prompt so the LLM knows what JSON to produce, and `parse()` takes the LLM's text output and uses Pydantic to validate and deserialise it.
- A is close but incomplete: it omits the format instructions injection step, which is what makes the output parser work end-to-end.
- C is wrong: LLMs always produce text; object parsing happens in Python.
- D is wrong: Pydantic validation, not regex, is used.

**A8. B** — `with_structured_output()` uses provider-native structured output (OpenAI's JSON mode / tool calling, Anthropic's tool use) to reliably produce output conforming to a schema, and wraps it in a Pydantic model or dict.
- A is wrong: streaming is a separate concern.
- C is wrong: Markdown formatting is not what this method does.
- D is wrong: it has nothing to do with caching.

**A9. C** — The docstring is the primary signal to the LLM about what the tool does, when to use it, and what it returns. The LLM reads the tool description (generated from the docstring) to decide whether to call the tool.
- A is wrong: return type annotations help with parsing but are less visible to the LLM.
- B is wrong: the function name matters but is secondary to the description.
- D is wrong: argument names help with schema but do not drive selection.

**A10. B** — `bind_tools()` attaches tool schemas to the model. The model may return an `AIMessage` with a populated `tool_calls` list. The model does NOT execute the tools — execution is the responsibility of the calling code (ToolNode, AgentExecutor, etc.).
- A is wrong: tools are never executed automatically by the model binding.
- C is wrong: tools are not added to the prompt as examples.
- D is wrong: sequential tool execution is not what happens here.

**A11. B** — `AgentExecutor` implements the agent loop: call the LLM, parse the output into an action, execute the tool, add the result to history, and repeat until the agent produces a `FINISH` action.
- A is wrong: there is no bytecode compilation.
- C is wrong: memory management uses `RunnableWithMessageHistory`.
- D is wrong: provider routing uses `.with_fallbacks()`.

**A12. B** — `RunnableWithMessageHistory` wraps any chain. On each invocation it loads history from the provided store, prepends it to the input, calls the chain, and appends the new exchange to the store.
- A is wrong: persistence depends on the `BaseChatMessageHistory` implementation; in-memory is the default.
- C is wrong: `ChatMessageHistory` is an in-memory implementation by default.
- D is wrong: the system prompt is not replaced.

**A13. C** — When the primary chain raises an exception that matches the `exceptions_to_handle` list (default: any exception), `.with_fallbacks()` calls the first fallback with the same original input.
- A is wrong: exceptions are not swallowed silently.
- B is wrong: `.with_fallbacks()` does not retry; use `.with_retry()` for retries.
- D is wrong: the fallback receives the original input, not the exception.

**A14. D** — `RetryOutputParser` wraps a parser and, on failure, retries the LLM call with the original output and the error context, giving the LLM a chance to fix its response. `OutputFixingParser` (B) does something similar but passes the error to a separate LLM call.
- A is wrong: `.with_retry()` retries the LLM call on exceptions, not output parsing failures.
- B is close — `OutputFixingParser` is also valid but `RetryOutputParser` is the more direct answer for retrying with error context fed back.
- C is wrong: `.with_fallbacks()` is not designed for output parsing retry.

**A15. B** — In LCEL, `(lambda x: x["key"])` (or `itemgetter("key")` from the standard library) is a common pattern to extract one key from a dict and pass it as input to the next runnable in the chain.
- A, C, D describe functionality not associated with this pattern.

**A16. C** — In modern LangGraph-based agents, `ToolNode` receives an `AIMessage` with `tool_calls`, executes the tools, and returns `ToolMessage` objects with results. In legacy `AgentExecutor`, it plays the same role.
- A is wrong: `ToolOutputParser` is not a standard LangChain component.
- B is wrong: `AgentAction` is a data structure, not a component that executes tools.
- D is wrong: `ChatMessageHistory` is for conversation history, not tool execution.

**A17. B** — `PromptTemplate` formats a single string from variables. `ChatPromptTemplate` formats a list of `BaseMessage` objects (system, human, AI), which is the format expected by chat models.
- A is wrong: both support variables.
- C is wrong: neither is restricted to streaming.
- D is wrong: `PromptTemplate` is still used for text-completion models.

**A18. B** — `RunnableLambda` wraps any callable (including `async def` functions) as a `Runnable`, making it composable in LCEL chains with `|`.
- A is wrong: async functions are supported.
- C is wrong: async callables run in the event loop, not a thread pool.
- D is wrong: `RunnableLambda` does not cache results.

**A19. B** — `chain.batch(inputs, config={"max_concurrency": 10})` is the idiomatic LangChain way to batch calls. It manages concurrency efficiently via the `Runnable` interface and respects the `max_concurrency` limit.
- A works but bypasses LangChain's rate-limiting and error-handling infrastructure.
- C is wrong: sequential list comprehension provides no concurrency.
- D is wrong: `stream()` does not accept a list of inputs.

**A20. C** — Both `content` and `tool_calls` can be non-empty simultaneously. The model may produce reasoning text in `content` alongside tool call requests in `tool_calls`. Content is not always empty when tool calls are present.
- A is wrong: they are not mutually exclusive.
- B is wrong: some models (especially with reasoning modes) produce both.
- D is wrong: both OpenAI and Anthropic models populate `tool_calls` in the standardised LangChain message format.
