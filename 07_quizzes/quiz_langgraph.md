# Quiz: LangGraph

20 multiple-choice questions covering StateGraph, nodes, edges, conditional routing, persistence, and human-in-the-loop.
Each question has four options (A–D). Answers and explanations are at the bottom.

---

## Questions

**Q1.** In LangGraph, what is the fundamental unit of computation in a `StateGraph`?

A) A `Runnable` chain  
B) A node — a Python function or callable that receives the current state and returns a partial state update  
C) An `AIMessage` in the message list  
D) An edge between two states  

---

**Q2.** What type must the state of a `StateGraph` be?

A) A Python `dict` or a `TypedDict` subclass  
B) A `BaseModel` Pydantic instance  
C) A plain Python `list`  
D) Any Python object serialisable to JSON  

---

**Q3.** You define `class State(TypedDict): messages: Annotated[list, add_messages]`. What does `add_messages` do?

A) Validates that all items in `messages` are instances of `BaseMessage`  
B) Replaces the messages list with the new value returned by a node  
C) Appends the new messages from a node's output to the existing list, rather than replacing the list  
D) Sorts messages by timestamp before updating  

---

**Q4.** What is the purpose of `START` and `END` in a LangGraph graph?

A) They are special node names used to define the first and last processing steps  
B) `START` is a sentinel that marks the graph's entry point; `END` is a sentinel that terminates execution when a node routes to it  
C) They are imported from `langchain_core` and represent special message types  
D) They are optional — the graph infers the start and end nodes automatically  

---

**Q5.** In `graph.add_conditional_edges(source_node, routing_fn, path_map)`, what must `routing_fn` return?

A) A boolean indicating whether execution should continue  
B) The next node's callable function  
C) A string that is a key in `path_map`, or `END`  
D) A `StateGraph` edge object  

---

**Q6.** What is the difference between a `StateGraph` and a `MessageGraph` in LangGraph?

A) `MessageGraph` is deprecated; `StateGraph` is the only modern option  
B) `StateGraph` uses a typed dict as state; `MessageGraph` uses a list of messages as state (equivalent to `StateGraph` with `Annotated[list, add_messages]` as the only field)  
C) `MessageGraph` supports streaming; `StateGraph` does not  
D) `StateGraph` requires a Pydantic model; `MessageGraph` accepts any dict  

---

**Q7.** You want an agent to loop: call the LLM, execute tools if tool calls are present, call the LLM again, and stop when the LLM produces no tool calls. Which routing function pattern is correct?

A) `lambda state: "tools" if state["messages"][-1].tool_calls else END`  
B) `lambda state: "tools" if len(state["messages"]) < 10 else END`  
C) `lambda state: END if state["messages"][-1].tool_calls else "tools"`  
D) `lambda state: "agent" if state["messages"][-1].content else END`  

---

**Q8.** What happens to a LangGraph graph's state between calls if you do NOT use a checkpointer?

A) The state is saved to a local SQLite database automatically  
B) The state is discarded; each call to `graph.invoke()` starts with a fresh initial state  
C) The state is stored in-memory and persists for the lifetime of the Python process  
D) The state is saved to LangSmith traces  

---

**Q9.** Which of the following correctly sets up a LangGraph checkpointer for persistence?

A) `graph.compile(checkpointer=MemorySaver(), thread_id="session-123")`  
B) `compiled = graph.compile(checkpointer=MemorySaver())` then pass `config={"configurable": {"thread_id": "session-123"}}` to each invocation  
C) `graph.add_memory(MemorySaver())`  
D) `MemorySaver.attach(graph, session_id="session-123")`  

---

**Q10.** What does the `thread_id` in a LangGraph checkpointer config represent?

A) A unique ID for each LLM call within the graph  
B) The Python thread that is executing the graph  
C) A unique identifier for a conversation session — all invocations with the same `thread_id` share the same persisted state  
D) The ID of the LangSmith trace  

---

**Q11.** How do you implement human-in-the-loop interruption in LangGraph so the agent pauses before executing a sensitive tool?

A) Add `raise HumanInterruptException()` inside the tool function  
B) Use `interrupt_before=["tool_node_name"]` in `graph.compile()`  
C) Use a `ConditionalEdge` that routes to a special `HumanApprovalNode`  
D) Set `human_in_the_loop=True` in the `StateGraph` constructor  

---

**Q12.** After a graph is interrupted for human review, how do you resume execution from where it stopped?

A) Call `graph.invoke(initial_state, config={"configurable": {"thread_id": "..."}})`  
B) Call `graph.invoke(None, config={"configurable": {"thread_id": "..."}})` — passing `None` resumes from the checkpoint  
C) Call `graph.resume(thread_id="...")`  
D) Re-run the full graph from scratch with the updated state  

---

**Q13.** What is a subgraph in LangGraph?

A) A subset of nodes within a graph that run in parallel  
B) A compiled `StateGraph` that is used as a node within another `StateGraph`, enabling modular, reusable agent components  
C) A debugging tool that renders a subset of the graph  
D) A reduced version of the graph created by pruning unused nodes  

---

**Q14.** What does `graph.get_state(config)` return?

A) The graph's schema and node definitions  
B) The current (or most recent) checkpoint state for the given `thread_id`  
C) A list of all state transitions since the graph started  
D) The graph's compiled bytecode  

---

**Q15.** In LangGraph, what is the purpose of the `Annotated[list, operator.add]` reducer on a state field?

A) It validates that the list contains only integers  
B) It defines how concurrent updates to that field are merged — specifically, it concatenates the lists from multiple nodes  
C) It sorts the list in ascending order after each node update  
D) It limits the list to a maximum length using the `add` constraint  

---

**Q16.** Which streaming mode in LangGraph yields the complete state snapshot after every node execution?

A) `stream_mode="updates"`  
B) `stream_mode="messages"`  
C) `stream_mode="values"`  
D) `stream_mode="debug"`  

---

**Q17.** You have a multi-agent system where a supervisor agent routes tasks to specialist agents. In LangGraph, which pattern best represents this?

A) A single graph with all nodes connected in a line  
B) A supervisor graph node that uses a conditional edge to route to specialist subgraph nodes, with each specialist routing back to the supervisor or END  
C) Multiple independent graphs that share a global state dict  
D) A `RunnableParallel` that runs all specialists concurrently and picks the best output  

---

**Q18.** What is the `command` API in recent LangGraph versions used for?

A) Sending shell commands to the host system from within a graph node  
B) Issuing control flow instructions from within a node — such as routing to a specific node, updating state, and resuming after interrupts — all in one return value  
C) Queuing asynchronous tasks for parallel execution  
D) Registering CLI commands for testing graphs from the terminal  

---

**Q19.** In LangGraph, if two nodes both write to the same state key and a reducer is not specified, what happens?

A) The graph raises a `ReducerConflictError` at compile time  
B) The last write wins — the node that finishes last overwrites earlier updates  
C) Both updates are merged using the default `dict.update()` semantics  
D) LangGraph buffers both updates and applies them in topological order  

---

**Q20.** What is the primary advantage of using `graph.compile(interrupt_before=["node_name"])` over implementing a confirmation step inside the node itself?

A) It is faster because the node is never instantiated  
B) It leverages the checkpointer to save state before the interrupt, enabling the human to inspect, modify, or reject the proposed state before resuming  
C) It prevents the node from accessing network resources during the pause  
D) It automatically sends a notification to LangSmith for human annotation  

---

## Answers

**A1. B** — Nodes are the fundamental computational units. Each node is a callable that takes the current state and returns a dict representing the partial state update to apply.
- A is wrong: a `Runnable` chain can be used as a node, but "a node" is the correct LangGraph term.
- C is wrong: messages are data in the state, not computational units.
- D is wrong: edges define routing, not computation.

**A2. A** — LangGraph state must be a `TypedDict` subclass (or a plain `dict` for untyped use). Pydantic `BaseModel` is also supported in newer versions, but `TypedDict` is the canonical approach.
- B is partially right (Pydantic models are supported), but `TypedDict` is the primary and most common requirement.
- C is wrong: a plain list is only used in the specialised `MessageGraph`.
- D is wrong: JSON serialisability is not the constraint.

**A3. C** — `add_messages` is a reducer that appends new messages to the existing list rather than replacing it. This is the standard pattern for chat agents where each node contributes new messages to a growing history.
- A is wrong: `add_messages` does not validate types.
- B describes the default (no reducer) behaviour.
- D is wrong: no sorting occurs.

**A4. B** — `START` and `END` are special sentinels imported from `langgraph.graph`. Edges FROM `START` define entry points; edges TO `END` terminate execution of that branch.
- A is wrong: they are not processing nodes — no computation happens at `START` or `END`.
- C is wrong: they are not message types.
- D is wrong: the start and end must be declared explicitly via edges.

**A5. C** — `routing_fn` receives the current state and must return a string key that exists in `path_map`, or the sentinel `END`. LangGraph uses the returned string to look up the next node in `path_map`.
- A is wrong: a boolean is not accepted.
- B is wrong: returning a callable is not the expected interface.
- D is wrong: edge objects are not returned from routing functions.

**A6. B** — `MessageGraph` is a convenience wrapper where the entire state is a single `list[BaseMessage]` — equivalent to `StateGraph` with one field annotated with `add_messages`. Note: `MessageGraph` is deprecated as of LangGraph 0.2.x — prefer `StateGraph` with an `add_messages` annotated field. However, the answer B best describes the functional difference.
- A is partially correct (it is deprecated), but the description "only modern option" is too strong — `MessageGraph` still works.
- C is wrong: both support streaming.
- D is wrong: `StateGraph` uses `TypedDict`, not Pydantic (as the primary pattern).

**A7. A** — The routing function checks the last message: if `tool_calls` is populated (the LLM wants to call a tool), route to the `"tools"` node. Otherwise route to `END` (no more tool calls needed).
- B is wrong: basing the condition on message count rather than tool calls is a common mistake — it terminates prematurely or allows unnecessary extra turns.
- C is wrong: the logic is inverted — this goes to END when there ARE tool calls.
- D is wrong: checking `content` does not correctly detect tool call completion.

**A8. B** — Without a checkpointer, state is ephemeral. Each `invoke()` call starts fresh. There is no persistence between calls.
- A is wrong: there is no automatic SQLite persistence without explicit configuration.
- C is wrong: there is no in-process state store by default.
- D is wrong: LangSmith stores traces for observability, not resumable state.

**A9. B** — The `thread_id` is not passed to `compile()` — it is passed at invocation time via `config`. `compile(checkpointer=MemorySaver())` creates the compiled graph with checkpointing capability, and the `thread_id` in `config` selects which conversation's state to load/save.
- A is wrong: `thread_id` is not a parameter of `compile()`.
- C is wrong: `add_memory()` is not a real method.
- D is wrong: that is not the correct API.

**A10. C** — `thread_id` is the conversation session identifier. All invocations with the same `thread_id` read from and write to the same checkpoint, enabling multi-turn conversations.
- A is wrong: individual LLM calls do not get thread IDs.
- B is wrong: Python threading has nothing to do with this.
- D is wrong: LangSmith trace IDs are separate.

**A11. B** — `interrupt_before=["tool_node_name"]` in `graph.compile()` causes the graph to pause before executing the named node, save its state to the checkpointer, and return control to the caller for human review.
- A is wrong: raising an exception would terminate the graph, not pause it.
- C is wrong: a `HumanApprovalNode` is a valid alternative pattern, but it is not as clean as the built-in `interrupt_before`.
- D is wrong: there is no `human_in_the_loop` constructor parameter.

**A12. B** — Resuming is done by invoking with `None` as the input and the same `thread_id` in config. LangGraph detects the interrupted checkpoint and resumes from that point.
- A is wrong: passing the initial state starts a new run over the saved state, not a resume.
- C is wrong: `graph.resume()` is not a real method.
- D is wrong: re-running from scratch defeats the purpose of checkpointing.

**A13. B** — A subgraph is a compiled `StateGraph` used as a node in a parent graph. This enables modular design: you can build a specialist agent as an independent graph and compose it into a supervisor graph.
- A is wrong: parallel execution uses `RunnableParallel` or concurrent edge patterns, not subgraphs.
- C is wrong: subgraphs are not a debugging tool.
- D is wrong: pruning is not what subgraphs do.

**A14. B** — `graph.get_state(config)` returns a `StateSnapshot` containing the most recent checkpoint state for the specified `thread_id`. Used for human-in-the-loop inspection.
- A is wrong: graph schema is accessed via `graph.get_graph()`.
- C is wrong: state history is accessed via `graph.get_state_history(config)`.
- D is wrong: LangGraph does not compile to bytecode.

**A15. B** — Reducers define merge semantics for concurrent state updates. `operator.add` on a list concatenates the new values from multiple nodes rather than having the last writer win. Essential for fan-out patterns where multiple nodes contribute to the same list.
- A is wrong: `operator.add` does not validate types.
- C is wrong: no sorting occurs.
- D is wrong: `add` does not impose a length limit.

**A16. C** — `stream_mode="values"` yields the complete state snapshot after each node execution. `"updates"` yields only the delta. `"messages"` yields individual message chunks. `"debug"` yields internal execution events.
- A is wrong: `"updates"` yields only the delta, not the full state.
- B is wrong: `"messages"` yields message chunks for token-level streaming.
- D is wrong: `"debug"` yields internal events for development inspection.

**A17. B** — The canonical supervisor pattern in LangGraph: a supervisor node classifies/routes incoming tasks, conditional edges send the task to the appropriate specialist subgraph node, and each specialist routes back to the supervisor (for follow-up) or END (when done).
- A is wrong: a linear chain cannot represent dynamic routing.
- C is wrong: separate graphs with shared global state is not idiomatic LangGraph.
- D is wrong: `RunnableParallel` runs all concurrently and cannot pick between outputs based on task type.

**A18. B** — The `Command` return type (from `langgraph.types`) allows a node to simultaneously specify: the next node to route to (`goto`), updates to apply to the state (`update`), and whether to resume after an interrupt (`resume`). It consolidates control flow and state updates in one return value.
- A is wrong: it has nothing to do with shell commands.
- C is wrong: it does not queue async tasks.
- D is wrong: it is not a CLI registration mechanism.

**A19. B** — Without a reducer, the default behaviour is last-write-wins. If two nodes write to the same key, the update that is applied last (in execution order) wins.
- A is wrong: LangGraph does not raise a compile-time error for missing reducers.
- C is wrong: `dict.update()` semantics describe how dict merging works, but the key question is which value wins — and without a reducer, it is the last writer.
- D is wrong: topological buffering is not the default behaviour.

**A20. B** — `interrupt_before` combined with a checkpointer saves the complete graph state at the interruption point. The human can inspect the state, optionally modify it using `graph.update_state()`, and then resume. This is more powerful than an in-node check, which would not save state and could not support modification before resuming.
- A is wrong: the node is still instantiated during compile — it just does not execute until resumed.
- C is wrong: network access is not related to the interrupt mechanism.
- D is wrong: LangSmith traces are separate; the interrupt mechanism does not automatically route to human annotation queues.
