# Quiz: Multi-Agent Systems

18 multiple-choice questions covering communication patterns, supervisor architecture, CrewAI, and AutoGen.
Each question has four options (A–D). Answers and explanations are at the bottom.

---

## Questions

**Q1.** What is the fundamental motivation for building multi-agent systems rather than using a single powerful agent?

A) LLMs have a hard limit of one tool call per response  
B) Specialised agents can be individually optimised, parallelised, and independently maintained — outperforming a single generalised agent on complex multi-step tasks  
C) Multi-agent systems are always cheaper because each agent uses a smaller model  
D) Regulatory requirements mandate that AI systems be distributed across multiple processes  

---

**Q2.** In the supervisor pattern, what is the supervisor agent's primary role?

A) Executing all tool calls on behalf of the specialist agents  
B) Breaking down the task, routing subtasks to the appropriate specialist agents, collecting their results, and synthesising the final response  
C) Monitoring the specialist agents for errors and restarting them on failure  
D) Enforcing a maximum number of tokens each specialist agent can consume  

---

**Q3.** In LangGraph's multi-agent supervisor implementation, how do specialist agents typically communicate their results back to the supervisor?

A) They write results to a shared global variable  
B) They append messages to a shared state graph, which the supervisor reads on the next step  
C) They return values via synchronous function calls  
D) They publish events to an external message queue  

---

**Q4.** What is the key difference between a "network" (peer-to-peer) multi-agent topology and a "hierarchical" (supervisor) topology?

A) In a network topology, agents run on different machines; in hierarchical, they run on the same machine  
B) In a network topology, any agent can communicate with any other agent directly; in hierarchical, communication flows through a supervisor that coordinates the work  
C) Network topologies are stateless; hierarchical topologies maintain state  
D) Network topologies use message queues; hierarchical topologies use shared memory  

---

**Q5.** What is the "handoff" pattern in multi-agent systems?

A) An agent passes its current task to a human operator for manual completion  
B) An agent delegates control to another agent by returning a special instruction that causes the orchestrator to route the next step to the specified agent  
C) One agent copies its system prompt to another agent to transfer its capabilities  
D) The completion of one agent's task automatically triggers the next agent in a fixed pipeline  

---

**Q6.** In CrewAI, what is the difference between a "task" and an "agent"?

A) A "task" is a Python function; an "agent" is an LLM configuration  
B) A "task" describes a specific piece of work with context, tools, and expected output; an "agent" is an autonomous entity with a role, goal, and backstory that executes tasks  
C) Tasks are sequential; agents can be parallel  
D) "Agent" and "task" are synonymous in CrewAI  

---

**Q7.** CrewAI supports two process types: `Process.sequential` and `Process.hierarchical`. What is the difference?

A) Sequential processes run tasks in parallel; hierarchical processes run them one at a time  
B) In sequential processes, tasks run in the order they are defined, with each task receiving the output of the previous; in hierarchical processes, a manager agent dynamically routes tasks to the most appropriate worker agent  
C) Sequential processes use a single LLM; hierarchical processes use multiple LLMs  
D) Hierarchical processes require human approval between each task; sequential processes do not  

---

**Q8.** In Microsoft AutoGen, what is the `AssistantAgent`'s relationship to the `UserProxyAgent`?

A) `AssistantAgent` generates code and plans; `UserProxyAgent` executes code, validates outputs, and may request human input — the two communicate through a conversation loop  
B) `UserProxyAgent` generates the prompts; `AssistantAgent` executes them  
C) Both agents are identical; they differ only in name  
D) `AssistantAgent` is the LLM; `UserProxyAgent` is the tool executor — they cannot communicate with each other directly  

---

**Q9.** AutoGen supports a `GroupChat` pattern. What problem does it solve compared to two-agent conversation?

A) It allows more than two agents to participate in a shared conversation, with a `GroupChatManager` moderating turn-taking and selecting the next speaker  
B) It adds encryption to the conversation between agents  
C) It prevents agents from repeating previous responses  
D) It enables agents on different machines to communicate  

---

**Q10.** What is the main risk of the "fully autonomous" multi-agent pattern where agents can delegate to each other without human oversight?

A) Agents may run out of context window space  
B) Agents can loop indefinitely, make compounding errors, or take irreversible actions before a human can intervene — particularly dangerous when write/action tools are available  
C) The system cannot scale beyond 5 agents without performance degradation  
D) LLM providers charge more for multi-agent architectures  

---

**Q11.** What is "agent state isolation" and why does it matter in multi-agent systems?

A) Each agent has its own encryption key for inter-agent communication  
B) Each agent maintains its own private context and memory; agents only share information explicitly through structured handoffs, preventing one agent's errors or injected content from polluting other agents' reasoning  
C) Agents are isolated to their own LLM provider to avoid rate limits  
D) Agent logs are stored in separate databases for compliance reasons  

---

**Q12.** In LangGraph multi-agent systems, what is the purpose of using subgraphs for each specialist agent rather than all nodes in one flat graph?

A) Subgraphs automatically get more LLM context than top-level nodes  
B) Specialist subgraphs encapsulate their own state, enable independent testing and deployment, and can be reused across multiple parent graphs  
C) Subgraphs execute faster because they bypass the main graph's event loop  
D) Subgraphs are required for any graph with more than 10 nodes  

---

**Q13.** What is "chain-of-agents" and how does it differ from supervisor-worker?

A) Chain-of-agents is identical to supervisor-worker  
B) In chain-of-agents, each agent processes the output of the previous agent in a pipeline (A → B → C → result); in supervisor-worker, a supervisor dynamically routes to any worker based on the task  
C) Chain-of-agents uses sequential tool calls; supervisor-worker uses parallel ones  
D) Chain-of-agents requires all agents to use the same LLM; supervisor-worker allows different models  

---

**Q14.** How do multi-agent systems handle disagreement between two specialist agents that produce conflicting results?

A) The result with more tokens is always preferred  
B) The framework automatically picks the first result  
C) Design patterns include: routing to a judge/arbitrator agent, returning both results to the user, requiring consensus before proceeding, or escalating to a human reviewer  
D) Conflicting results always indicate a bug in the agent implementation  

---

**Q15.** In CrewAI, what does the `memory=True` flag enable for an agent?

A) The agent retains conversation context within a single task  
B) The agent can access short-term (within-run), long-term (across-run), and entity memory, enabling it to remember facts from previous crew executions  
C) The agent stores its outputs to disk for audit purposes  
D) The agent caches all tool call results to avoid redundant API calls  

---

**Q16.** What is the "oracle agent" anti-pattern in multi-agent systems?

A) An agent that uses a database to answer all questions without involving an LLM  
B) A single centralised agent that all other agents must consult for every decision, creating a bottleneck that defeats the purpose of distributing work across specialists  
C) An agent that accesses external APIs directly without user permission  
D) An agent that generates predictions about future user behaviour  

---

**Q17.** You are building a multi-agent system for financial research. Each agent produces an intermediate analysis. How would you design a robust mechanism to verify that one agent's output is correct before passing it to the next?

A) Trust each agent's output — LLMs are accurate enough that verification is unnecessary overhead  
B) Use a dedicated verifier/critic agent that reviews the output against the original data sources and flags inconsistencies before the result is passed downstream  
C) Have each agent run twice and compare the two outputs  
D) Set the temperature to 0 on all agents — this guarantees correct output  

---

**Q18.** What is the difference between "tool-calling agents" and "conversational agents" in the context of multi-agent architectures?

A) Tool-calling agents communicate by invoking tools; conversational agents communicate by passing messages — the distinction determines how inter-agent communication is implemented in frameworks like AutoGen and LangGraph  
B) Tool-calling agents can only call external APIs; conversational agents only call LLMs  
C) Conversational agents have memory; tool-calling agents do not  
D) Tool-calling agents require GPT-4; conversational agents work with any model  

---

## Answers

**A1. B** — Specialisation, parallelism, and independent maintenance are the core motivations. A specialist coder agent can be fine-tuned on code tasks; a specialist researcher can be optimised for information retrieval. Together they outperform a single agent that must do everything at average quality.
- A is wrong: LLMs can make multiple tool calls in a single response.
- C is wrong: multi-agent systems can be more expensive because each agent invocation has its own token cost.
- D is wrong: there are no such regulatory requirements.

**A2. B** — The supervisor's job is task decomposition, routing, result collection, and synthesis — it is the orchestrator of the multi-agent workflow.
- A is wrong: tool execution happens in each specialist agent's context.
- C is wrong: error monitoring and restart logic is typically handled by the orchestration framework, not the supervisor LLM.
- D is wrong: token budgets are an infrastructure concern, not the supervisor's LLM-level role.

**A3. B** — In LangGraph, the shared `AgentState` is the communication medium. Each specialist appends its results (as messages or other state fields), and the supervisor node reads the latest state to determine the next step.
- A is wrong: shared global variables are not the LangGraph pattern and would not be safe for concurrent agents.
- C is wrong: synchronous function calls describe non-agentic programming; agents communicate through state.
- D is wrong: external message queues are a valid pattern in some architectures but not LangGraph's default.

**A4. B** — In a network (peer-to-peer) topology, agents can directly address and invoke each other. In a hierarchical topology, a supervisor mediates all communication, giving it visibility and control over the workflow.
- A is wrong: topology refers to communication patterns, not physical machine distribution.
- C is wrong: both topologies can be stateful.
- D is wrong: the communication mechanism (queues vs. shared memory) is an implementation detail, not the defining characteristic of the topology.

**A5. B** — A handoff is when an agent explicitly routes control to another agent. In LangGraph this is implemented by routing to the target agent's subgraph; in AutoGen, one agent transfers the conversation to another.
- A is wrong: transferring to a human is "escalation" or "human-in-the-loop," not a handoff.
- C is wrong: copying system prompts between agents is not what handoff means.
- D is wrong: a fixed pipeline is sequential chaining, not a dynamic handoff.

**A6. B** — In CrewAI, an `Agent` has a role, goal, backstory, and tools — it represents who does the work. A `Task` specifies what work needs to be done: the description, context, expected output, and which agent to assign it to.
- A is wrong: neither is purely a Python function or config object.
- C is wrong: sequentiality/parallelism is a process-level property, not what distinguishes agents from tasks.
- D is wrong: they are clearly different abstractions.

**A7. B** — In `Process.sequential`, tasks execute in the order listed, with each getting the previous task's output as context. In `Process.hierarchical`, a manager LLM dynamically assigns tasks to the most suitable agent rather than following a fixed order.
- A is wrong: the descriptions are reversed.
- C is wrong: both process types can use multiple LLMs.
- D is wrong: human approval is a separate concern from process type.

**A8. A** — This is the canonical AutoGen two-agent pattern: `AssistantAgent` reasons and generates code/plans; `UserProxyAgent` executes code in a sandbox, checks results, and loops back to the assistant with the output. The human can intervene through the `UserProxyAgent`.
- B is wrong: the roles are reversed.
- C is wrong: they have different default configurations and behaviours.
- D is wrong: they communicate through AutoGen's conversation mechanism.

**A9. A** — `GroupChat` enables N-way conversations between multiple agents. The `GroupChatManager` uses the current conversation context and configured speaker selection strategy to decide which agent speaks next.
- B is wrong: GroupChat does not add encryption.
- C is wrong: preventing repeated responses is a separate concern (handled by `max_consecutive_auto_reply`).
- D is wrong: network distribution is a separate infrastructure concern.

**A10. B** — Without human oversight, agents can enter feedback loops (Agent A → Agent B → Agent A ...), each step amplifying errors. With access to write tools (send emails, execute code, place orders), mistakes can have real-world consequences before anyone notices.
- A is wrong: context window limits are a concern but not the primary risk of full autonomy.
- C is wrong: there is no hard performance limit at 5 agents.
- D is wrong: LLM providers do not charge differently for multi-agent patterns.

**A11. B** — State isolation ensures that if one agent is compromised by prompt injection or makes an incorrect inference, that contamination does not automatically propagate to other agents. Agents share information only through explicit, structured outputs.
- A is wrong: encryption is not what agent state isolation means.
- C is wrong: rate limit management is an infrastructure concern, not state isolation.
- D is wrong: log isolation is a compliance concern, not state isolation.

**A12. B** — Subgraphs provide encapsulation, making each specialist independently testable. They can be versioned and deployed independently. They can be reused as nodes in multiple different parent graphs without code duplication.
- A is wrong: subgraphs do not get extra LLM context automatically.
- C is wrong: there is no event loop bypass for subgraphs.
- D is wrong: there is no node count threshold that requires subgraphs.

**A13. B** — Chain-of-agents is a pipeline: Agent A processes input and passes its output to Agent B, which passes to Agent C. The sequence is fixed. Supervisor-worker is dynamic: the supervisor routes to different workers based on the task requirements.
- A is wrong: they are distinct patterns.
- C is wrong: both can use sequential or parallel tool calls within each agent.
- D is wrong: both patterns are model-agnostic.

**A14. C** — There are several valid design patterns for conflict resolution: a judge agent that evaluates both outputs, presenting both to the user, requiring n-of-m consensus, or escalating to a human. The right choice depends on the stakes and the task.
- A is wrong: length is not a quality signal.
- B is wrong: arbitrary first-result selection ignores quality.
- D is wrong: conflicting results can arise from genuine ambiguity in the task, not necessarily bugs.

**A15. B** — With `memory=True`, CrewAI gives agents access to a multi-tier memory system: short-term (within the current execution), long-term (stored in a vector DB across executions), and entity memory (facts about specific named entities). This allows the crew to improve over time.
- A is wrong: within-task context is always present; `memory=True` specifically adds persistence across executions.
- C is wrong: output storage for audit is a logging concern.
- D is wrong: tool call caching is a separate optimisation, not what `memory=True` enables.

**A16. B** — The oracle anti-pattern creates a single point of contention: all agents wait for the oracle, the oracle becomes a bottleneck, and the system loses the parallelism and specialisation benefits of a multi-agent design.
- A is wrong: using a database is not inherently an anti-pattern.
- C is wrong: unauthorised API access is a security issue, not an architectural anti-pattern called "oracle."
- D is wrong: predictive agents are a legitimate design pattern.

**A17. B** — A dedicated critic/verifier agent is the standard pattern. It receives the upstream agent's output along with the original data and is prompted to fact-check, identify inconsistencies, and flag errors before the output is used downstream.
- A is wrong: LLMs hallucinate; trust without verification is not appropriate for financial systems.
- C is wrong: running the same agent twice does not improve accuracy reliably — the same errors tend to recur.
- D is wrong: temperature 0 makes outputs deterministic, but deterministic does not mean correct. Hallucinations still occur at temperature 0.

**A18. A** — This distinction defines how agents in a multi-agent system communicate: tool-calling agents use tool invocations to delegate to other agents (as in LangGraph's handoff pattern); conversational agents use message-passing in a shared conversation (as in AutoGen's GroupChat).
- B is wrong: both types can call external APIs and LLMs.
- C is wrong: memory is orthogonal to this distinction.
- D is wrong: both patterns work with any tool-capable model.
