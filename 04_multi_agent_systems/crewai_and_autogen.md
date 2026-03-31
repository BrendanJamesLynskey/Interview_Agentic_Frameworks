# CrewAI and AutoGen

CrewAI and AutoGen are the two most widely deployed multi-agent frameworks alongside LangGraph. Interviews at companies that have evaluated or adopted these frameworks expect you to understand their core models, strengths, and failure modes — and to compare them critically.

---

## Fundamentals

### Q1. What are the four core concepts in CrewAI and how do they relate to each other?

**Answer:**

CrewAI models multi-agent systems using a work metaphor: a business crew with defined roles completing a project.

**1. Agent**
A configured LLM actor with a specific identity, goal, and optionally a backstory that shapes its behaviour:
```python
from crewai import Agent

researcher = Agent(
    role="Senior Research Analyst",
    goal="Uncover cutting-edge developments in AI",
    backstory="You are an expert researcher with a PhD in Computer Science...",
    tools=[SerperDevTool(), WebsiteSearchTool()],
    llm=ChatOpenAI(model="gpt-4o"),
    verbose=True,
    allow_delegation=False,  # cannot hand off to other agents
    max_iter=10,             # iteration limit
)
```

**2. Task**
A specific piece of work assigned to an Agent, with a defined expected output:
```python
from crewai import Task

research_task = Task(
    description="Research the latest developments in {topic} and compile findings",
    expected_output="A detailed report with key findings, citations, and implications",
    agent=researcher,
    context=[],  # other tasks whose output this task depends on
)
```

**3. Crew**
The collection of Agents and Tasks, with a defined process for execution:
```python
from crewai import Crew, Process

crew = Crew(
    agents=[researcher, writer, editor],
    tasks=[research_task, writing_task, editing_task],
    process=Process.sequential,  # or Process.hierarchical
    verbose=True,
)
result = crew.kickoff(inputs={"topic": "agentic AI"})
```

**4. Tool**
An external capability that Agents can use (web search, code execution, database query). CrewAI integrates with LangChain tools and provides its own tool library.

**Relationship:** A Crew orchestrates Agents, each completing assigned Tasks using their Tools. Tasks can specify dependencies on other tasks via `context`, creating a directed dependency graph.

---

### Q2. What are the two process types in CrewAI and when would you use each?

**Answer:**

**Process.sequential:**
Tasks execute in the order they are defined. Each task's output is automatically passed as context to subsequent tasks.
```
Task 1 (Research) -> Task 2 (Write) -> Task 3 (Edit) -> Result
```
- Simple to reason about
- Output flows naturally from one task to the next
- No dynamic routing — the order is fixed at crew creation time
- Best for: linear workflows where each step clearly feeds the next

**Process.hierarchical:**
A manager agent is automatically created (or explicitly specified) to coordinate the other agents. The manager decides which agent/task to work on next based on the current state.
```
Manager Agent
    |
    +-- assigns Task 1 to Researcher -> reviews output
    +-- assigns Task 2 to Writer -> reviews output
    +-- reassigns Task 2 to Writer (not good enough) -> reviews again
    +-- assigns Task 3 to Editor -> final output
```
- More flexible: manager can reassign tasks, request revisions, or reorder work
- More expensive: manager LLM calls add overhead
- Best for: complex tasks where quality judgement is needed between steps

**Example of when hierarchical is justified:**
A content creation crew where the quality standard for the output is high and the manager needs to validate each step before proceeding. The manager acts as a quality gate, not just a sequencer.

---

### Q3. What is AutoGen's core conversational model and how is it different from CrewAI's?

**Answer:**

**AutoGen** (Microsoft Research) models multi-agent systems as *conversations* between agents. Every interaction is a message exchange — agents are defined by their conversational behaviour (when to respond, what to say, when to terminate).

**Core primitives:**

**ConversableAgent:** The base class. Any agent that can send and receive messages.
```python
from autogen import ConversableAgent

assistant = ConversableAgent(
    name="assistant",
    system_message="You are a helpful AI assistant.",
    llm_config={"config_list": [{"model": "gpt-4o", "api_key": "..."}]},
    human_input_mode="NEVER",   # no human-in-the-loop
    max_consecutive_auto_reply=10,
)

user_proxy = ConversableAgent(
    name="user_proxy",
    human_input_mode="TERMINATE",  # human can intervene or approve termination
    code_execution_config={"work_dir": "workspace"},
)
```

**Two-agent conversation:**
```python
user_proxy.initiate_chat(
    assistant,
    message="Write a Python function to sort a list of dicts by a given key"
)
```

**Key difference from CrewAI:**

| Aspect | CrewAI | AutoGen |
|---|---|---|
| Core model | Roles, tasks, work assignment | Conversations, message passing |
| Coordination | Crew with process (sequential/hierarchical) | Chat patterns (two-agent, group chat) |
| Task definition | Explicit Task objects with expected outputs | Implicit — emerges from conversation |
| Code execution | Tool-based | Built-in code executor (runs Python) |
| Termination | Task completion | Conversation termination condition |
| Human-in-the-loop | Limited | First-class feature (`human_input_mode`) |

---

### Q4. Quiz — Multiple Choice

**In CrewAI's sequential process, Task 3 requires information produced by Task 1. You do NOT list Task 1 in Task 3's `context` field. What happens?**

A) CrewAI raises an error because of the missing dependency declaration
B) Task 3 still receives Task 1's output because sequential tasks automatically pass all previous outputs forward
C) Task 3 receives only Task 2's output (its immediate predecessor) and has no access to Task 1's output
D) The crew skips Task 3 and goes directly to the next task

**Correct answer: B**

In CrewAI's sequential process, each task receives the accumulated context of all previous task outputs as part of its execution context — not just the immediately preceding task. The `context` parameter is used to specify explicit dependencies in non-sequential processes or when you want to be explicit about which outputs a task needs.

- C would be true in a strict pipeline where only the immediate predecessor's output is passed, but CrewAI's sequential process accumulates all previous outputs.
- A is wrong: CrewAI does not validate task dependencies at crew creation time.
- D has no basis in CrewAI's behaviour.

---

## Intermediate

### Q5. Explain AutoGen's GroupChat pattern. How does it differ from a two-agent conversation?

**Answer:**

**Two-agent conversation:**
Two agents talk to each other directly. One initiates, the other responds, and they alternate until a termination condition is met. Simple but limited to two participants.

**GroupChat:**
Multiple agents participate in a shared conversation. A `GroupChatManager` (an LLM-powered moderator) decides which agent speaks next.

```python
from autogen import GroupChat, GroupChatManager

researcher = ConversableAgent(name="researcher", ...)
writer = ConversableAgent(name="writer", ...)
critic = ConversableAgent(name="critic", ...)

group_chat = GroupChat(
    agents=[researcher, writer, critic],
    messages=[],
    max_round=12,           # maximum conversation turns
    speaker_selection_method="auto",  # LLM decides next speaker
    # alternatives: "round_robin", "random", or a custom callable
)

manager = GroupChatManager(
    groupchat=group_chat,
    llm_config=llm_config,
)

user_proxy.initiate_chat(manager, message="Research and write about quantum computing")
```

**Speaker selection methods:**
- `"auto"`: GroupChatManager LLM decides based on conversation history — most flexible but adds LLM overhead
- `"round_robin"`: each agent speaks once per round in order — predictable but ignores context
- `"random"`: random selection — rarely useful in practice
- `Callable`: custom function that takes the group chat state and returns the next agent — enables domain-specific routing

**When GroupChat shines:**
- Debate or critique patterns (writer produces, critic critiques, writer revises)
- Brainstorming (multiple agents contribute different perspectives)
- Peer review (all agents review a draft, manager synthesises)

**GroupChat failure modes:**
- Agents "talk past each other" if the manager fails to route to the most relevant agent
- Conversations can loop indefinitely if no agent asserts termination
- `max_round` is a hard stop but may truncate before the task is done

---

### Q6. Compare CrewAI and AutoGen on code execution capabilities. Which is more suited to an AI coding assistant?

**Answer:**

**CrewAI code execution:**
- Code execution is implemented via tools (e.g., a PythonREPLTool from LangChain)
- Agents call the tool explicitly as part of their task completion
- No built-in sandboxed execution environment — developer sets up the tool environment
- Security is the developer's responsibility

```python
from langchain.tools import PythonREPLTool

coder = Agent(
    role="Python Developer",
    tools=[PythonREPLTool()],
    ...
)
```

**AutoGen code execution:**
- First-class built-in feature, not an afterthought
- `UserProxyAgent` can be configured to execute code blocks in LLM responses automatically
- Supports multiple execution backends: local, Docker (sandboxed), remote
- Code execution results are automatically fed back into the conversation for the LLM to reason about
- Human-in-the-loop: `ALWAYS` mode requires human approval before executing code

```python
user_proxy = ConversableAgent(
    name="executor",
    code_execution_config={
        "executor": LocalCommandLineCodeExecutor(work_dir="workspace"),
    },
    human_input_mode="ALWAYS",  # ask human before executing
)
```

**For a coding assistant:**
AutoGen is more mature and purpose-built for code-execution workflows. The tight feedback loop (LLM writes code -> executor runs it -> result returned to LLM -> LLM debugs) is native to AutoGen's conversational model. CrewAI can do this but requires more custom tooling.

**For complex task orchestration beyond code:**
CrewAI's explicit task/role model is cleaner when the workflow involves multiple non-coding specialists with distinct responsibilities.

---

### Q7. What are the primary weaknesses of each framework that you would raise in a build-vs-buy evaluation?

**Answer:**

**CrewAI weaknesses:**

1. **Opaque internals:** The task execution loop is abstracted away. Debugging requires verbose logging or reading framework source code. Compared to LangGraph (where the graph is explicit), CrewAI's execution flow is a black box.

2. **Limited conditional logic:** The sequential and hierarchical processes cover most cases, but complex conditional flows (e.g., "if research finds X, skip the writing step and go directly to a database update") require workarounds. LangGraph handles this natively.

3. **Agent delegation quality:** When `allow_delegation=True`, agents can delegate to each other. The delegation decision is made by the LLM and can be unpredictable or incorrect. Difficult to constrain.

4. **Testing difficulty:** CrewAI applications are hard to unit test because the framework wraps LLM calls in ways that are difficult to mock cleanly.

5. **Dependency on proprietary tooling:** CrewAI Enterprise features (crews-as-a-service, deployment) are commercial. The open-source version is actively developed but the API has changed significantly between minor versions.

**AutoGen weaknesses:**

1. **Conversation state management:** The "everything is a conversation" model becomes unwieldy for complex multi-step workflows. Managing what information is in the conversation history vs. structured state is the developer's problem.

2. **Termination complexity:** Implementing reliable termination conditions requires careful design. Conversations can loop or terminate prematurely.

3. **Context window growth:** As conversations grow, the message history grows. Long tasks accumulate tokens and hit context limits without an explicit message summarisation strategy.

4. **Less structured output:** AutoGen's conversational output is less predictable than CrewAI's task expected_output mechanism. Extracting structured data from conversation outputs requires additional parsing.

5. **Rapid API changes:** AutoGen v0.4 (`pyautogen`) represented a significant rewrite. Code written for earlier versions does not run on current versions without modification.

---

### Q8. Quiz — Multiple Choice

**You are building an automated code review system. The workflow is: (1) static analysis agent runs linting tools, (2) security agent checks for vulnerabilities, (3) senior reviewer agent writes a summary. Steps 1 and 2 can run in parallel; step 3 must wait for both. Which framework/pattern combination is most natural for this?**

A) CrewAI with Process.sequential — just list the tasks in order
B) AutoGen with a two-agent conversation between the linter and security agent
C) LangGraph with a parallel fan-out from a router node to linting and security nodes, then a join into the reviewer node
D) CrewAI with Process.hierarchical so the manager can decide when to run the reviewer

**Correct answer: C**

This workflow has explicit parallelism (steps 1 and 2 independent) followed by a synchronisation point (step 3 waits for both). LangGraph's parallel fan-out pattern with an explicit join node directly represents this topology. The state reducer merges results from both parallel branches before passing to the reviewer node.

- A (CrewAI sequential) would run linting, then security, then reviewer — sequentially. The parallelism opportunity is lost.
- B (two-agent conversation) only involves two agents and has no natural way to synchronise two independent agents' outputs before a third.
- D (CrewAI hierarchical) could work but the manager adds overhead for a straightforward "wait for both" synchronisation that does not require intelligent routing.

---

## Advanced

### Q9. You have a CrewAI application in production. Users report that the "Senior Writer Agent" frequently ignores the research provided by the "Researcher Agent" and writes generic content. Diagnose and fix the issue.

**Answer:**

**Diagnosing the failure:**

The Writer Agent is ignoring the Researcher Agent's output. Possible causes:

1. **Context not being passed:** The writer's task is not receiving the researcher's output as context.
2. **Backstory/goal overrides context:** The writer's system prompt (role + backstory + goal) is so strong that it overrides the instruction to use the provided research.
3. **Output format mismatch:** The researcher returns a long, unformatted block of text that the writer LLM does not parse as structured input.
4. **Task description is too vague:** The writer's task description does not explicitly instruct it to base content on the provided research.

**Debugging steps:**
```python
crew = Crew(
    agents=[researcher, writer],
    tasks=[research_task, writing_task],
    process=Process.sequential,
    verbose=2,  # Set to 2 for maximum debug output — logs all agent thoughts and actions
)
result = crew.kickoff()
```

Inspect the logged output to see what context the writer actually received and what reasoning led to the generic output.

**Fixes:**

**Fix 1: Explicit context dependency:**
```python
writing_task = Task(
    description="Write a detailed blog post about {topic}. "
                "You MUST base your content on the research provided. "
                "Do not use general knowledge not present in the research.",
    expected_output="A 800-word blog post that directly references the provided research findings",
    agent=writer,
    context=[research_task],  # explicitly declare dependency
)
```

**Fix 2: Structured research output:**
```python
research_task = Task(
    description="Research {topic}",
    expected_output="""A JSON-formatted research report with:
    - key_findings: list of 5 specific findings with sources
    - statistics: list of relevant statistics with citations
    - expert_quotes: list of relevant expert statements""",
    agent=researcher,
    output_json=ResearchReport,  # enforce structured output
)
```
Structured output is easier for the writer to consume than unformatted prose.

**Fix 3: Writer agent backstory adjustment:**
The backstory should reinforce reliance on provided materials:
```python
writer = Agent(
    role="Research-Based Content Writer",
    goal="Transform research findings into compelling articles",
    backstory="You are a journalist who prides yourself on accuracy. "
              "You never write content that cannot be traced back to the research "
              "you have been given. Fabrication is a professional failure.",
    ...
)
```

---

### Q10. Compare LangGraph, CrewAI, and AutoGen on the following dimensions: observability, testing, production readiness, and extensibility. When would you recommend each?

**Answer:**

**Observability:**

| Framework | Observability |
|---|---|
| LangGraph | Excellent: LangSmith integration traces every node, state transition, and LLM call. Graph structure is explicit and inspectable. |
| CrewAI | Moderate: verbose=True logs agent thoughts; CrewAI+ has a dashboard. No first-class tracing integration. |
| AutoGen | Moderate: conversation history is the log. AgentOps integration available but requires setup. |

**Testing:**

| Framework | Testability |
|---|---|
| LangGraph | Good: nodes are plain Python functions, easily unit tested. State is a plain dict/TypedDict, easily inspected. |
| CrewAI | Moderate: Agent and Task objects can be tested in isolation, but crew execution requires LLM mocking. |
| AutoGen | Harder: conversation-based execution is difficult to mock cleanly; requires patching LLM responses in conversational flow. |

**Production readiness (as of early 2026):**

| Framework | Production readiness |
|---|---|
| LangGraph | Strong: LangGraph Cloud for deployment, LangSmith for monitoring, stable API |
| CrewAI | Growing: CrewAI Enterprise available, but API instability between versions is a risk |
| AutoGen | Growing: AutoGen Studio provides a UI; v0.4 API is more stable than earlier versions but still maturing |

**Extensibility:**

| Framework | Extensibility |
|---|---|
| LangGraph | Maximum: add any node type, conditional edge, subgraph, or custom state reducer |
| CrewAI | Moderate: custom tools and agents are straightforward; adding new process types requires framework modification |
| AutoGen | Moderate: custom agents by subclassing ConversableAgent; custom speaker selection via callable |

**Recommendation matrix:**

- **Choose LangGraph** when: workflow has complex conditional logic, production observability is required, you want maximum control over execution, team has strong Python skills, system will be maintained long-term.

- **Choose CrewAI** when: team is new to multi-agent systems and benefits from the intuitive role/task model, sequential or hierarchical task workflow is appropriate, rapid prototyping is prioritised, the crew metaphor maps naturally to the problem domain.

- **Choose AutoGen** when: the core use case involves code generation and execution, human-in-the-loop approval is required at multiple steps, conversational collaboration between agents is the natural model, you want built-in code sandboxing.

---

### Q11. Quiz — Multiple Choice

**An AutoGen GroupChat conversation has been running for 45 rounds. The user_proxy agent's `max_consecutive_auto_reply` is set to 10. The `GroupChat.max_round` is set to 50. The task is still incomplete at round 45. What happens next?**

A) The conversation continues indefinitely until the task is marked complete
B) At round 50, the GroupChat terminates due to `max_round` being reached, regardless of task completion
C) At round 45 + 10 = 55, the user_proxy terminates, but the group chat would have already ended at round 50
D) The GroupChatManager automatically summarises and returns what has been accomplished so far

**Correct answer: B**

`GroupChat.max_round=50` is a hard limit on the total number of conversation rounds in the group chat. At round 50, the group chat terminates. The `user_proxy.max_consecutive_auto_reply=10` is a separate limit that applies to how many times the user_proxy can respond consecutively without human input — this does not extend the group chat's round limit.

At round 50, the conversation ends with whatever state has been produced. There is no automatic summarisation unless explicitly implemented.

- A is wrong: `max_round` prevents indefinite continuation.
- C has the arithmetic wrong: the user_proxy limit and the group chat round limit are independent; the group chat ends first at round 50.
- D is wrong: there is no built-in automatic summarisation on termination; this must be implemented by the developer.
