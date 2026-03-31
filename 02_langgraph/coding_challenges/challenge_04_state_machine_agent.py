"""
Challenge 04: State Machine Agent
====================================
An agent whose behaviour is governed by explicit, named states with
defined transitions between them. Unlike ad-hoc conditional logic,
a state machine makes all possible states and transitions explicit
and inspectable.

States:
  PLANNING   — analyse the task and break it into sub-tasks
  EXECUTING  — execute the current sub-task (may call tools)
  REVIEWING  — evaluate the output of the executed sub-task
  REVISING   — revise a sub-task output that failed review
  COMPLETE   — all sub-tasks passed review; synthesise final answer

Transitions:
  PLANNING   -> EXECUTING    (after plan is created)
  EXECUTING  -> REVIEWING    (after sub-task attempt)
  REVIEWING  -> EXECUTING    (next sub-task if current passed)
  REVIEWING  -> REVISING     (if current sub-task failed review)
  REVIEWING  -> COMPLETE     (if all sub-tasks passed)
  REVISING   -> REVIEWING    (after revision attempt)
  COMPLETE   -> END          (final answer produced)

Key concepts:
  - Explicit agent_state field in graph state that drives routing
  - All transitions logged for auditability
  - Quality threshold controls REVIEWING -> REVISING vs. EXECUTING
  - Budget (max_revisions) prevents infinite revision loops
"""

from typing import Annotated, TypedDict, Optional, Literal
from operator import add
from datetime import datetime

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.callbacks.manager import CallbackManagerForLLMRun

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages


# ---------------------------------------------------------------------------
# Type definitions
# ---------------------------------------------------------------------------

AgentStateName = Literal["PLANNING", "EXECUTING", "REVIEWING", "REVISING", "COMPLETE"]


class SubTask(TypedDict):
    id: int
    description: str
    status: str              # "pending" | "in_progress" | "passed" | "failed" | "revised"
    output: Optional[str]
    review_score: float
    review_feedback: str
    revision_count: int
    max_revisions: int


class TransitionLog(TypedDict):
    from_state: str
    to_state: str
    reason: str
    timestamp: str


# ---------------------------------------------------------------------------
# Agent state schema
# ---------------------------------------------------------------------------

class StateMachineAgentState(TypedDict):
    # Input
    task: str

    # Current agent state (the state machine's active state)
    agent_state: AgentStateName

    # Planning outputs
    sub_tasks: list[SubTask]
    current_task_index: int

    # Execution / revision
    current_output: Optional[str]

    # Review
    review_score: float
    review_feedback: str

    # Synthesis
    final_answer: Optional[str]

    # Audit trail
    transition_log: Annotated[list[TransitionLog], add]
    messages: Annotated[list[BaseMessage], add_messages]


# ---------------------------------------------------------------------------
# Mock LLM
# ---------------------------------------------------------------------------

from typing import Any


class MockStateMachineLLM(BaseChatModel):
    """Mock LLM that simulates planning, execution, review, and revision."""

    model_name: str = "mock-state-machine"
    _call_index: int = 0

    @property
    def _llm_type(self) -> str:
        return "mock-state-machine"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        prompt = str(messages[-1].content).lower() if messages else ""
        self._call_index += 1

        if "plan" in prompt and "sub-task" in prompt:
            content = self._plan(prompt)
        elif "execute" in prompt or "complete this sub-task" in prompt:
            content = self._execute(prompt)
        elif "review" in prompt and "score" in prompt:
            content = self._review(prompt)
        elif "revise" in prompt:
            content = self._revise(prompt)
        elif "synthesise" in prompt or "final answer" in prompt:
            content = self._synthesise(prompt)
        else:
            content = "Mock response for unrecognised prompt type."

        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=content))])

    def _plan(self, prompt: str) -> str:
        if "write" in prompt or "blog" in prompt or "article" in prompt:
            return (
                "1. Research the topic and gather key facts\n"
                "2. Write an introduction paragraph\n"
                "3. Write the main body with supporting details\n"
                "4. Write a conclusion"
            )
        return (
            "1. Analyse the requirements\n"
            "2. Design the solution architecture\n"
            "3. Implement the core logic\n"
            "4. Test and validate the output"
        )

    def _execute(self, prompt: str) -> str:
        task_descriptions = {
            "research": "Key facts gathered: This topic has three main aspects — (A) theoretical foundations, (B) practical applications, and (C) recent developments. Sources consulted: academic papers, industry reports.",
            "introduction": "Introduction: This article explores the fundamental concepts and practical applications of the subject matter. The field has evolved significantly over the past decade, driven by advances in technology and methodology.",
            "main body": "Main Body: The core principles can be categorised into three areas. First, the theoretical framework provides the conceptual basis. Second, implementation strategies vary by context. Third, empirical evidence supports the effectiveness of the approach.",
            "conclusion": "Conclusion: In summary, the subject demonstrates significant potential. Future directions include further research, broader adoption, and continued refinement of existing approaches.",
            "analyse": "Requirements analysis complete. The system needs to handle concurrent requests, maintain state across sessions, and provide sub-second response times.",
            "design": "Architecture design: Microservices approach with event-driven communication. Three main components: API gateway, processing engine, and data store.",
            "implement": "Implementation complete. Core logic uses a pipeline pattern with error handling and logging at each step.",
            "test": "Testing complete. 47 unit tests, 12 integration tests — all passing. Edge cases handled: empty input, malformed data, timeout scenarios.",
        }
        for keyword, output in task_descriptions.items():
            if keyword in prompt:
                return output
        # Alternate between good and mediocre outputs for demonstration
        if self._call_index % 3 == 0:
            return "Output produced, but it is somewhat vague and lacks specific details."
        return "Detailed and comprehensive output produced with clear structure and supporting evidence."

    def _review(self, prompt: str) -> str:
        if "vague" in prompt or "lacks" in prompt:
            return "0.45\nThe output is too vague. Needs specific examples, quantitative data, and clearer structure."
        return "0.88\nGood output with clear structure. Minor improvements possible but overall meets the quality bar."

    def _revise(self, prompt: str) -> str:
        return "Revised output: Enhanced with specific examples (e.g., case study from industry), quantitative data (30% improvement metric), and restructured for clarity with clear topic sentences."

    def _synthesise(self, prompt: str) -> str:
        return (
            "Final Synthesised Answer:\n\n"
            "All sub-tasks have been completed and reviewed successfully. "
            "The comprehensive analysis covers: "
            "(1) thorough research with verified sources, "
            "(2) a clear introduction establishing context, "
            "(3) a well-structured main body with evidence and examples, "
            "and (4) a conclusion with actionable insights and future directions. "
            "Quality assurance was applied at each stage, with revisions where necessary."
        )


llm = MockStateMachineLLM()


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def log_transition(
    from_state: str,
    to_state: str,
    reason: str,
) -> TransitionLog:
    return {
        "from_state": from_state,
        "to_state": to_state,
        "reason": reason,
        "timestamp": datetime.now().isoformat(),
    }


def get_current_task(state: StateMachineAgentState) -> Optional[SubTask]:
    """Return the current sub-task or None if all are complete."""
    idx = state["current_task_index"]
    tasks = state["sub_tasks"]
    if idx < len(tasks):
        return tasks[idx]
    return None


# ---------------------------------------------------------------------------
# Node functions
# ---------------------------------------------------------------------------

def planning_node(state: StateMachineAgentState) -> dict:
    """
    STATE: PLANNING
    Break the main task into a list of sub-tasks.
    Transition to: EXECUTING
    """
    task = state["task"]
    print(f"\n[PLANNING] Task: {task!r}")

    response = llm.invoke(
        f"Plan this task by breaking it into 3-4 specific sub-tasks. "
        f"Return one sub-task per line, numbered.\n\nTask: {task}"
    )

    # Parse the response into SubTask objects
    lines = [l.strip() for l in response.content.strip().split("\n") if l.strip()]
    sub_tasks: list[SubTask] = []
    for i, line in enumerate(lines):
        # Strip leading number/dot
        description = line.lstrip("0123456789. ").strip()
        sub_tasks.append({
            "id": i,
            "description": description,
            "status": "pending",
            "output": None,
            "review_score": 0.0,
            "review_feedback": "",
            "revision_count": 0,
            "max_revisions": 2,
        })

    print(f"[PLANNING] Created {len(sub_tasks)} sub-tasks:")
    for t in sub_tasks:
        print(f"  {t['id']+1}. {t['description']}")

    transition = log_transition("PLANNING", "EXECUTING", f"Created {len(sub_tasks)} sub-tasks")

    return {
        "agent_state": "EXECUTING",
        "sub_tasks": sub_tasks,
        "current_task_index": 0,
        "transition_log": [transition],
        "messages": [AIMessage(content=f"[PLANNING] Created {len(sub_tasks)} sub-tasks.")],
    }


def executing_node(state: StateMachineAgentState) -> dict:
    """
    STATE: EXECUTING
    Execute the current sub-task.
    Transition to: REVIEWING
    """
    current_task = get_current_task(state)
    if not current_task:
        transition = log_transition("EXECUTING", "COMPLETE", "No more sub-tasks to execute")
        return {"agent_state": "COMPLETE", "transition_log": [transition]}

    idx = state["current_task_index"]
    description = current_task["description"]
    print(f"\n[EXECUTING] Sub-task {idx+1}: {description!r}")

    response = llm.invoke(
        f"Execute and complete this sub-task. Provide detailed output.\n\n"
        f"Sub-task: {description}"
    )
    output = response.content.strip()
    print(f"[EXECUTING] Output: {output[:80]}...")

    # Update the sub-task's status and output
    updated_tasks = list(state["sub_tasks"])
    updated_tasks[idx] = {
        **current_task,
        "status": "in_progress",
        "output": output,
    }

    transition = log_transition("EXECUTING", "REVIEWING", f"Completed sub-task {idx+1}")

    return {
        "agent_state": "REVIEWING",
        "sub_tasks": updated_tasks,
        "current_output": output,
        "transition_log": [transition],
        "messages": [AIMessage(content=f"[EXECUTING] Sub-task {idx+1} output produced.")],
    }


def reviewing_node(state: StateMachineAgentState) -> dict:
    """
    STATE: REVIEWING
    Evaluate the quality of the current sub-task's output.
    Does not determine next state — that is handled by the router.
    """
    current_task = get_current_task(state)
    if not current_task:
        return {}

    idx = state["current_task_index"]
    output = state.get("current_output") or current_task.get("output", "")
    description = current_task["description"]

    print(f"\n[REVIEWING] Evaluating sub-task {idx+1} output")

    response = llm.invoke(
        f"Review this output and give a quality score 0.0-1.0.\n"
        f"Sub-task: {description}\n"
        f"Output: {output}\n\n"
        f"Return: '<score>\n<feedback>' e.g. '0.8\nGood but needs more detail.'"
    )

    lines = response.content.strip().split("\n", 1)
    try:
        score = float(lines[0].strip())
        feedback = lines[1].strip() if len(lines) > 1 else "No feedback."
    except (ValueError, IndexError):
        score = 0.5
        feedback = response.content.strip()

    print(f"[REVIEWING] Score: {score:.2f} — {feedback[:60]}...")

    # Update sub-task with review results
    updated_tasks = list(state["sub_tasks"])
    updated_tasks[idx] = {
        **current_task,
        "review_score": score,
        "review_feedback": feedback,
    }

    return {
        "sub_tasks": updated_tasks,
        "review_score": score,
        "review_feedback": feedback,
        "messages": [AIMessage(content=f"[REVIEWING] Score: {score:.2f}")],
    }


def revising_node(state: StateMachineAgentState) -> dict:
    """
    STATE: REVISING
    Revise the current sub-task's output based on review feedback.
    Transition to: REVIEWING (re-evaluate after revision)
    """
    current_task = get_current_task(state)
    if not current_task:
        transition = log_transition("REVISING", "REVIEWING", "No task to revise")
        return {"agent_state": "REVIEWING", "transition_log": [transition]}

    idx = state["current_task_index"]
    description = current_task["description"]
    original_output = current_task.get("output", "")
    feedback = state["review_feedback"]

    print(f"\n[REVISING] Revising sub-task {idx+1} (attempt {current_task['revision_count']+1})")
    print(f"[REVISING] Feedback: {feedback[:60]}...")

    response = llm.invoke(
        f"Revise this output based on the feedback.\n"
        f"Sub-task: {description}\n"
        f"Original output: {original_output}\n"
        f"Feedback: {feedback}\n\n"
        f"Provide an improved revised output."
    )
    revised_output = response.content.strip()
    print(f"[REVISING] Revised output: {revised_output[:80]}...")

    updated_tasks = list(state["sub_tasks"])
    updated_tasks[idx] = {
        **current_task,
        "output": revised_output,
        "status": "revised",
        "revision_count": current_task["revision_count"] + 1,
    }

    transition = log_transition("REVISING", "REVIEWING", f"Revision {current_task['revision_count']+1} complete")

    return {
        "agent_state": "REVIEWING",
        "sub_tasks": updated_tasks,
        "current_output": revised_output,
        "transition_log": [transition],
        "messages": [AIMessage(content=f"[REVISING] Sub-task {idx+1} revised.")],
    }


def complete_node(state: StateMachineAgentState) -> dict:
    """
    STATE: COMPLETE
    Synthesise all sub-task outputs into the final answer.
    Transition to: END
    """
    print(f"\n[COMPLETE] All sub-tasks finished. Synthesising final answer.")

    sub_tasks = state["sub_tasks"]
    outputs_summary = "\n\n".join(
        f"Sub-task {t['id']+1}: {t['description']}\n"
        f"Output: {t['output']}\n"
        f"Quality: {t['review_score']:.2f}"
        for t in sub_tasks
    )

    response = llm.invoke(
        f"Synthesise these sub-task outputs into a cohesive final answer.\n\n"
        f"Original task: {state['task']}\n\n"
        f"Sub-task outputs:\n{outputs_summary}"
    )

    final_answer = response.content.strip()
    print(f"[COMPLETE] Final answer produced ({len(final_answer)} chars)")

    return {
        "final_answer": final_answer,
        "messages": [AIMessage(content=f"[COMPLETE] Final answer: {final_answer[:100]}...")],
    }


# ---------------------------------------------------------------------------
# Router functions
# ---------------------------------------------------------------------------

def route_from_state(state: StateMachineAgentState) -> str:
    """
    Central router: routes based on the current agent_state field.
    This single router handles all transitions except REVIEWING.
    """
    agent_state = state["agent_state"]
    print(f"[router] Current state: {agent_state}")

    routes = {
        "PLANNING": "plan",
        "EXECUTING": "execute",
        "REVIEWING": "review",
        "REVISING": "revise",
        "COMPLETE": "complete",
    }
    return routes.get(agent_state, END)


def route_after_review(state: StateMachineAgentState) -> str:
    """
    Routing logic for after the REVIEWING node.
    Determines next agent state based on review score and budget.
    """
    score = state["review_score"]
    idx = state["current_task_index"]
    tasks = state["sub_tasks"]
    current_task = tasks[idx] if idx < len(tasks) else None

    QUALITY_THRESHOLD = 0.7

    if current_task is None:
        # No current task — go to COMPLETE
        state_copy = dict(state)
        state_copy["agent_state"] = "COMPLETE"
        transition = log_transition("REVIEWING", "COMPLETE", "All tasks done")
        return "complete"

    if score >= QUALITY_THRESHOLD:
        # Passed review — mark as passed and move to next task
        print(f"[route_after_review] Passed (score={score:.2f}). Moving to next task.")
        # Determine if there are more tasks
        next_idx = idx + 1
        if next_idx >= len(tasks):
            # All tasks complete
            return "to_complete"
        else:
            return "to_next_task"

    # Failed review — check revision budget
    revision_count = current_task.get("revision_count", 0)
    max_revisions = current_task.get("max_revisions", 2)

    if revision_count >= max_revisions:
        # Budget exhausted — accept and move on despite low score
        print(f"[route_after_review] Max revisions ({max_revisions}) reached. Accepting.")
        next_idx = idx + 1
        if next_idx >= len(tasks):
            return "to_complete"
        return "to_next_task"

    # Revise
    print(f"[route_after_review] Failed (score={score:.2f}). Revising.")
    return "revise"


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

def advance_to_next_task_node(state: StateMachineAgentState) -> dict:
    """Helper node: marks current task as passed and advances the index."""
    idx = state["current_task_index"]
    tasks = list(state["sub_tasks"])
    if idx < len(tasks):
        tasks[idx] = {**tasks[idx], "status": "passed"}

    transition = log_transition(
        "REVIEWING", "EXECUTING",
        f"Sub-task {idx+1} passed. Moving to sub-task {idx+2}."
    )
    return {
        "agent_state": "EXECUTING",
        "sub_tasks": tasks,
        "current_task_index": idx + 1,
        "transition_log": [transition],
        "messages": [AIMessage(content=f"[REVIEWING] Sub-task {idx+1} passed. Advancing.")],
    }


def transition_to_complete_node(state: StateMachineAgentState) -> dict:
    """Helper node: marks current task as passed and transitions to COMPLETE."""
    idx = state["current_task_index"]
    tasks = list(state["sub_tasks"])
    if idx < len(tasks):
        tasks[idx] = {**tasks[idx], "status": "passed"}

    transition = log_transition("REVIEWING", "COMPLETE", "All sub-tasks passed review")
    return {
        "agent_state": "COMPLETE",
        "sub_tasks": tasks,
        "transition_log": [transition],
        "messages": [AIMessage(content="[REVIEWING] All sub-tasks complete!")],
    }


def set_revising_state(state: StateMachineAgentState) -> dict:
    """Helper: set agent state to REVISING."""
    idx = state["current_task_index"]
    transition = log_transition("REVIEWING", "REVISING", f"Sub-task {idx+1} failed review")
    return {
        "agent_state": "REVISING",
        "transition_log": [transition],
    }


def build_state_machine_graph() -> Any:
    """
    Build the state machine agent graph.

    The graph uses a combination of:
    - A dispatch node (route_from_state) that routes based on the state name
    - Dedicated nodes for each state
    - A post-review router that handles the complex REVIEWING transitions
    """
    graph = StateGraph(StateMachineAgentState)

    # Add all state nodes
    graph.add_node("plan", planning_node)
    graph.add_node("execute", executing_node)
    graph.add_node("review", reviewing_node)
    graph.add_node("revise", revising_node)
    graph.add_node("complete", complete_node)

    # Helper transition nodes
    graph.add_node("to_next_task", advance_to_next_task_node)
    graph.add_node("to_complete", transition_to_complete_node)
    graph.add_node("to_revise", set_revising_state)

    # Entry -> planning
    graph.add_edge(START, "plan")

    # PLANNING -> EXECUTING
    graph.add_edge("plan", "execute")

    # EXECUTING -> REVIEWING
    graph.add_edge("execute", "review")

    # REVIEWING -> (next task | revise | complete) based on score
    graph.add_conditional_edges(
        "review",
        route_after_review,
        {
            "to_next_task": "to_next_task",
            "to_complete": "to_complete",
            "revise": "to_revise",
        }
    )

    # Helper transitions
    graph.add_edge("to_next_task", "execute")     # advance to next sub-task
    graph.add_edge("to_complete", "complete")      # all done, synthesise
    graph.add_edge("to_revise", "revise")          # revise the current output

    # REVISING -> back to REVIEWING
    graph.add_edge("revise", "review")

    # COMPLETE -> END
    graph.add_edge("complete", END)

    return graph.compile()


def print_transition_log(state: StateMachineAgentState) -> None:
    """Display the full transition history."""
    print("\n=== STATE MACHINE TRANSITION LOG ===")
    for entry in state.get("transition_log", []):
        print(f"  {entry['from_state']:12s} -> {entry['to_state']:12s} | {entry['reason']}")
    print("=" * 40)


def print_sub_task_summary(state: StateMachineAgentState) -> None:
    """Display a summary of all sub-tasks and their outcomes."""
    print("\n=== SUB-TASK SUMMARY ===")
    for task in state["sub_tasks"]:
        status_symbol = {"passed": "PASS", "failed": "FAIL", "revised": "REVD"}.get(
            task["status"], task["status"].upper()
        )
        print(
            f"  [{status_symbol}] Sub-task {task['id']+1}: {task['description'][:50]}... "
            f"(score={task['review_score']:.2f}, revisions={task['revision_count']})"
        )
    print("=" * 40)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Challenge 04: State Machine Agent")
    print("=" * 60)

    app = build_state_machine_graph()

    tasks = [
        "Write a comprehensive technical blog post about transformer architecture",
        "Design and implement a simple REST API for a todo list application",
    ]

    for task in tasks:
        print(f"\n{'='*60}")
        print(f"TASK: {task}")
        print("=" * 60)

        initial_state: StateMachineAgentState = {
            "task": task,
            "agent_state": "PLANNING",
            "sub_tasks": [],
            "current_task_index": 0,
            "current_output": None,
            "review_score": 0.0,
            "review_feedback": "",
            "synthesis": None,
            "final_answer": None,
            "transition_log": [],
            "messages": [HumanMessage(content=task)],
        }

        result = app.invoke(initial_state, config={"recursion_limit": 100})

        print_sub_task_summary(result)
        print_transition_log(result)
        print("\nFINAL ANSWER:")
        print(result["final_answer"])
        print(f"\nTotal transitions: {len(result['transition_log'])}")
        print(f"Total messages: {len(result['messages'])}")
