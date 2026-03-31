"""
Challenge 01: Supervisor Agent with LangGraph
===============================================
Build a supervisor agent that routes tasks to specialist sub-agents.

Architecture:
  - Supervisor agent: LLM-powered router that decides which specialist to call next
  - Researcher agent: finds and summarises information
  - Writer agent: drafts content based on research
  - Reviewer agent: critiques drafts and identifies improvements

The supervisor receives all agent outputs and decides:
  - Which agent to call next
  - When the task is complete (FINISH)

Key concepts demonstrated:
  - TypedDict state with message accumulation (Annotated list + operator.add)
  - Conditional edges driven by supervisor's structured output
  - All specialist agents route back to supervisor (hub-and-spoke topology)
  - Iteration guard to prevent infinite loops

Interview talking points:
  - Why all agents route back to supervisor (not directly to each other)
  - How the supervisor prompt determines routing quality
  - The infinite loop risk and how MAX_ITERATIONS prevents it
  - Structured output vs free-text output for routing decisions
  - Why HumanMessage with name= is used instead of AIMessage
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, Sequence

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.pydantic_v1 import BaseModel, Field
from typing_extensions import TypedDict

from langgraph.graph import END, StateGraph

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MAX_ITERATIONS = 10  # Safety guard against infinite supervisor loops
AGENTS = ["researcher", "writer", "reviewer"]


# ---------------------------------------------------------------------------
# State definition
# ---------------------------------------------------------------------------

class SupervisorState(TypedDict):
    """
    Shared state for the supervisor multi-agent system.

    messages: Annotated with operator.add so that all agents can append to the
    same list concurrently without overwriting each other. This is LangGraph's
    standard pattern for accumulating message history.

    next: The supervisor sets this field to route to the correct specialist
    or to "FINISH" to terminate.

    iteration: Tracks supervisor calls to enforce MAX_ITERATIONS.
    """
    messages: Annotated[Sequence[BaseMessage], operator.add]
    next: str
    iteration: int
    task: str  # The original user task, preserved for context


# ---------------------------------------------------------------------------
# Pydantic schema for supervisor routing
# ---------------------------------------------------------------------------

class RoutingDecision(BaseModel):
    """
    Structured output schema for the supervisor's routing decision.

    Using structured output (rather than parsing free text) makes routing
    deterministic. The Literal type constrains the LLM to valid agent names.
    """
    next_agent: Literal["researcher", "writer", "reviewer", "FINISH"] = Field(
        description=(
            "The next agent to invoke. Choose:\n"
            "  'researcher' — to gather information about the topic\n"
            "  'writer' — to draft content based on available research\n"
            "  'reviewer' — to critique and suggest improvements to a draft\n"
            "  'FINISH' — when the task is complete and the output is satisfactory"
        )
    )
    reasoning: str = Field(
        description="Brief explanation of why this agent was chosen"
    )


# ---------------------------------------------------------------------------
# Mock specialist agents
# ---------------------------------------------------------------------------

class MockResearcherAgent:
    """
    Simulates a researcher that gathers information.

    In production this agent would have tools like:
      - TavilySearchResults (web search)
      - WikipediaQueryRun
      - VectorStore retrieval
    """

    def run(self, task: str, context: str) -> str:
        return (
            f"[Researcher Output]\n"
            f"I have researched '{task}' and found the following key information:\n"
            f"1. The topic is widely discussed in recent literature (2023-2025)\n"
            f"2. Key experts include researchers at major AI labs\n"
            f"3. Core mechanisms involve: (a) retrieval, (b) generation, (c) grading\n"
            f"4. Practical applications span enterprise search, coding assistants, and RAG systems\n"
            f"5. Current limitations include latency overhead and cost of additional LLM calls\n"
            f"Research confidence: HIGH. Sources consulted: 5 documents."
        )


class MockWriterAgent:
    """
    Simulates a writer that drafts content based on research.

    In production this agent would:
      - Access the full research from the message history
      - Apply style guidelines from its system prompt
      - Optionally use a file writing tool
    """

    def run(self, task: str, context: str) -> str:
        return (
            f"[Writer Output]\n"
            f"Draft: '{task}'\n\n"
            f"Introduction: The landscape of AI applications has been transformed by "
            f"recent advances in retrieval and generation techniques.\n\n"
            f"Key Points:\n"
            f"- Recent research highlights three core components\n"
            f"- Practical adoption has grown 3x in the past year\n"
            f"- Limitations remain around latency and cost\n\n"
            f"Conclusion: This technology represents a significant step forward.\n\n"
            f"[Draft complete — approximately 150 words. Ready for review.]"
        )


class MockReviewerAgent:
    """
    Simulates a reviewer that critiques content.

    In production this agent would:
      - Check factual accuracy against retrieved sources
      - Apply editorial guidelines
      - Suggest specific rewrite targets
    """

    def run(self, task: str, context: str) -> str:
        # Check if a draft exists in the context
        if "Writer Output" in context:
            return (
                f"[Reviewer Output]\n"
                f"Review of draft for '{task}':\n\n"
                f"STRENGTHS:\n"
                f"+ Clear structure with introduction, body, and conclusion\n"
                f"+ Key points are well-organised\n\n"
                f"IMPROVEMENTS NEEDED:\n"
                f"- The '3x growth' claim requires a citation\n"
                f"- Introduction could be more specific — 'transformed' is vague\n"
                f"- Conclusion does not reference the limitations mentioned in body\n\n"
                f"VERDICT: Acceptable for publication with minor revisions.\n"
                f"Recommendation: Writer should address citation and introduction specificity."
            )
        else:
            return (
                f"[Reviewer Output]\n"
                f"No draft found to review for '{task}'. "
                f"Please route to the writer agent first."
            )


# ---------------------------------------------------------------------------
# Node functions
# ---------------------------------------------------------------------------

def supervisor_node(state: SupervisorState) -> dict:
    """
    The supervisor's role: read the full message history and decide which
    specialist agent to call next, or whether the task is complete.

    This is an LLM-powered router. The quality of this node determines
    the quality of the entire multi-agent system.

    In production, replace the mock decision with:
        llm = ChatOpenAI(model="gpt-4o").with_structured_output(RoutingDecision)
        decision = llm.invoke([system_msg] + list(state["messages"]))
    """
    iteration = state.get("iteration", 0) + 1
    print(f"\n[Supervisor] Iteration {iteration}/{MAX_ITERATIONS}")

    # Safety: force finish if iteration budget is exhausted
    if iteration > MAX_ITERATIONS:
        print(f"[Supervisor] FORCED FINISH: iteration budget ({MAX_ITERATIONS}) exhausted")
        return {"next": "FINISH", "iteration": iteration}

    # Analyse message history to determine what has been done
    message_contents = " ".join(
        m.content for m in state["messages"] if isinstance(m, HumanMessage)
    )
    has_research  = "Researcher Output" in message_contents
    has_draft     = "Writer Output"     in message_contents
    has_review    = "Reviewer Output"   in message_contents

    # --- Mock supervisor decision logic ---
    # In production, the LLM would reason about the message history.
    # Here we implement a simple state machine to simulate that reasoning.
    if not has_research:
        decision = RoutingDecision(
            next_agent="researcher",
            reasoning="No research has been conducted yet. Start with information gathering.",
        )
    elif not has_draft:
        decision = RoutingDecision(
            next_agent="writer",
            reasoning="Research is complete. Draft content based on the findings.",
        )
    elif not has_review:
        decision = RoutingDecision(
            next_agent="reviewer",
            reasoning="Draft exists but has not been reviewed. Quality check required.",
        )
    else:
        decision = RoutingDecision(
            next_agent="FINISH",
            reasoning="Research, draft, and review are all complete. Task is done.",
        )

    print(f"[Supervisor] Route -> {decision.next_agent}: {decision.reasoning}")

    # Add supervisor's routing reasoning to message history for auditability
    supervisor_message = HumanMessage(
        content=f"[Supervisor decision] Next: {decision.next_agent}. Reason: {decision.reasoning}",
        name="supervisor",
    )

    return {
        "next": decision.next_agent,
        "iteration": iteration,
        "messages": [supervisor_message],
    }


def researcher_node(state: SupervisorState) -> dict:
    """Researcher agent node."""
    print(f"\n[Researcher] Running...")
    agent = MockResearcherAgent()

    # Build context from message history (last 3 messages for brevity)
    context = "\n".join(m.content for m in list(state["messages"])[-3:])
    result = agent.run(state["task"], context)
    print(f"[Researcher] Complete: {result[:80]}...")

    # Wrap result as HumanMessage with name= for identification in history
    return {
        "messages": [HumanMessage(content=result, name="researcher")]
    }


def writer_node(state: SupervisorState) -> dict:
    """Writer agent node."""
    print(f"\n[Writer] Running...")
    agent = MockWriterAgent()

    context = "\n".join(m.content for m in list(state["messages"])[-5:])
    result = agent.run(state["task"], context)
    print(f"[Writer] Complete: {result[:80]}...")

    return {
        "messages": [HumanMessage(content=result, name="writer")]
    }


def reviewer_node(state: SupervisorState) -> dict:
    """Reviewer agent node."""
    print(f"\n[Reviewer] Running...")
    agent = MockReviewerAgent()

    context = "\n".join(m.content for m in list(state["messages"])[-5:])
    result = agent.run(state["task"], context)
    print(f"[Reviewer] Complete: {result[:80]}...")

    return {
        "messages": [HumanMessage(content=result, name="reviewer")]
    }


# ---------------------------------------------------------------------------
# Routing function
# ---------------------------------------------------------------------------

def route_from_supervisor(
    state: SupervisorState,
) -> Literal["researcher", "writer", "reviewer", "__end__"]:
    """
    Conditional edge function: translates supervisor's routing decision
    into a graph node name.

    LangGraph requires the routing function to return a string that matches
    one of the keys in the conditional_edges mapping, or the special END sentinel.
    """
    next_agent = state["next"]
    if next_agent == "FINISH":
        return "__end__"
    return next_agent


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

def build_supervisor_graph() -> Any:
    """
    Assemble the supervisor multi-agent LangGraph.

    Topology:
        supervisor -> [conditional] -> researcher -> supervisor
                                    -> writer     -> supervisor
                                    -> reviewer   -> supervisor
                                    -> END

    Hub-and-spoke: all agents connect back to the supervisor.
    The supervisor controls all routing.
    """
    workflow = StateGraph(SupervisorState)

    # Add nodes
    workflow.add_node("supervisor", supervisor_node)
    workflow.add_node("researcher", researcher_node)
    workflow.add_node("writer",     writer_node)
    workflow.add_node("reviewer",   reviewer_node)

    # Entry point: always start at supervisor
    workflow.set_entry_point("supervisor")

    # Supervisor's conditional routing
    workflow.add_conditional_edges(
        "supervisor",
        route_from_supervisor,
        {
            "researcher": "researcher",
            "writer":     "writer",
            "reviewer":   "reviewer",
            "__end__":    END,
        },
    )

    # All specialist agents return to supervisor (hub-and-spoke)
    for agent_name in ["researcher", "writer", "reviewer"]:
        workflow.add_edge(agent_name, "supervisor")

    return workflow.compile()


# ---------------------------------------------------------------------------
# Main execution
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 70)
    print("Supervisor Agent Demo")
    print("=" * 70)

    app = build_supervisor_graph()

    test_tasks = [
        "Write a technical blog post about Corrective RAG (CRAG) for software engineers",
        "Create a summary of the benefits of multi-agent AI systems",
    ]

    for i, task in enumerate(test_tasks, 1):
        print(f"\n{'#' * 70}")
        print(f"Task {i}: {task}")
        print(f"{'#' * 70}")

        initial_state: SupervisorState = {
            "messages": [HumanMessage(content=f"Task: {task}", name="user")],
            "next": "",
            "iteration": 0,
            "task": task,
        }

        final_state = app.invoke(initial_state)

        print(f"\n[FINAL RESULTS for Task {i}]")
        print(f"Supervisor iterations: {final_state['iteration']}")
        print(f"Total messages in history: {len(final_state['messages'])}")
        print(f"\nFull message trace:")
        for msg in final_state["messages"]:
            sender = getattr(msg, "name", "unknown")
            print(f"  [{sender}]: {msg.content[:100]}...")

    print(f"\n{'=' * 70}")
    print("Supervisor Agent Demo Complete")
    print()
    print("Architecture notes:")
    print(f"1. Supervisor ran with MAX_ITERATIONS={MAX_ITERATIONS} guard")
    print("2. Hub-and-spoke: all agents returned to supervisor before next step")
    print("3. Structured output (RoutingDecision) makes routing deterministic")
    print("4. Message history (operator.add) provides full context to all agents")
    print("5. agent_name in HumanMessage.name= makes trace readable")
