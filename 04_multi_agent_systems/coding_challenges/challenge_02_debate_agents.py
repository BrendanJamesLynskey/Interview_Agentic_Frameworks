"""
Challenge 02: Debate Agents with LangGraph
============================================
Two agents debate a topic, taking turns arguing for/against, with a judge
agent that evaluates the debate and declares a winner.

Architecture:
  - Proponent agent: argues FOR the proposition
  - Opponent agent: argues AGAINST the proposition
  - Judge agent: evaluates argument quality and delivers a verdict
  - Turn controller: manages whose turn it is and when to call the judge

Debate flow:
  1. Proponent makes opening argument
  2. Opponent responds
  3. Proponent rebuts
  4. Opponent makes closing argument
  5. Judge reviews all arguments and scores both sides

Key concepts demonstrated:
  - Turn-based state management (tracking whose turn it is)
  - Bounded loops with explicit turn counters
  - Multiple agents reading the same shared message history
  - A separate evaluation agent that processes prior agents' outputs
  - Conditional edge that transitions from debate to evaluation

Interview talking points:
  - How turn order is managed through state (not graph topology)
  - Why the judge reads the full history, not just the last message
  - How to prevent debates from going on indefinitely
  - The difference between peer-to-peer (agents talking to each other) and
    supervisor (all go through a central router)
  - How this pattern extends to multi-agent critique/refinement workflows
"""

from __future__ import annotations

import operator
from dataclasses import dataclass
from typing import Annotated, Any, Literal, Sequence

from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.pydantic_v1 import BaseModel, Field
from typing_extensions import TypedDict

from langgraph.graph import END, StateGraph


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

TOTAL_TURNS = 4   # Number of individual argument turns (2 per side)
TURN_ORDER: list[str] = ["proponent", "opponent", "proponent", "opponent"]


# ---------------------------------------------------------------------------
# State definition
# ---------------------------------------------------------------------------

class DebateState(TypedDict):
    """
    Shared state for the debate multi-agent system.

    proposition: The statement being debated.
    messages: Full debate transcript (accumulated by all agents).
    turn_index: Index into TURN_ORDER — which agent speaks next.
    debate_complete: Flag set to True when all turns are finished.
    verdict: The judge's final decision (populated at the end).
    scores: Per-side argument quality scores from the judge.
    """
    proposition: str
    messages: Annotated[Sequence[BaseMessage], operator.add]
    turn_index: int
    debate_complete: bool
    verdict: str
    scores: dict[str, int]


# ---------------------------------------------------------------------------
# Pydantic schema for judge verdict
# ---------------------------------------------------------------------------

@dataclass
class ArgumentScore:
    """Score for one side's overall argument quality."""
    side: str
    score: int       # 1-10
    strengths: list[str]
    weaknesses: list[str]


class JudgeVerdict(BaseModel):
    """The judge's structured evaluation of the debate."""
    proponent_score: int = Field(description="Score for the FOR side, 1-10", ge=1, le=10)
    opponent_score: int = Field(description="Score for the AGAINST side, 1-10", ge=1, le=10)
    winner: Literal["proponent", "opponent", "tie"] = Field(
        description="Who won the debate on argument quality"
    )
    reasoning: str = Field(
        description="Detailed explanation of the verdict"
    )
    key_turning_point: str = Field(
        description="The single most important argument or rebuttal that influenced the outcome"
    )


# ---------------------------------------------------------------------------
# Mock debater agents
# ---------------------------------------------------------------------------

class MockProponentAgent:
    """
    Argues FOR the proposition.

    In production this would be an LLM with a system prompt like:
      "You are a skilled debater. Your role is to argue strongly FOR the
       given proposition. Use evidence, logical reasoning, and address
       counterarguments. Keep each argument to 150 words."
    """

    def argue(self, proposition: str, turn: int, opponent_last_arg: str = "") -> str:
        if turn == 1:  # Opening argument
            return (
                f"[Proponent - Opening]\n"
                f"I strongly SUPPORT the proposition: '{proposition}'\n\n"
                f"First, consider the empirical evidence: multiple peer-reviewed studies "
                f"demonstrate consistent positive outcomes. Second, the economic analysis "
                f"shows a net benefit to all stakeholders. Third, historical precedents "
                f"from analogous situations confirm this approach is sound.\n\n"
                f"The burden of proof lies with those who oppose progress. "
                f"I look forward to defending these positions with rigorous argument."
            )
        else:  # Rebuttal
            return (
                f"[Proponent - Rebuttal]\n"
                f"My opponent raises concerns, but they mischaracterise the evidence.\n\n"
                f"Addressing their points directly:\n"
                f"1. The 'risk' argument ignores existing safeguards and mitigation strategies\n"
                f"2. The cost objection is short-term thinking — long-term ROI is strongly positive\n"
                f"3. The precedent they cite is not analogous to this situation\n\n"
                f"My core argument stands: the evidence supports this proposition. "
                f"I urge the judge to weigh empirical data over speculative concerns."
            )


class MockOpponentAgent:
    """
    Argues AGAINST the proposition.

    In production this would be an LLM with a system prompt like:
      "You are a skilled debater. Your role is to argue strongly AGAINST the
       given proposition. Use evidence, logical reasoning, and address
       counterarguments. Keep each argument to 150 words."
    """

    def argue(self, proposition: str, turn: int, proponent_last_arg: str = "") -> str:
        if turn == 1:  # Response to opening
            return (
                f"[Opponent - Response]\n"
                f"I strongly OPPOSE the proposition: '{proposition}'\n\n"
                f"My opponent's claims rest on cherry-picked evidence. The full dataset "
                f"shows a different picture. Furthermore:\n"
                f"1. The risks are systematically underestimated in their analysis\n"
                f"2. Alternative approaches achieve the same goals with fewer downsides\n"
                f"3. The historical precedents they cite actually support my position\n\n"
                f"The case for this proposition has not been made. "
                f"I will demonstrate why the status quo or an alternative path is preferable."
            )
        else:  # Closing argument
            return (
                f"[Opponent - Closing]\n"
                f"My opponent has failed to address the core objection: risk.\n\n"
                f"To summarise the debate:\n"
                f"- Their opening made three claims; I refuted each with evidence\n"
                f"- Their rebuttal was rhetorical, not substantive\n"
                f"- They have not proposed adequate safeguards for the risks identified\n\n"
                f"The proposition should be rejected on the grounds of unacceptable risk "
                f"and the availability of superior alternatives. The judge should note "
                f"that my opponent offered no concrete data to counter my evidence."
            )


class MockJudgeAgent:
    """
    Evaluates the debate and delivers a verdict.

    The judge has access to the complete debate transcript and must:
    1. Score each side's argument quality independently
    2. Identify the key turning point
    3. Declare a winner based on argument quality (not personal belief)

    In production this would be a capable LLM (gpt-4o) with a structured
    output schema for deterministic verdict format.
    """

    def evaluate(
        self,
        proposition: str,
        debate_transcript: str,
    ) -> JudgeVerdict:
        """
        Produce a mock verdict based on debate transcript length/content.
        In production: llm.with_structured_output(JudgeVerdict).invoke(prompt)
        """
        # Heuristic scoring: proponent gets credit for rebuttals, opponent for closing
        pro_score = 7 if "Rebuttal" in debate_transcript else 5
        opp_score = 6 if "Closing" in debate_transcript else 5

        if pro_score > opp_score:
            winner = "proponent"
        elif opp_score > pro_score:
            winner = "opponent"
        else:
            winner = "tie"

        return JudgeVerdict(
            proponent_score=pro_score,
            opponent_score=opp_score,
            winner=winner,
            reasoning=(
                f"Both sides presented structured arguments for '{proposition}'. "
                f"The proponent's rebuttal directly addressed the opponent's risk concerns, "
                f"scoring points for responsiveness. However, the opponent's closing "
                f"argument effectively highlighted the lack of concrete safeguard proposals. "
                f"Overall, argument quality was {'higher for the proponent' if winner == 'proponent' else 'higher for the opponent' if winner == 'opponent' else 'equal'}."
            ),
            key_turning_point=(
                "The proponent's rebuttal in turn 3 failed to provide concrete data "
                "to counter the opponent's risk quantification, leaving the central "
                "objection partially unaddressed."
            ),
        )


# ---------------------------------------------------------------------------
# Node functions
# ---------------------------------------------------------------------------

def proponent_node(state: DebateState) -> dict:
    """
    Proponent argues FOR the proposition.

    Reads the current turn_index to determine whether this is an opening
    argument (turn_index 0) or a rebuttal (turn_index 2).
    """
    turn_number = state["turn_index"]
    print(f"\n[Proponent] Turn {turn_number + 1}")

    agent = MockProponentAgent()

    # Find the opponent's last argument from message history (for rebuttal context)
    opponent_messages = [
        m for m in state["messages"]
        if isinstance(m, HumanMessage) and getattr(m, "name", "") == "opponent"
    ]
    last_opponent_arg = opponent_messages[-1].content if opponent_messages else ""

    argument = agent.argue(
        proposition=state["proposition"],
        turn=1 if turn_number == 0 else 2,
        opponent_last_arg=last_opponent_arg,
    )

    print(f"[Proponent] Argued: {argument[:80]}...")

    # Increment turn index AFTER this node runs
    return {
        "messages": [HumanMessage(content=argument, name="proponent")],
        "turn_index": state["turn_index"] + 1,
    }


def opponent_node(state: DebateState) -> dict:
    """
    Opponent argues AGAINST the proposition.

    Reads the proponent's latest argument from the message history.
    """
    turn_number = state["turn_index"]
    print(f"\n[Opponent] Turn {turn_number + 1}")

    agent = MockOpponentAgent()

    # Find the proponent's last argument (for response context)
    proponent_messages = [
        m for m in state["messages"]
        if isinstance(m, HumanMessage) and getattr(m, "name", "") == "proponent"
    ]
    last_pro_arg = proponent_messages[-1].content if proponent_messages else ""

    argument = agent.argue(
        proposition=state["proposition"],
        turn=1 if turn_number == 1 else 2,
        proponent_last_arg=last_pro_arg,
    )

    print(f"[Opponent] Argued: {argument[:80]}...")

    debate_complete = (state["turn_index"] + 1) >= TOTAL_TURNS

    return {
        "messages": [HumanMessage(content=argument, name="opponent")],
        "turn_index": state["turn_index"] + 1,
        "debate_complete": debate_complete,
    }


def judge_node(state: DebateState) -> dict:
    """
    Judge evaluates the complete debate and delivers a verdict.

    This node only runs AFTER all debate turns are complete.
    It has access to the full transcript via state["messages"].
    """
    print(f"\n[Judge] Evaluating debate transcript ({len(state['messages'])} messages)")

    agent = MockJudgeAgent()

    # Build the full transcript string for the judge to evaluate
    transcript = "\n\n".join(
        f"{getattr(m, 'name', 'unknown').upper()}: {m.content}"
        for m in state["messages"]
        if isinstance(m, HumanMessage) and getattr(m, "name", "") in ("proponent", "opponent")
    )

    verdict = agent.evaluate(state["proposition"], transcript)

    verdict_text = (
        f"[Judge's Verdict]\n\n"
        f"Proposition: '{state['proposition']}'\n\n"
        f"SCORES:\n"
        f"  Proponent (FOR):  {verdict.proponent_score}/10\n"
        f"  Opponent (AGAINST): {verdict.opponent_score}/10\n\n"
        f"WINNER: {verdict.winner.upper()}\n\n"
        f"REASONING: {verdict.reasoning}\n\n"
        f"KEY TURNING POINT: {verdict.key_turning_point}"
    )

    print(f"\n{verdict_text}")

    return {
        "verdict": verdict_text,
        "scores": {
            "proponent": verdict.proponent_score,
            "opponent": verdict.opponent_score,
        },
        "messages": [HumanMessage(content=verdict_text, name="judge")],
    }


# ---------------------------------------------------------------------------
# Turn controller node and routing
# ---------------------------------------------------------------------------

def turn_controller_node(state: DebateState) -> dict:
    """
    Determines whose turn it is based on turn_index.
    This node updates the routing state without doing any agent work.
    """
    turn_index = state.get("turn_index", 0)
    debate_complete = state.get("debate_complete", False)

    if debate_complete or turn_index >= TOTAL_TURNS:
        next_speaker = "judge"
    elif turn_index < len(TURN_ORDER):
        next_speaker = TURN_ORDER[turn_index]
    else:
        next_speaker = "judge"

    print(f"\n[Turn Controller] turn_index={turn_index}, next={next_speaker}")
    return {}  # State is read-only in this node; routing handled by conditional edge


def route_debate(
    state: DebateState,
) -> Literal["proponent", "opponent", "judge"]:
    """
    Conditional edge: routes to the next debater or to the judge.

    This function reads turn_index and debate_complete to determine
    the correct next node.
    """
    if state.get("debate_complete", False) or state.get("turn_index", 0) >= TOTAL_TURNS:
        return "judge"

    turn_index = state.get("turn_index", 0)
    if turn_index < len(TURN_ORDER):
        return TURN_ORDER[turn_index]
    return "judge"


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

def build_debate_graph() -> Any:
    """
    Assemble the debate multi-agent LangGraph.

    Graph topology:
        turn_controller -> [conditional] -> proponent -> turn_controller
                                         -> opponent  -> turn_controller
                                         -> judge     -> END

    The turn_controller acts as a lightweight router without LLM overhead.
    The debate loop runs for TOTAL_TURNS turns, then routes to the judge.
    """
    workflow = StateGraph(DebateState)

    # Add nodes
    workflow.add_node("turn_controller", turn_controller_node)
    workflow.add_node("proponent",       proponent_node)
    workflow.add_node("opponent",        opponent_node)
    workflow.add_node("judge",           judge_node)

    # Entry point: start at the turn controller
    workflow.set_entry_point("turn_controller")

    # Conditional routing from turn controller
    workflow.add_conditional_edges(
        "turn_controller",
        route_debate,
        {
            "proponent": "proponent",
            "opponent":  "opponent",
            "judge":     "judge",
        },
    )

    # Both debaters loop back to the turn controller after speaking
    workflow.add_edge("proponent", "turn_controller")
    workflow.add_edge("opponent",  "turn_controller")

    # Judge terminates the debate
    workflow.add_edge("judge", END)

    return workflow.compile()


# ---------------------------------------------------------------------------
# Main execution
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 70)
    print("Debate Agents Demo")
    print("=" * 70)
    print(f"Debate format: {TOTAL_TURNS} turns ({TURN_ORDER})")

    app = build_debate_graph()

    propositions = [
        "Artificial intelligence will create more jobs than it eliminates by 2030",
        "Open-source LLMs will surpass proprietary models in quality within 5 years",
    ]

    for i, proposition in enumerate(propositions, 1):
        print(f"\n{'#' * 70}")
        print(f"Debate {i}")
        print(f"Proposition: '{proposition}'")
        print(f"{'#' * 70}")

        initial_state: DebateState = {
            "proposition": proposition,
            "messages": [
                HumanMessage(
                    content=f"Debate proposition: '{proposition}'",
                    name="moderator",
                )
            ],
            "turn_index": 0,
            "debate_complete": False,
            "verdict": "",
            "scores": {},
        }

        final_state = app.invoke(initial_state)

        print(f"\n[DEBATE SUMMARY]")
        print(f"  Proposition:        {final_state['proposition']}")
        print(f"  Turns completed:    {final_state['turn_index']}")
        print(f"  Total messages:     {len(final_state['messages'])}")
        if final_state["scores"]:
            pro = final_state["scores"].get("proponent", "N/A")
            opp = final_state["scores"].get("opponent", "N/A")
            print(f"  Proponent score:    {pro}/10")
            print(f"  Opponent score:     {opp}/10")

    print(f"\n{'=' * 70}")
    print("Debate Agents Demo Complete")
    print()
    print("Architecture notes:")
    print(f"1. Turn order managed by turn_index in state (not hard-coded in graph topology)")
    print(f"2. Debate bounded by TOTAL_TURNS={TOTAL_TURNS} — no infinite loops possible")
    print("3. Judge reads the FULL transcript from message history (not just last message)")
    print("4. Turn controller adds no LLM cost — it is pure routing logic")
    print("5. This pattern extends to: code generation -> critique -> revision loops")
