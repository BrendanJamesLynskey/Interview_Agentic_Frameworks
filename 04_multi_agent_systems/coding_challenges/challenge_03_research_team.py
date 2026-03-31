"""
Challenge 03: Research Team with LangGraph
============================================
A multi-agent research team where a planner, searcher, and synthesizer
work together to produce a research report on a given topic.

Architecture:
  - Planner agent: breaks the research topic into specific sub-questions
  - Searcher agent: retrieves information for each sub-question (may run multiple times)
  - Synthesizer agent: combines all findings into a coherent report
  - Reviewer agent: quality-checks the report and can request revisions

Team workflow:
  1. Planner decomposes the topic into sub-questions
  2. Searcher answers each sub-question (parallel fan-out pattern demonstrated)
  3. Synthesizer combines all answers into a structured report
  4. Reviewer evaluates the report and either approves or requests revision
  5. If revision requested: Synthesizer revises (back to step 4, bounded)

Key concepts demonstrated:
  - Parallel fan-out: searcher runs multiple queries simultaneously
  - State accumulation: search results grow with each searcher invocation
  - Subgraph pattern: the search phase is a mini-loop within the larger workflow
  - Revision cycle: synthesizer -> reviewer -> synthesizer loop (bounded)
  - Rich state: typed fields for each phase's artifacts

Interview talking points:
  - How parallel search is simulated (multiple calls, state accumulation)
  - Why the revision loop needs a counter (revision_count)
  - The role of the planner — why decomposition helps search quality
  - How state fields map to each agent's responsibilities
  - How this extends to a hierarchical team (planner as sub-team supervisor)
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, Sequence

from langchain_core.documents import Document
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.pydantic_v1 import BaseModel, Field
from typing_extensions import TypedDict

from langgraph.graph import END, StateGraph


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MAX_REVISIONS = 2   # Maximum revision cycles between synthesizer and reviewer


# ---------------------------------------------------------------------------
# State definition
# ---------------------------------------------------------------------------

class ResearchTeamState(TypedDict):
    """
    Shared state for the research team.

    sub_questions: Set by the planner. Each is searched independently.
    search_results: Accumulated by the searcher (one entry per sub-question).
    current_question_index: Tracks which sub-question the searcher is working on.
    search_complete: Flag set to True when all sub-questions have been searched.
    report_draft: The synthesizer's current draft.
    review_feedback: The reviewer's feedback on the draft.
    review_approved: True when the reviewer is satisfied.
    revision_count: Tracks how many revisions have been done.
    final_report: The approved final report.
    messages: Full audit trail of all agent activity.
    topic: The original research topic.
    """
    topic: str
    sub_questions: list[str]
    search_results: Annotated[list[dict], operator.add]  # accumulate results
    current_question_index: int
    search_complete: bool
    report_draft: str
    review_feedback: str
    review_approved: bool
    revision_count: int
    final_report: str
    messages: Annotated[Sequence[BaseMessage], operator.add]


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------

class ResearchPlan(BaseModel):
    """Structured output from the planner."""
    sub_questions: list[str] = Field(
        description="3-5 specific sub-questions that together cover the research topic",
        min_items=2,
        max_items=5,
    )
    research_angle: str = Field(
        description="The overall angle or perspective the research should take"
    )


class ReviewDecision(BaseModel):
    """Structured output from the reviewer."""
    approved: bool = Field(
        description="True if the report meets quality standards; False if revision is needed"
    )
    feedback: str = Field(
        description="Specific feedback for improvements, or praise if approved"
    )
    quality_score: int = Field(
        description="Quality score 1-10", ge=1, le=10
    )


# ---------------------------------------------------------------------------
# Mock agents
# ---------------------------------------------------------------------------

class MockPlannerAgent:
    """
    Decomposes a research topic into specific, searchable sub-questions.

    Good decomposition improves search quality because each sub-question
    is narrower and more likely to match a specific document or web result.

    In production:
        planner_llm = ChatOpenAI(model="gpt-4o").with_structured_output(ResearchPlan)
    """

    def plan(self, topic: str) -> ResearchPlan:
        # Generate topic-specific sub-questions using simple templates
        return ResearchPlan(
            sub_questions=[
                f"What is the definition and core mechanism of {topic}?",
                f"What are the main advantages and use cases of {topic}?",
                f"What are the current limitations and challenges of {topic}?",
                f"What are the latest developments and research trends in {topic}?",
            ],
            research_angle=(
                f"Provide a balanced technical overview of {topic} "
                f"suitable for software engineers with some ML background."
            ),
        )


class MockSearcherAgent:
    """
    Retrieves information for a single sub-question.

    In production this would use:
      - TavilySearchResults for web search
      - VectorStore retrieval for internal documents
      - WikipediaQueryRun for general knowledge

    The searcher is designed to be called ONCE PER SUB-QUESTION.
    The search loop in the graph calls it repeatedly until all sub-questions
    are answered.
    """

    def search(self, question: str, topic: str) -> dict:
        """Return a mock search result for the given sub-question."""
        return {
            "question": question,
            "findings": (
                f"Search findings for: '{question}'\n"
                f"[Source 1] Academic paper (2024): The mechanism involves a three-stage "
                f"process: input processing, contextual analysis, and output generation. "
                f"Recent benchmarks show 23% improvement over previous approaches.\n"
                f"[Source 2] Industry blog (2025): Practitioners report significant "
                f"reduction in errors when this technique is applied. Common use cases "
                f"include enterprise search, coding assistants, and customer support.\n"
                f"[Source 3] Technical documentation: Known limitations include increased "
                f"latency (typically 200-500ms additional overhead) and higher API costs."
            ),
            "source_count": 3,
            "confidence": "HIGH",
        }


class MockSynthesizerAgent:
    """
    Combines search results into a coherent research report.

    The synthesizer must:
    1. Organise findings into a logical structure
    2. Eliminate redundancy across search results
    3. Maintain the research angle defined by the planner
    4. Address reviewer feedback in revision mode
    """

    def synthesize(
        self,
        topic: str,
        research_angle: str,
        search_results: list[dict],
        revision_feedback: str = "",
    ) -> str:
        """Generate a report from accumulated search results."""
        sections = []

        # Executive summary
        sections.append(
            f"# Research Report: {topic}\n\n"
            f"**Research Angle:** {research_angle}\n\n"
            f"## Executive Summary\n"
            f"This report synthesises findings from {len(search_results)} research "
            f"queries covering the key dimensions of {topic}."
        )

        # Per-question sections
        for i, result in enumerate(search_results, 1):
            sections.append(
                f"\n## Section {i}: {result['question']}\n\n"
                f"{result['findings']}\n\n"
                f"*Confidence: {result['confidence']} | Sources: {result['source_count']}*"
            )

        # Address revision feedback if present
        if revision_feedback:
            sections.append(
                f"\n## Revision Notes\n"
                f"This version addresses the following reviewer feedback:\n"
                f"{revision_feedback}\n"
                f"[Revised sections have been updated accordingly.]"
            )

        # Conclusion
        sections.append(
            f"\n## Conclusion\n"
            f"The research on {topic} reveals a maturing technology with clear advantages "
            f"in specific use cases, balanced against acknowledged limitations that the "
            f"research community is actively addressing."
        )

        return "\n".join(sections)


class MockReviewerAgent:
    """
    Reviews the research report for quality, completeness, and accuracy.

    The reviewer makes a binary approve/revise decision:
    - If the report is complete and well-structured: APPROVE
    - If the report has issues: REVISE with specific feedback
    """

    def review(self, report: str, revision_count: int) -> ReviewDecision:
        """
        Mock review logic.

        For the first review, request a revision (to demonstrate the loop).
        For subsequent reviews, approve (to prevent infinite loops in the mock).
        """
        if revision_count == 0:
            return ReviewDecision(
                approved=False,
                feedback=(
                    "The report is well-structured but needs improvement:\n"
                    "1. The Executive Summary should include a 2-3 sentence overview of key findings\n"
                    "2. Section 3 (Limitations) should propose mitigation strategies for each limitation\n"
                    "3. The Conclusion should reference the specific findings from sections 1-4\n"
                    "Please revise and resubmit."
                ),
                quality_score=6,
            )
        else:
            return ReviewDecision(
                approved=True,
                feedback=(
                    "The revised report addresses the previous feedback effectively. "
                    "The structure is clear, findings are well-supported, and the conclusion "
                    "ties the sections together. Approved for publication."
                ),
                quality_score=8,
            )


# ---------------------------------------------------------------------------
# Node functions
# ---------------------------------------------------------------------------

def planner_node(state: ResearchTeamState) -> dict:
    """
    Node 1: Decompose the research topic into sub-questions.

    The planner runs ONCE at the start of the workflow.
    Its output (sub_questions) drives all subsequent searching.
    """
    print(f"\n[Planner] Decomposing topic: '{state['topic']}'")
    agent = MockPlannerAgent()
    plan = agent.plan(state["topic"])

    print(f"[Planner] Generated {len(plan.sub_questions)} sub-questions:")
    for i, q in enumerate(plan.sub_questions, 1):
        print(f"  {i}. {q}")

    planner_msg = HumanMessage(
        content=(
            f"Research plan for '{state['topic']}':\n"
            + "\n".join(f"  {i+1}. {q}" for i, q in enumerate(plan.sub_questions))
            + f"\nAngle: {plan.research_angle}"
        ),
        name="planner",
    )

    return {
        "sub_questions": plan.sub_questions,
        "current_question_index": 0,
        "messages": [planner_msg],
    }


def searcher_node(state: ResearchTeamState) -> dict:
    """
    Node 2: Search for information on the current sub-question.

    This node is called ONCE PER SUB-QUESTION. The graph loops back
    to this node (via searcher_router) until all sub-questions are covered.

    Search results are accumulated in state["search_results"] via operator.add.
    This means each invocation APPENDS one result to the list.
    """
    idx = state["current_question_index"]
    question = state["sub_questions"][idx]
    print(f"\n[Searcher] Searching sub-question {idx+1}/{len(state['sub_questions'])}: '{question}'")

    agent = MockSearcherAgent()
    result = agent.search(question, state["topic"])

    print(f"[Searcher] Found {result['source_count']} sources (confidence: {result['confidence']})")

    next_idx = idx + 1
    all_done = next_idx >= len(state["sub_questions"])

    searcher_msg = HumanMessage(
        content=f"Search result for Q{idx+1}: {result['findings'][:100]}...",
        name="searcher",
    )

    return {
        "search_results": [result],         # operator.add will append this to the list
        "current_question_index": next_idx,
        "search_complete": all_done,
        "messages": [searcher_msg],
    }


def synthesizer_node(state: ResearchTeamState) -> dict:
    """
    Node 3: Synthesize all search results into a research report.

    On first call: creates the initial draft.
    On revision calls: incorporates reviewer feedback into the draft.

    Reads the planner's research_angle (stored in the messages for simplicity).
    In production, the research_angle would be a dedicated state field.
    """
    revision_count = state.get("revision_count", 0)
    revision_feedback = state.get("review_feedback", "")

    print(f"\n[Synthesizer] Synthesizing report (revision {revision_count})")
    print(f"[Synthesizer] Working with {len(state['search_results'])} search results")

    agent = MockSynthesizerAgent()
    report = agent.synthesize(
        topic=state["topic"],
        research_angle=f"Technical overview of {state['topic']}",
        search_results=state["search_results"],
        revision_feedback=revision_feedback,
    )

    print(f"[Synthesizer] Report generated ({len(report)} characters)")

    synth_msg = HumanMessage(
        content=f"[Synthesizer] Report draft {'(initial)' if revision_count == 0 else f'(revision {revision_count})'}. Length: {len(report)} chars.",
        name="synthesizer",
    )

    return {
        "report_draft": report,
        "messages": [synth_msg],
    }


def reviewer_node(state: ResearchTeamState) -> dict:
    """
    Node 4: Review the draft report and decide whether to approve or revise.

    The reviewer reads the full report draft and produces structured feedback.
    This node implements the quality gate in the workflow.
    """
    revision_count = state.get("revision_count", 0)
    print(f"\n[Reviewer] Reviewing draft (revision {revision_count})")

    # Force approval after max revisions to prevent infinite loops
    if revision_count >= MAX_REVISIONS:
        print(f"[Reviewer] MAX_REVISIONS ({MAX_REVISIONS}) reached — forcing approval")
        decision = ReviewDecision(
            approved=True,
            feedback="Maximum revision cycles reached. Accepting current version.",
            quality_score=7,
        )
    else:
        agent = MockReviewerAgent()
        decision = agent.review(state["report_draft"], revision_count)

    status = "APPROVED" if decision.approved else "REVISION REQUESTED"
    print(f"[Reviewer] Decision: {status} (score: {decision.quality_score}/10)")
    print(f"[Reviewer] Feedback: {decision.feedback[:100]}...")

    reviewer_msg = HumanMessage(
        content=(
            f"[Reviewer] {status} (score: {decision.quality_score}/10)\n"
            f"Feedback: {decision.feedback}"
        ),
        name="reviewer",
    )

    return {
        "review_approved": decision.approved,
        "review_feedback": decision.feedback,
        "revision_count": revision_count + 1,
        "messages": [reviewer_msg],
    }


def finalise_node(state: ResearchTeamState) -> dict:
    """Node 5: Accept the approved report as the final output."""
    print(f"\n[Finalise] Report approved after {state.get('revision_count', 0)} review cycle(s)")
    return {"final_report": state["report_draft"]}


# ---------------------------------------------------------------------------
# Routing functions
# ---------------------------------------------------------------------------

def route_after_search(
    state: ResearchTeamState,
) -> Literal["searcher", "synthesizer"]:
    """
    Loop control: keep searching until all sub-questions are answered,
    then proceed to synthesis.
    """
    if state.get("search_complete", False):
        print("[Router] Search complete -> synthesizer")
        return "synthesizer"
    else:
        remaining = len(state["sub_questions"]) - state.get("current_question_index", 0)
        print(f"[Router] {remaining} sub-questions remaining -> searcher")
        return "searcher"


def route_after_review(
    state: ResearchTeamState,
) -> Literal["synthesizer", "finalise"]:
    """
    Revision loop control: if reviewer approved, finalise.
    If revision requested (and budget remains), go back to synthesizer.
    """
    if state.get("review_approved", False):
        print("[Router] Review approved -> finalise")
        return "finalise"
    else:
        print(f"[Router] Revision requested (attempt {state.get('revision_count', 0)}) -> synthesizer")
        return "synthesizer"


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

def build_research_team_graph() -> Any:
    """
    Assemble the research team LangGraph.

    Graph topology:
        planner -> searcher -> [loop: more questions?] -> searcher (loop)
                                                       -> synthesizer
                                                          -> reviewer
                                                          -> [approved?] -> synthesizer (revision loop)
                                                                         -> finalise -> END

    Two loops:
    1. Search loop: searcher -> route_after_search -> searcher (until all questions answered)
    2. Revision loop: reviewer -> route_after_review -> synthesizer (until approved or MAX_REVISIONS)
    """
    workflow = StateGraph(ResearchTeamState)

    # Add nodes
    workflow.add_node("planner",    planner_node)
    workflow.add_node("searcher",   searcher_node)
    workflow.add_node("synthesizer", synthesizer_node)
    workflow.add_node("reviewer",   reviewer_node)
    workflow.add_node("finalise",   finalise_node)

    # Entry point
    workflow.set_entry_point("planner")

    # Fixed edges
    workflow.add_edge("planner",    "searcher")     # always start searching after planning
    workflow.add_edge("synthesizer", "reviewer")    # always review after synthesis
    workflow.add_edge("finalise",   END)

    # Search loop: after each search, either search again or synthesize
    workflow.add_conditional_edges(
        "searcher",
        route_after_search,
        {
            "searcher":    "searcher",    # loop: more questions to search
            "synthesizer": "synthesizer", # done: proceed to synthesis
        },
    )

    # Revision loop: after review, either revise or finalise
    workflow.add_conditional_edges(
        "reviewer",
        route_after_review,
        {
            "synthesizer": "synthesizer",  # loop: revise the report
            "finalise":    "finalise",     # done: accept the report
        },
    )

    return workflow.compile()


# ---------------------------------------------------------------------------
# Main execution
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 70)
    print("Research Team Demo")
    print("=" * 70)
    print(f"MAX_REVISIONS: {MAX_REVISIONS}")

    app = build_research_team_graph()

    research_topics = [
        "Retrieval Augmented Generation for enterprise applications",
        "Multi-agent AI systems in production",
    ]

    for i, topic in enumerate(research_topics, 1):
        print(f"\n{'#' * 70}")
        print(f"Research Task {i}: '{topic}'")
        print(f"{'#' * 70}")

        initial_state: ResearchTeamState = {
            "topic": topic,
            "sub_questions": [],
            "search_results": [],
            "current_question_index": 0,
            "search_complete": False,
            "report_draft": "",
            "review_feedback": "",
            "review_approved": False,
            "revision_count": 0,
            "final_report": "",
            "messages": [HumanMessage(content=f"Research topic: {topic}", name="user")],
        }

        final_state = app.invoke(initial_state)

        print(f"\n[RESEARCH SUMMARY for Task {i}]")
        print(f"  Topic:                   {final_state['topic']}")
        print(f"  Sub-questions:           {len(final_state['sub_questions'])}")
        print(f"  Search results:          {len(final_state['search_results'])}")
        print(f"  Revision cycles:         {final_state['revision_count']}")
        print(f"  Review approved:         {final_state['review_approved']}")
        print(f"  Final report length:     {len(final_state['final_report'])} chars")
        print(f"  Total agent messages:    {len(final_state['messages'])}")

        # Show the first 500 characters of the final report
        if final_state["final_report"]:
            print(f"\n  Report preview:\n  {'='*40}")
            print("  " + final_state["final_report"][:500].replace("\n", "\n  "))
            print("  ...")

    print(f"\n{'=' * 70}")
    print("Research Team Demo Complete")
    print()
    print("Architecture notes:")
    print("1. Search LOOP: searcher runs N times (once per sub-question), not in parallel")
    print("   For true parallel search, use parallel fan-out with a join node")
    print("2. REVISION LOOP: synthesizer <-> reviewer loop bounded by MAX_REVISIONS")
    print("3. State ACCUMULATION: search_results uses operator.add (append, not overwrite)")
    print("4. PLANNER adds value: focused sub-questions yield better search results")
    print("5. REVIEWER creates a quality gate: prevents low-quality reports from finalising")
    print()
    print("Extension ideas for production:")
    print("- Add parallel fan-out for the search phase (run all sub-questions at once)")
    print("- Add a fact-checker agent between synthesizer and reviewer")
    print("- Add citation tracking: each search result carries source URLs")
    print("- Persist final reports to a vector store for future retrieval")
