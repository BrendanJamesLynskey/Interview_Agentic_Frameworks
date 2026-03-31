"""
Challenge 01: ReAct Agent with LangGraph
==========================================
Build a complete ReAct (Reason + Act) agent using LangGraph.

Architecture:
  START -> agent -> [tools -> agent]* -> END

The agent node calls the LLM with bound tools. The conditional edge checks
whether the LLM produced tool calls. If yes, the ToolNode executes them and
routes back to the agent. If no, the graph terminates with the final answer.

Key concepts demonstrated:
  - StateGraph with Annotated message list
  - ToolNode for automatic tool execution
  - Conditional edges for the tool-calling loop
  - bind_tools() for attaching tool schemas to the LLM
  - Thread-based memory via MemorySaver checkpointer
  - Streaming agent responses

Note: Uses a mock LLM for standalone execution. Replace MockReActLLM with:
  from langchain_openai import ChatOpenAI
  llm = ChatOpenAI(model="gpt-4o-mini")
"""

import math
from typing import Any, Annotated, TypedDict, Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool, BaseTool
from langchain_core.callbacks.manager import CallbackManagerForLLMRun

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver


# ---------------------------------------------------------------------------
# Tool definitions
# ---------------------------------------------------------------------------

@tool
def calculator(expression: str) -> str:
    """Evaluate a mathematical expression.

    Supports: +, -, *, /, **, %, sqrt, sin, cos, tan, log, abs, pi, e.
    Use Python syntax. Example: 'sqrt(16) + 2**8'.

    Args:
        expression: Mathematical expression string.

    Returns:
        Numeric result as a string, or an error message.
    """
    safe = {
        "__builtins__": {},
        "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos, "tan": math.tan,
        "log": math.log, "log10": math.log10, "abs": abs, "round": round,
        "pi": math.pi, "e": math.e, "pow": math.pow,
    }
    try:
        return str(eval(expression, safe))
    except Exception as exc:
        return f"Error: {exc}"


@tool
def word_counter(text: str) -> str:
    """Count the number of words, sentences, and characters in a text string.

    Args:
        text: Any text string.

    Returns:
        A summary with word count, sentence count, and character count.
    """
    words = len(text.split())
    sentences = text.count(".") + text.count("!") + text.count("?")
    chars = len(text)
    chars_no_spaces = len(text.replace(" ", ""))
    return (
        f"Words: {words}, Sentences: {sentences}, "
        f"Characters: {chars} (excluding spaces: {chars_no_spaces})"
    )


@tool
def dictionary_lookup(word: str) -> str:
    """Look up the definition of an English word.

    Use this when the user asks for word definitions, synonyms, or etymology.

    Args:
        word: The English word to look up.

    Returns:
        The definition and a brief example.
    """
    # Mock dictionary — in production, call a real dictionary API
    definitions = {
        "recursion": "The process of defining something in terms of itself; in computer science, a function that calls itself. Example: 'The recursion continued until the base case was reached.'",
        "abstraction": "The process of hiding complex implementation details while exposing only essential features. Example: 'Good abstraction makes code easier to reason about.'",
        "polymorphism": "The ability of different objects to respond to the same interface in different ways. Example: 'Polymorphism allows a dog and a cat to both respond to speak() differently.'",
        "encapsulation": "Bundling data and the methods that operate on that data within a single unit. Example: 'Encapsulation hides internal state from external access.'",
    }
    word_lower = word.lower().strip()
    if word_lower in definitions:
        return f"{word}: {definitions[word_lower]}"
    return f"Definition for '{word}' not found in mock dictionary. In production, query a real API."


TOOLS: list[BaseTool] = [calculator, word_counter, dictionary_lookup]
TOOL_MAP = {t.name: t for t in TOOLS}


# ---------------------------------------------------------------------------
# Mock LLM that simulates multi-turn ReAct reasoning
# ---------------------------------------------------------------------------

class MockReActLLM(BaseChatModel):
    """
    Mock LLM that simulates ReAct-style tool calling.

    Behaviour:
      - If no ToolMessages in history: decides which tools to call
      - If ToolMessages present: synthesises a final answer from results
    """

    model_name: str = "mock-react"

    @property
    def _llm_type(self) -> str:
        return "mock-react"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        tool_results = [m for m in messages if isinstance(m, ToolMessage)]

        if tool_results:
            message = self._synthesise_answer(messages, tool_results)
        else:
            message = self._plan_tool_calls(messages)

        return ChatResult(generations=[ChatGeneration(message=message)])

    def _plan_tool_calls(self, messages: list[BaseMessage]) -> AIMessage:
        """Decide which tools to call based on the user's query."""
        last_human = next(
            (m.content for m in reversed(messages) if isinstance(m, HumanMessage)),
            ""
        )
        lower = last_human.lower()

        tool_calls = []

        # Calculator triggers
        if any(kw in lower for kw in ["calculate", "compute", "math", "sqrt", "square root", "sum"]):
            import re
            expr_match = re.search(r"[\d\s\.\+\-\*\/\(\)sqrtpie]+", lower)
            expression = expr_match.group().strip() if expr_match else "2 + 2"
            expression = expression.replace("square root of ", "sqrt(").replace("pi", "pi")
            if expression.count("sqrt(") > expression.count(")"):
                expression += ")"
            tool_calls.append({
                "id": "call_calc_001",
                "name": "calculator",
                "args": {"expression": expression},
            })

        # Word counter triggers
        if any(kw in lower for kw in ["count words", "word count", "how many words", "character"]):
            # Extract the text to count from the message
            text_to_count = last_human
            tool_calls.append({
                "id": "call_wc_001",
                "name": "word_counter",
                "args": {"text": text_to_count},
            })

        # Dictionary lookup triggers
        if any(kw in lower for kw in ["define", "definition", "what does", "what is the meaning", "look up"]):
            words = last_human.lower().split()
            target_word = "recursion"  # default mock
            for i, w in enumerate(words):
                if w in ("define", "definition") and i + 1 < len(words):
                    target_word = words[i + 1].strip("?.,")
                    break
            tool_calls.append({
                "id": "call_dict_001",
                "name": "dictionary_lookup",
                "args": {"word": target_word},
            })

        if not tool_calls:
            # No tools needed — answer directly
            return AIMessage(
                content=f"I can answer that directly based on my knowledge: "
                        f"The answer to your question about '{last_human[:50]}...' is a direct response."
            )

        return AIMessage(content="", tool_calls=tool_calls)

    def _synthesise_answer(
        self, messages: list[BaseMessage], tool_results: list[ToolMessage]
    ) -> AIMessage:
        """Synthesise a final answer from tool results."""
        results_summary = "\n".join(
            f"- {m.name}: {m.content}" for m in tool_results
        )
        return AIMessage(
            content=(
                f"Based on the tool results:\n{results_summary}\n\n"
                f"Here is a synthesised answer: The tools returned the above information, "
                f"which directly addresses your question."
            )
        )


# ---------------------------------------------------------------------------
# LangGraph ReAct agent
# ---------------------------------------------------------------------------

class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def build_react_agent(llm: BaseChatModel, tools: list[BaseTool]) -> Any:
    """
    Build the ReAct agent graph.

    Graph topology:
      START
        |
      [agent] -- has tool_calls? --> [tools] --> back to [agent]
        |                                               |
      END <------------------------------------------- | (no tool calls)
    """
    llm_with_tools = llm.bind_tools(tools)

    def agent_node(state: AgentState) -> dict:
        """Call the LLM. Returns AIMessage, possibly with tool_calls."""
        response = llm_with_tools.invoke(state["messages"])
        return {"messages": [response]}

    def should_continue(state: AgentState) -> Literal["tools", "__end__"]:
        """Route: if last message has tool_calls -> execute tools; else -> END."""
        last_msg = state["messages"][-1]
        if isinstance(last_msg, AIMessage) and last_msg.tool_calls:
            return "tools"
        return END

    # ToolNode automatically:
    #   1. Reads tool_calls from the last AIMessage
    #   2. Calls each tool by name
    #   3. Returns ToolMessage objects with results
    tool_node = ToolNode(tools, handle_tool_errors=True)

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)

    graph.add_edge(START, "agent")
    graph.add_conditional_edges(
        "agent",
        should_continue,
        {"tools": "tools", END: END},
    )
    graph.add_edge("tools", "agent")  # loop back after tool execution

    return graph.compile()


def build_react_agent_with_memory(llm: BaseChatModel, tools: list[BaseTool]) -> Any:
    """
    Same ReAct agent but with a MemorySaver checkpointer for multi-turn memory.
    """
    llm_with_tools = llm.bind_tools(tools)

    def agent_node(state: AgentState) -> dict:
        response = llm_with_tools.invoke(state["messages"])
        return {"messages": [response]}

    def should_continue(state: AgentState) -> Literal["tools", "__end__"]:
        last_msg = state["messages"][-1]
        if isinstance(last_msg, AIMessage) and last_msg.tool_calls:
            return "tools"
        return END

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")

    checkpointer = MemorySaver()
    return graph.compile(checkpointer=checkpointer)


def run_with_streaming(app: Any, query: str, config: dict | None = None) -> str:
    """
    Stream the agent's execution, printing each event as it occurs.
    Returns the final answer string.
    """
    print(f"\n[Streaming] Query: {query}")
    print("-" * 50)

    final_answer = ""
    invoke_config = config or {}

    for event in app.stream(
        {"messages": [HumanMessage(content=query)]},
        config=invoke_config,
        stream_mode="updates",  # one dict per node execution
    ):
        for node_name, update in event.items():
            if node_name == "agent":
                msgs = update.get("messages", [])
                for msg in msgs:
                    if isinstance(msg, AIMessage):
                        if msg.tool_calls:
                            calls = [f"{tc['name']}({tc['args']})" for tc in msg.tool_calls]
                            print(f"  [Agent] Requesting tools: {calls}")
                        elif msg.content:
                            print(f"  [Agent] Final answer: {msg.content[:100]}...")
                            final_answer = msg.content
            elif node_name == "tools":
                msgs = update.get("messages", [])
                for msg in msgs:
                    if isinstance(msg, ToolMessage):
                        print(f"  [Tool: {msg.name}] Result: {msg.content[:80]}...")

    return final_answer


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Challenge 01: LangGraph ReAct Agent")
    print("=" * 60)

    llm = MockReActLLM()

    # --- Example 1: Stateless agent (no memory between invocations) ---
    print("\n[Example 1: Stateless ReAct Agent]")
    stateless_app = build_react_agent(llm, TOOLS)

    queries = [
        "Calculate the square root of 144 plus 2 to the power of 8.",
        "Define the word 'recursion'.",
        "Count the words in: 'The quick brown fox jumps over the lazy dog'.",
    ]

    for query in queries:
        result = stateless_app.invoke({"messages": [HumanMessage(content=query)]})
        final = result["messages"][-1].content
        print(f"\nQ: {query}")
        print(f"A: {final[:150]}...")
        # Show which tools were used
        tool_calls_made = [
            m.name for m in result["messages"] if isinstance(m, ToolMessage)
        ]
        print(f"   Tools used: {tool_calls_made}")

    # --- Example 2: Agent with persistent memory ---
    print("\n" + "=" * 60)
    print("[Example 2: Agent with MemorySaver (multi-turn)]")
    memory_app = build_react_agent_with_memory(llm, TOOLS)

    # Each session has a unique thread_id
    session_config = {"configurable": {"thread_id": "user-session-demo-001"}}

    turn1 = memory_app.invoke(
        {"messages": [HumanMessage("Define abstraction")]},
        config=session_config
    )
    print(f"\nTurn 1: Define abstraction")
    print(f"Answer: {turn1['messages'][-1].content[:120]}...")

    turn2 = memory_app.invoke(
        {"messages": [HumanMessage("Now define encapsulation")]},
        config=session_config
    )
    print(f"\nTurn 2: Now define encapsulation")
    print(f"Answer: {turn2['messages'][-1].content[:120]}...")
    print(f"Total messages in thread: {len(turn2['messages'])}")

    # --- Example 3: Streaming ---
    print("\n" + "=" * 60)
    print("[Example 3: Streaming Agent Execution]")
    streaming_app = build_react_agent(llm, TOOLS)
    run_with_streaming(streaming_app, "Calculate sqrt(256) and then define polymorphism.")

    # --- Example 4: Inspect tool schemas ---
    print("\n" + "=" * 60)
    print("[Example 4: Tool schemas (what the LLM sees)]")
    for t in TOOLS:
        schema = t.tool_call_schema.model_json_schema()
        props = list(schema.get("properties", {}).keys())
        print(f"  {t.name}: params={props}")

    # --- Example 5: Direct tool invocation (without the agent) ---
    print("\n" + "=" * 60)
    print("[Example 5: Direct tool invocation]")
    print(f"calculator('sqrt(256)'): {calculator.invoke({'expression': 'sqrt(256)' })}")
    print(f"word_counter('hello world'): {word_counter.invoke({'text': 'hello world'})}")
    print(f"dictionary_lookup('recursion'): {dictionary_lookup.invoke({'word': 'recursion'})[:80]}...")
