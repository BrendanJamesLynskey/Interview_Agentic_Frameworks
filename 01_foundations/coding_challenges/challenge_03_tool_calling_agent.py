"""
Challenge 03: Tool-Calling Agent
==================================
Build a complete tool-calling agent that:
  1. Has access to custom tools (calculator, unit converter, web search mock)
  2. Uses the LLM to decide which tool to call
  3. Executes tools and feeds results back to the LLM
  4. Loops until the LLM produces a final answer (no more tool calls)

Two implementations are shown:
  - Manual loop: explicitly handles the tool call / tool result cycle
  - LangGraph loop: uses StateGraph + ToolNode for the same behaviour

Key concepts:
  - @tool decorator and StructuredTool
  - bind_tools() and tool schemas
  - AIMessage.tool_calls structure
  - ToolMessage with tool_call_id
  - Parallel tool calls (multiple tool calls in one LLM response)
  - Error handling in tool execution

Note: Uses a mock LLM for standalone execution. For a real LLM:
  from langchain_openai import ChatOpenAI
  llm = ChatOpenAI(model="gpt-4o-mini")
"""

import math
import json
from typing import Any, Annotated, TypedDict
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


# ---------------------------------------------------------------------------
# Tool definitions
# ---------------------------------------------------------------------------

@tool
def calculator(expression: str) -> str:
    """Evaluate a mathematical expression and return the result.

    Supports standard arithmetic operators (+, -, *, /, **, %), trigonometric
    functions (sin, cos, tan), sqrt, log, and abs. Use Python expression syntax.

    Args:
        expression: A mathematical expression string, e.g. '2 ** 10' or 'sqrt(144)'.

    Returns:
        The numeric result as a string, or an error message if evaluation fails.
    """
    # Restricted evaluation: only safe math functions allowed
    safe_namespace = {
        "__builtins__": {},
        "sqrt": math.sqrt,
        "sin": math.sin,
        "cos": math.cos,
        "tan": math.tan,
        "log": math.log,
        "log10": math.log10,
        "abs": abs,
        "round": round,
        "pi": math.pi,
        "e": math.e,
        "pow": math.pow,
        "ceil": math.ceil,
        "floor": math.floor,
    }
    try:
        result = eval(expression, safe_namespace)
        return f"{result}"
    except ZeroDivisionError:
        return "Error: Division by zero."
    except Exception as e:
        return f"Error evaluating '{expression}': {e}"


@tool
def unit_converter(value: float, from_unit: str, to_unit: str) -> str:
    """Convert a value between units of measurement.

    Supported conversions:
      Length: metres, feet, inches, kilometres, miles, centimetres
      Weight: kilograms, pounds, ounces, grams
      Temperature: celsius, fahrenheit, kelvin

    Args:
        value: The numeric value to convert.
        from_unit: The unit to convert from (e.g., 'metres', 'celsius').
        to_unit: The unit to convert to (e.g., 'feet', 'fahrenheit').

    Returns:
        The converted value with units as a string.
    """
    conversions: dict[str, dict[str, float]] = {
        # Length — base: metres
        "metres": 1.0, "meters": 1.0, "m": 1.0,
        "feet": 0.3048, "foot": 0.3048, "ft": 0.3048,
        "inches": 0.0254, "inch": 0.0254, "in": 0.0254,
        "kilometres": 1000.0, "kilometers": 1000.0, "km": 1000.0,
        "miles": 1609.344, "mile": 1609.344, "mi": 1609.344,
        "centimetres": 0.01, "centimeters": 0.01, "cm": 0.01,
        # Weight — base: kilograms
        "kilograms": 1.0, "kg": 1.0,
        "pounds": 0.453592, "pound": 0.453592, "lbs": 0.453592, "lb": 0.453592,
        "ounces": 0.0283495, "ounce": 0.0283495, "oz": 0.0283495,
        "grams": 0.001, "gram": 0.001, "g": 0.001,
    }

    from_lower = from_unit.lower()
    to_lower = to_unit.lower()

    # Special case: temperature conversions
    temp_units = {"celsius", "fahrenheit", "kelvin", "c", "f", "k"}
    if from_lower in temp_units or to_lower in temp_units:
        return _convert_temperature(value, from_lower, to_lower)

    if from_lower not in conversions:
        return f"Error: Unknown unit '{from_unit}'."
    if to_lower not in conversions:
        return f"Error: Unknown unit '{to_unit}'."

    # Convert via base unit
    value_in_base = value * conversions[from_lower]
    result = value_in_base / conversions[to_lower]
    return f"{value} {from_unit} = {result:.4f} {to_unit}"


def _convert_temperature(value: float, from_unit: str, to_unit: str) -> str:
    """Convert between Celsius, Fahrenheit, and Kelvin."""
    # Normalise to Celsius first
    if from_unit in ("fahrenheit", "f"):
        celsius = (value - 32) * 5 / 9
    elif from_unit in ("kelvin", "k"):
        celsius = value - 273.15
    elif from_unit in ("celsius", "c"):
        celsius = value
    else:
        return f"Error: Unknown temperature unit '{from_unit}'."

    # Convert from Celsius to target
    if to_unit in ("fahrenheit", "f"):
        result = celsius * 9 / 5 + 32
        target_label = "Fahrenheit"
    elif to_unit in ("kelvin", "k"):
        result = celsius + 273.15
        target_label = "Kelvin"
    elif to_unit in ("celsius", "c"):
        result = celsius
        target_label = "Celsius"
    else:
        return f"Error: Unknown temperature unit '{to_unit}'."

    return f"{value} {from_unit} = {result:.2f} {target_label}"


@tool
def web_search(query: str, max_results: int = 3) -> str:
    """Search the web for information about a topic.

    Use this tool when you need current information, factual data, or
    details that may not be in your training data.

    Args:
        query: The search query string.
        max_results: Maximum number of results to return (1-5).

    Returns:
        Mock search results with titles and snippets.
    """
    # Mock search results — in production replace with a real search API
    mock_database: dict[str, list[dict]] = {
        "python": [
            {"title": "Python 3.13 Release Notes", "snippet": "Python 3.13 adds a new JIT compiler and improved error messages..."},
            {"title": "Python Official Documentation", "snippet": "Comprehensive reference for Python standard library and language features..."},
        ],
        "langchain": [
            {"title": "LangChain LCEL Documentation", "snippet": "LangChain Expression Language (LCEL) provides a composable interface for building chains..."},
            {"title": "LangGraph Overview", "snippet": "LangGraph extends LangChain for building stateful, multi-actor applications..."},
        ],
        "default": [
            {"title": f"Search result for: {query}", "snippet": f"This is a mock result for the query '{query}'. In production, use a real search API."},
        ],
    }

    query_lower = query.lower()
    results = mock_database.get("default")
    for key in mock_database:
        if key in query_lower:
            results = mock_database[key]
            break

    output_lines = [f"Search results for: '{query}'"]
    for i, r in enumerate(results[:max_results], 1):
        output_lines.append(f"\n[{i}] {r['title']}")
        output_lines.append(f"    {r['snippet']}")

    return "\n".join(output_lines)


# ---------------------------------------------------------------------------
# All tools in a registry
# ---------------------------------------------------------------------------

TOOLS: list[BaseTool] = [calculator, unit_converter, web_search]
TOOL_MAP: dict[str, BaseTool] = {t.name: t for t in TOOLS}


# ---------------------------------------------------------------------------
# Mock LLM that simulates tool-calling behaviour
# ---------------------------------------------------------------------------

class MockToolCallingLLM(BaseChatModel):
    """
    Mock LLM that simulates multi-turn tool-calling conversations.

    Turn 0: Issues tool call(s) based on the user's question.
    Turn 1: After receiving tool results, produces a final answer.
    """

    model_name: str = "mock-tool-caller"
    _call_count: int = 0

    @property
    def _llm_type(self) -> str:
        return "mock-tool-calling"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        # Count how many ToolMessages are in the conversation
        tool_messages_seen = sum(1 for m in messages if isinstance(m, ToolMessage))

        if tool_messages_seen == 0:
            # No tool results yet — decide which tools to call
            message = self._decide_tool_calls(messages)
        else:
            # We have tool results — produce final answer
            message = self._produce_final_answer(messages)

        return ChatResult(generations=[ChatGeneration(message=message)])

    def _decide_tool_calls(self, messages: list[BaseMessage]) -> AIMessage:
        """Simulate the LLM deciding to call tools."""
        last_human = next(
            (m.content for m in reversed(messages) if isinstance(m, HumanMessage)),
            ""
        )
        lower = last_human.lower()

        tool_calls = []

        if "convert" in lower and ("kg" in lower or "pound" in lower or "celsius" in lower or "fahrenheit" in lower):
            tool_calls.append({
                "id": "call_convert_001",
                "name": "unit_converter",
                "args": self._extract_conversion_args(lower),
            })

        if any(op in lower for op in ["calculate", "compute", "what is", "sqrt", "**", "^", "×", "÷"]):
            expr = self._extract_expression(lower)
            tool_calls.append({
                "id": "call_calc_001",
                "name": "calculator",
                "args": {"expression": expr},
            })

        if "search" in lower or "look up" in lower or "find" in lower:
            tool_calls.append({
                "id": "call_search_001",
                "name": "web_search",
                "args": {"query": last_human, "max_results": 2},
            })

        # Default: if nothing matched, use calculator for any math-looking query
        if not tool_calls and any(c.isdigit() for c in lower):
            tool_calls.append({
                "id": "call_calc_002",
                "name": "calculator",
                "args": {"expression": self._extract_expression(lower)},
            })

        if not tool_calls:
            # No tools needed — answer directly
            return AIMessage(content=f"I can answer that directly: {last_human}")

        return AIMessage(content="", tool_calls=tool_calls)

    def _extract_expression(self, text: str) -> str:
        """Very naive expression extraction for mock purposes."""
        # Look for patterns like "2 + 3", "sqrt(16)", etc.
        import re
        match = re.search(r"[\d\.\s\+\-\*\/\^\(\)sqrtlogabs]+", text)
        if match:
            expr = match.group().strip()
            expr = expr.replace("^", "**")
            return expr if expr else "2 + 2"
        return "2 + 2"

    def _extract_conversion_args(self, text: str) -> dict:
        """Extract conversion arguments from text."""
        if "kg" in text and "pound" in text:
            return {"value": 70.0, "from_unit": "kilograms", "to_unit": "pounds"}
        if "celsius" in text and "fahrenheit" in text:
            return {"value": 100.0, "from_unit": "celsius", "to_unit": "fahrenheit"}
        return {"value": 1.0, "from_unit": "metres", "to_unit": "feet"}

    def _produce_final_answer(self, messages: list[BaseMessage]) -> AIMessage:
        """Produce a final answer using tool results."""
        tool_results = [
            f"- {m.name}: {m.content}"
            for m in messages
            if isinstance(m, ToolMessage)
        ]
        results_text = "\n".join(tool_results)
        return AIMessage(
            content=f"Based on the tool results:\n{results_text}\n\nThis is the final answer synthesised from the above information."
        )


# ---------------------------------------------------------------------------
# Implementation A: Manual tool-calling loop
# ---------------------------------------------------------------------------

def run_manual_agent(
    user_input: str,
    llm: BaseChatModel,
    tools: list[BaseTool],
    max_iterations: int = 10,
    verbose: bool = True,
) -> str:
    """
    Manual implementation of the tool-calling agent loop.

    Iteration:
      1. Call LLM with current messages
      2. If response has tool_calls -> execute tools, add ToolMessages, repeat
      3. If no tool_calls -> return response content (final answer)
    """
    tool_registry = {t.name: t for t in tools}
    llm_with_tools = llm.bind_tools(tools)
    messages: list[BaseMessage] = [HumanMessage(content=user_input)]

    if verbose:
        print(f"\n[Manual Agent] User: {user_input}")

    for iteration in range(max_iterations):
        if verbose:
            print(f"  [Iteration {iteration + 1}] Calling LLM...")

        response: AIMessage = llm_with_tools.invoke(messages)
        messages.append(response)

        # No tool calls means the LLM has produced its final answer
        if not response.tool_calls:
            if verbose:
                print(f"  [Final Answer] {response.content}")
            return response.content

        if verbose:
            print(f"  [Tool Calls] {[tc['name'] for tc in response.tool_calls]}")

        # Execute all tool calls (may be multiple — parallel tool calling)
        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            tool_call_id = tool_call["id"]

            if tool_name not in tool_registry:
                tool_result = f"Error: Tool '{tool_name}' not found. Available: {list(tool_registry.keys())}"
            else:
                try:
                    tool_result = str(tool_registry[tool_name].invoke(tool_args))
                    if verbose:
                        print(f"  [{tool_name}] {tool_args} -> {tool_result[:80]}")
                except Exception as exc:
                    tool_result = f"Tool execution error: {exc}"
                    if verbose:
                        print(f"  [{tool_name}] ERROR: {exc}")

            messages.append(
                ToolMessage(
                    content=tool_result,
                    tool_call_id=tool_call_id,
                    name=tool_name,
                )
            )

    return "Agent reached maximum iterations without a final answer."


# ---------------------------------------------------------------------------
# Implementation B: LangGraph-based agent
# ---------------------------------------------------------------------------

class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def build_langgraph_agent(llm: BaseChatModel, tools: list[BaseTool]):
    """
    LangGraph implementation of the tool-calling agent.

    Graph structure:
      START -> agent -> [tools -> agent]* -> END

    The conditional edge checks whether the last AIMessage has tool calls:
      - Yes -> route to "tools" node (ToolNode executes them, loops back)
      - No  -> route to END
    """
    llm_with_tools = llm.bind_tools(tools)

    def agent_node(state: AgentState) -> dict:
        """Call the LLM and return the response message."""
        response = llm_with_tools.invoke(state["messages"])
        return {"messages": [response]}

    def should_continue(state: AgentState) -> str:
        """Router: loop back if there are tool calls, otherwise end."""
        last_message = state["messages"][-1]
        if isinstance(last_message, AIMessage) and last_message.tool_calls:
            return "tools"
        return END

    # ToolNode automatically handles tool execution and ToolMessage creation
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
    graph.add_edge("tools", "agent")  # after tools, go back to agent

    return graph.compile()


def run_langgraph_agent(
    user_input: str,
    llm: BaseChatModel,
    tools: list[BaseTool],
    verbose: bool = True,
) -> str:
    """Run the LangGraph-based agent and return the final answer."""
    app = build_langgraph_agent(llm, tools)

    if verbose:
        print(f"\n[LangGraph Agent] User: {user_input}")

    result = app.invoke(
        {"messages": [HumanMessage(content=user_input)]}
    )

    final_message = result["messages"][-1]
    if verbose:
        # Show tool usage summary
        tool_msgs = [m for m in result["messages"] if isinstance(m, ToolMessage)]
        if tool_msgs:
            print(f"  Tools used: {[m.name for m in tool_msgs]}")
        print(f"  [Final Answer] {final_message.content}")

    return final_message.content


# ---------------------------------------------------------------------------
# Entry point with example queries
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Challenge 03: Tool-Calling Agent")
    print("=" * 60)

    llm = MockToolCallingLLM()

    # Show tool schemas (what the LLM sees)
    print("\n[Tool schemas sent to the LLM]")
    for t in TOOLS:
        schema = t.tool_call_schema.model_json_schema()
        print(f"\n  {t.name}:")
        print(f"    description: {t.description[:80]}...")
        params = schema.get("properties", {})
        print(f"    parameters: {list(params.keys())}")

    print("\n" + "=" * 60)
    print("MANUAL AGENT EXAMPLES")
    print("=" * 60)

    queries = [
        "Convert 70 kg to pounds.",
        "Calculate sqrt(144) + 2 ** 8.",
        "Search for information about LangChain.",
    ]

    for query in queries:
        run_manual_agent(query, llm, TOOLS, verbose=True)

    print("\n" + "=" * 60)
    print("LANGGRAPH AGENT EXAMPLES")
    print("=" * 60)

    for query in queries:
        run_langgraph_agent(query, llm, TOOLS, verbose=True)

    # Demonstrate direct tool invocation (outside the agent loop)
    print("\n" + "=" * 60)
    print("DIRECT TOOL INVOCATION")
    print("=" * 60)
    print(f"calculator('2 ** 10'): {calculator.invoke({'expression': '2 ** 10'})}")
    print(f"unit_converter(100, 'celsius', 'fahrenheit'): "
          f"{unit_converter.invoke({'value': 100, 'from_unit': 'celsius', 'to_unit': 'fahrenheit'})}")
    print(f"web_search('python', 2): {web_search.invoke({'query': 'python', 'max_results': 2})}")
