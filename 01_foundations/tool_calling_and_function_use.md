# Tool Calling and Function Use — Interview Questions

Tool calling (also called function calling) is the mechanism by which LLMs can request the execution of external functions. It is the foundation of all agent architectures. Understanding tool schemas, how models select tools, and how to handle tool results and errors is central to building reliable agents.

---

## Fundamentals

### Q1. What is tool calling and how does it work at the API level?

**Question:** Explain the tool calling mechanism. What does the LLM actually produce when it "calls" a tool?

**Answer:**

Tool calling is not direct function execution by the LLM. The LLM produces a **structured request** (a tool call specification), and the host application is responsible for executing the function and returning the result.

**The exchange at the API level:**

1. **Request:** The application sends a prompt plus a list of tool schemas (JSON Schema format) to the LLM API.
2. **Tool call response:** If the LLM decides a tool is needed, it returns a message where `finish_reason == "tool_calls"` and `tool_calls` is a list of `{id, name, arguments}` objects. The `arguments` field is a JSON string.
3. **Tool execution:** The application parses the `arguments`, calls the actual Python function, and captures the result.
4. **Tool result:** The application appends a `ToolMessage(content=result, tool_call_id=id)` to the message list and sends the updated list back to the LLM.
5. **Final response:** The LLM uses the tool result to generate its final answer, with `finish_reason == "stop"`.

```python
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool

@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    return f"The weather in {city} is sunny and 22°C."

llm = ChatOpenAI(model="gpt-4o-mini")
llm_with_tools = llm.bind_tools([get_weather])

# Step 1: LLM decides to call the tool
messages = [HumanMessage("What's the weather in London?")]
response = llm_with_tools.invoke(messages)
# response.tool_calls = [{"name": "get_weather", "args": {"city": "London"}, "id": "call_abc123"}]

# Step 2: Execute the tool
tool_call = response.tool_calls[0]
tool_result = get_weather.invoke(tool_call["args"])

# Step 3: Feed result back to LLM
messages.append(response)
messages.append(ToolMessage(content=tool_result, tool_call_id=tool_call["id"]))
final_response = llm_with_tools.invoke(messages)
print(final_response.content)
# "The weather in London is sunny and 22°C."
```

---

### Q2. How do you define a tool using the `@tool` decorator?

**Question:** Show how to define a tool with `@tool`. What information is automatically extracted to form the tool schema?

**Answer:**

The `@tool` decorator (from `langchain_core.tools`) converts a Python function into a `StructuredTool` by:

1. Using the function name as the tool name
2. Using the docstring as the tool description
3. Inferring the JSON Schema from the function's type annotations

```python
from langchain_core.tools import tool
from typing import Optional

@tool
def calculate_compound_interest(
    principal: float,
    annual_rate: float,
    years: int,
    compounds_per_year: int = 12,
) -> float:
    """Calculate compound interest.

    Args:
        principal: Initial investment amount in USD.
        annual_rate: Annual interest rate as a decimal (e.g., 0.05 for 5%).
        years: Number of years to compound.
        compounds_per_year: Number of compounding periods per year (default: 12 for monthly).

    Returns:
        Final balance after compounding.
    """
    amount = principal * (1 + annual_rate / compounds_per_year) ** (compounds_per_year * years)
    return round(amount, 2)

# Inspect the generated schema
print(calculate_compound_interest.name)
# "calculate_compound_interest"

print(calculate_compound_interest.description)
# "Calculate compound interest. Args: principal: ..."

print(calculate_compound_interest.args_schema.model_json_schema())
# {"properties": {"principal": {"type": "number", ...}, ...}}
```

**Important:** The docstring quality directly affects the LLM's ability to select and use the tool correctly. Write clear, specific descriptions of each parameter and the return value. Vague docstrings produce incorrect tool selection.

**Calling the tool directly (outside the LLM loop):**
```python
result = calculate_compound_interest.invoke({
    "principal": 10000,
    "annual_rate": 0.07,
    "years": 10
})
# result = 20096.61
```

---

### Q3. What is `bind_tools()` and what does it do to the LLM?

**Question:** Explain `llm.bind_tools(tools)`. What changes in the LLM's API call behaviour?

**Answer:**

`bind_tools()` is a method on chat models that pre-configures the LLM with a set of tool schemas. It returns a new `Runnable` with the tool definitions baked in:

```python
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool

@tool
def search_web(query: str) -> str:
    """Search the web and return relevant results."""
    return f"Mock results for: {query}"

@tool
def get_date() -> str:
    """Get today's date."""
    from datetime import date
    return str(date.today())

llm = ChatOpenAI(model="gpt-4o-mini")

# Bind tools — returns a new Runnable, does not modify llm in place
llm_with_tools = llm.bind_tools([search_web, get_date])
```

**What changes at the API level:** `bind_tools()` calls `llm.bind(tools=[...])` which attaches the tools to every subsequent API call as the `tools` parameter. The resulting request to the OpenAI API includes:

```json
{
  "model": "gpt-4o-mini",
  "messages": [...],
  "tools": [
    {
      "type": "function",
      "function": {
        "name": "search_web",
        "description": "Search the web and return relevant results.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}
      }
    },
    ...
  ]
}
```

**`tool_choice` parameter:** Control whether the LLM must use a tool:
```python
# Force the LLM to call a specific tool
llm_forced = llm.bind_tools([search_web], tool_choice="search_web")

# Force the LLM to call any tool (not answer directly)
llm_any_tool = llm.bind_tools([search_web, get_date], tool_choice="any")

# Let the LLM decide (default)
llm_auto = llm.bind_tools([search_web, get_date], tool_choice="auto")
```

---

### Q4. What is `StructuredTool` and when would you use it over `@tool`?

**Question:** Compare `@tool` decorator with `StructuredTool.from_function()`. When does `StructuredTool` offer more control?

**Answer:**

`StructuredTool` is the underlying class created by `@tool`. You use `StructuredTool.from_function()` directly when you need more control over the tool definition:

```python
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

class DatabaseQueryInput(BaseModel):
    """Input schema for database queries."""
    table: str = Field(description="Table name to query")
    conditions: dict = Field(default_factory=dict, description="WHERE clause conditions")
    limit: int = Field(default=10, ge=1, le=1000, description="Maximum rows to return")

def query_database(table: str, conditions: dict, limit: int) -> list[dict]:
    # Mock implementation
    return [{"id": 1, "name": "example"}]

db_tool = StructuredTool.from_function(
    func=query_database,
    name="query_database",              # override function name
    description="Query the application database. Use for retrieving records.",
    args_schema=DatabaseQueryInput,     # use explicit Pydantic schema
    return_direct=False,                # if True, skip final LLM call and return tool output directly
)
```

**When to use `StructuredTool` over `@tool`:**
- You need `Annotated` Pydantic validators (e.g., `ge=1, le=1000`) on arguments
- You want a `name` different from the function name
- You need `return_direct=True` to short-circuit the agent loop
- You have a `coroutine` (async function) to pass separately from the sync version
- You want to use `handle_tool_error` for custom error handling (see Q9)

**Async support:**
```python
async def async_search(query: str) -> str:
    # async implementation
    return "results"

search_tool = StructuredTool.from_function(
    func=None,           # no sync implementation
    coroutine=async_search,
    name="search",
    description="Search asynchronously"
)
```

---

### Q5. How does an LLM decide which tool to call?

**Question:** What factors determine whether an LLM calls a tool, which tool it selects, and what arguments it passes?

**Answer:**

The LLM makes tool selection decisions based on:

1. **Tool name:** The name should be a clear, descriptive identifier. Names like `get_stock_price` are better than `tool1` or `data_fetch`.

2. **Tool description:** This is the most important factor. The LLM reads the description to determine if a tool is relevant to the current task. A description should explain WHEN to use the tool, not just what it does:
   - Poor: "Gets weather data."
   - Better: "Use this tool when the user asks about current weather conditions, forecasts, or temperature for any city."

3. **Parameter descriptions:** Each parameter's `description` field guides argument extraction from the user's message.

4. **Conversation context:** The LLM considers the full message history when deciding whether a tool call is appropriate.

5. **System prompt instructions:** You can steer tool usage with system prompt instructions like "Always verify facts using the search tool before answering." or "Only use the calculator tool for arithmetic; do not perform calculations yourself."

**Practical test — the "tool use rate" problem:**
If the LLM is not calling a tool when it should, check:
- Is the tool description specific enough?
- Is the tool name intuitive?
- Does the system prompt encourage tool use?
- Is `tool_choice="auto"` actually the right setting (vs. `"required"`)?

If the LLM is calling tools when it should not:
- Is the tool description too broad?
- Does the system prompt say when NOT to use the tool?

---

## Intermediate

### Q6. How do you implement a complete tool-calling agent loop manually?

**Question:** Without using `create_react_agent` or similar helpers, show how to implement the full tool-execution loop.

**Answer:**

The manual agent loop illustrates exactly what higher-level helpers do internally:

```python
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage, BaseMessage
from langchain_core.tools import tool
from typing import Union

@tool
def add(a: float, b: float) -> float:
    """Add two numbers together."""
    return a + b

@tool
def multiply(a: float, b: float) -> float:
    """Multiply two numbers together."""
    return a * b

# Tool registry — map names to callables
TOOLS = {t.name: t for t in [add, multiply]}

llm = ChatOpenAI(model="gpt-4o-mini")
llm_with_tools = llm.bind_tools(list(TOOLS.values()))

def run_agent(user_input: str, max_iterations: int = 10) -> str:
    """Run the tool-calling agent loop."""
    messages: list[BaseMessage] = [HumanMessage(content=user_input)]

    for iteration in range(max_iterations):
        response: AIMessage = llm_with_tools.invoke(messages)
        messages.append(response)

        # If no tool calls, the LLM has produced its final answer
        if not response.tool_calls:
            return response.content

        # Execute all tool calls (may be multiple in one response)
        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            tool_call_id = tool_call["id"]

            if tool_name not in TOOLS:
                tool_result = f"Error: Tool '{tool_name}' not found."
            else:
                try:
                    tool_result = str(TOOLS[tool_name].invoke(tool_args))
                except Exception as e:
                    tool_result = f"Error executing {tool_name}: {e}"

            messages.append(
                ToolMessage(
                    content=tool_result,
                    tool_call_id=tool_call_id,
                    name=tool_name
                )
            )

    return "Max iterations reached without a final answer."


if __name__ == "__main__":
    result = run_agent("What is (3 + 4) * 5?")
    print(result)
    # The LLM calls add(3, 4) -> 7, then multiply(7, 5) -> 35
    # Final answer: "The result of (3 + 4) * 5 is 35."
```

**Key observations from this loop:**
- The LLM may request multiple tool calls in a single response (parallel tool calling)
- Each tool call needs its own `ToolMessage` with matching `tool_call_id`
- The loop terminates when there are no tool calls in the response (the LLM has its final answer)
- A `max_iterations` guard prevents infinite loops

---

### Q7. How do you use `ToolNode` in LangGraph for tool execution?

**Question:** What is `ToolNode` and how does it simplify tool execution in a LangGraph agent?

**Answer:**

`ToolNode` (from `langgraph.prebuilt`) is a pre-built LangGraph node that handles the entire tool execution step: it reads `tool_calls` from the last `AIMessage` in state, executes the corresponding tools, and appends `ToolMessage` results to the state.

```python
from typing import Annotated, TypedDict
from langchain_core.messages import BaseMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

@tool
def search(query: str) -> str:
    """Search the internet for information."""
    return f"Mock search result for: {query}"

@tool
def calculator(expression: str) -> str:
    """Evaluate a mathematical expression."""
    try:
        result = eval(expression, {"__builtins__": {}}, {})
        return str(result)
    except Exception as e:
        return f"Error: {e}"

tools = [search, calculator]

class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

llm = ChatOpenAI(model="gpt-4o-mini")
llm_with_tools = llm.bind_tools(tools)

def agent_node(state: AgentState) -> dict:
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}

def should_continue(state: AgentState) -> str:
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"
    return END

# ToolNode automatically maps tool names to callables
tool_node = ToolNode(tools)

graph = StateGraph(AgentState)
graph.add_node("agent", agent_node)
graph.add_node("tools", tool_node)
graph.add_edge(START, "agent")
graph.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
graph.add_edge("tools", "agent")  # loop back after tool execution

app = graph.compile()
```

**What `ToolNode` handles automatically:**
- Routing tool calls to the correct tool by name
- Calling `tool.invoke(args)` with proper error handling
- Creating `ToolMessage` objects with correct `tool_call_id` values
- Handling parallel tool calls (multiple calls in one LLM response)
- Optionally handling tool execution errors (via `handle_tool_errors=True`)

---

### Q8. How do you pass context to a tool without the LLM providing it?

**Question:** You have a tool that needs the current user's ID from the session, but you do not want the LLM to pass this as an argument (it should not be LLM-controlled). How do you inject this?

**Answer:**

Use `InjectedToolArg` (from `langchain_core.tools`) to mark parameters that are injected by the application rather than filled by the LLM:

```python
from langchain_core.tools import tool, InjectedToolArg
from langchain_core.runnables import RunnableConfig
from typing import Annotated

@tool
def get_user_orders(
    status_filter: str,
    user_id: Annotated[str, InjectedToolArg],  # hidden from LLM schema
) -> list[dict]:
    """Get orders for the current user, optionally filtered by status.

    Args:
        status_filter: Filter by order status ('pending', 'shipped', 'delivered', 'all').
    """
    # user_id is injected by the application, not provided by the LLM
    print(f"Fetching orders for user {user_id} with status={status_filter}")
    return [{"order_id": "ORD-001", "status": status_filter, "user_id": user_id}]

# The LLM only sees: {"status_filter": {"type": "string"}}
# user_id is NOT in the schema the LLM receives
print(get_user_orders.tool_call_schema.model_json_schema())
```

**Injecting the value at runtime via `RunnableConfig`:**

The cleanest pattern is to inject context via `RunnableConfig` and read it from within the tool:

```python
from langchain_core.tools import tool
from langchain_core.runnables import RunnableConfig

@tool
def get_user_orders(status_filter: str, config: RunnableConfig) -> list[dict]:
    """Get orders for the current user."""
    # Extract injected context from config
    user_id = config.get("configurable", {}).get("user_id", "unknown")
    print(f"Fetching for user: {user_id}")
    return [{"order_id": "ORD-001", "user_id": user_id}]

# Inject user_id when invoking the agent
result = app.invoke(
    {"messages": [HumanMessage("Show my pending orders")]},
    config={"configurable": {"user_id": "user-alice-123"}}
)
```

`RunnableConfig` parameters are automatically threaded through the entire agent graph, making them accessible to any tool without any explicit wiring.

---

### Q9. How do you handle errors in tool execution?

**Question:** A tool raises an exception during execution. What happens by default, and how do you implement graceful error handling?

**Answer:**

**Default behaviour:** If a tool raises an exception, `ToolNode` (with default settings) will propagate the exception, crashing the agent. Without `ToolNode`, you need to handle exceptions in your own loop.

**`ToolNode` with `handle_tool_errors=True`:**
```python
from langgraph.prebuilt import ToolNode

# Catch all exceptions and return them as tool messages
tool_node = ToolNode(tools, handle_tool_errors=True)
# The tool message content becomes: "Error: <exception message>"
# The LLM can read this and decide how to proceed
```

**Custom error handler:**
```python
def my_error_handler(error: Exception, tool_call: dict) -> str:
    """Return a helpful error message for the LLM."""
    if isinstance(error, ValueError):
        return f"Invalid input: {error}. Please check the argument format."
    elif isinstance(error, TimeoutError):
        return "The tool timed out. Please try a simpler query."
    return f"Tool execution failed: {error}. Please try a different approach."

tool_node = ToolNode(tools, handle_tool_errors=my_error_handler)
```

**Tool-level error handling with `handle_tool_error` on the tool itself:**
```python
from langchain_core.tools import StructuredTool

def unstable_api_call(query: str) -> str:
    import random
    if random.random() < 0.5:
        raise ConnectionError("API unavailable")
    return "results"

def handle_api_error(error: ConnectionError) -> str:
    return "The API is temporarily unavailable. Please retry or use an alternative source."

api_tool = StructuredTool.from_function(
    func=unstable_api_call,
    name="api_search",
    description="Search via external API",
    handle_tool_error=handle_api_error,  # called only for this tool
)
```

**Retry logic within the tool:**
```python
@tool
def reliable_search(query: str) -> str:
    """Search with automatic retry on failure."""
    import time
    for attempt in range(3):
        try:
            return do_search(query)
        except Exception as e:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)  # exponential backoff
```

---

## Advanced

### Q10. How do you implement multi-tool calls and parallel tool execution?

**Question:** Modern LLMs can issue multiple tool calls in a single response. How does this work and what are the ordering constraints when feeding results back?

**Answer:**

When an LLM produces multiple tool calls in a single response, the `tool_calls` list contains multiple entries. All tool calls in a single response can be executed in parallel (they are independent within that step), and all their results must be returned before the LLM continues:

```python
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langchain_core.tools import tool
import asyncio

@tool
async def get_stock_price(ticker: str) -> float:
    """Get current stock price for a ticker symbol."""
    await asyncio.sleep(0.1)  # simulate API call
    prices = {"AAPL": 195.50, "GOOGL": 175.20, "MSFT": 410.80}
    return prices.get(ticker, 0.0)

@tool
async def get_company_news(ticker: str) -> str:
    """Get recent news headlines for a company ticker."""
    await asyncio.sleep(0.1)
    return f"Recent news for {ticker}: Strong quarterly earnings reported."

tools = [get_stock_price, get_company_news]
llm = ChatOpenAI(model="gpt-4o")
llm_with_tools = llm.bind_tools(tools)
tool_map = {t.name: t for t in tools}

async def run_parallel_tools(tool_calls: list[dict]) -> list[ToolMessage]:
    """Execute all tool calls concurrently."""
    async def execute_one(tc: dict) -> ToolMessage:
        tool = tool_map[tc["name"]]
        result = await tool.ainvoke(tc["args"])
        return ToolMessage(
            content=str(result),
            tool_call_id=tc["id"],
            name=tc["name"]
        )

    # All tool calls run in parallel
    return await asyncio.gather(*[execute_one(tc) for tc in tool_calls])

async def agent_step(messages: list) -> list:
    response = await llm_with_tools.ainvoke(messages)
    messages.append(response)

    if response.tool_calls:
        # Execute all tool calls from this response in parallel
        tool_messages = await run_parallel_tools(response.tool_calls)
        messages.extend(tool_messages)

    return messages

# Example: LLM will call both tools in one response
messages = [HumanMessage("Compare AAPL and MSFT: current prices and news.")]
messages = await agent_step(messages)
# After: messages contains the AIMessage with 2 tool calls
# + 2 ToolMessages (get_stock_price for AAPL, get_stock_price for MSFT, news calls)
```

**Ordering constraint:** All `ToolMessage` objects from a single `AIMessage`'s tool calls must appear in the message list before the next `AIMessage`. The LLM API will reject a request where an `AIMessage` with tool calls is not immediately followed by the corresponding `ToolMessage` objects.

**ToolNode handles this automatically:** It executes all tool calls from the last `AIMessage`, in parallel for async tools, and appends all results before returning.

---

### Q11. How do you build tools that have access to the agent's conversation state?

**Question:** You want a tool that can read the entire conversation history to answer a question about what was previously discussed. How do you implement this?

**Answer:**

Pass state into tools using `InjectedState` from `langgraph.prebuilt`:

```python
from typing import Annotated, TypedDict
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState
from langgraph.graph.message import add_messages

class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

@tool
def summarise_conversation(
    aspect: str,
    state: Annotated[AgentState, InjectedState],  # full state injected, not from LLM
) -> str:
    """Summarise a specific aspect of the current conversation.

    Args:
        aspect: What aspect to summarise (e.g., 'decisions made', 'topics discussed').
    """
    messages = state["messages"]
    history = "\n".join(
        f"{m.__class__.__name__}: {m.content}"
        for m in messages
        if hasattr(m, "content") and m.content
    )
    # In a real implementation, pass `history` to an LLM for summarisation
    return f"Conversation summary ({aspect}): {len(messages)} messages covering: {history[:200]}..."

# The LLM schema only shows {aspect}; state is injected automatically by ToolNode
print(summarise_conversation.tool_call_schema.model_json_schema())
# {"properties": {"aspect": {"type": "string"}}, "required": ["aspect"]}
```

**Injecting a subset of state:**
```python
@tool
def check_remaining_budget(
    action: str,
    state: Annotated[dict, InjectedState],  # full graph state injected
) -> str:
    """Check if a proposed action is within the conversation's established budget."""
    # Read budget from conversation history
    return f"Analysing {len(messages)} messages for budget context..."
```

**When to use this pattern:**
- Meta-tools that reason about the conversation itself
- Tools that need to avoid repeating searches already done in the current session
- Audit or review tools that evaluate what the agent has done so far
