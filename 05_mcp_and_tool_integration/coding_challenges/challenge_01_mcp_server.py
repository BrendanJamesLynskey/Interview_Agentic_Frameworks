"""
Challenge 01: Build a Simple MCP Server
========================================
Difficulty: Intermediate

Task
----
Build an MCP server using the Python MCP SDK that exposes the following tools:

1. calculator   — Performs basic arithmetic (add, subtract, multiply, divide).
2. weather_mock — Returns mock weather data for a given city.
3. unit_convert — Converts between common units (length, weight, temperature).

Requirements:
- Proper tool schemas with descriptions and input validation.
- All tools return TextContent with clearly formatted results.
- Error cases return isError-style TextContent (not raised exceptions).
- Server supports both stdio and HTTP/SSE transports (selectable via CLI).
- Comprehensive docstrings on all public functions.
- Tests demonstrating happy paths and error cases.

Run the server:
    python challenge_01_mcp_server.py --transport stdio
    python challenge_01_mcp_server.py --transport http --port 8080

Run the tests:
    pytest challenge_01_mcp_server.py -v

Dependencies:
    pip install mcp aiohttp pytest pytest-asyncio
"""

from __future__ import annotations

import argparse
import asyncio
import math
from typing import Any

# ---------------------------------------------------------------------------
# MCP imports — mcp package must be installed
# ---------------------------------------------------------------------------
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, Tool

# ---------------------------------------------------------------------------
# Server instantiation
# ---------------------------------------------------------------------------
server = Server("demo-tools-server")


# ===========================================================================
# Tool definitions
# ===========================================================================

TOOLS: list[Tool] = [
    Tool(
        name="calculator",
        description=(
            "Perform basic arithmetic on two numbers. "
            "Supports addition, subtraction, multiplication, and division. "
            "Use this whenever the user asks for a calculation result."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "operation": {
                    "type": "string",
                    "enum": ["add", "subtract", "multiply", "divide"],
                    "description": "The arithmetic operation to perform.",
                },
                "a": {
                    "type": "number",
                    "description": "The first operand.",
                },
                "b": {
                    "type": "number",
                    "description": "The second operand.",
                },
            },
            "required": ["operation", "a", "b"],
            "additionalProperties": False,
        },
    ),
    Tool(
        name="weather_mock",
        description=(
            "Return the current weather conditions for a given city. "
            "This is a mock implementation that returns simulated data. "
            "Do not use for real-time forecasts."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "city": {
                    "type": "string",
                    "description": "The city name (e.g., 'London', 'Tokyo').",
                    "minLength": 1,
                    "maxLength": 100,
                },
                "units": {
                    "type": "string",
                    "enum": ["celsius", "fahrenheit"],
                    "description": "Temperature unit. Defaults to 'celsius'.",
                    "default": "celsius",
                },
            },
            "required": ["city"],
            "additionalProperties": False,
        },
    ),
    Tool(
        name="unit_convert",
        description=(
            "Convert a value from one unit to another. "
            "Supports: length (metres/feet/inches/kilometres/miles), "
            "weight (kilograms/pounds/ounces/grams), "
            "temperature (celsius/fahrenheit/kelvin)."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "value": {
                    "type": "number",
                    "description": "The numeric value to convert.",
                },
                "from_unit": {
                    "type": "string",
                    "description": "The source unit (e.g., 'metres', 'pounds', 'celsius').",
                },
                "to_unit": {
                    "type": "string",
                    "description": "The target unit (e.g., 'feet', 'kilograms', 'fahrenheit').",
                },
            },
            "required": ["value", "from_unit", "to_unit"],
            "additionalProperties": False,
        },
    ),
]


# ===========================================================================
# Tool implementations
# ===========================================================================

def run_calculator(operation: str, a: float, b: float) -> str:
    """
    Execute an arithmetic operation and return a formatted result string.

    Returns an error string if division by zero is attempted.
    All other operations are always well-defined for finite float inputs.
    """
    if operation == "add":
        result = a + b
        symbol = "+"
    elif operation == "subtract":
        result = a - b
        symbol = "-"
    elif operation == "multiply":
        result = a * b
        symbol = "*"
    elif operation == "divide":
        if b == 0:
            return "Error: division by zero is undefined."
        result = a / b
        symbol = "/"
    else:
        return f"Error: unknown operation '{operation}'."

    # Format cleanly: use int display for whole numbers
    a_str = int(a) if a == math.floor(a) else a
    b_str = int(b) if b == math.floor(b) else b
    result_str = int(result) if result == math.floor(result) else round(result, 10)

    return f"{a_str} {symbol} {b_str} = {result_str}"


# Mock weather database — keyed by normalised city name
_MOCK_WEATHER: dict[str, dict[str, Any]] = {
    "london":       {"temp_c": 12, "condition": "Overcast", "humidity": 78, "wind_kph": 20},
    "tokyo":        {"temp_c": 22, "condition": "Partly cloudy", "humidity": 55, "wind_kph": 15},
    "new york":     {"temp_c": 18, "condition": "Sunny", "humidity": 45, "wind_kph": 25},
    "sydney":       {"temp_c": 26, "condition": "Clear", "humidity": 60, "wind_kph": 18},
    "paris":        {"temp_c": 14, "condition": "Light rain", "humidity": 82, "wind_kph": 12},
    "dubai":        {"temp_c": 38, "condition": "Sunny", "humidity": 30, "wind_kph": 10},
    "reykjavik":    {"temp_c": 2,  "condition": "Snow", "humidity": 90, "wind_kph": 40},
}


def get_weather_mock(city: str, units: str = "celsius") -> str:
    """
    Return mock weather data for the requested city.

    Args:
        city:  City name (case-insensitive).
        units: 'celsius' or 'fahrenheit'.

    Returns:
        Formatted weather string, or an error string if the city is unknown.
    """
    key = city.strip().lower()
    data = _MOCK_WEATHER.get(key)

    if data is None:
        available = ", ".join(c.title() for c in sorted(_MOCK_WEATHER))
        return (
            f"Error: no weather data available for '{city}'. "
            f"Available cities: {available}."
        )

    temp_c = data["temp_c"]
    if units == "fahrenheit":
        temp_display = f"{temp_c * 9/5 + 32:.1f}°F"
    else:
        temp_display = f"{temp_c}°C"

    return (
        f"Weather in {city.title()}: {data['condition']}, "
        f"{temp_display}, "
        f"Humidity: {data['humidity']}%, "
        f"Wind: {data['wind_kph']} km/h"
    )


# Unit conversion tables — all values are ratios TO a base unit
# Length base: metres
_LENGTH_TO_METRES: dict[str, float] = {
    "metres": 1.0, "meter": 1.0, "meters": 1.0,
    "feet": 0.3048, "foot": 0.3048,
    "inches": 0.0254, "inch": 0.0254,
    "kilometres": 1000.0, "kilometer": 1000.0, "kilometers": 1000.0, "km": 1000.0,
    "miles": 1609.344, "mile": 1609.344,
    "centimetres": 0.01, "centimeters": 0.01, "cm": 0.01,
    "millimetres": 0.001, "millimeters": 0.001, "mm": 0.001,
}

# Weight base: kilograms
_WEIGHT_TO_KG: dict[str, float] = {
    "kilograms": 1.0, "kilogram": 1.0, "kg": 1.0, "kgs": 1.0,
    "pounds": 0.453592, "pound": 0.453592, "lb": 0.453592, "lbs": 0.453592,
    "ounces": 0.0283495, "ounce": 0.0283495, "oz": 0.0283495,
    "grams": 0.001, "gram": 0.001, "g": 0.001,
    "tonnes": 1000.0, "tonne": 1000.0,
    "tons": 907.185, "ton": 907.185,  # US short ton
}

_TEMPERATURE_UNITS = {"celsius", "fahrenheit", "kelvin"}


def convert_units(value: float, from_unit: str, to_unit: str) -> str:
    """
    Convert a value between supported units.

    Returns a formatted result string, or an error string if the conversion
    is not supported or the units are incompatible (e.g., length to weight).
    """
    f = from_unit.strip().lower()
    t = to_unit.strip().lower()

    if f == t:
        return f"{value} {from_unit} = {value} {to_unit}"

    # --- Temperature (special case: not a simple ratio) ---
    if f in _TEMPERATURE_UNITS or t in _TEMPERATURE_UNITS:
        if f not in _TEMPERATURE_UNITS or t not in _TEMPERATURE_UNITS:
            return f"Error: cannot convert between temperature and non-temperature units."

        # Convert to Celsius first, then to target
        if f == "celsius":
            celsius = value
        elif f == "fahrenheit":
            celsius = (value - 32) * 5 / 9
        else:  # kelvin
            celsius = value - 273.15

        if t == "celsius":
            result = celsius
        elif t == "fahrenheit":
            result = celsius * 9 / 5 + 32
        else:  # kelvin
            result = celsius + 273.15

        return f"{value} {from_unit} = {round(result, 4)} {to_unit}"

    # --- Length ---
    if f in _LENGTH_TO_METRES and t in _LENGTH_TO_METRES:
        metres = value * _LENGTH_TO_METRES[f]
        result = metres / _LENGTH_TO_METRES[t]
        return f"{value} {from_unit} = {round(result, 6)} {to_unit}"

    # --- Weight ---
    if f in _WEIGHT_TO_KG and t in _WEIGHT_TO_KG:
        kg = value * _WEIGHT_TO_KG[f]
        result = kg / _WEIGHT_TO_KG[t]
        return f"{value} {from_unit} = {round(result, 6)} {to_unit}"

    # --- Incompatible categories ---
    if f in _LENGTH_TO_METRES and t in _WEIGHT_TO_KG:
        return f"Error: cannot convert length ({from_unit}) to weight ({to_unit})."
    if f in _WEIGHT_TO_KG and t in _LENGTH_TO_METRES:
        return f"Error: cannot convert weight ({from_unit}) to length ({to_unit})."

    return (
        f"Error: unsupported unit conversion from '{from_unit}' to '{to_unit}'. "
        "Supported categories: length, weight, temperature."
    )


# ===========================================================================
# MCP handler registration
# ===========================================================================

@server.list_tools()
async def list_tools() -> list[Tool]:
    """Return the list of all available tools."""
    return TOOLS


@server.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    """
    Dispatch an incoming tool call to the appropriate implementation.

    All errors are returned as TextContent with an 'Error:' prefix rather
    than raising exceptions, so the LLM can read them and respond gracefully.
    """
    if name == "calculator":
        operation = arguments.get("operation", "")
        a = arguments.get("a")
        b = arguments.get("b")

        if a is None or b is None:
            return [TextContent(type="text", text="Error: 'a' and 'b' are required.")]
        if not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
            return [TextContent(type="text", text="Error: 'a' and 'b' must be numbers.")]

        result_text = run_calculator(operation, float(a), float(b))
        return [TextContent(type="text", text=result_text)]

    elif name == "weather_mock":
        city = arguments.get("city")
        if not city or not isinstance(city, str):
            return [TextContent(type="text", text="Error: 'city' is required and must be a string.")]

        units = arguments.get("units", "celsius")
        if units not in ("celsius", "fahrenheit"):
            return [TextContent(type="text", text="Error: 'units' must be 'celsius' or 'fahrenheit'.")]

        result_text = get_weather_mock(city, units)
        return [TextContent(type="text", text=result_text)]

    elif name == "unit_convert":
        value = arguments.get("value")
        from_unit = arguments.get("from_unit")
        to_unit = arguments.get("to_unit")

        if value is None or from_unit is None or to_unit is None:
            return [TextContent(type="text", text="Error: 'value', 'from_unit', and 'to_unit' are all required.")]
        if not isinstance(value, (int, float)):
            return [TextContent(type="text", text="Error: 'value' must be a number.")]

        result_text = convert_units(float(value), str(from_unit), str(to_unit))
        return [TextContent(type="text", text=result_text)]

    else:
        return [TextContent(type="text", text=f"Error: unknown tool '{name}'.")]


# ===========================================================================
# Transport runners
# ===========================================================================

async def run_stdio() -> None:
    """Run the server over stdin/stdout (for local / CLI hosts)."""
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


async def run_http(host: str, port: int) -> None:
    """Run the server over HTTP/SSE (for remote / multi-client deployments)."""
    try:
        from aiohttp import web
        from mcp.server.sse import SseServerTransport
    except ImportError:
        raise ImportError("aiohttp is required for HTTP transport: pip install aiohttp")

    sse_transport = SseServerTransport("/messages")

    async def handle_sse(request: web.Request) -> web.Response:  # noqa: ARG001
        async with sse_transport.connect_sse(
            request.app["read"], request.app["write"]
        ) as streams:
            await server.run(*streams, server.create_initialization_options())
        return web.Response()

    web_app = web.Application()
    web_app.router.add_get("/sse", handle_sse)
    web_app.router.add_post("/messages", sse_transport.handle_post_message)
    web_app.router.add_get("/health", lambda _: web.Response(text="ok"))

    runner = web.AppRunner(web_app)
    await runner.setup()
    site = web.TCPSite(runner, host, port)
    await site.start()
    print(f"MCP server listening on http://{host}:{port}/sse  (health: /health)")
    await asyncio.Event().wait()


# ===========================================================================
# Tests
# ===========================================================================

import pytest  # noqa: E402  (import at bottom is conventional for embedded tests)


class TestCalculator:
    def test_addition(self):
        assert run_calculator("add", 3, 4) == "3 + 4 = 7"

    def test_subtraction(self):
        assert run_calculator("subtract", 10, 3) == "10 - 3 = 7"

    def test_multiplication(self):
        assert run_calculator("multiply", 6, 7) == "6 * 7 = 42"

    def test_division(self):
        assert run_calculator("divide", 10, 4) == "10 / 4 = 2.5"

    def test_division_by_zero(self):
        result = run_calculator("divide", 5, 0)
        assert result.startswith("Error:")

    def test_float_operands(self):
        result = run_calculator("add", 1.5, 2.5)
        assert "4" in result

    def test_unknown_operation(self):
        result = run_calculator("modulo", 10, 3)
        assert result.startswith("Error:")


class TestWeatherMock:
    def test_known_city_celsius(self):
        result = get_weather_mock("London", "celsius")
        assert "London" in result
        assert "°C" in result

    def test_known_city_fahrenheit(self):
        result = get_weather_mock("Tokyo", "fahrenheit")
        assert "°F" in result

    def test_case_insensitive(self):
        result = get_weather_mock("SYDNEY")
        assert not result.startswith("Error:")

    def test_unknown_city(self):
        result = get_weather_mock("Atlantis")
        assert result.startswith("Error:")

    def test_city_with_spaces(self):
        result = get_weather_mock("New York")
        assert not result.startswith("Error:")


class TestUnitConvert:
    def test_metres_to_feet(self):
        result = convert_units(1.0, "metres", "feet")
        assert "3.2808" in result

    def test_kg_to_pounds(self):
        result = convert_units(1.0, "kilograms", "pounds")
        assert "2.2046" in result

    def test_celsius_to_fahrenheit(self):
        result = convert_units(0.0, "celsius", "fahrenheit")
        assert "32" in result

    def test_celsius_to_kelvin(self):
        result = convert_units(0.0, "celsius", "kelvin")
        assert "273.15" in result

    def test_same_unit(self):
        result = convert_units(5.0, "metres", "metres")
        assert "5.0 metres = 5.0 metres" in result

    def test_incompatible_categories(self):
        result = convert_units(1.0, "metres", "kilograms")
        assert result.startswith("Error:")

    def test_temperature_to_length_error(self):
        result = convert_units(100.0, "celsius", "metres")
        assert result.startswith("Error:")

    def test_unsupported_unit(self):
        result = convert_units(1.0, "furlongs", "parsecs")
        assert result.startswith("Error:")


@pytest.mark.asyncio
class TestMcpHandlers:
    async def test_list_tools_returns_three_tools(self):
        tools = await list_tools()
        assert len(tools) == 3
        names = {t.name for t in tools}
        assert names == {"calculator", "weather_mock", "unit_convert"}

    async def test_call_calculator_happy_path(self):
        result = await call_tool("calculator", {"operation": "multiply", "a": 6, "b": 7})
        assert len(result) == 1
        assert "42" in result[0].text

    async def test_call_weather_happy_path(self):
        result = await call_tool("weather_mock", {"city": "Paris"})
        assert not result[0].text.startswith("Error:")

    async def test_call_unit_convert_happy_path(self):
        result = await call_tool("unit_convert", {"value": 100, "from_unit": "cm", "to_unit": "metres"})
        assert "1.0" in result[0].text

    async def test_call_unknown_tool(self):
        result = await call_tool("teleport", {})
        assert result[0].text.startswith("Error:")

    async def test_calculator_missing_operand(self):
        result = await call_tool("calculator", {"operation": "add", "a": 5})
        assert result[0].text.startswith("Error:")


# ===========================================================================
# Entry point
# ===========================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Demo MCP Tools Server")
    parser.add_argument(
        "--transport",
        choices=["stdio", "http"],
        default="stdio",
        help="Transport protocol to use (default: stdio)",
    )
    parser.add_argument("--host", default="0.0.0.0", help="Bind host for HTTP transport")
    parser.add_argument("--port", type=int, default=8080, help="Port for HTTP transport")
    args = parser.parse_args()

    if args.transport == "stdio":
        asyncio.run(run_stdio())
    else:
        asyncio.run(run_http(args.host, args.port))
