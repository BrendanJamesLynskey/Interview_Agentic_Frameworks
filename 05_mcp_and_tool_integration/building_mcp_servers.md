# Building MCP Servers — Interview Questions

## Overview

Building an MCP server means exposing capabilities (tools, resources, prompts) through the MCP protocol using a server SDK. The Python MCP SDK (`mcp`) is the primary reference implementation. Questions in this section test whether a candidate can build production-quality MCP servers, not just hello-world examples.

---

## Tier 1 — Fundamentals

### Q1. What is the minimal structure of an MCP server in Python? Walk through each component.

**Answer.**

```python
"""
minimal_mcp_server.py — the smallest possible working MCP server
"""
import asyncio
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent

# 1. Instantiate the server with a human-readable name
server = Server("my-server")


# 2. Register a tool list handler — called when a client runs tools/list
@server.list_tools()
async def list_tools() -> list[Tool]:
    return [
        Tool(
            name="greet",
            description="Return a greeting for the given name.",
            inputSchema={
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "The name to greet."}
                },
                "required": ["name"],
            },
        )
    ]


# 3. Register a tool call handler — called when a client runs tools/call
@server.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    if name == "greet":
        return [TextContent(type="text", text=f"Hello, {arguments['name']}!")]
    raise ValueError(f"Unknown tool: {name}")


# 4. Wire up the stdio transport and start the event loop
async def main() -> None:
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())
```

**Components explained:**

- `Server("my-server")`: Creates the server instance. The name appears in the client's server info during the handshake.
- `@server.list_tools()`: Registers the handler that returns available tool definitions. Clients call this to discover what the server can do.
- `@server.call_tool()`: Registers the handler for tool invocations. It receives the tool name and arguments, executes the logic, and returns content.
- `stdio_server()`: A context manager that opens stdin/stdout as async streams for the MCP protocol.
- `server.run(...)`: Starts the MCP protocol loop — reads requests, dispatches to handlers, writes responses.

---

### Q2. What is the purpose of `inputSchema` in a tool definition, and what format does it use?

**Answer.**

`inputSchema` is a JSON Schema object that describes the arguments the tool accepts. It serves two purposes:

1. **Client-side validation**: Before calling the tool, the host can validate the LLM's proposed arguments against the schema, rejecting obviously malformed calls without a round-trip to the server.
2. **LLM guidance**: The schema is included in the tool description sent to the LLM. A well-written schema tells the LLM exactly what fields are required, what types they are, and what they mean — reducing hallucinated arguments.

**Format:** Standard JSON Schema Draft 7, the same format used by OpenAI's function calling and LangChain tools.

```python
Tool(
    name="search_documents",
    description="Search the document store for relevant content.",
    inputSchema={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Natural language search query.",
                "minLength": 1,
                "maxLength": 500,
            },
            "top_k": {
                "type": "integer",
                "description": "Number of results to return.",
                "minimum": 1,
                "maximum": 20,
                "default": 5,
            },
            "filter_tag": {
                "type": "string",
                "description": "Optional tag to filter results by.",
                "enum": ["engineering", "finance", "legal", "hr"],
            },
        },
        "required": ["query"],
        "additionalProperties": False,  # rejects unexpected fields
    },
)
```

**`additionalProperties: False`** is particularly important — it prevents the LLM from passing fields the tool doesn't know how to handle, which could mask bugs or cause unexpected behaviour.

---

### Q3. How do you expose a resource in an MCP server? Give an example.

**Answer.**

Resources require two handlers: one that lists available resources, and one that reads a specific resource by URI.

```python
from mcp.types import Resource, TextResourceContents
import pathlib

DOCS_DIR = pathlib.Path("/var/app/docs")


@server.list_resources()
async def list_resources() -> list[Resource]:
    """Return a resource entry for each markdown file in the docs directory."""
    resources = []
    for path in DOCS_DIR.glob("*.md"):
        resources.append(
            Resource(
                uri=f"file://{path}",
                name=path.stem,
                description=f"Documentation file: {path.name}",
                mimeType="text/markdown",
            )
        )
    return resources


@server.read_resource()
async def read_resource(uri: str) -> TextResourceContents:
    """Read and return the content of the requested resource."""
    # Security check: ensure the resolved path is inside DOCS_DIR
    requested = pathlib.Path(uri.removeprefix("file://")).resolve()
    if not requested.is_relative_to(DOCS_DIR.resolve()):
        raise ValueError(f"Access denied: {uri} is outside the allowed directory.")
    if not requested.exists():
        raise FileNotFoundError(f"Resource not found: {uri}")
    return TextResourceContents(
        uri=uri,
        mimeType="text/markdown",
        text=requested.read_text(encoding="utf-8"),
    )
```

**Critical security note:** Always resolve and validate the path before reading. The URI in the request is controlled by the client; without a path traversal check, a malicious client could read arbitrary files (e.g., `file:///etc/passwd`).

---

### Q4. What is the server lifecycle in MCP, and what hooks can you use to manage resources like database connections?

**Answer.**

The MCP server lifecycle has three phases:

1. **Startup**: The process starts; the server object is created; any `@server.lifespan` hooks run; the transport is opened; the initialisation handshake occurs.
2. **Running**: The server processes requests. Handlers are invoked as clients make calls.
3. **Shutdown**: The transport closes (e.g., client disconnects or stdin closes); lifespan cleanup runs; the process exits.

**Using the lifespan context manager for resource management:**

```python
from contextlib import asynccontextmanager
from mcp.server import Server
import asyncpg

server = Server("db-server")
_db_pool: asyncpg.Pool | None = None


@asynccontextmanager
async def lifespan(srv: Server):
    """Open a DB connection pool on startup; close it on shutdown."""
    global _db_pool
    _db_pool = await asyncpg.create_pool(
        dsn="postgresql://user:pass@localhost/analytics",
        min_size=2,
        max_size=10,
    )
    print("Database pool opened.")
    try:
        yield  # server is running
    finally:
        await _db_pool.close()
        print("Database pool closed.")


server = Server("db-server", lifespan=lifespan)


@server.call_tool()
async def call_tool(name: str, arguments: dict):
    from mcp.types import TextContent
    if name == "run_query":
        async with _db_pool.acquire() as conn:
            rows = await conn.fetch(arguments["sql"])
            return [TextContent(type="text", text=str(list(rows)))]
```

**Why this matters:** Opening a new DB connection per tool call would be extremely slow and would exhaust connection limits. The lifespan pattern ensures the pool is created once and reused across all calls during the server's lifetime.

---

## Tier 2 — Intermediate

### Q5. How do you implement robust input validation in an MCP tool handler? What should happen when validation fails?

**Answer.**

Validation should happen at multiple layers:

```python
from mcp.types import TextContent
import re

# Layer 1: Use jsonschema to validate against the declared schema
import jsonschema

QUERY_SCHEMA = {
    "type": "object",
    "properties": {
        "sql": {"type": "string", "minLength": 1, "maxLength": 2000},
        "timeout_ms": {"type": "integer", "minimum": 100, "maximum": 30000},
    },
    "required": ["sql"],
    "additionalProperties": False,
}

# Layer 2: Domain-specific validation (e.g., only allow SELECT)
DANGEROUS_KEYWORDS = re.compile(
    r"\b(DROP|DELETE|INSERT|UPDATE|TRUNCATE|ALTER|CREATE|GRANT|EXEC)\b",
    re.IGNORECASE,
)


@server.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    if name == "run_query":
        # Layer 1: Schema validation
        try:
            jsonschema.validate(instance=arguments, schema=QUERY_SCHEMA)
        except jsonschema.ValidationError as exc:
            # Return an isError result so the LLM can self-correct
            return [TextContent(type="text", text=f"Validation error: {exc.message}")]

        sql = arguments["sql"].strip()

        # Layer 2: Domain safety check
        if DANGEROUS_KEYWORDS.search(sql):
            return [TextContent(
                type="text",
                text="Error: only read-only SELECT queries are permitted."
            )]

        # Layer 3: Execute with a timeout
        try:
            result = await asyncio.wait_for(
                execute_query(sql),
                timeout=arguments.get("timeout_ms", 5000) / 1000,
            )
            return [TextContent(type="text", text=result)]
        except asyncio.TimeoutError:
            return [TextContent(type="text", text="Error: query timed out.")]
        except Exception as exc:
            return [TextContent(type="text", text=f"Database error: {exc}")]

    raise ValueError(f"Unknown tool: {name}")
```

**What should happen on failure:** Return a result with `isError: true` content (by returning an error message as `TextContent`). Do NOT raise an unhandled exception — that generates a JSON-RPC protocol error, which the host treats as a connectivity failure rather than a usable error signal for the LLM. The LLM can read an `isError` result and attempt to fix its arguments or inform the user; it cannot gracefully recover from a protocol error.

---

### Q6. How do you test an MCP server? Describe unit testing and integration testing strategies.

**Answer.**

**Unit testing — test handlers in isolation (no transport):**

```python
# test_server.py
import pytest
import asyncio
from my_mcp_server import list_tools, call_tool  # import the handler functions directly

@pytest.mark.asyncio
async def test_list_tools_returns_expected_tools():
    tools = await list_tools()
    names = {t.name for t in tools}
    assert "run_query" in names
    assert "greet" in names

@pytest.mark.asyncio
async def test_call_tool_greet_returns_greeting():
    result = await call_tool("greet", {"name": "Alice"})
    assert len(result) == 1
    assert result[0].text == "Hello, Alice!"

@pytest.mark.asyncio
async def test_call_tool_rejects_dml():
    result = await call_tool("run_query", {"sql": "DELETE FROM users"})
    assert result[0].text.startswith("Error:")

@pytest.mark.asyncio
async def test_call_tool_unknown_raises():
    with pytest.raises(ValueError, match="Unknown tool"):
        await call_tool("nonexistent", {})
```

**Integration testing — run a real in-process server:**

```python
# test_integration.py
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
import subprocess

@pytest.mark.asyncio
async def test_end_to_end_tool_call():
    """Spin up the server as a subprocess and call it over stdio."""
    server_params = StdioServerParameters(
        command="python",
        args=["my_mcp_server.py"],
    )
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            # Discover tools
            tools_result = await session.list_tools()
            tool_names = [t.name for t in tools_result.tools]
            assert "greet" in tool_names

            # Call a tool
            call_result = await session.call_tool("greet", {"name": "Bob"})
            assert call_result.content[0].text == "Hello, Bob!"
```

**What to cover in tests:**
- Happy path for each tool
- Missing required arguments
- Arguments that fail domain validation
- Unknown tool names
- Timeout scenarios (use mock with `asyncio.sleep`)
- Concurrent calls (to catch shared-state bugs in the handler)

---

### Q7. What are prompts in MCP, and when should you use them instead of just writing tool descriptions?

**Answer.**

MCP prompts are server-defined, parameterised templates that produce pre-built message sequences for common workflows. They are surface to users in the host's UI (e.g., as slash commands in Claude Desktop).

```python
from mcp.types import Prompt, PromptArgument, GetPromptResult, PromptMessage, TextContent

@server.list_prompts()
async def list_prompts() -> list[Prompt]:
    return [
        Prompt(
            name="summarise_table",
            description="Generate a prompt that asks the LLM to summarise a database table.",
            arguments=[
                PromptArgument(
                    name="table_name",
                    description="The name of the table to summarise.",
                    required=True,
                )
            ],
        )
    ]

@server.get_prompt()
async def get_prompt(name: str, arguments: dict) -> GetPromptResult:
    if name == "summarise_table":
        table = arguments["table_name"]
        return GetPromptResult(
            description=f"Summarise the {table} table",
            messages=[
                PromptMessage(
                    role="user",
                    content=TextContent(
                        type="text",
                        text=(
                            f"Please describe the structure and contents of the '{table}' "
                            f"database table. Use the run_query tool to inspect the schema "
                            f"and sample rows."
                        ),
                    ),
                )
            ],
        )
    raise ValueError(f"Unknown prompt: {name}")
```

**Use prompts when:**
- There is a well-defined, reusable task that users perform repeatedly (code review, incident triage, report generation).
- The workflow requires a specific sequence of tool calls that benefits from LLM guidance.
- You want to surface capabilities as first-class UI affordances (clickable templates in the host's interface) rather than requiring users to know tool names.

**Use tool descriptions when:**
- The capability is invoked programmatically by the LLM during a conversation.
- The use case is too varied to template.

---

## Tier 3 — Advanced

### Q8. Your MCP server handles file operations and you need to support pagination for listing large directories. How does MCP handle pagination, and how would you implement it?

**Answer.**

MCP supports cursor-based pagination for list operations. A handler returns a `nextCursor` field alongside its results; the client passes this cursor in the next request via the `cursor` parameter.

```python
from mcp.types import Resource, ListResourcesResult
import pathlib
import base64
import json

DOCS_DIR = pathlib.Path("/var/app/docs")
PAGE_SIZE = 20


def _encode_cursor(offset: int) -> str:
    return base64.b64encode(json.dumps({"offset": offset}).encode()).decode()


def _decode_cursor(cursor: str) -> int:
    return json.loads(base64.b64decode(cursor).decode())["offset"]


@server.list_resources()
async def list_resources(cursor: str | None = None) -> ListResourcesResult:
    all_files = sorted(DOCS_DIR.glob("**/*"), key=lambda p: str(p))
    all_files = [f for f in all_files if f.is_file()]

    offset = _decode_cursor(cursor) if cursor else 0
    page = all_files[offset : offset + PAGE_SIZE]

    resources = [
        Resource(
            uri=f"file://{f}",
            name=f.name,
            mimeType="text/plain",
        )
        for f in page
    ]

    next_cursor = None
    if offset + PAGE_SIZE < len(all_files):
        next_cursor = _encode_cursor(offset + PAGE_SIZE)

    return ListResourcesResult(resources=resources, nextCursor=next_cursor)
```

**Important implementation details:**

1. **Cursor stability**: The cursor encodes a position, not a page number. If files are added between page requests, a page-number approach would skip or repeat entries. An offset-based cursor is simpler but has the same problem at boundaries. For truly stable pagination, encode a sort key (e.g., the last file path returned) rather than a numeric offset.

2. **Cursor opacity**: Clients treat cursors as opaque strings. Do not rely on clients parsing cursor internals. Encode them as base64 or similar to discourage inspection.

3. **Tools also support pagination**: The same `cursor` / `nextCursor` pattern applies to `list_tools` and `list_prompts`.

---

### Q9. Describe how you would deploy an MCP server with proper observability in a production Kubernetes environment.

**Answer.**

**Dockerfile:**

```dockerfile
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# Run as non-root
RUN useradd -m mcpuser
USER mcpuser
EXPOSE 8080
CMD ["python", "server.py", "--transport", "http", "--port", "8080"]
```

**Kubernetes deployment with health and observability:**

```yaml
# mcp-server-deployment.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: my-mcp-server
spec:
  replicas: 3
  selector:
    matchLabels:
      app: my-mcp-server
  template:
    metadata:
      labels:
        app: my-mcp-server
      annotations:
        prometheus.io/scrape: "true"
        prometheus.io/path: "/metrics"
        prometheus.io/port: "9090"
    spec:
      containers:
        - name: server
          image: my-registry/my-mcp-server:1.2.0
          ports:
            - containerPort: 8080  # MCP SSE
            - containerPort: 9090  # Prometheus metrics
          env:
            - name: DB_DSN
              valueFrom:
                secretKeyRef:
                  name: db-credentials
                  key: dsn
            - name: OTEL_EXPORTER_OTLP_ENDPOINT
              value: "http://otel-collector:4317"
          livenessProbe:
            httpGet:
              path: /health
              port: 8080
            initialDelaySeconds: 10
            periodSeconds: 15
          readinessProbe:
            httpGet:
              path: /ready
              port: 8080
            initialDelaySeconds: 5
            periodSeconds: 10
          resources:
            requests:
              cpu: "100m"
              memory: "256Mi"
            limits:
              cpu: "500m"
              memory: "512Mi"
```

**Instrumentation inside the server:**

```python
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from prometheus_client import Counter, Histogram, start_http_server
import time

# Prometheus metrics
TOOL_CALLS = Counter("mcp_tool_calls_total", "Total tool calls", ["tool_name", "status"])
TOOL_LATENCY = Histogram("mcp_tool_duration_seconds", "Tool call latency", ["tool_name"])

# OpenTelemetry tracing
provider = TracerProvider()
provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
trace.set_tracer_provider(provider)
tracer = trace.get_tracer("my-mcp-server")


@server.call_tool()
async def call_tool(name: str, arguments: dict):
    start = time.monotonic()
    status = "success"
    with tracer.start_as_current_span(f"tool/{name}") as span:
        span.set_attribute("tool.name", name)
        try:
            result = await _execute_tool(name, arguments)
            return result
        except Exception as exc:
            status = "error"
            span.record_exception(exc)
            raise
        finally:
            duration = time.monotonic() - start
            TOOL_CALLS.labels(tool_name=name, status=status).inc()
            TOOL_LATENCY.labels(tool_name=name).observe(duration)
```

**Key production concerns:**
- Secrets via Kubernetes Secrets / external secret manager (Vault, AWS Secrets Manager) — never baked into the image.
- Horizontal scaling works because HTTP/SSE servers are stateless; stdio servers are not horizontally scalable (one process per client).
- Use a `PodDisruptionBudget` to ensure at least one replica stays available during node drain.
- Log structured JSON to stdout so log aggregators (Loki, CloudWatch) can parse fields without regex.
