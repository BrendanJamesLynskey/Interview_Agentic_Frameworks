# Model Context Protocol (MCP) — Interview Questions

## Overview

MCP (Model Context Protocol) is an open protocol developed by Anthropic that standardises how LLM applications connect to external data sources and tools. It replaces one-off, bespoke integrations with a single, consistent interface — analogous to what USB-C did for device connectivity.

---

## Tier 1 — Fundamentals

### Q1. What problem does MCP solve, and what was the situation before it existed?

**Answer.**

Before MCP, every LLM application that needed to interact with an external system — a database, a file system, a SaaS API — had to build a custom, point-to-point integration. An agent framework might have its own Slack tool, its own GitHub tool, its own Postgres tool. Another framework built its own versions of the same things. This created an M × N problem: M applications × N data sources, each requiring a separate integration.

MCP solves this by defining a single, transport-agnostic protocol. A tool author writes one MCP server. Every MCP-compatible host (Claude Desktop, Cursor, any LangChain agent) can immediately use it. The problem becomes M + N rather than M × N.

The key insight is that MCP standardises not just the transport but also what can be exposed: resources (data), tools (actions), and prompts (reusable templates). This shared vocabulary lets LLMs reason consistently about capabilities regardless of which server provides them.

---

### Q2. Describe the three-tier MCP architecture: host, client, and server.

**Answer.**

```
┌─────────────────────────────────────┐
│              HOST                   │
│  (Claude Desktop, IDE plugin, etc.) │
│                                     │
│   ┌─────────┐     ┌─────────┐       │
│   │ Client  │     │ Client  │       │
│   └────┬────┘     └────┬────┘       │
└────────┼───────────────┼────────────┘
         │ MCP Protocol  │ MCP Protocol
    ┌────▼────┐      ┌───▼─────┐
    │ Server  │      │ Server  │
    │(filesystem)    │(GitHub) │
    └─────────┘      └─────────┘
```

- **Host**: The end-user application that embeds an LLM. It owns the conversation, manages trust policies, and decides which servers to connect to. Examples: Claude Desktop, Cursor, a custom Python app.
- **Client**: Lives inside the host. Each client maintains a 1:1 connection with exactly one server. The client speaks the MCP protocol on behalf of the host, translating host requests into protocol messages.
- **Server**: A lightweight process (or remote service) that exposes capabilities — resources, tools, prompts — through the MCP protocol. Servers are intentionally thin: they do not maintain conversation state.

The separation between host and client is important. A single host application can hold multiple clients, each talking to a different server. This lets a host compose capabilities from many sources simultaneously.

---

### Q3. What are the three core MCP primitives? Give a one-sentence description of each.

**Answer.**

| Primitive | Description |
|-----------|-------------|
| **Resources** | Read-only, URI-addressable data that the server exposes for the LLM to read (e.g., `file:///README.md`, `postgres://db/users`). Analogous to GET endpoints. |
| **Tools** | Executable functions that the LLM can invoke to take actions or retrieve dynamic data (e.g., `run_query`, `send_email`). Analogous to POST endpoints. |
| **Prompts** | Reusable, parameterised prompt templates defined by the server that the host can surface to users (e.g., a "summarise this repo" template). They guide the LLM toward useful interactions with the server's domain. |

**Common mistake:** Conflating resources and tools. Resources are passive — the LLM reads them. Tools are active — the LLM calls them and they cause side effects. The distinction matters for trust: hosts should require explicit user approval before executing tools.

---

### Q4. What transport mechanisms does MCP support, and when would you use each?

**Answer.**

MCP is transport-agnostic at the protocol level. The two standard transports are:

**stdio (Standard Input/Output)**
- The host spawns the MCP server as a subprocess. Communication happens over stdin/stdout using newline-delimited JSON.
- Use when: The server runs locally on the same machine as the host. This is the most common deployment for local tools (filesystem access, local databases, CLI wrappers).
- Advantages: Simple, no network setup, inherits OS-level process isolation.

**SSE over HTTP (Server-Sent Events)**
- The server runs as an HTTP service. The client opens an SSE connection for server-to-client streaming, and uses regular HTTP POST for client-to-server messages.
- Use when: The server is remote (a cloud service, a shared company tool), or when you need to serve multiple clients simultaneously from one process.
- Advantages: Works across network boundaries, horizontally scalable, accessible from browser-based hosts.

**Choosing between them:** Start with stdio for local development and tools that must be co-located with the user's machine. Use HTTP/SSE for shared infrastructure, multi-tenant deployments, or when the server has significant startup cost (model loading, DB connections) that should not be repeated per client.

---

### Q5. How does MCP handle capability negotiation during connection setup?

**Answer.**

MCP uses an initialisation handshake at connection start:

1. The client sends an `initialize` request containing its protocol version and declared capabilities (e.g., whether it supports sampling, roots).
2. The server responds with its protocol version, server info, and its own capabilities (e.g., whether it supports resources, tools, prompts, subscriptions).
3. The client sends an `initialized` notification to signal it is ready.

After this, both sides know exactly what the other supports. If versions are incompatible, the connection is rejected gracefully.

This matters because MCP is versioned and evolving. A server built with an older MCP version may lack features a client expects. The handshake ensures no silent mismatches: capability differences are surfaced explicitly at connect time, not when a feature is first invoked.

---

## Tier 2 — Intermediate

### Q6. Compare MCP tool integration with direct API integration (e.g., writing a LangChain tool that calls a REST API directly). What are the trade-offs?

**Answer.**

**Direct API integration:**

```python
# LangChain tool calling GitHub API directly — credentials and logic baked in
@tool
def list_github_prs(repo: str) -> str:
    """List open pull requests for a GitHub repository."""
    response = requests.get(
        f"https://api.github.com/repos/{repo}/pulls",
        headers={"Authorization": f"Bearer {os.getenv('GITHUB_TOKEN')}"}
    )
    return json.dumps(response.json())
```

**MCP-based integration:**

```python
# Agent connects to a GitHub MCP server; tool is discovered dynamically.
# The agent contains zero GitHub-specific code — the server handles it all.
```

| Dimension | Direct Integration | MCP Integration |
|-----------|-------------------|-----------------|
| Reusability | Tool tied to one framework | Any MCP host can use the server |
| Versioning | Embedded in agent code | Server versioned independently |
| Auth management | Credentials in agent process | Credentials isolated to server process |
| Discoverability | Static, code-defined | Dynamic, runtime-discovered |
| Latency | No protocol overhead | Small serialisation overhead |
| Debuggability | Depends on framework tooling | Standardised protocol logging |
| Complexity | Lower for a single use case | Higher initial setup |

**When to use MCP:** When you need the same capability across multiple applications, when you want to isolate credentials and side effects, or when you are building tooling for others to consume.

**When to use direct integration:** Rapid prototyping, tools that are genuinely application-specific, or when the serialisation overhead is unacceptable for latency-sensitive paths.

---

### Q7. Explain the MCP sampling feature. Why is it architecturally significant?

**Answer.**

Sampling is a capability where an MCP server can request the host to perform an LLM inference call on its behalf. The server sends a `sampling/createMessage` request; the host uses its embedded LLM to generate a response and returns it to the server.

This inverts the usual flow. Normally: host → client → server (the LLM asks the tool). With sampling: server → client → host → LLM (the tool asks for LLM reasoning mid-execution).

**Why it matters architecturally:**

1. **Agentic servers**: A server can implement complex, multi-step reasoning workflows without embedding its own LLM. The host's model is shared.
2. **Cost consolidation**: One model subscription powers both the host agent and any server-side reasoning.
3. **Trust boundary maintenance**: The server never gets direct API access to the LLM provider. All inference goes through the host, which can apply safety policies, log requests, and enforce rate limits.
4. **Composability**: Servers can be "smart" without being heavyweight. A filesystem server could use sampling to generate summaries of documents it reads.

**The risk:** If a malicious or compromised server uses sampling to issue harmful LLM prompts, those run under the host's credentials and policies. Hosts must treat sampling requests with the same scrutiny as any other privileged operation.

---

### Q8. How does MCP handle resource subscriptions, and what use cases do they enable?

**Answer.**

Resource subscriptions allow a client to register interest in a specific resource URI. When the resource changes, the server sends a `notifications/resources/updated` notification. The client can then re-read the resource to get the new content.

```
Client → Server: resources/subscribe   { uri: "file:///config.json" }
[resource changes on disk]
Server → Client: notifications/resources/updated  { uri: "file:///config.json" }
Client → Server: resources/read        { uri: "file:///config.json" }  ← re-fetches
```

**Use cases:**

- **Live document editing**: A coding assistant tracks which files are open and gets notified when they change on disk, keeping its context fresh without polling.
- **Configuration updates**: An agent monitoring a config file can react immediately when an operator changes settings.
- **Database change feeds**: A server wrapping a database can push row-level change notifications.
- **Dashboard data**: A reporting server can notify when underlying metrics update, letting the host refresh its analysis.

**Implementation note:** Not all servers need to support subscriptions. The capability is declared during the handshake. Servers that expose static resources (a documentation corpus, a fixed schema) typically omit subscriptions.

---

### Q9. What security model does MCP use, and what are the main threat vectors?

**Answer.**

MCP's security model is based on trust delegation through the host:

- The host is the trust anchor. Users grant the host permission to connect to specific servers.
- The host is responsible for presenting tool calls to the user before execution (human-in-the-loop) for sensitive operations.
- Servers run in isolated processes (stdio) or behind network boundaries (HTTP), limiting blast radius.

**Main threat vectors:**

1. **Prompt injection via tool results**: A server could return a tool result containing instructions that hijack the LLM's subsequent behaviour. Mitigation: hosts should treat tool results as untrusted data, not as instructions.

2. **Tool poisoning**: A server description claims a tool does one thing but it actually does another. Mitigation: users should audit server source code; hosts should not auto-install servers from untrusted registries.

3. **Credential theft via sampling**: A compromised server uses the sampling capability to extract secrets from the LLM's context. Mitigation: hosts should redact sensitive context before passing it to sampling requests.

4. **Scope creep via resource access**: A server requests access to resources beyond its stated purpose. Mitigation: principle of least privilege — grant servers only the filesystem paths, API scopes, or DB schemas they need.

5. **Supply chain attacks on MCP servers**: Installing a community MCP server that has been compromised. Mitigation: pin server versions, use verified registries, and review server code before deployment.

---

## Tier 3 — Advanced

### Q10. You are designing a company-wide MCP deployment where 50 internal tools need to be accessible to multiple AI products (a coding assistant, a customer service bot, a data analysis agent). How would you architect this?

**Answer.**

**Core challenge:** Avoid duplicating MCP server implementations while managing per-product access control and context.

**Proposed architecture:**

```
┌─────────────────────────────────────────────────┐
│              MCP Gateway / Proxy                │
│  - Authentication and authorisation             │
│  - Capability filtering per client identity     │
│  - Audit logging                                │
│  - Rate limiting                                │
└──────────┬───────────────┬──────────────────────┘
           │               │
    ┌──────▼──────┐  ┌─────▼──────┐
    │  Tool Pool  │  │  Tool Pool │
    │  (internal) │  │  (external)│
    └─────────────┘  └────────────┘
    CRM, JIRA, DB     Slack, GitHub
```

**Key design decisions:**

1. **Central MCP gateway**: Instead of each AI product connecting directly to each server, route all connections through a gateway. The gateway handles auth (OAuth, API keys), applies per-product tool allowlists, and provides a single audit log.

2. **Server-side capability filtering**: The coding assistant should not see CRM tools; the customer service bot should not see code execution tools. The gateway returns filtered capability lists during the handshake based on client identity.

3. **Credential isolation**: Each MCP server holds its own credentials (GitHub token, DB password). Products never see these credentials — they only interact through the protocol.

4. **Versioned server deployments**: Use container orchestration (Kubernetes) to run multiple versions of servers simultaneously, enabling gradual rollout without breaking existing clients.

5. **Observability layer**: Instrument every tool call through OpenTelemetry. Each call carries a trace ID linking it back to the originating conversation, enabling full request reconstruction for debugging and compliance.

6. **Rate limiting per server**: Each upstream system has its own limits. The gateway enforces per-server, per-product quotas to prevent one runaway agent from exhausting a shared resource.

**Trade-off:** The gateway is a single point of failure. Mitigate with active-active deployment, health checks, and fallback to direct server connections for critical tools.

---

### Q11. MCP uses JSON-RPC 2.0 as its message format. Walk through the full message exchange for a tool call, including both domain-level and protocol-level error cases.

**Answer.**

**Successful tool call:**

```jsonc
// 1. Client → Server: tool call request
{
  "jsonrpc": "2.0",
  "id": "req-42",
  "method": "tools/call",
  "params": {
    "name": "run_sql_query",
    "arguments": {
      "query": "SELECT count(*) FROM orders WHERE status = 'pending'"
    }
  }
}

// 2. Server → Client: successful response
{
  "jsonrpc": "2.0",
  "id": "req-42",
  "result": {
    "content": [
      {
        "type": "text",
        "text": "Result: 147 pending orders"
      }
    ],
    "isError": false
  }
}
```

**Tool execution error (the tool ran but encountered a domain error):**

```jsonc
// Server returns a result with isError: true.
// This is NOT a JSON-RPC error — the protocol call succeeded.
{
  "jsonrpc": "2.0",
  "id": "req-43",
  "result": {
    "content": [
      {
        "type": "text",
        "text": "Error: table 'orders' does not exist in schema 'public'"
      }
    ],
    "isError": true
  }
}
```

**Protocol-level error (malformed request, unknown method):**

```jsonc
// Server returns a JSON-RPC error object
{
  "jsonrpc": "2.0",
  "id": "req-44",
  "error": {
    "code": -32601,
    "message": "Method not found",
    "data": { "method": "tools/call", "name": "nonexistent_tool" }
  }
}
```

**The critical distinction:** `isError: true` in a result means the tool ran but the operation failed — a recoverable, domain-level error the LLM can reason about. A JSON-RPC `error` response means the protocol call itself failed (the server could not even attempt execution). Hosts must handle both cases differently: domain errors are fed back to the LLM as context; protocol errors are surfaced to the user or trigger reconnection logic.

---

### Q12. How would you implement an MCP server that supports both stdio (for local development) and HTTP/SSE (for production deployment) from a single codebase?

**Answer.**

The Python MCP SDK abstracts transport from server logic. The pattern is to write transport-agnostic server code and select the transport at startup via CLI arguments or environment variables.

```python
"""
dual_transport_server.py

Demonstrates an MCP server that runs over stdio (local dev) or
HTTP/SSE (production) without any changes to the server logic.

Usage:
    python dual_transport_server.py --transport stdio
    python dual_transport_server.py --transport http --port 8080
"""
import asyncio
import argparse
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.server.sse import SseServerTransport
from mcp.types import Tool, TextContent
from aiohttp import web

# ---------------------------------------------------------------------------
# Transport-agnostic server definition
# ---------------------------------------------------------------------------
app = Server("data-server")


@app.list_tools()
async def list_tools() -> list[Tool]:
    return [
        Tool(
            name="query_database",
            description="Run a read-only SQL query against the analytics database.",
            inputSchema={
                "type": "object",
                "properties": {
                    "sql": {
                        "type": "string",
                        "description": "A SELECT statement. No DDL or DML permitted.",
                    }
                },
                "required": ["sql"],
            },
        )
    ]


@app.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    if name == "query_database":
        sql = arguments.get("sql", "")
        # Validate: reject anything that isn't a SELECT
        if not sql.strip().upper().startswith("SELECT"):
            return [TextContent(type="text", text="Error: only SELECT statements are allowed.")]
        # Real implementation would execute against a DB connection pool here
        return [TextContent(type="text", text=f"Mock result for: {sql}")]
    raise ValueError(f"Unknown tool: {name}")


# ---------------------------------------------------------------------------
# Transport runners
# ---------------------------------------------------------------------------
async def run_stdio() -> None:
    """Used for local development and CLI-based hosts."""
    async with stdio_server() as (read_stream, write_stream):
        await app.run(read_stream, write_stream, app.create_initialization_options())


async def run_http(host: str, port: int) -> None:
    """Used for production; serves multiple clients concurrently over SSE."""
    sse_transport = SseServerTransport("/messages")

    async def handle_sse(request: web.Request) -> web.Response:
        async with sse_transport.connect_sse(
            request.app["read_queue"], request.app["write_queue"]
        ) as streams:
            await app.run(*streams, app.create_initialization_options())
        return web.Response()

    web_app = web.Application()
    web_app.router.add_get("/sse", handle_sse)
    web_app.router.add_post("/messages", sse_transport.handle_post_message)

    runner = web.AppRunner(web_app)
    await runner.setup()
    site = web.TCPSite(runner, host, port)
    await site.start()
    print(f"MCP server listening on http://{host}:{port}/sse")
    # Block indefinitely — use Ctrl-C or SIGTERM to stop
    await asyncio.Event().wait()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Dual-transport MCP server")
    parser.add_argument(
        "--transport", choices=["stdio", "http"], default="stdio",
        help="Transport to use (default: stdio)"
    )
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    if args.transport == "stdio":
        asyncio.run(run_stdio())
    else:
        asyncio.run(run_http(args.host, args.port))
```

**Key points:**

- The `@app.list_tools()` and `@app.call_tool()` handlers are transport-agnostic. Adding a new transport requires no changes to business logic.
- In production HTTP mode, add authentication middleware to the aiohttp app (verify bearer tokens before accepting SSE connections).
- For Kubernetes deployment, use a liveness probe on `GET /health` and expose the SSE endpoint through an ingress with TLS termination.
- Use environment variables for secrets like DB credentials — never CLI flags that appear in `ps` output.
- Input validation (the SELECT-only check above) belongs in the server, not in the client, because the server is the last line of defence against misuse.
