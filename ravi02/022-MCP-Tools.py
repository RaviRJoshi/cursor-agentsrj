"""
022-MCP-Tools.py
================
Learning MCP (Model Context Protocol) with the OpenAI Agents SDK.

Covers four topics you asked about:
  1. Tool discovery        - listing the tools an MCP server exposes
  2. Tool schemas          - the JSON Schema input_schema each tool declares
  3. Filtering             - choosing which MCP tools reach the model
  4. Approval workflows    - human-in-the-loop before a tool runs

Prerequisites
-------------
pip install openai-agents   (already in your .venv)
A containerized MCP server you can reach via stdio (docker run -i).

This file connects to YOUR containerized server. Edit the DOCKER_IMAGE and
DOCKER_ARGS below to match your image (the one that serves add_numbers,
divide_numbers, etc.).

Run:
    .venv/bin/python ravi01/022-MCP-Tools.py
"""

import asyncio
import json
from typing import Any

from agents import Agent, Runner, ToolApprovalItem, function_tool
from agents.mcp import MCPServerStdio
from dotenv import load_dotenv

load_dotenv(override=True)

# ---------------------------------------------------------------------------
# 0. Configure your containerized MCP server here
# ---------------------------------------------------------------------------
# Your server has NO OpenAI dependency (good!) and is containerized, so we
# reach it over stdio inside a Docker container. Replace these values.
DOCKER_IMAGE = "your-math-mcp:latest"   # <-- change to your image
DOCKER_ARGS = [
    "run", "--rm", "-i",                # -i keeps stdin/stdopen attached
    DOCKER_IMAGE,
]

# If you prefer streamable HTTP (your container exposes an HTTP endpoint),
# use MCPServerStreamableHttp instead of MCPServerStdio:
#   from agents.mcp import MCPServerStreamableHttp
#   server = MCPServerStreamableHttp(url="http://localhost:8080/mcp")


def make_server(tool_filter=None, require_approval=None) -> MCPServerStdio:
    """Build an MCPServerStdio pointed at your containerized server."""
    return MCPServerStdio(
        name="math-mcp",
        params={
            "command": "docker",
            "args": DOCKER_ARGS,
        },
        cache_tools_list=False,          # set True in prod to avoid re-listing
        tool_filter=tool_filter,         # <-- topic 3: filtering
        require_approval=require_approval,  # <-- topic 4: approvals
    )


# ===========================================================================
# TOPIC 1 — Tool discovery
# ===========================================================================
#
# After the client connects to the MCP server, it can ask "what tools do you
# have?" via the MCP `tools/list` request. The SDK surfaces this as
# `server.list_tools(...)`, which returns a list of MCPTool objects.
#
# Each MCPTool carries:
#   - name            : the tool name the model will call (e.g. "add_numbers")
#   - description     : human-readable description (from the server)
#   - input_schema    : JSON Schema dict describing valid arguments
#   - output_schema   : optional JSON Schema for the tool's return value
#
# Discovery happens automatically when you put the server in
# `Agent(mcp_servers=[...])`, but you can also list tools explicitly to
# inspect / log / validate what the server offers before handing them to the
# model.

async def discover_tools(server: MCPServerStdio) -> None:
    print("\n=== TOPIC 1: Tool discovery ===")
    tools = await server.list_tools()
    print(f"The MCP server exposes {len(tools)} tool(s):")
    for t in tools:
        print(f"  - {t.name}: {t.description}")


# ===========================================================================
# TOPIC 2 — Tool schemas
# ===========================================================================
#
# Every MCP tool declares an `input_schema` (a JSON Schema). This is the
# contract: it tells the model (and you) what arguments the tool accepts.
#
# Example add_numbers input_schema:
#   {
#     "type": "object",
#     "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
#     "required": ["a", "b"],
#   }
#
# The OpenAI Agents SDK converts each MCPTool into an OpenAI-compatible tool
# definition (name + parameters JSON Schema) under the hood, so the model can
# call it natively. Printing input_schema is useful for debugging and for
# building client-side validation before a call is made.

async def show_schemas(server: MCPServerStdio) -> None:
    print("\n=== TOPIC 2: Tool schemas ===")
    tools = await server.list_tools()
    for t in tools:
        print(f"\nTool: {t.name}")
        print(f"  description: {t.description}")
        print(f"  input_schema (JSON Schema):")
        print(json.dumps(t.input_schema, indent=2))
        if t.output_schema:
            print(f"  output_schema: {json.dumps(t.output_schema)}")


# ===========================================================================
# TOPIC 3 — Filtering
# ===========================================================================
#
# Not every tool an MCP server exposes should reach the model. You filter at
# the MCPServer level with `tool_filter`. It accepts either:
#
#   a) a callable:  (context, tool) -> bool        (True => expose the tool)
#   b) a static dict: {"always": [...names], "never": [...names]}
#
# The `context` (ToolFilterContext) gives you run_context, agent, and
# server_name, so you can filter dynamically per user/session.
#
# Common patterns:
#   - expose only a safe allow-list (e.g. read-only math tools)
#   - block destructive tools (e.g. divide_numbers by zero risk, delete_*)
#   - prefix names so MCP tools don't collide with native function tools
#     (MCP names are namespaced automatically as "mcp__<server>__<tool>")

def safe_tool_filter(context, tool) -> bool:
    """Example: expose only addition/subtraction; block division."""
    allowed = {"add_numbers", "subtract_numbers"}
    return tool.name in allowed


def static_filter_example() -> dict[str, list[str]]:
    """Example: static allow/deny list."""
    return {
        "always": ["add_numbers", "subtract_numbers"],
        "never": ["divide_numbers", "multiply_numbers"],
    }


# ===========================================================================
# TOPIC 4 — Approval workflows (human-in-the-loop)
# ===========================================================================
#
# Some tools should not run automatically; they need a human to say "yes."
# Configure approval at the MCPServer level with `require_approval`:
#
#   require_approval="always"             # every MCP tool needs approval
#   require_approval="never"              # none need approval (default)
#   require_approval={"always":["divide_numbers"], "never":[]}
#   require_approval=(context, tool) -> bool   # dynamic decision
#
# When the model calls an approval-required tool, the run is interrupted:
#   - state = result.to_state(); state.get_interruptions() -> list[ToolApprovalItem]
#   - each item has .tool_name and .raw_item (the proposed call + args)
#
# Resume flow:
#   1. result = await Runner.run(agent, query)           # may interrupt
#   2. state = result.to_state(); inspect interruptions
#   3. state.approve(item)  or  state.reject(item, rejection_message="...")
#   4. result = await Runner.run(agent, state)            # resume
#
# RunState is serializable (to_string/from_string, to_json/from_json), so you
# can persist it and resume later (even in another process).

async def run_with_approval(server: MCPServerStdio, query: str) -> None:
    agent = Agent(
        name="Math Assistant",
        instructions=(
            "You are a helpful math assistant. Use the available MCP tools "
            "to answer. If a tool needs approval, wait for the user."
        ),
        mcp_servers=[server],
    )

    print(f"\n=== TOPIC 4: Approval workflow ===")
    print(f"User query: {query!r}")

    # First pass — may be interrupted for approval.
    result = await Runner.run(agent, query)

    # Approval interruptions live on the RunState, not directly on RunResult.
    state = result.to_state()
    interruptions = state.get_interruptions()

    if interruptions:
        print("Run interrupted for tool approval:")
        for item in interruptions:
            assert isinstance(item, ToolApprovalItem)
            print(f"  - tool: {item.tool_name!r}")
            print(f"    args: {getattr(item.raw_item, 'arguments', item.raw_item)!r}")

        # --- Human-in-the-loop decision point --------------------------------
        # In a real app you'd prompt a human here. For the demo we auto-approve
        # addition but reject division.
        for item in interruptions:
            if item.tool_name and "divide" in item.tool_name:
                state.reject(item, rejection_message="Division requires manual sign-off.")
                print(f"  [auto-rejected] {item.tool_name}")
            else:
                state.approve(item)
                print(f"  [auto-approved] {item.tool_name}")

        # Resume execution with the approvals applied.
        result = await Runner.run(agent, state)

    print(f"Final output: {result.final_output}")


# ===========================================================================
# A small native function tool (for comparison with MCP tools)
# ===========================================================================
@function_tool
def echo(text: str) -> str:
    """Echo back the given text (native function tool, not MCP)."""
    return text


# ===========================================================================
# main
# ===========================================================================
async def main() -> None:
    # Topics 1 & 2: discovery + schemas (read-only; doesn't execute tools).
    server = make_server()
    async with server:
        await discover_tools(server)
        await show_schemas(server)

    # Topic 3: filtering — rebuild the server so only safe tools are exposed.
    filtered_server = make_server(tool_filter=safe_tool_filter)
    async with filtered_server:
        tools = await filtered_server.list_tools()
        names = [t.name for t in tools]
        print(f"\n=== TOPIC 3: Filtering result ===")
        print(f"After filtering, exposed tools: {names}")

    # Topic 4: approval — require approval for divide_numbers.
    approval_server = make_server(
        require_approval={"always": ["divide_numbers"], "never": []}
    )

    # Run 1: a safe addition (no approval needed).
    await run_with_approval(approval_server, "What is 2 + 3?")

    # Run 2: a division (interrupts for approval, then resumes).
    await run_with_approval(approval_server, "What is 10 divided by 2?")


if __name__ == "__main__":
    asyncio.run(main())
