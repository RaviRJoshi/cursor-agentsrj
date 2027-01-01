
"""
MathBot MCP 2.x client.

Connects to MathBot using Streamable HTTP.
Discovers tools, displays schemas, invokes tools,
and handles tool execution failures.
"""

import asyncio
import json
import logging
from typing import Any

from mcp import Client

# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

SERVER_URL = "http://127.0.0.1:18000/mcp"

logging.basicConfig(level=logging.INFO, format =  "%(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("mathbot_client")


# ---------------------------------------------------------
# Display helpers
# ---------------------------------------------------------

def display_tools(tools: list[Any]) -> None:
    """Display discovered tools and their input schemas."""

    print("\n========== DISCOVERED TOOLS ==========")

    for tool in tools:
        print(f"\nTool: {tool.name}")
        print(f"Description: {tool.description}")

        print("Input schema:")
        print(json.dumps(tool.input_schema, indent=4))


def display_result(tool_name: str, result: Any) -> None:
    """Display a tool result, handling execution errors."""

    print(f"\n========== RESULT: {tool_name} ==========")

    if result.is_error:
        print("STATUS: TOOL EXECUTION FAILED")

        for item in result.content:
            if item.type == "text":
                print(f"ERROR: {item.text}")

        return

    print("STATUS: SUCCESS")

    if result.structured_content is not None:
        print("Structured content:")
        ret = json.dumps(result.structured_content, indent=4)
        print(ret)
    else:
        for item in result.content:
            if item.type == "text":
                print(item.text)


# ---------------------------------------------------------
# Client operations
# ---------------------------------------------------------

async def run_client() -> None:

    logger.info("Connecting to MathBot at %s", SERVER_URL)

    async with Client(SERVER_URL) as client:

        logger.info("Connected to MathBot")

        # 1. Discover available tools
        tool_list = await client.list_tools()

        display_tools(tool_list.tools)

        # 3. Successful division
        result = await client.call_tool(
            "divide_numbers",
            {"a": 100, "b": 4},
        )
        display_result("divide_numbers", result)


        # 4. Deliberately trigger a tool execution error
        result = await client.call_tool(
            "divide_numbers",
            {"a": 100, "b": 0},
        )
        display_result("divide_numbers", result)

        # 2. Addition
        result = await client.call_tool(
            "add_numbers",
            {"a": 10.0, "b": 20.0},
        )
        display_result("add_numbers", result)



    logger.info("Disconnected from MathBot")


# ---------------------------------------------------------
# Entry point
# ---------------------------------------------------------

def main() -> None:

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    try:
        asyncio.run(run_client())

    except KeyboardInterrupt:
        logger.info("Client interrupted by user")

    except Exception:
        logger.exception("MCP client encountered an unexpected failure")


if __name__ == "__main__":
    main()
