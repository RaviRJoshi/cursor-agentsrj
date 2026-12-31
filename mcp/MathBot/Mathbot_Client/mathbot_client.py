
import asyncio
import json
import logging

from agents import (
    Agent,
    MessageOutputItem,
    Runner,
    ToolCallItem,
    ToolCallOutputItem,
)
from agents.mcp import MCPServerStreamableHttp
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

logging.basicConfig(level=logging.INFO)

logger = logging.getLogger("MathBotClient")

MODEL = "gpt-6-luna"
MATHBOT_URL="http://localhost:18000/mcp"

console = Console()

def inspect_run_result(result) -> None:

    # 1. Run summary
    console.print(
        Panel(
            f"[bold]Input:[/bold] {result.input}\n"
            f"[bold]Final output:[/bold] {result.final_output}\n"
            f"[bold]Last agent:[/bold] {result.last_agent.name}\n",
            title="Run Summary",
            border_style="green",
        )
    )

    # 2. Execution history
    table = Table(title="Execution History")
    table.add_column("#", justify="right")
    table.add_column("Item Type")
    table.add_column("Details", overflow="fold")

    for index, item in enumerate(result.new_items, start=1):

        if isinstance(item, ToolCallItem):
            details = (
                f"Tool: {item.raw_item.name}\n"
                f"Arguments: {item.raw_item.arguments}"
            )

        elif isinstance(item, ToolCallOutputItem):
            details = str(item.output)

        elif isinstance(item, MessageOutputItem):
            details = str(item.raw_item.content)

        else:
            details = str(item)

        table.add_row(
            str(index),
            type(item).__name__,
            details,
        )

    console.print(table)

    # 3. Usage
    usage = result.context_wrapper.usage

    usage_table = Table(title="Token Usage")
    usage_table.add_column("Metric")
    usage_table.add_column("Value", justify="right")

    usage_table.add_row("Requests", str(usage.requests))
    usage_table.add_row("Input tokens", str(usage.input_tokens))
    usage_table.add_row("Output tokens", str(usage.output_tokens))
    usage_table.add_row("Total tokens", str(usage.total_tokens))

    console.print(usage_table)

def inspect_result(result) -> None:

    print("\n========== RUN SUMMARY ==========")

    print("Input:", result.input)
    print("Final output:", result.final_output)
#    print("Current turn:", result.current_turn)
    print("Last agent:", result.last_agent.name)

    print("\n========== EXECUTION HISTORY ==========")

    for index, item in enumerate(result.new_items):

        print(f"\nItem #{index + 1}")
        print("Type:", type(item).__name__)

        if isinstance(item, ToolCallItem):

            print("Tool:", item.raw_item.name)
            print("Arguments:", item.raw_item.arguments)

        elif isinstance(item, ToolCallOutputItem):

            print("Tool output:", item.output)

        elif isinstance(item, MessageOutputItem):

            print("Agent message:")

            for content in item.raw_item.content:
                if hasattr(content, "text"):
                    print(content.text)

    print("\n========== TOKEN USAGE ==========")

    usage = result.context_wrapper.usage

    print("Requests:", usage.requests)
    print("Input tokens:", usage.input_tokens)
    print("Output tokens:", usage.output_tokens)
    print("Total tokens:", usage.total_tokens)

def approval_policy(run_context, agent, tool) -> bool:

    if tool.name == "issue_refund":
        logger.info("Refund tool requires human approval")
        return True

    logger.info("Tool %s does not require approval", tool.name)
    return False


async def main() -> None:

    async with MCPServerStreamableHttp(
        name="MathBot",
        params={ "url": MATHBOT_URL, "timeout": 30,        },
        cache_tools_list=True,
        require_approval=approval_policy,
    ) as mathbot:

        # Discover remote tools.
        # tools = await mathbot.list_tools()

        agent = Agent(
            name="MathBotAssistant",
            model=MODEL,
            instructions="""
            You are a mathematical assistant.

            Use MathBot MCP tools math operations.
            Do not calculate these operations mentally.

            Explain the calculation and return the result.
            If it is divide a number by zero, mcp tool handle it.
            """,
            mcp_servers=[mathbot],
            mcp_config={
                "convert_schemas_to_strict": True,
                "include_server_in_tool_names": True,
                "failure_error_function": None
            }
        )

        questions = [
            "What is 45 divide by 0",
            "Can you issue a refund of 20$ to account 12345 due to overcharge?"
        ]

        for question in questions:

            print(f"\nUser: {question}")

            try:
                result = await Runner.run(
                    starting_agent=agent,
                    input=question,
                )

                while result.interruptions:

                    state = result.to_state()

                    for interruption in result.interruptions:

                        print("\nAPPROVAL REQUIRED")
                        print("Tool:", interruption.name)
                        print("Arguments:", interruption.arguments)

                        console.print(
                            Panel(
                                f"[bold]Tool:[/bold] {interruption.name}\n"
                                f"[bold]Arguments:[/bold] {interruption.arguments}",
                                title="Pending MCP Tool Approval",
                                border_style="yellow",
                            )
                        )
                        answer = await asyncio.to_thread(
                            input, "Approve this operation? (y/N): "
                        )

                        if answer.strip().lower() == "y":
                            state.approve(interruption)
                            print("Approved.")
                        else:
                            state.reject(interruption)
                            print("Rejected.")

                    # Resume the original execution.
                    result = await Runner.run(agent, state)


                inspect_run_result(result)

            except Exception as exc:
                # Case 2: the MCP ToolError propagated as a raised exception
                # rather than being returned as an error result.
                print("Tool execution raised an exception!")
                logger.exception("MathBot tool call failed for: %s", question)
                print(f"Underlying error: {exc}")
                continue

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except Exception:
        logger.exception("MathBot client failed")
        raise
