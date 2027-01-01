import asyncio

from agents import Agent, HostedMCPTool, Runner

# cloudflared tunnel --url http://127.0.0.1:18000 to get below URL

SERVER_URL = "https://democrat-hunt-quantity-mason.trycloudflare.com/mcp"

agent = Agent(
    name="MathBot Assistant",
    instructions="You are a mathematical assistant.",
    tools=[
        HostedMCPTool(
            tool_config={
                "type": "mcp",
                "server_label": "mathbot",
                "server_url": SERVER_URL,
                "require_approval": "never",
            }
        )
    ],
)

async def main():
    result = await Runner.run(
        agent,
        "Calculate 45 + 55 using MathBot."
    )
    print(result.final_output)

asyncio.run(main())