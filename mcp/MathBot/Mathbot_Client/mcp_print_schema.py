
import asyncio
import json

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

MATHBOT_URL = "http://localhost:18000/mcp"


async def main():
    async with streamablehttp_client(MATHBOT_URL) as (read, write, _),   async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.list_tools()

            for tool in result.tools:
                print(f"\n=== {tool.name} ===")
                print(tool.description or "(no description)")
                print(json.dumps(tool.inputSchema, indent=2))


asyncio.run(main())