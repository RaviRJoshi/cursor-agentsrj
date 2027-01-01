"""MCP server (mcp 2.x) served over Streamable HTTP at http://127.0.0.1:28000/mcp"""


from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings
from mcp_types import ToolAnnotations

mcp = MCPServer("mathbot")

@mcp.tool(annotations=ToolAnnotations(read_only_hint=True))
def add_numbers(a: float, b: float) -> float:
    """Add two numbers."""
    return a + b


@mcp.tool(annotations=ToolAnnotations(read_only_hint=True))
def divide_numbers(a: float, b: float) -> float:
    """Divide a by b."""
    if b == 0:
        raise ToolError("Cannot divide by zero.")
    return a / b



if __name__ == "__main__":
    transport_security = TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        validate_host=True,
        allowed_hosts=[
            "127.0.0.1:*",
            "localhost:*",
            "democrat-hunt-quantity-mason.trycloudflare.com",
            "democrat-hunt-quantity-mason.trycloudflare.com:*",
        ],
    )

    mcp.run(
        transport="streamable-http",
        host="127.0.0.1",
        port=18000,
        streamable_http_path="/mcp",
        transport_security=transport_security,
    )
