
import logging

import uvicorn
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("MathBot")

mcp = FastMCP("MathBot", stateless_http=True)

@mcp.tool()
def add_numbers(a: float, b: float) -> float:
    """
    Add two numbers.

    Args:
        a: The first operand.
        b: The second operand.
    """
    logger.info("Adding %s and %s", a, b)
    return a + b

@mcp.tool()
def divide_numbers(a: float, b: float) -> float:
    """
    Divide first number by second number.

    Args:
        a: First Number
        b: Second Number

        if b is zero, throw exception
    """
    logger.info("dividing %s by %s", a, b)
    if b == 0:
        raise ToolError(f"Cannot divide {a} by zero: 'b' must be a non-zero number.")
        
    return a / b

@mcp.tool()
async def issue_refund(
    order_id: int,
    amount:   float,
    reason:   str
) -> str:
    logger.info(
        "Processing refund: order=%d amount=%.2f reason=%s",
        order_id, amount, reason
    )

    return (
        f"Order {order_id} refunded. "
        f"Amount: {amount:.2f}. Reason: {reason}"
    )

if __name__ == "__main__":

    logger.info("Starting MathBot MCP server")

    app = mcp.streamable_http_app()

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=18000,
        log_level="info",
    )