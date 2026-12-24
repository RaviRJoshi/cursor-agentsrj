
"""
billing_agent.py

Billing support example using OpenAI Agents SDK.

Demonstrates:
- Structured Pydantic tool output
- Decimal-based financial calculations
- Authoritative order lookup
- Separation of business logic and LLM
- Explicit tool exception propagation
- Logging and exception diagnostics
- Safe handling of business failures
"""

import logging
import os
from decimal import Decimal
from typing import Any, Literal

from agents import (
    Agent,
    AsyncOpenAI,
    OpenAIResponsesModel,
    RunContextWrapper,
    RunHooks,
    Runner,
    Tool,
    function_tool,
)
from dotenv import load_dotenv
from pydantic import BaseModel

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

load_dotenv(override=True)

MODEL_NAME = "deepseek-flash"

# Create DeepSeek client
deepseek_client = AsyncOpenAI(
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com"
)


# Configure model
MODEL = OpenAIResponsesModel(
    model=MODEL_NAME,
    openai_client=deepseek_client
)



logging.basicConfig(
    level=logging.INFO,
    format=(
        "%(asctime)s | %(levelname)s | "
        "%(name)s | %(message)s"
    )
)

logger = logging.getLogger("billing")

hooklogger = logging.getLogger("billing.hooks")

class BillingRunHooks(RunHooks):
    async def on_agent_start( self, context: Any, agent: Agent ) -> None:
        logger.info ( "[AGENT START] %s", agent.name)

    async def on_agent_end( self, context: Any, agent: Agent,
    output: Any ) -> None:
        usage = context.usage
        logger.info(
            "[AGENT END] %s | Requests=%s | Tokens=%s",
            agent.name,
            usage.requests,
            usage.total_tokens )

        async def on_tool_start(
            self,
            context: RunContextWrapper[Any],
            agent: Agent,
            tool: Tool
        ) -> None:

            logger.info(
                "[TOOL START] Agent=%s | Tool=%s",
                agent.name,
                tool.name
            )

    async def on_tool_end(
        self,
        context: RunContextWrapper[Any],
        agent: Agent,
        tool: Tool,
        result: Any
    ) -> None:

        logger.info(
            "[TOOL END] Agent=%s | Tool=%s",
            agent.name,
            tool.name
        )

# --------------------------------------------------
# 2. Domain model
# --------------------------------------------------

class OrderRecord(BaseModel):
    order_id: str
    billed_amount: Decimal
    expected_amount: Decimal
    currency: str = "USD"


class BillingAssessment(BaseModel):
    order_id: str
    status: Literal[
        "overcharged",
        "correctly_billed",
        "order_not_found"
    ]

    billed_amount: str | None = None
    expected_amount: str | None = None
    adjustment_amount: str = "0.00"
    adjustment_processed: bool = False

    message: str


# --------------------------------------------------
# 3. Simulated billing repository
# --------------------------------------------------

class BillingRepository:

    def __init__(self) -> None:

        # Simulating records retrieved from a database.
        self._orders = {
            "12345": OrderRecord(
                order_id="12345",
                billed_amount=Decimal("100.00"),
                expected_amount=Decimal("80.00")
            ),

            "12346": OrderRecord(
                order_id="12346",
                billed_amount=Decimal("80.00"),
                expected_amount=Decimal("80.00")
            )
        }

    def get_order(self, order_id: str) -> OrderRecord | None:              

        return self._orders.get(order_id)


# --------------------------------------------------
# 4. Billing business logic
# --------------------------------------------------

class BillingService:

    def __init__(
        self,
        repository: BillingRepository
    ) -> None:

        self.repository = repository

    def assess_billing(
        self,
        order_id: str
    ) -> BillingAssessment:

        order = self.repository.get_order(order_id)

        if order is None:

            logger.warning("Order lookup failed")

            return BillingAssessment(
                order_id=order_id,
                status="order_not_found",
                message="Order does not exist."
            )

        difference = (
            order.billed_amount - order.expected_amount
        )

        if difference > Decimal("0"):

            logger.info(
                "Overcharge detected for order %s",
                order_id
            )

            return BillingAssessment(
                order_id=order_id,
                status="overcharged",
                billed_amount=str(order.billed_amount),
                expected_amount=str(order.expected_amount),
                adjustment_amount=str(difference),
                adjustment_processed=False,
                message=(
                    "Overcharge detected. "
                    "Adjustment has NOT been processed."
                )
            )

        logger.info(
            "No overcharge detected for order %s",
            order_id
        )

        return BillingAssessment(
            order_id=order_id,
            status="correctly_billed",
            billed_amount=str(order.billed_amount),
            expected_amount=str(order.expected_amount),
            adjustment_amount="0.00",
            adjustment_processed=False,
            message="Customer was billed correctly."
        )


# --------------------------------------------------
# 5. Initialize application services
# --------------------------------------------------

repository = BillingRepository()

billing_service = BillingService(repository)


# --------------------------------------------------
# 6. Function tool
# --------------------------------------------------

@function_tool(failure_error_function=None)
def handle_incorrect_billing(
    order_id: str,
    issue: str
) -> BillingAssessment:

    """
    Investigate a customer's billing complaint.

    Retrieve authoritative order information and determine
    whether the customer was overcharged.

    This tool only assesses billing. It does not process
    refunds or financial adjustments.
    """

    logger.info(
        "Billing tool invoked for order %s",
        order_id
    )

    if not order_id.strip():
        raise ValueError("Order ID cannot be empty.")

    try:

        result = billing_service.assess_billing(order_id)

        logger.info(
            "Billing assessment completed: %s",
            result.status
        )

        return result

    except Exception:

        logger.exception(
            "Unexpected billing tool failure"
        )

        raise


# --------------------------------------------------
# 7. Billing agent
# --------------------------------------------------

billing_agent = Agent(
    name="Billing Agent",

    instructions="""
    You are a customer billing support agent.

    Your responsibilities:

    1. Understand the customer's billing complaint.
    2. Extract the order ID.
    3. Invoke handle_incorrect_billing.
    4. Interpret the structured result.

    Important rules:

    - Never invent billing information.
    - Never assume the customer's claimed amounts are correct.
    - Use the billing tool's returned information as authoritative.
    - If status is 'overcharged', explain the overcharge.
    - If status is 'correctly_billed', explain that no overcharge
      was detected.
    - If status is 'order_not_found', ask the customer to verify
      their order ID.
    - Never claim that a refund or adjustment was processed
      when adjustment_processed is False.
    - Never invent a billing-system error.
    """,

    model=MODEL,

    tools=[handle_incorrect_billing]
)


# --------------------------------------------------
# 8. Application entry point
# --------------------------------------------------

def main() -> None:

    cases = [
        "My order id is 12345. I believe I was overcharged.",

        "My order id is 12346. Please check my bill.",

        "My order id is 99999. Please investigate."
    ]

    for case in cases:

        print("\n" + "=" * 65)
        print(f"Customer: {case}")

        try:

            result = Runner.run_sync(
                billing_agent,
                case,
                hooks=BillingRunHooks()
           )

            print("\nAgent response:")
            print(result.final_output)

        except Exception:

            logger.exception(
                "Agent run failed"
            )

            print(
                "\nUnable to process this request. "
                "Please try again later."
            )


if __name__ == "__main__":
    main()
