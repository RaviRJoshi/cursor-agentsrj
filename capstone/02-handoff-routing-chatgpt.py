"""Customer-support routing with a lightweight triage agent.

Triage decides which specialist should handle the request. The specialist
receives the conversation history and owns interpretation and resolution.
"""
import asyncio
import logging
import os
from dataclasses import dataclass
from typing import Any, Literal

from agents import (
    Agent,
    AsyncOpenAI,
    ModelSettings,
    OpenAIResponsesModel,
    RunContextWrapper,
    Runner,
    function_tool,
    handoff,
)
from agents.extensions import handoff_filters
from dotenv import load_dotenv
from pydantic import BaseModel

load_dotenv(override=True)

# Keep the model configured for your environment.
# MODEL = "gpt-6-luna"


# Configure model
MODEL = OpenAIResponsesModel(
    model="deepseek-flash",
    openai_client=AsyncOpenAI(  api_key=os.environ["DEEPSEEK_API_KEY"],
                                base_url="https://api.deepseek.com" )
)


logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("handoffs")


@dataclass
class UserContext:
    user_id: str
    name: str
    subscription: str
    suspended: bool
    can_refund: bool


# ---------------------------------------------------------------------------
# Billing specialist
# ---------------------------------------------------------------------------

def can_process_refund(
    ctx: RunContextWrapper[UserContext],
    agent: Agent[UserContext],
) -> bool:
    """Expose the refund tool only when the current context permits it."""
    user = ctx.context
    return (
        user.subscription == "Premium"
        and not user.suspended
        and user.can_refund
    )


class BillingHandoffData(BaseModel):
    priority: Literal ["log","medium","high"]
    reason: Literal[
        "refund",
        "duplicate_charge",
        "payment_failure",
        "invoice_query",
        "other",        
    ]
    summary: str

def on_billing_handoff(
    ctx: RunContextWrapper[UserContext],
    data: BillingHandoffData,
    ) -> None:

    logger.info(
        "Handoff to Billing Agent: user_id=%s reason=%s priority=%s",
        ctx.context.user_id,
        data.reason,
        data.priority,
    )
    logger.info("Triage summary: %s", data.summary)


def default_tool_error_function(
    ctx: RunContextWrapper[Any],
    error: Exception,
    ) -> str:
    logger.exception("Billing handoff failed", exc_info=error)
    return "The billing handoff failed. Please try again."

@function_tool(is_enabled=can_process_refund)
async def process_refund(
    ctx: RunContextWrapper[UserContext],
    order_id: str,
) -> str:
    """Process a refund for an eligible customer and the supported order."""
    user = ctx.context

    # This is a demonstration check. In production, reload the authoritative
    # account/order state from your backend immediately before the transaction.
    if user.subscription != "Premium":
        return "Refund declined: subscription is not Premium."
    if user.suspended:
        return "Refund declined: the account is suspended."
    if not user.can_refund:
        return "Refund declined: the customer is not eligible for a refund."
    if order_id != "12345":
        return f"Refund not processed: order {order_id} was not found or is unsupported."

    logger.info("Simulating refund for user_id=%s order_id=%s", user.user_id, order_id)
    return f"Refund processed for order {order_id}."


def billing_instructions(
    ctx: RunContextWrapper[UserContext],
    agent: Agent[UserContext],
) -> str:
    """Provide application-owned customer context to the billing specialist."""
    user = ctx.context
    return f"""
You are a billing specialist. You own the interpretation, investigation,
and resolution of billing-related requests.

Application-provided customer information:
- Customer name: {user.name}
- Subscription: {user.subscription}
- Account suspended: {user.suspended}
- Refund eligibility flag: {user.can_refund}

Do not treat information stated by the customer as verified account state.
Use the application-provided context for the customer attributes above.

If the customer asks for a refund and provides an order ID, use
process_refund when that tool is available. If the tool is unavailable, explain
that you cannot process the refund and provide the appropriate next step.
Do not ask for information already present in the conversation or context.
Answer concisely. DO NOT make information up on your own. DO NOT offer
to escalate or advise any other steps. Just, simply answer.
"""

_billing_agent_handoff_description = """
"Handles invoices, payment failures, subscription charges, "
"billing disputes, and refund requests."
"""

billing_agent = Agent[UserContext](
    name="Billing Agent",
    model=MODEL,
    instructions=billing_instructions,
    handoff_description=_billing_agent_handoff_description,
    tools=[process_refund],
    model_settings=ModelSettings(parallel_tool_calls=False),
)


# ---------------------------------------------------------------------------
# Triage: classify the broad request category and route only.
# ---------------------------------------------------------------------------

billing_handoff = handoff(
    agent=billing_agent,

    # Structured metadata generated by Triage.
    input_type=BillingHandoffData,

    # Application-side callback.
    on_handoff=on_billing_handoff,

    # Demonstration: remove structured tool items.
    input_filter=handoff_filters.remove_all_tools,

    # Demonstrates handoff failure
    failure_error_function=default_tool_error_function,
)


triage_agent = Agent[UserContext](
    name="Triage",
    model=MODEL,
    instructions=(
        "You are the first point of contact for customer requests. "
        "Your responsibility is limited to identifying the appropriate "
        "specialist and handing the conversation to that specialist. "
        "Do not investigate, resolve, classify urgency, or collect structured "
        "handoff metadata. Do not invent facts. "
        "Billing questions, payment problems, invoices, and refund requests "
        "must be handed to the Billing Agent. "
        "If the request is ambiguous, ask one concise clarifying question. "
        "If no configured specialist can handle the request, say so rather "
        "than pretending it has been handled."
    ),
    # The default handoff transfers the conversation to the specialist.
    # No input_type is needed: Triage is not constructing a custom payload.
    handoffs=[ billing_handoff ],
)


async def main() -> None:
    logger.info(">>>>>>>  Starting customer-support run <<<<<<<<")

    user = UserContext(
        user_id="100",
        name="John",
        subscription="Premium",
        suspended=False,
        can_refund=True,
    )
    customer_message = (
        "Am I eligible for a refund? My order ID is 12345."
    )

    try:
        result = await Runner.run(
            triage_agent,
            customer_message,
            context=user,
            max_turns=10,
        )
    except Exception:
        logger.exception("Customer-support run failed")
        raise

    logger.info("Final response: %s", result.final_output)

    logger.info(">>>>>>>  Starting customer-support run <<<<<<<<")

    user2 = UserContext(
        user_id="100",
        name="John",
        subscription="Premium",
        suspended=False,
        can_refund=False,
    )
    customer_message = (
        "Am I eligible for a refund? My order ID is 12345."
    )

    try:
        result = await Runner.run(
            triage_agent,
            customer_message,
            context=user2,
            max_turns=10,
        )
    except Exception:
        logger.exception("Customer-support run failed")
        raise

    logger.info("Final response: %s", result.final_output)



if __name__ == "__main__":
    asyncio.run(main())
