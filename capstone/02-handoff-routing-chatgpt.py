# My recommendation for what comes next: Rather than immediately introducing another SDK feature, build one integrated multi-agent application that exercises these concepts:
# - Triage with dynamic routing.
# - Billing and Shipping specialists.
# - Callable instructions.
# - Structured handoff metadata.
# - Application-side handoff callbacks.
# - Dynamic tool availability.
# - A mixture of handoffs and agents-as-tools.
# - RunHooks and tracing for observability.


"""Customer-support routing with a lightweight triage agent.

Triage decides which specialist should handle the request. The specialist
receives the conversation history and owns interpretation and resolution.
"""
import asyncio
import json
import logging
from dataclasses import dataclass
from typing import Any, Literal

from agents import (
    Agent,
    ModelSettings,
    RunContextWrapper,
    Runner,
    function_tool,
    handoff,
)
from agents.extensions import handoff_filters
from dotenv import load_dotenv
from pydantic import BaseModel

load_dotenv(override=True)


MODEL = "gpt-6-luna"

# ---------------------------------------------------------------------------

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
    preferred_carrier: str
# ---------------------------------------------------------------------------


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

# ==========================================
# Shipping Related
# ==========================================


# ==========================================
# 1. Simulated Data Layer (replace with real database/API)
# ==========================================
SHIPMENTS = {
    "SHP-1001": {
        "order_id": "12345",
        "carrier": "UPS",
        "tracking_number": "1Z999AA10123456784",
        "status": "in_transit",
        "estimated_delivery": "2026-01-05",
        "destination": "New York, NY"
    },
    "SHP-1002": {
        "order_id": "12346",
        "carrier": "FedEx",
        "tracking_number": "772345678901",
        "status": "delivered",
        "estimated_delivery": "2025-12-28",
        "destination": "Lost Wages, NV"
    }
}

# ==========================================
# 2. Tools (functions the agent can call)
# ==========================================
@function_tool
def lookup_shipment(order_id: str) -> str:
    """Look up shipping information by order ID.
    
    Args:
        order_id: The order identifier, e.g. ORD-5001
    """
    for shipment in SHIPMENTS.values():
        if shipment["order_id"].lower() == order_id.lower():
            return json.dumps(shipment)
    return json.dumps({"error": f"No shipment found for order {order_id}"})

@function_tool
def get_tracking_status(tracking_number: str) -> str:
    """Get the latest tracking status for a tracking number.
    
    Args:
        tracking_number: The carrier tracking number
    """
    for shipment in SHIPMENTS.values():
        if shipment["tracking_number"] == tracking_number:
            return json.dumps({
                "tracking_number": tracking_number,
                "status": shipment["status"],
                "estimated_delivery": shipment["estimated_delivery"]
            })
    return json.dumps({"error": f"Tracking number {tracking_number} not found"})

@function_tool
def estimate_delivery(destination_zip: str, weight_lbs: float) -> str:
    """Estimate delivery time based on destination ZIP and package weight.
    
    Args:
        destination_zip: Destination postal code
        weight_lbs: Package weight in pounds
    """
    # Placeholder logic - replace with real carrier API
    if weight_lbs > 50:
        return json.dumps({"estimate": "5-7 business days", "note": "Heavy package"})
    return json.dumps({"estimate": "2-3 business days", "note": "Standard shipping"})


# ==========================================
# 3. Shipping Agent Definition and related callbacks
# ==========================================

class ShippingHandoffData(BaseModel):
    order_id: str

@dataclass
class ShippingContext:
    order_id: str

_shipping_agent_handoff_description = """
    "Handles shipping inquiries: order tracking, delivery status, "
    "carrier information, estimated delivery times, and shipping address issues. "
    "Route here for any questions about packages in transit or delivery."
    """
    
def on_shipping_handoff(
    ctx: RunContextWrapper[ShippingContext],
    data: ShippingHandoffData,
    ) -> None:

    logger.info("TODO: Log something" )

def shipping_instructions(
    ctx: RunContextWrapper[ShippingContext],
    agent: Agent[ShippingContext],
) -> str:

    shipping = ctx.context
    return f"""
    "You are a shipping specialist. Your job is to help customers with "
    "package tracking, delivery status, and shipping-related questions.\n\n"
    "Guidelines:\n"
    "- Always use the lookup_shipment tool first when a customer provides an order ID.\n"
    "- If the customer provides a tracking number instead, use get_tracking_status.\n"
    "- Be concise and provide specific details: carrier, status, and estimated delivery.\n"
    "- If no shipment is found, politely ask the customer to verify their order ID.\n"
    "- Do NOT handle billing, refunds, or payment issues. "
    "If the customer asks about those, say: 'That's a billing matter. "
    "I'll transfer you to the Billing Agent.'"
    "order id is {shipping.order_id}"
    """

shipping_agent = Agent(
    name="Shipping Agent",
    model = MODEL,
    handoff_description=_shipping_agent_handoff_description,
    instructions=shipping_instructions,
    tools=[lookup_shipment, get_tracking_status, estimate_delivery],
)


# ---------------------------------------------------------------------------
# Triage: classify the broad request category and route only.
# ---------------------------------------------------------------------------

shipping_handoff = handoff(
    agent = shipping_agent,

    input_type=ShippingHandoffData,

    on_handoff=on_shipping_handoff,

    input_filter=handoff_filters.remove_all_tools
)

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

def triage_instructions (
    ctx: RunContextWrapper[UserContext],
    agent: Agent[UserContext],
) -> str:
    """Provide application-owned customer context to the billing specialist."""
    user = ctx.context
    return """
        "You are the first point of contact for customer requests. "
        "Your responsibility is limited to identifying the appropriate "
        "specialist and handing the conversation to that specialist. "
        "Do not invent facts. "
        "Billing questions, payment problems, invoices, and refund requests "
        "must be handed to the Billing Agent. "
        "If the request is ambiguous, ask one concise clarifying question. "
        "If no configured specialist can handle the request, say so rather "
        "than pretending it has been handled."
        "For all shipping questions, handoff to Shipping Agent"
    """

triage_agent = Agent(
    name="Triage",
    model=MODEL,
    instructions=triage_instructions,
    handoffs=[  billing_handoff,
                shipping_handoff ],
)


async def main() -> None:
    # logger.info(">>>>>>>  Starting customer-support run <<<<<<<<")

    # user = UserContext(
    #     user_id="100",
    #     name="John",
    #     subscription="Premium",
    #     suspended=False,
    #     can_refund=True,
    # )
    # customer_message = (
    #     "Am I eligible for a refund? My order ID is 12345."
    # )

    # try:
    #     result = await Runner.run(
    #         triage_agent,
    #         customer_message,
    #         context=user,
    #         max_turns=10,
    #     )
    # except Exception:
    #     logger.exception("Customer-support run failed")
    #     raise

    # logger.info("Final response: %s", result.final_output)

    logger.info(">>>>>>>  Starting shipping-support run <<<<<<<<")

    customer_message = (
        "What is the status of my shipping order id 12345"
    )

    shipping_context = ShippingContext(order_id="12345")
    try:
        result = await Runner.run(
            triage_agent,
            customer_message,
            context = shipping_context,
            max_turns=10,
        )
    except Exception:
        logger.exception("Customer-support run failed")
        raise

    logger.info("Final response: %s", result.final_output)



if __name__ == "__main__":
    asyncio.run(main())
