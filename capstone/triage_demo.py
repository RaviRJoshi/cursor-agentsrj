"""
triage_demo.py

Complete 3-agent wiring: Billing + Shipping + Triage.

Imports the Shipping Agent from shipping_agent.py and defines a minimal
Billing Agent inline, then routes between them through a Triage agent.

Run with:  python triage_demo.py
"""

from __future__ import annotations

import asyncio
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

from shipping_agent import ShippingContext, shipping_agent, shipping_handoff

load_dotenv(override=True)

MODEL = "gpt-6-luna"

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("triage")


# --------------------------------------------------
# 3. Billing specialist (minimal, for the demo)
# --------------------------------------------------

class BillingHandoffData(BaseModel):
    reason: Literal[
        "refund",
        "duplicate_charge",
        "payment_failure",
        "invoice_query",
        "other",
    ]
    order_id: str
    priority: Literal["low", "medium", "high"] = "medium"
    summary: str


def on_billing_handoff(
    ctx: RunContextWrapper[ShippingContext],
    data: BillingHandoffData,
) -> None:
    logger.info(
        "Handoff to Billing Agent: user_id=%s reason=%s priority=%s order_id=%s",
        ctx.context.user_id,
        data.reason,
        data.priority,
        data.order_id,
    )
    logger.info("Triage summary: %s", data.summary)


@function_tool
async def check_invoice(
    ctx: RunContextWrapper[ShippingContext],
    order_id: str,
) -> str:
    """Look up billing/invoice status for an order (simulated)."""
    return f"Invoice for order {order_id}: billed $100.00, expected $80.00 (overcharged)."


def billing_instructions(
    ctx: RunContextWrapper[ShippingContext],
    agent: Agent[ShippingContext],
) -> str:
    user = ctx.context
    return f"""
You are a billing specialist. You own billing-related customer requests.

Customer: {user.name} (user_id={user.user_id})

Available tools:
- check_invoice(order_id) - invoice/billing status

Rules:
- Ask for the order ID before looking up an invoice.
- Treat tool results as authoritative; never invent billing data.
- Answer concisely. DO NOT make information up.
"""


billing_agent = Agent[ShippingContext](
    name="Billing Agent",
    model=MODEL,
    instructions=billing_instructions,
    handoff_description="Handles invoices, payment failures, subscription charges, and refund requests.",
    tools=[check_invoice],
    model_settings=ModelSettings(parallel_tool_calls=False),
)

billing_handoff = handoff(
    agent=billing_agent,
    input_type=BillingHandoffData,
    on_handoff=on_billing_handoff,
    input_filter=handoff_filters.remove_all_tools,
    failure_error_function=lambda ctx, err: "The billing handoff failed. Please try again.",
)


# --------------------------------------------------
# 4. Triage agent
# --------------------------------------------------

def triage_instructions(
    ctx: RunContextWrapper[ShippingContext],
    agent: Agent[ShippingContext],
) -> str:
    user = ctx.context
    return f"""
You are the first point of contact for customer-support requests.

Customer: {user.name} (user_id={user.user_id})

Your job is limited to identifying the right specialist and handing off.

- Shipping questions (where is my package, delivery estimate, change address,
  lost/damaged package) -> hand off to the Shipping Agent.
- Billing questions (invoice, overcharge, payment, refund) -> hand off to the
  Billing Agent.

Preserve all details the customer supplied, especially order ID. If a request
mentions several issues, hand off to the specialist for the first one and note
the rest. Do not resolve specialist requests yourself. If no configured
specialist can handle the request, say so.
"""


triage_agent = Agent[ShippingContext](
    name="Triage",
    model=MODEL,
    instructions=triage_instructions,
    handoffs=[shipping_handoff, billing_handoff],
)


# --------------------------------------------------
# 5. Demo
# --------------------------------------------------

async def main() -> None:
    logger.info(">>>>>>> Starting 3-agent triage demo <<<<<<<<")

    ctx = ShippingContext(
        user_id="100",
        name="John Doe",
        email="john@example.com",
        address_verified=True,
    )

    cases = [
        "Where is my shipment for order 12345?",          # -> Shipping
        "My invoice for order 12345 looks wrong.",        # -> Billing
        "I need to change the address for order 12346.",  # -> Shipping
        "Help me reset my password.",                     # -> no specialist
    ]

    for message in cases:
        logger.info("CUSTOMER: %s", message)
        try:
            result = await Runner.run(
                triage_agent,
                message,
                context=ctx,
                max_turns=10,
            )
            logger.info("Final agent: %s", result.last_agent.name)
            logger.info("Final output: %s", result.final_output)
        except Exception:
            logger.exception("Triage run failed")
        logger.info("-" * 60)


if __name__ == "__main__":
    asyncio.run(main())
