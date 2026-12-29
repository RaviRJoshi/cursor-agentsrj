"""
shipping_agent.py

Boilerplate for a Shipping specialist agent built with the OpenAI Agents SDK.

This is one of three specialists (Billing, Shipping, Triage) in a
customer-support triage setup. The file contains:

  * Shipping domain models (Pydantic)
  * A simulated in-memory shipment database
  * Shipping tools (track_shipment, estimate_delivery, update_shipping_address)
  * The Shipping Agent itself
  * Structured handoff metadata + on_handoff callback
  * A small self-contained demo you can run with `python shipping_agent.py`

Wire it into a Triage agent alongside your Billing agent (see the commented
"Triage" section at the bottom of this file, or capstone/triage_demo.py).
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from datetime import date, datetime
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
from pydantic import BaseModel, Field

load_dotenv(override=True)

# Keep the model configured for your environment.
MODEL = "gpt-6-luna"

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("shipping")


# --------------------------------------------------
# 1. Application context passed to every run
# --------------------------------------------------

@dataclass
class ShippingContext:
    user_id: str
    name: str
    email: str
    address_verified: bool


# --------------------------------------------------
# 2. Domain models
# --------------------------------------------------

class Shipment(BaseModel):
    shipment_id: str
    order_id: str
    carrier: str
    tracking_number: str
    status: Literal[
        "processing",
        "shipped",
        "in_transit",
        "out_for_delivery",
        "delivered",
        "delayed",
        "exception",
        "returned",
    ]
    estimated_delivery: date | None = None
    delivered_at: datetime | None = None


class ShippingHandoffData(BaseModel):
    """Structured metadata Triage fills in when handing off to Shipping."""

    reason: Literal[
        "track_order",
        "delivery_estimate",
        "change_address",
        "lost_package",
        "damaged_package",
        "other",
    ]
    order_id: str = Field(..., description="The customer's order ID.")
    priority: Literal["low", "medium", "high"] = "medium"
    summary: str = Field(..., description="One-sentence summary from Triage.")


# --------------------------------------------------
# 3. Simulated shipment database (replace with your backend)
# --------------------------------------------------

class Shipments:
    """In-memory repository simulating a shipment database."""

    def __init__(self) -> None:
        self._shipments: dict[str, Shipment] = {}
        self.reset()

    def reset(self) -> None:
        self._shipments = {s.shipment_id: s for s in self._seed()}

    @staticmethod
    def _seed() -> list[Shipment]:
        return [
            Shipment(
                shipment_id="SHIP-1001",
                order_id="12345",
                carrier="FastShip",
                tracking_number="FS987654321",
                status="in_transit",
                estimated_delivery=date(2026, 1, 15),
            ),
            Shipment(
                shipment_id="SHIP-1002",
                order_id="12346",
                carrier="FastShip",
                tracking_number="FS123456789",
                status="delivered",
                estimated_delivery=date(2026, 1, 10),
                delivered_at=datetime(2026, 1, 10, 14, 30),
            ),
        ]

    def get_shipment_by_order(self, order_id: str) -> Shipment | None:
        for shipment in self._shipments.values():
            if shipment.order_id == order_id:
                return shipment
        return None

    def get_shipment(self, shipment_id: str) -> Shipment | None:
        return self._shipments.get(shipment_id)


shipments = Shipments()


# --------------------------------------------------
# 4. Shipping tools
# --------------------------------------------------

@function_tool
async def track_shipment(
    ctx: RunContextWrapper[ShippingContext],
    order_id: str,
) -> str:
    """Look up the current shipping status and tracking number for an order.

    Args:
        order_id: The customer's order identifier.
    """
    shipment = shipments.get_shipment_by_order(order_id)
    if shipment is None:
        return f"No shipment found for order {order_id}."
    return (
        f"Order {order_id} (shipment {shipment.shipment_id}): "
        f"status={shipment.status}, carrier={shipment.carrier}, "
        f"tracking={shipment.tracking_number}"
    )


@function_tool
async def estimate_delivery(
    ctx: RunContextWrapper[ShippingContext],
    order_id: str,
) -> str:
    """Return the estimated delivery date for an order's shipment.

    Args:
        order_id: The customer's order identifier.
    """
    shipment = shipments.get_shipment_by_order(order_id)
    if shipment is None or shipment.estimated_delivery is None:
        return f"No estimated delivery date available for order {order_id}."
    return f"Estimated delivery for order {order_id}: {shipment.estimated_delivery}."


@function_tool
async def update_shipping_address(
    ctx: RunContextWrapper[ShippingContext],
    order_id: str,
    new_address: str,
) -> str:
    """Update the shipping address for an order (simulated).

    Only available when the customer's address is verified in context.

    Args:
        order_id: The customer's order identifier.
        new_address: The new shipping address supplied by the customer.
    """
    if not ctx.context.address_verified:
        return "Address update declined: customer address is not verified."
    shipment = shipments.get_shipment_by_order(order_id)
    if shipment is None:
        return f"No shipment found for order {order_id}."
    return f"Shipping address for order {order_id} updated to: {new_address}."


# --------------------------------------------------
# 5. Handoff configuration (used by Triage)
# --------------------------------------------------

def can_update_address(
    ctx: RunContextWrapper[ShippingContext],
    agent: Agent[ShippingContext],
) -> bool:
    """Expose the address-change tool only when the address is verified."""
    return ctx.context.address_verified


def on_shipping_handoff(
    ctx: RunContextWrapper[ShippingContext],
    data: ShippingHandoffData,
) -> None:
    """Application-side callback fired when Triage hands off to Shipping."""
    logger.info(
        "Handoff to Shipping Agent: user_id=%s reason=%s priority=%s order_id=%s",
        ctx.context.user_id,
        data.reason,
        data.priority,
        data.order_id,
    )
    logger.info("Triage summary: %s", data.summary)


def default_tool_error_function(
    ctx: RunContextWrapper[Any],
    error: Exception,
) -> str:
    logger.exception("Shipping handoff failed", exc_info=error)
    return "The shipping handoff failed. Please try again."


_shipping_agent_handoff_description = (
    "Handles shipment tracking, delivery estimates, address changes, "
    "and lost or damaged package inquiries."
)


def shipping_instructions(
    ctx: RunContextWrapper[ShippingContext],
    agent: Agent[ShippingContext],
) -> str:
    """Provide application-owned customer context to the shipping specialist."""
    user = ctx.context
    return f"""
You are a shipping specialist. You own shipping-related customer requests.

Application-provided customer information:
- Customer name: {user.name}
- Address verified: {user.address_verified}

Do not treat information stated by the customer as verified account state.
Use the application-provided context for the attributes above.

Available tools:
- track_shipment(order_id) - current status and tracking number
- estimate_delivery(order_id) - estimated delivery date
- update_shipping_address(order_id, new_address) - change shipping address
  (only available when the customer's address is verified)

Rules:
- Always ask for the order ID before looking up a shipment.
- Treat tool results as authoritative; never invent shipment details.
- For address changes, confirm the new address with the customer before
  calling update_shipping_address.
- Answer concisely. DO NOT make information up. DO NOT offer steps outside
  shipping unless handing off to another specialist.
"""


shipping_agent = Agent[ShippingContext](
    name="Shipping Agent",
    model=MODEL,
    instructions=shipping_instructions,
    handoff_description=_shipping_agent_handoff_description,
    tools=[track_shipment, estimate_delivery, update_shipping_address],
    model_settings=ModelSettings(parallel_tool_calls=False),
)

shipping_handoff = handoff(
    agent=shipping_agent,
    input_type=ShippingHandoffData,
    on_handoff=on_shipping_handoff,
    input_filter=handoff_filters.remove_all_tools,
    failure_error_function=default_tool_error_function,
)


# --------------------------------------------------
# 6. Triage wiring (all three agents together)
# --------------------------------------------------
#
# Uncomment and complete this section once you have a billing_agent.
#
# from billing_agent import billing_agent, billing_handoff
#
# def triage_instructions(
#     ctx: RunContextWrapper[ShippingContext],
#     agent: Agent[ShippingContext],
# ) -> str:
#     return """
#     You are the first point of contact for customer requests.
#     Route shipping questions to the Shipping Agent and billing questions
#     to the Billing Agent. Do not resolve specialist requests yourself.
#     """
#
# triage_agent = Agent[ShippingContext](
#     name="Triage",
#     model=MODEL,
#     instructions=triage_instructions,
#     handoffs=[shipping_handoff, billing_handoff],
# )


# --------------------------------------------------
# 7. Self-contained demo
# --------------------------------------------------

async def main() -> None:
    logger.info(">>>>>>> Starting shipping-agent demo <<<<<<<<")

    ctx = ShippingContext(
        user_id="100",
        name="John Doe",
        email="john@example.com",
        address_verified=True,
    )

    cases = [
        "Where is my shipment for order 12345?",
        "When will order 12346 be delivered?",
        "I need to change the shipping address for order 12345 to 123 Main St.",
        "Track order 99999 that does not exist.",
    ]

    for message in cases:
        logger.info("CUSTOMER: %s", message)
        try:
            result = await Runner.run(
                shipping_agent,
                message,
                context=ctx,
                max_turns=10,
            )
            logger.info("Final output: %s", result.final_output)
        except Exception:
            logger.exception("Shipping run failed")
        logger.info("-" * 60)


if __name__ == "__main__":
    asyncio.run(main())
