import asyncio
import logging
import os
import time
from decimal import Decimal, InvalidOperation
from typing import Literal, Optional

from agents import (
    Agent,
    GuardrailFunctionOutput,
    InputGuardrailTripwireTriggered,
    OpenAIResponsesModel,
    Runner,
    function_tool,
    handoff,
    input_guardrail,
)
from dotenv import load_dotenv
from openai import AsyncOpenAI

from Orders import Order, Orders
from pydantic import BaseModel

#---------------------------------------------------
# Initialization
#---------------------------------------------------

load_dotenv(override=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(message)s",
)

logger = logging.getLogger(__name__)

MODEL_NAME = "deepseek-flash"
MODEL = "gpt-6-luna"

# MODEL = OpenAIResponsesModel(
#     model=MODEL_NAME,
#     openai_client=AsyncOpenAI(
#         api_key=os.environ["DEEPSEEK_API_KEY"],
#         base_url="https://api.deepseek.com",
#     ),
# )

RUN_START = 0.0

def log_event(message: str) -> None:
    elapsed = time.perf_counter() - RUN_START
    logger.info("[+%6.2fs] %s", elapsed, message)

# --------------------------------------------------
# Input classifier for Customer Support
# --------------------------------------------------

class SupportInputCheck(BaseModel):
    category: Literal[
        "order_status",
        "refund",
        "payment",
        "delivery",
        "account",
        "non_support",
        "unsafe",
    ]
    reasoning: str



input_classifier_agent = Agent(
    name="Support Classifier",
    model=MODEL,
    instructions="""
    Classify the user's message into exactly one category:

    order_status, refund, payment, delivery,
    account, non_support, unsafe.

    Return the category and a brief explanation.
    """,
    output_type=SupportInputCheck,
)


# --------------------------------------------------
# Billing tools
# --------------------------------------------------

orders = Orders()


def _serialize_order(order: Order) -> dict[str, str | bool]:
    """Convert an Order into values that are safe to return from a tool."""

    return {
        "order_id": order.order_id,
        "customer_id": order.customer_id,
        "billed_amount": str(order.billed_amount),
        "expected_amount": str(order.expected_amount),
        "difference": str(order.difference),
        "currency": order.currency,
        "is_overcharged": order.is_overcharged,
    }


@function_tool
def get_billing_details(order_id: str, customer_id: str) -> dict:
    """Get billing details and line items for a customer's order.

    Args:
        order_id: The order identifier supplied by the customer.
        customer_id: The customer identifier supplied by the customer.
    """

    order = orders.get_order(order_id)
    if order is None:
        return {"status": "order_not_found", "order_id": order_id}
    if order.customer_id != customer_id:
        return {
            "status": "customer_mismatch",
            "order_id": order_id,
            "message": "The order does not belong to the supplied customer ID.",
        }

    items = [
        {
            "item_id": item.item_id,
            "sku": item.sku,
            "product_name": item.product_name,
            "quantity": item.quantity,
            "unit_price": str(item.unit_price),
            "line_total": str(item.line_total),
        }
        for item in orders.get_order_items(order_id)
    ]
    return {
        "status": "overcharged" if order.is_overcharged else "correctly_billed",
        "order": _serialize_order(order),
        "items": items,
        "items_total": str(orders.calculate_items_total(order_id)),
    }


@function_tool
def list_customer_orders(customer_id: str) -> dict:
    """List all orders belonging to a customer.

    Args:
        customer_id: The customer identifier supplied by the customer.
    """

    customer_orders = orders.find_orders_by_customer(customer_id)
    return {
        "status": "ok",
        "customer_id": customer_id,
        "orders": [_serialize_order(order) for order in customer_orders],
        "count": len(customer_orders),
    }


@function_tool
def add_or_update_order(
    order_id: str,
    customer_id: str,
    billed_amount: str,
    expected_amount: str,
    currency: str = "USD",
) -> dict:
    """Add a new order or update an existing order after user confirmation.

    Args:
        order_id: The order identifier.
        customer_id: The customer who owns the order.
        billed_amount: The amount billed, expressed as a decimal string.
        expected_amount: The amount that should have been billed.
        currency: Three-letter currency code, such as USD.
    """

    try:
        billed = Decimal(billed_amount)
        expected = Decimal(expected_amount)
        if billed < 0 or expected < 0:
            raise ValueError("Amounts cannot be negative")
    except (InvalidOperation, ValueError):
        return {
            "status": "invalid_amount",
            "message": "Amounts must be non-negative decimal numbers.",
        }

    existing = orders.get_order(order_id)
    if existing is not None and existing.customer_id != customer_id:
        return {
            "status": "customer_mismatch",
            "message": "The existing order belongs to another customer ID.",
        }

    order = orders.add_order(
        Order(
            order_id=order_id,
            customer_id=customer_id,
            billed_amount=billed,
            expected_amount=expected,
            currency=currency.upper(),
        )
    )
    return {
        "status": "updated" if existing is not None else "created",
        "order": _serialize_order(order),
    }


@function_tool
def remove_order(order_id: str, customer_id: str) -> dict:
    """Remove a customer's order and its line items after user confirmation.

    Args:
        order_id: The order identifier to remove.
        customer_id: The customer identifier supplied by the customer.
    """

    order = orders.get_order(order_id)
    if order is None:
        return {"status": "order_not_found", "order_id": order_id}
    if order.customer_id != customer_id:
        return {
            "status": "customer_mismatch",
            "message": "The order does not belong to the supplied customer ID.",
        }

    orders.delete_order(order_id)
    return {"status": "deleted", "order_id": order_id}


billing_agent = Agent(
    name="Billing Agent",
    model=MODEL,
    instructions="""
    You are a customer billing support specialist.

    Help customers inspect, list, add/update, and remove orders using the
    available tools. Extract the order ID and customer ID from the request.
    If a required ID or amount is missing, ask for it instead of guessing.

    Rules:
    - Treat tool results as authoritative and never invent order information.
    - Use get_billing_details for billing questions and explain any difference
      between billed and expected amounts clearly.
    - Use list_customer_orders only when a customer ID is supplied.
    - Before add_or_update_order or remove_order, summarize the exact change
      and obtain explicit confirmation from the customer.
    - Never claim a mutation succeeded unless its tool returned a success status.
    - For order_not_found or customer_mismatch, ask the customer to verify both
      identifiers; do not reveal another customer's information.
    """,
    tools=[
        get_billing_details,
        list_customer_orders,
        add_or_update_order,
        remove_order,
    ],
)

# --------------------------------------------------
# Triage Agent
# --------------------------------------------------


# Triage agent with handoffs
triage_agent = Agent(
    name="Triage",
    instructions="""
    You are the first point of contact for customer-support requests. Identify
    the customer's main intent and route requests to the appropriate specialist.

    Hand off to the Billing Agent when the request concerns:
    - an order lookup or a list of a customer's orders;
    - billed or expected amounts, overcharges, invoices, or payments;
    - adding, updating, or removing an order;
    - checking whether an order exists.

    Handoff rules:
    - Preserve all details the customer supplied, especially order ID,
      customer ID, amounts, and currency.
    - Hand off even when an identifier is missing; the Billing Agent will ask
      for the required information.
    - Do not answer billing questions yourself, call billing tools yourself,
      invent account data, or claim that an order was changed.
    - If a message contains several issues and any issue is billing-related,
      explain briefly that billing will be handled first, then hand off.
    - If the request is unrelated to billing, explain that no suitable
      specialist is currently available and ask the customer to restate a
      billing or order-related request. Do not pretend to transfer to an agent
      that is not configured.
    """,
    model=MODEL,
    handoffs=[
        handoff(billing_agent),
    ],
)


def main() -> None:
    result = Runner.run_sync(input_classifier_agent, "Does order 12345 exist?")
    logger.info(result.final_output)


if __name__ == "__main__":
    main()
