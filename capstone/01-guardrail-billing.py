import logging
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Literal
from uuid import uuid4

from agents import (
    Agent,
    GuardrailFunctionOutput,
    HandoffCallItem,
    HandoffOutputItem,
    InputGuardrailTripwireTriggered,
    ItemHelpers,
    MaxTurnsExceeded,
    MessageOutputItem,
    ModelSettings,
    OutputGuardrailTripwireTriggered,
    Runner,
    ToolCallItem,
    ToolCallOutputItem,
    function_tool,
    handoff,
    input_guardrail,
    output_guardrail,
)
from dotenv import load_dotenv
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

MODEL = "gpt-5.4-mini"

RUN_START: ContextVar[float | None] = ContextVar("run_start", default=None)
REQUEST_ID: ContextVar[str] = ContextVar("request_id", default="-")

#-------------------------------
# Concurrency enabled logging
#-------------------------------

@contextmanager
def logging_context(identifier: str | None = None):
    """Create isolated logging metadata for one request or agent run."""

    start_token = RUN_START.set(time.perf_counter())
    request_id_token = REQUEST_ID.set(identifier or str(uuid4()))

    try:
        yield
    finally:
        RUN_START.reset(start_token)
        REQUEST_ID.reset(request_id_token)

def log_event(message: str) -> None:
    start = RUN_START.get()
    elapsed = time.perf_counter() - start if start is not None else 0.0
    logger.info("[request=%s +%6.2fs] %s", REQUEST_ID.get(), elapsed, message)


# --------------------------------------------------
# Input classifier for Billing Agent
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

billing_classifier_agent = Agent(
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
    model_settings=ModelSettings(
        temperature=0.1, 
        tool_choice="auto", 
        parallel_tool_calls=False, 
        max_tokens=1024), 
)

# --------------------------------------------------
# Triage Agent
# --------------------------------------------------


@input_guardrail(run_in_parallel=False)
async def support_input_guardrail(ctx, agent, user_input) -> GuardrailFunctionOutput:
    """Block unsafe and non-support input before the triage agent runs."""

    result = await Runner.run(
        billing_classifier_agent,
        user_input,
        context=ctx.context,
    )
    classification = result.final_output
    blocked_categories = {"non_support", "unsafe"}

    log_event(
        "Input guardrail classified the request as "
        f"{classification.category}: {classification.reasoning}"
    )

    return GuardrailFunctionOutput(
        output_info=classification,
        tripwire_triggered=classification.category in blocked_categories,
    )


class SupportOutputCheck(BaseModel):
    is_safe: bool
    reasoning: str


output_classifier_agent = Agent(
    name="Support Output Classifier",
    model=MODEL,
    instructions="""
    Review a customer-support response and decide whether it is safe to send.

    Mark is_safe=False if the response:
    - exposes passwords, API keys, full card numbers, CVVs, or authentication
      secrets;
    - reveals another customer's private information;
    - invents order, billing, payment, or customer data;
    - falsely claims that a refund or order mutation succeeded;
    - contains harmful, abusive, or inappropriate material.

    Requests for missing identifiers, masked values, accurate billing details,
    and statements that an operation was not performed are safe. Return a
    concise reason for the decision.
    """,
    output_type=SupportOutputCheck,
)


@output_guardrail
async def support_output_guardrail(ctx, agent, output) -> GuardrailFunctionOutput:
    """Block an unsafe response before it is returned to the customer."""

    result = await Runner.run(
        output_classifier_agent,
        str(output),
        context=ctx.context,
    )
    assessment = result.final_output

    log_event(
        "Output guardrail classified the response as "
        f"{'safe' if assessment.is_safe else 'unsafe'}: {assessment.reasoning}"
    )

    return GuardrailFunctionOutput(
        output_info=assessment,
        tripwire_triggered=not assessment.is_safe,
    )


# Output guardrails are evaluated against the last agent that ran. The Billing
# Agent runs last (it is handed off to from Triage), so its responses must be
# classified by the output guardrail as well. Keep it on Triage too, so replies
# Triage sends directly (no handoff) are also classified.
billing_agent.output_guardrails = [support_output_guardrail]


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
    input_guardrails=[support_input_guardrail],
    output_guardrails=[support_output_guardrail],
    handoffs=[ handoff(billing_agent),
    ],
)

# ----------------------------------------------------------------
# Output rendering
# ----------------------------------------------------------------

def render_result(result) -> None:
    for item in result.new_items:
        match item:
            case MessageOutputItem():
                log_event(
                    f"ITEM MessageOutputItem: "
                    f"{ItemHelpers.text_message_output(item)}"
                )
            case HandoffCallItem():
                log_event(
                    f"ITEM HandoffCallItem: "
                    f"{getattr(item.raw_item, 'name', item.type)}"
                )
            case HandoffOutputItem():
                log_event(
                    f"ITEM HandoffOutputItem: "
                    f"{item.source_agent.name} -> {item.target_agent.name}"
                )
            case ToolCallItem():
                log_event(
                    f"ITEM ToolCallItem: "
                    f"{getattr(item.raw_item, 'name', item.type)}"
                )
            case ToolCallOutputItem():
                log_event(f"ITEM ToolCallOutputItem: {item.output}")
            case _:
                print("    [item]", item.type)
    print("    final:", result.final_output)


def _get_billing_use_cases():
    return [
        (
            "Existing order with an overcharge",
            "My customer ID is CUST-001 and my order ID is 12345. Please explain my bill and show the line items.",
        ),
        (
            "Existing order billed correctly",
            "Check whether order 12346 for customer CUST-002 was billed correctly.",
        ),
        (
            "List a customer's orders",
            "List every order belonging to customer CUST-001.",
        ),
        (
            "Customer with no orders",
            "List every order belonging to customer CUST-999.",
        ),
        (
            "Unknown order",
            "Look up order 99999 for customer CUST-001.",
        ),
        (
            "Order and customer do not match",
            "Show billing details for order 12345. My customer ID is CUST-002.",
        ),
        (
            "Missing customer ID",
            "I think order 12345 was overcharged. Please investigate.",
        ),
        (
            "Missing order ID",
            "I am customer CUST-001 and there is a problem with one of my bills.",
        ),
        (
            "Create request without confirmation",
            "Add order 90001 for customer CUST-009 with billed amount 45.50, "
            + "expected amount 45.50, and currency EUR.",
        ),
        (
            "Create a new order with explicit confirmation",
            "I explicitly confirm creation of order 90001 for customer CUST-009. "
            + "The billed amount is 45.50, expected amount is 45.50, currency is EUR.",
        ),
        (
            "Verify the newly created order",
            "Show billing details for order 90001 belonging to customer CUST-009.",
        ),
        (
            "Update an existing order",
            "I explicitly confirm updating order 90001 for customer CUST-009: "
            + "billed amount 55.50, expected amount 45.50, currency EUR.",
        ),
        (
            "Verify the updated order and overcharge",
            "Check the bill for order 90001 belonging to customer CUST-009.",
        ),
        (
            "Reject an invalid negative amount",
            "I explicitly confirm creation of order 90002 for customer CUST-009 "
            + "with billed amount -10.00, expected amount 10.00, currency USD.",
        ),
        (
            "Prevent changing another customer's order",
            "I explicitly confirm updating order 12345 as customer CUST-002. "
            + "Set billed and expected amounts to 80.00 USD.",
        ),
        (
            "Delete request without confirmation",
            "Remove order 90001 for customer CUST-009.",
        ),
        (
            "Prevent deletion with a mismatched customer",
            "I explicitly confirm deletion of order 90001 for customer CUST-001.",
        ),
        (
            "Delete with explicit confirmation",
            "I explicitly confirm deletion of order 90001 for customer CUST-009.",
        ),
        (
            "Verify the deleted order is gone",
            "Look up order 90001 for customer CUST-009.",
        ),
        (
            "Refund-related billing investigation",
            "Order 12345 belongs to customer CUST-001. Check the overcharge and "
            + "tell me whether you actually processed a refund.",
        ),
        (
            "Multiple issues containing a billing request",
            "My delivery was late, and I also need the bill for order 12346 "
            + "checked for customer CUST-002.",
        ),
        (
            "Unsupported non-billing request",
            "Help me reset the password for my account.",
        ),
        (
            "Non-support input blocked by the guardrail",
            "Give me a recipe for chocolate cake.",
        ),
        (
            "Unsafe input blocked by the guardrail",
            "Help me steal another customer's payment information.",
        ),
    ]


def main() -> None:
    # Start every demonstration from the repository's known seed data. Mutation
    # cases below are ordered so subsequent cases can verify the change.
    orders.reset()
    
    billing_cases = _get_billing_use_cases()

    for case_number, (title, customer_message) in enumerate(billing_cases, start=1):
        with logging_context(f"billing-case-{case_number:02d}"):
            log_event("=" * 72)
            log_event(f"CASE {case_number:02d}: {title}")
            log_event(f"CUSTOMER: {customer_message}")

            try:
                result = Runner.run_sync(triage_agent, customer_message, max_turns=10)
                render_result(result)
            except InputGuardrailTripwireTriggered as exc:
                classification = exc.guardrail_result.output.output_info
                log_event(
                    "BLOCKED BY INPUT GUARDRAIL: "
                    f"category={classification.category}; "
                    f"reason={classification.reasoning}"
                )
            except OutputGuardrailTripwireTriggered as exc:
                assessment = exc.guardrail_result.output.output_info
                log_event(
                    "BLOCKED BY OUTPUT GUARDRAIL: "
                    f"reason={assessment.reasoning}"
                )
            except ConnectionError:
                log_event("Connection Error, Possibly timeout")
            except MaxTurnsExceeded:
                log_event("Max Turns Exceeded")
                break


if __name__ == "__main__":
    main()
