"""
028-Handoffs-Triage-Billing-Shipping.py
---------------------------------------
Complete, runnable reference for the OpenAI Agents SDK (v0.26.0) Handoff
feature using three agents: Triage, Billing and Shipping.

Every handoff capability is demonstrated:

  1. Agent(handoffs=[...])            - declare handoff targets on the triage agent.
  2. Agent.handoff_description        - the string the routing (triage) model reads
                                        to decide WHERE to hand off.
  3. handoff(agent, on_handoff=...)   - callback that runs the moment a handoff is
                                        invoked (audit / side effects).
  4. handoff(..., input_type=..)      - structured input the routing model MUST
                                        supply; validated by the SDK.
  5. handoff(..., input_filter=..)    - trim / reshape what the target agent sees
                                        before it starts.
  6. handoff(..., is_enabled=..)      - dynamically enable/disable a route per
                                        request context (e.g. tier-gating).
  7. handoff(..., nest_handoff_history=..) - whether the target inherits the full
                                        transcript leading up to the handoff.
  8. Inspect result.new_items for HandoffCallItem / HandoffOutputItem and
     result.last_agent to see who finished the conversation.

The scenarios run with Runner.run_sync and an OpenAI-compatible model. A real
API key is required to execute main(); the module can be imported and the agents
constructed without one.
"""

from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Literal
from uuid import uuid4

from agents import (
    Agent,
    HandoffCallItem,
    HandoffOutputItem,
    ItemHelpers,
    MessageOutputItem,
    ModelSettings,
    RunContextWrapper,
    Runner,
    ToolCallItem,
    ToolCallOutputItem,
    function_tool,
    handoff,
)
from agents.handoffs import HandoffInputData
from dotenv import load_dotenv
from pydantic import BaseModel

load_dotenv(override=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

MODEL = "gpt-6-luna"  # swap for any OpenAI-compatible model you have access to

RUN_START: ContextVar[float | None] = ContextVar("run_start", default=None)
REQUEST_ID: ContextVar[str] = ContextVar("request_id", default="-")


@contextmanager
def logging_context(identifier: str | None = None):
    """Isolated request metadata for one agent run."""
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


# ===============================================================
# Shared per-run context — threaded into every run via context=
# ===============================================================

class SupportContext(BaseModel):
    user_id: str
    tier: Literal["free", "pro", "enterprise"] = "free"
    language: str = "en"

    def tier_note(self) -> str:
        return {
            "free": "Free tier: standard shipping only, no refunds.",
            "pro": "Pro tier: refunds and expedited shipping available.",
            "enterprise": "Enterprise tier: all shipping options and priority refunds.",
        }[self.tier]


# ===============================================================
# Seed data + tools
# ===============================================================

ORDERS: dict[str, dict[str, str]] = {
    "1001": {"status": "processing", "amount": "80.00", "currency": "USD"},
    "1002": {"status": "shipped", "amount": "45.50", "currency": "EUR"},
}

SHIPMENTS: dict[str, dict[str, str]] = {
    "9001": {"carrier": "FastShip", "status": "in transit", "eta": "2026-01-05"},
    "9002": {"carrier": "FastShip", "status": "delivered", "eta": "2026-12-20"},
}


@function_tool
def lookup_order(order_id: str) -> str:
    """Look up an order's current status and amount."""
    o = ORDERS.get(order_id)
    if not o:
        return f"Order {order_id} not found."
    return f"Order {order_id}: {o['status']}, {o['currency']} {o['amount']}."


@function_tool
def lookup_shipment(tracking_id: str) -> str:
    """Look up a shipment's carrier, status and ETA."""
    s = SHIPMENTS.get(tracking_id)
    if not s:
        return f"Tracking {tracking_id} not found."
    return f"Tracking {tracking_id}: {s['carrier']}, {s['status']}, ETA {s['eta']}."


# Refund restricted to pro/enterprise.
@function_tool(
    is_enabled=lambda ctx, agent: ctx.context.tier in ("pro", "enterprise")
)
def issue_refund(order_id: str, amount: str) -> str:
    """Issue a refund for an order (pro/enterprise tiers only)."""
    return f"Refund of {amount} for {order_id} submitted (demo)."


# Expedited shipping restricted to pro/enterprise.
@function_tool(
    is_enabled=lambda ctx, agent: ctx.context.tier in ("pro", "enterprise")
)
def request_expedited_shipping(tracking_id: str) -> str:
    """Upgrade a shipment to expedited (pro/enterprise tiers only)."""
    return f"Expedited shipping requested for {tracking_id} (demo)."


# ===============================================================
# Structured handoff input models (topic 4: input_type)
# ===============================================================

class BillingHandoffInput(BaseModel):
    """What the triage model must supply when handing off to Billing."""
    reason: str
    order_id: str | None = None
    amount: str | None = None


class ShippingHandoffInput(BaseModel):
    """What the triage model must supply when handing off to Shipping."""
    reason: str
    tracking_id: str | None = None
    expedite: bool = False


# ===============================================================
# Handoff callbacks (topic 3: on_handoff)
# ===============================================================

def on_billing_handoff(
    ctx: RunContextWrapper[SupportContext],
    input_data: BillingHandoffInput,
) -> None:
    """Runs when the billing handoff is invoked — audit / side effects here."""
    u = ctx.context
    log_event(
        f"[on_handoff] BILLING user={u.user_id} tier={u.tier} "
        f"reason={input_data.reason} order={input_data.order_id} "
        f"amount={input_data.amount}"
    )


def on_shipping_handoff(
    ctx: RunContextWrapper[SupportContext],
    input_data: ShippingHandoffInput,
) -> None:
    """Runs when the shipping handoff is invoked — audit / side effects here."""
    u = ctx.context
    log_event(
        f"[on_handoff] SHIPPING user={u.user_id} tier={u.tier} "
        f"reason={input_data.reason} tracking={input_data.tracking_id} "
        f"expedite={input_data.expedite}"
    )


# ===============================================================
# Input filters (topic 5: input_filter)
# ===============================================================

def billing_input_filter(data: HandoffInputData) -> HandoffInputData:
    """
    Trim what the billing agent sees. Keep only the most recent customer message
    so the specialist isn't distracted by the triage turn, but preserve the
    structured pre-handoff input.
    """
    if isinstance(data.input_history, tuple):
        trimmed = data.input_history[-1:]
    else:
        trimmed = data.input_history[-200:]
    return HandoffInputData(
        input_history=trimmed,
        pre_handoff_items=data.pre_handoff_items,
        new_items=data.new_items,
        run_context=data.run_context,
        input_items=data.input_items,
    )


def shipping_input_filter(data: HandoffInputData) -> HandoffInputData:
    """Shipping only needs the tracking context; drop the rest."""
    if isinstance(data.input_history, tuple):
        trimmed = data.input_history[-1:]
    else:
        trimmed = data.input_history[-200:]
    return HandoffInputData(
        input_history=trimmed,
        pre_handoff_items=data.pre_handoff_items,
        new_items=data.new_items,
        run_context=data.run_context,
        input_items=data.input_items,
    )


# ===============================================================
# Specialist agents (topic 2: handoff_description)
# ===============================================================

billing_agent = Agent(
    name="Billing Agent",
    model=MODEL,
    instructions=(
        "You are the Billing Agent. Handle invoices, overcharges, refunds and "
        "payment disputes. Use lookup_order and issue_refund. Refunds are "
        "restricted to pro/enterprise customers. Be concise and never invent "
        "order data."
    ),
    handoff_description=(
        "Handles billing: invoices, overcharges, refunds, payment disputes. "
        "Refunds restricted to pro/enterprise."
    ),
    tools=[lookup_order, issue_refund],
    model_settings=ModelSettings(tool_choice="auto", parallel_tool_calls=False),
)

shipping_agent = Agent(
    name="Shipping Agent",
    model=MODEL,
    instructions=(
        "You are the Shipping Agent. Handle delivery status, tracking and "
        "shipping-address issues. Use lookup_shipment and "
        "request_expedited_shipping. Expedited shipping is pro/enterprise only."
    ),
    handoff_description=(
        "Handles shipping: delivery status, tracking, shipping address. "
        "Expedited shipping restricted to pro/enterprise."
    ),
    tools=[lookup_shipment, request_expedited_shipping],
)


# ===============================================================
# Triage agent — the router (topics 1, 3, 4, 5, 6, 7)
# ===============================================================

triage_agent = Agent(
    name="Triage",
    model=MODEL,
    instructions=(
        "You are the Triage Agent for customer support. Route each customer to "
        "the right specialist:\n"
        "- Billing: invoices, overcharges, refunds, payment disputes.\n"
        "- Shipping: delivery status, tracking, shipping address.\n"
        "If you can answer yourself (e.g. a simple greeting), do so. Otherwise "
        "hand off to the specialist whose handoff_description matches the "
        "customer's request. When you hand off, include the structured input "
        "the specialist expects (reason, order_id/tracking_id, ...)."
    ),
    handoffs=[
        # --- Billing route: FULL feature set -------------------------------
        handoff(
            billing_agent,
            on_handoff=on_billing_handoff,        # topic 3: callback
            input_type=BillingHandoffInput,       # topic 4: structured input
            input_filter=billing_input_filter,    # topic 5: trim history
            nest_handoff_history=False,           # topic 7: target sees only
                                                  #       the current turn
        ),
        # --- Shipping route: full history, gated expedite ------------------
        handoff(
            shipping_agent,
            on_handoff=on_shipping_handoff,       # topic 3
            input_type=ShippingHandoffInput,      # topic 4
            input_filter=shipping_input_filter,   # topic 5
            nest_handoff_history=True,            # topic 7: full transcript
            is_enabled=lambda ctx, agent: ctx.context.tier in ("pro", "enterprise"),  # topic 6
        ),
    ],
)


# ===============================================================
# Output rendering
# ===============================================================

def render_result(result, label: str) -> None:
    log_event(f"=== {label} ===")
    for item in result.new_items:
        match item:
            case MessageOutputItem():
                log_event(
                    "ITEM MessageOutputItem: "
                    + ItemHelpers.text_message_output(item)[:160]
                )
            case HandoffCallItem():
                raw = getattr(item, "raw_item", None)
                name = getattr(raw, "name", item.type) if raw else item.type
                log_event(f"ITEM HandoffCallItem: {name}")
            case HandoffOutputItem():
                log_event(
                    f"ITEM HandoffOutputItem: {item.source_agent.name} "
                    f"-> {item.target_agent.name}"
                )
            case ToolCallItem():
                raw = getattr(item, "raw_item", None)
                name = getattr(raw, "name", item.type) if raw else item.type
                log_event(f"ITEM ToolCallItem: {name}")
            case ToolCallOutputItem():
                log_event(f"ITEM ToolCallOutputItem: {str(item.output)[:160]}")
            case _:
                log_event(f"ITEM {item.type}")
    log_event(f"final_agent={result.last_agent.name}")
    log_event(f"final_output={str(result.final_output)[:180]}")


# ===============================================================
# Scenarios — each exercises a different handoff capability
# ===============================================================

SCENARIOS = [
    (
        "1a. overcharge -> billing (on_handoff + input_type + input_filter)",
        SupportContext(user_id="U-100", tier="pro", language="en"),
        "I was charged $120 instead of $80 on order 1001. Please refund the difference.",
    ),
    (
        "1b. missing package -> shipping (nest_handoff_history=True, pro tier)",
        SupportContext(user_id="U-200", tier="pro", language="en"),
        "My package tracking 9001 still hasn't arrived and it was due yesterday. Where is it?",
    ),
    (
        "2. free user asks for expedited shipping (handoff is_enabled gating)",
        SupportContext(user_id="U-300", tier="free", language="en"),
        "Can you upgrade my shipment 9001 to expedited shipping? I need it faster.",
    ),
    (
        "3. general greeting answered by triage (no handoff)",
        SupportContext(user_id="U-400", tier="enterprise", language="en"),
        "Hello! What help do you offer?",
    ),
]


def run_scenarios() -> None:
    for title, ctx, message in SCENARIOS:
        with logging_context(title.split(".")[0].strip().lower().replace(" ", "-")):
            log_event(f"SCENARIO: {title}")
            log_event(f"context={ctx.model_dump()}")
            log_event(f"CUSTOMER: {message}")
            try:
                result = Runner.run_sync(triage_agent, message, context=ctx, max_turns=10)
                render_result(result, f"triage → {result.last_agent.name}")
            except Exception as exc:  # noqa: BLE001 — demo harness
                log_event(f"RUN FAILED: {type(exc).__name__}: {exc}")


# ===============================================================
# Feature summary printed at the end
# ===============================================================

HANDOFF_FEATURES = """
================================================================================
Handoff feature checklist (SDK v0.26.0) — all demonstrated above
================================================================================
[1] Agent(handoffs=[...])          triage_agent lists Billing + Shipping.
[2] Agent.handoff_description      the routing model reads this to pick a target.
[3] handoff(..., on_handoff=..)    callback fires at handoff time (audit).
[4] handoff(..., input_type=..)    structured Pydantic input validated by SDK.
[5] handoff(..., input_filter=..)  reshape/trim history the target receives.
[6] handoff(..., is_enabled=..)    dynamic per-context gating (tier-based).
[7] handoff(..., nest_handoff_history=..) full vs trimmed transcript.
[8] result.new_items               HandoffCallItem / HandoffOutputItem.
[9] result.last_agent              the agent that finished the conversation.

When to use a handoff vs agent.as_tool():
  - handoff: transfer the conversation to a specialist (cold transfer).
  - as_tool: consult a specialist while keeping control (manager stays).
================================================================================
"""


def main() -> None:
    run_scenarios()
    print(HANDOFF_FEATURES)


if __name__ == "__main__":
    main()
