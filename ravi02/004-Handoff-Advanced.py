"""
004-Handoff-Advanced.py
-----------------------
Triage <-> Billing handoff using the advanced ``handoff(...)`` options:

  - handoff_description : what the triage model reads to pick a route.
  - input_type          : structured payload (Pydantic model) the routing model
                          must fill in when it calls the handoff tool.
  - on_handoff          : callback that runs with (ctx, parsed_payload) at the
                          moment of transfer -> audit log + stash the payload on
                          the shared context so Billing can read it.
  - input_filter        : rewrite what the Billing agent sees (trim older
                          history turns). The SDK also ships
                          ``agents.extensions.handoff_filters.remove_all_tools``
                          if you want to strip triage's tool traffic too.
  - nest_handoff_history: False, because our custom input_filter replaces the
                          automatic transcript summarisation.

Key point: ``input_type`` data goes to ``on_handoff``, NOT to the target
agent's prompt. To "communicate" it to Billing we store it on the shared
context in ``on_handoff`` and read it from Billing's callable instructions.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Literal

from agents import (
    Agent,
    ModelSettings,
    RunContextWrapper,
    Runner,
    function_tool,
    handoff,
)
from agents.handoffs import HandoffInputData
from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv(override=True)

MODEL = "gpt-6-luna"

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("handoffs")


# ===============================================================
# 1. Shared per-run context
# ===============================================================


class BillingRequest(BaseModel):
    """Structured payload the triage model must fill when handing off."""

    reason: str = Field(description="Why the customer is being handed to billing")
    priority: Literal["low", "medium", "high"] = Field(
        description="Urgency of the billing issue"
    )
    order_id: str | None = Field(
        default=None, description="Order the customer is asking about, if known"
    )
    wants_refund: bool = Field(
        default=False, description="True if the customer explicitly asked for a refund"
    )


@dataclass
class UserContext:
    user_id: str
    name: str
    subscription: str
    suspended: bool
    can_refund: bool
    # Filled by on_handoff so Billing (and our code) can see the handoff payload.
    active_billing_request: BillingRequest | None = None
    handoff_log: list[dict] = field(default_factory=list)


# ===============================================================
# 2. Billing agent (target of the handoff)
# ===============================================================


def can_process_refund(
    ctx: RunContextWrapper[UserContext],
    agent: Agent[UserContext],
) -> bool:
    user = ctx.context
    return (
        user.subscription == "Premium"
        and not user.suspended
        and user.can_refund
    )


@function_tool
async def check_refund_eligibility(
    ctx: RunContextWrapper[UserContext],
    order_id: str,
) -> bool:
    """Check whether the customer is eligible for a refund on an order."""
    user = ctx.context
    return (
        order_id == "12345"
        and user.subscription == "Premium"
        and not user.suspended
        and user.can_refund
    )


@function_tool(is_enabled=can_process_refund)
async def process_refund(
    ctx: RunContextWrapper[UserContext],
    order_id: str,
) -> str:
    """Process a customer refund (Premium, active, eligible customers only)."""
    user = ctx.context
    approved = (
        order_id == "12345"
        and user.subscription == "Premium"
        and not user.suspended
        and user.can_refund
    )
    if approved:
        return "Refund Processed"
    if user.subscription != "Premium":
        return "Subscription is not Premium. Refund declined"
    if user.suspended:
        return "User is suspended"
    if not user.can_refund:
        return "User is not eligible for refund"
    return "Refund not processed"


def billing_instructions(
    ctx: RunContextWrapper[UserContext],
    agent: Agent[UserContext],
) -> str:
    """Callable instructions: include the handoff payload written by on_handoff."""
    user = ctx.context
    req = user.active_billing_request

    handoff_block = (
        f"""
    Handoff summary from Triage:
    - Reason      : {req.reason}
    - Priority    : {req.priority}
    - Order ID    : {req.order_id or 'not provided'}
    - Wants refund: {req.wants_refund}
    """
        if req
        else "\n    No handoff summary available.\n"
    )

    return f"""
    You are a billing specialist.

    Customer: {user.name} ({user.user_id})
    Subscription: {user.subscription}
    Suspended: {user.suspended}
    Can refund: {user.can_refund}
    {handoff_block}

    Rules:
    - The customer is eligible for a refund when subscription is Premium,
      suspended is False and can_refund is True.
    - If eligible and an order ID was provided (or can be inferred), call
      check_refund_eligibility, then process_refund if eligible.
    - Do not ask the customer for information already given above.
    - Be concise. Never claim a refund was processed or escalated unless a
      tool explicitly said so.
    """


billing_agent = Agent(
    name="Billing Agent",
    model=MODEL,
    # This is what the TRIAGE model reads when deciding whether to hand off.
    handoff_description=(
        "Handles billing issues: overcharges, invoices, refund requests and "
        "payment problems. Do NOT use for general questions or account profile."
    ),
    instructions=billing_instructions,
    tools=[check_refund_eligibility, process_refund],
    model_settings=ModelSettings(parallel_tool_calls=False),
)


# ===============================================================
# 3. Handoff callback + input filter
# ===============================================================


def on_billing_handoff(
    ctx: RunContextWrapper[UserContext],
    data: BillingRequest,
) -> None:
    """Runs once when Triage calls the transfer_to_billing_agent tool."""
    user = ctx.context
    user.active_billing_request = data
    user.handoff_log.append(
        {
            "user_id": user.user_id,
            "reason": data.reason,
            "priority": data.priority,
            "order_id": data.order_id,
            "wants_refund": data.wants_refund,
        }
    )
    logger.info(
        "(on_handoff) Triage -> Billing | user=%s priority=%s order=%s wants_refund=%s reason=%r",
        user.name,
        data.priority,
        data.order_id,
        data.wants_refund,
        data.reason,
    )


def billing_input_filter(data: HandoffInputData) -> HandoffInputData:
    """
    Shape what the Billing agent sees.

    Keep only the last 4 conversation history items so Billing is not loaded
    with the whole transcript. We leave ``pre_handoff_items`` / ``new_items``
    untouched so the handoff call/output still appear in ``result.new_items``.

    NOTE: ``data.input_history`` is a str when the run started from a plain
    string and a tuple when it started from a list of messages.
    """
    history = data.input_history
    if isinstance(history, tuple):
        trimmed = history[-4:]
        logger.info("(input_filter) history items: %d -> %d", len(history), len(trimmed))
    else:
        trimmed = history
        logger.info("(input_filter) history is a single string (%d chars)", len(history))

    return data.clone(input_history=trimmed)


# ===============================================================
# 4. Triage agent (start agent)
# ===============================================================

triage_agent = Agent(
    name="Triage",
    model=MODEL,
    instructions=(
        "You are the first point of contact for customer support. "
        "If the customer has a billing issue (overcharge, invoice, refund, payment), "
        "hand the conversation off to the Billing Agent using transfer_to_billing_agent. "
        "You MUST fill the handoff fields: reason, priority, order_id (if known), wants_refund. "
        "Do NOT make up billing answers yourself; just say you do not know. "
        "Be brief."
    ),
    handoffs=[
        handoff(
            billing_agent,
            input_type=BillingRequest,              # structured payload for on_handoff
            on_handoff=on_billing_handoff,          # audit + store payload on ctx
            input_filter=billing_input_filter,      # trim what Billing sees
            nest_handoff_history=False,             # custom filter replaces nesting
            # Optional: override the tool name/description the model sees.
            # tool_name_override="transfer_to_billing",
            # tool_description_override="Transfer billing issues to Billing Agent.",
        ),
    ],
)


# ===============================================================
# 5. Demo
# ===============================================================


async def run_case(title: str, message: str, user: UserContext) -> None:
    logger.info("=" * 70)
    logger.info("CASE: %s", title)
    logger.info("USER: %s", message)

    result = await Runner.run(triage_agent, message, context=user, max_turns=10)

    logger.info("FINAL AGENT : %s", result.last_agent.name)
    logger.info("FINAL OUTPUT: %s", result.final_output)
    logger.info("HANDOFF LOG : %s", user.handoff_log)

    for item in result.new_items:
        name = getattr(item, "type", type(item).__name__)
        if name == "handoff_call_item":
            logger.info("ITEM handoff_call -> %s", getattr(item.raw_item, "name", "?"))
        elif name == "handoff_output_item":
            logger.info(
                "ITEM handoff_output: %s -> %s",
                item.source_agent.name,
                item.target_agent.name,
            )
        elif name == "tool_call_item":
            logger.info("ITEM tool_call -> %s", getattr(item.raw_item, "name", "?"))


async def main() -> None:
    customer = UserContext(
        user_id="100",
        name="John",
        subscription="Premium",
        suspended=False,
        can_refund=True,
    )

    await run_case(
        "Premium customer asks for a refund on order 12345",
        "My order id is 12345 and I was charged $100 instead of $80. "
        "I'd like a refund please.",
        customer,
    )

    # A second customer with a different payload/priority to show the handoff
    # summary driving Billing's callable instructions.
    customer2 = UserContext(
        user_id="101",
        name="Sara",
        subscription="Free",
        suspended=False,
        can_refund=False,
    )

    await run_case(
        "Free customer asks for a refund (ineligible, no process_refund tool)",
        "Order 12345 was billed twice. Can I get a refund? High priority!",
        customer2,
    )


if __name__ == "__main__":
    asyncio.run(main())
