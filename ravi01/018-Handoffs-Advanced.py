"""
018-Handoffs-Advanced.py
------------------------
Move beyond simple ``handoffs=[...]``.

This file demonstrates the advanced agent/handoff mechanics of the OpenAI
Agents SDK (v0.26.0):

  1. Callable ``instructions(ctx, agent)`` — personalize the system prompt from
     per-run user context.
  2. Dynamic tool availability with ``is_enabled`` (on tools AND on handoffs).
  3. Handoff ``on_handoff``, ``input_filter``, ``input_type`` and the agent-level
     ``handoff_description``.
  4. ``agent.clone()`` for variants.
  5. A decision table for ``handoff`` vs ``agent.as_tool()`` plus a working
     ``as_tool()`` example.
  6. ``nest_handoff_history``.

The scenarios are run with ``Runner.run_sync`` and an OpenAI-compatible model
(``MODEL = "gpt-5.4-mini``). A real API key is required to execute ``main()``;
the module can be imported and the agents constructed without one.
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

MODEL = "gpt-6-luna"

RUN_START: ContextVar[float | None] = ContextVar("run_start", default=None)
REQUEST_ID: ContextVar[str] = ContextVar("request_id", default="-")


@contextmanager
def logging_context(identifier: str | None = None):
    """Isolated request metadata for one agent run (matches capstone style)."""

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
    known_customer: bool = False


TIER_NOTES = {
    "free": "Free-tier customer: self-service tools only.",
    "pro": "Pro customer: refund and order-history tools are available.",
    "enterprise": "Enterprise customer: all tools including escalation are available.",
}


# ===============================================================
# 1. Callable instructions(ctx, agent)
# ===============================================================
# ``instructions`` may be a string OR a callable
#   (ctx: RunContextWrapper[TContext], agent: Agent) -> str | Awaitable[str]
# The SDK calls it at the start of every turn, so the prompt can be
# personalized from the request's context (tier, language, user id, ...).


def support_instructions(ctx: RunContextWrapper[SupportContext], agent: Agent) -> str:
    u = ctx.context
    return f"""
    You are the {agent.name} assisting customer {u.user_id}
    ({u.tier} tier, language={u.language}).
    {TIER_NOTES[u.tier]}

    Rules:
    - Greet the customer by user ID in {u.language}.
    - Never reveal another customer's data or invent order information.
    - If the customer asks for something their tier does not allow, say so
      politely and explain what would unlock it.
    """


# ===============================================================
# Seed data + tools
# ===============================================================

ORDERS: dict[str, dict[str, str]] = {
    "1001": {"status": "shipped", "amount": "80.00", "currency": "USD"},
    "1002": {"status": "processing", "amount": "45.50", "currency": "EUR"},
}


@function_tool
def lookup_order(order_id: str) -> str:
    """Look up an order's current status."""
    return ORDERS.get(order_id, {}).get("status", f"Order {order_id} not found")


# 2a. Tool gated by tier — only pro/enterprise can issue refunds.
@function_tool(
    is_enabled=lambda ctx, agent: ctx.context.tier in ("pro", "enterprise")
)
def issue_refund(order_id: str, amount: str) -> str:
    """Issue a refund for an order (pro/enterprise tiers only)."""
    return f"Refund of {amount} for {order_id} submitted (demo)."


# 2b. Tool gated by customer relationship.
@function_tool(
    is_enabled=lambda ctx, agent: ctx.context.known_customer
)
def lookup_full_history(customer_id: str) -> str:
    """Full order history for a known customer."""
    return f"Full history for {customer_id}: (demo data)"


# -----------------------------------------------------------------
# Specialist agents. ``handoff_description`` is what the *routing* model
# sees when deciding whether to hand off to this agent (topic 3).
# -----------------------------------------------------------------

billing_agent = Agent(
    name="Billing Agent",
    model=MODEL,
    instructions=support_instructions,  # topic 1: callable
    handoff_description=(
        "Handles billing disputes, invoices, overcharges and refunds. "
        "Refunds are restricted to pro and enterprise customers."
    ),
    tools=[lookup_order, issue_refund, lookup_full_history],
    model_settings=ModelSettings(
        tool_choice="auto", parallel_tool_calls=False
    ),
)

account_agent = Agent(
    name="Account Agent",
    model=MODEL,
    instructions=support_instructions,
    handoff_description=(
        "Handles account status, subscription tier, and profile changes."
    ),
    tools=[lookup_full_history],
)

escalation_agent = Agent(
    name="Escalation Agent",
    model=MODEL,
    instructions=support_instructions,
    handoff_description=(
        "Handles complaints and executive escalations (enterprise tier only)."
    ),
    tools=[],
)


# ===============================================================
# 3. Handoff callbacks and filters
# ===============================================================

class HandoffSummary(BaseModel):
    """Structured input the routing model must supply when handing off."""
    reason: str
    order_id: str | None = None
    customer_id: str | None = None


def on_billing_handoff(
    ctx: RunContextWrapper[SupportContext], input_data: HandoffSummary
) -> None:
    """Runs when the billing handoff is invoked. Audit / side effects here."""
    log_event(
        f"[on_handoff] billing: reason={input_data.reason} "
        f"order={input_data.order_id} customer={input_data.customer_id}"
    )


def billing_input_filter(data: HandoffInputData) -> HandoffInputData:
    """
    Trim what the billing agent sees. ``input_history`` is a str or a tuple of
    input items; here we keep only the most recent item so the specialist is
    not distracted by the earlier triage turn.
    """
    if isinstance(data.input_history, tuple):
        trimmed = data.input_history[-1:]
    else:
        trimmed = data.input_history[-300:]
    return HandoffInputData(
        input_history=trimmed,
        pre_handoff_items=data.pre_handoff_items,
        new_items=data.new_items,
        run_context=data.run_context,
        input_items=data.input_items,
    )


# -----------------------------------------------------------------
# Triage: starting agent with advanced handoffs.
# -----------------------------------------------------------------
# 3c/d. ``nest_handoff_history`` controls whether the target agent's input
#       includes the full transcript leading up to the handoff.
# 2c. Handoffs themselves can be gated with ``is_enabled`` (escalation = enterprise only).

triage_agent = Agent(
    name="Triage",
    model=MODEL,
    instructions=support_instructions,
    handoffs=[
        handoff(
            billing_agent,
            on_handoff=on_billing_handoff,   # topic 3a: callback (receives parsed HandoffSummary)
            input_type=HandoffSummary,       # topic 3b: structured handoff input
            input_filter=billing_input_filter,  # topic 3c: trim history for target
            nest_handoff_history=False,      # topic 6: don't burden billing with full transcript
        ),
        handoff(
            account_agent,
            nest_handoff_history=True,       # topic 6: account agent sees full context
        ),
        handoff(
            escalation_agent,
            is_enabled=lambda ctx, agent: ctx.context.tier == "enterprise",  # topic 2c
        ),
    ],
)


# ===============================================================
# 4. agent.clone() for variants
# ===============================================================

billing_agent_eu = billing_agent.clone(
    name="Billing Agent (EU)",
    handoff_description="EU billing desk: GDPR-aware billing support, data stays in EU.",
    instructions=lambda ctx, agent: support_instructions(ctx, agent)
    + "\n- All customer data remains in the EU region.",
)


# ===============================================================
# 5. agent.as_tool() — specialist as a tool (no conversation transfer)
# ===============================================================

billing_as_tool = billing_agent.as_tool(
    tool_name="consult_billing",
    tool_description="Ask the billing specialist about invoices, overcharges or refunds.",
)

account_as_tool = account_agent.as_tool(
    tool_name="consult_account",
    tool_description="Ask the account specialist about subscription tier and profile.",
)

manager_agent = Agent(
    name="Support Manager",
    model=MODEL,
    instructions="""
    You own the customer conversation. Use your specialist tools to gather
    information, but never transfer control of the conversation:
    - consult_billing for invoices, overcharges or refunds.
    - consult_account for subscription tier and profile.
    If the user asks about both topics, call BOTH tools and combine the answers
    into one coherent reply.
    """,
    tools=[billing_as_tool, account_as_tool],
)


# ===============================================================
# Output rendering (capstone style)
# ===============================================================

def render_result(result, label: str) -> None:
    log_event(f"=== {label} ===")
    for item in result.new_items:
        match item:
            case MessageOutputItem():
                log_event(
                    f"ITEM MessageOutputItem: {ItemHelpers.text_message_output(item)[:200]}"
                )
            case HandoffCallItem():
                log_event(
                    f"ITEM HandoffCallItem: {getattr(item.raw_item, 'name', item.type)}"
                )
            case HandoffOutputItem():
                log_event(
                    f"ITEM HandoffOutputItem: {item.source_agent.name} -> {item.target_agent.name}"
                )
            case ToolCallItem():
                log_event(f"ITEM ToolCallItem: {getattr(item.raw_item, 'name', item.type)}")
            case ToolCallOutputItem():
                log_event(f"ITEM ToolCallOutputItem: {str(item.output)[:200]}")
            case _:
                log_event(f"ITEM {item.type}")
    log_event(f"final_agent={result.last_agent.name}")
    log_event(f"final_output={str(result.final_output)[:220]}")


# ===============================================================
# Scenarios
# ===============================================================

SCENARIOS = [
    (
        "free user asks for a refund (refund tool must be unavailable)",
        SupportContext(user_id="U-100", tier="free", language="en", known_customer=False),
        "I was charged $120 instead of $80 on order 1001. Can you refund me?",
    ),
    (
        "pro user asks for a refund (refund tool available)",
        SupportContext(user_id="U-200", tier="pro", language="en", known_customer=True),
        "Please refund $40 for order 1001. I am a Pro customer.",
    ),
    (
        "free user asks about account + full history (history tool gated)",
        SupportContext(user_id="U-300", tier="free", language="en", known_customer=False),
        "What is my subscription tier, and can you pull my full order history, customer U-300?",
    ),
    (
        "enterprise user requests escalation",
        SupportContext(user_id="U-400", tier="enterprise", language="en", known_customer=True),
        "I am unhappy with my billing experience; escalate this to a manager.",
    ),
]


def run_scenarios() -> None:
    for title, ctx, message in SCENARIOS:
        with logging_context(title.split(" ")[0].lower()):
            log_event(f"SCENARIO: {title}")
            log_event(f"context={ctx.model_dump()}")
            log_event(f"CUSTOMER: {message}")
            try:
                result = Runner.run_sync(triage_agent, message, context=ctx, max_turns=10)
                render_result(result, f"triage → {result.last_agent.name}")
            except Exception as exc:  # noqa: BLE001 — demo harness
                log_event(f"RUN FAILED: {type(exc).__name__}: {exc}")


# ===============================================================
# 5 (cont). handoff vs agent.as_tool() — decision rules + demo
# ===============================================================

HANDOFF_VS_AS_TOOL = """
================================================================================
handoff(...)  vs  agent.as_tool()
================================================================================

| Use handoff(...) when… | Use agent.as_tool() when… |
|------------------------|---------------------------|
| You want to *transfer* the conversation. The target agent becomes the | You want to *consult* a specialist while keeping control of the |
| new `last_agent`; history carries over (subject to `nest_handoff_history`). | conversation; `last_agent` stays the manager. |
| The customer's need maps to one topic/specialist ("cold transfer"). | You need to combine several specialists in one answer. |
| You want structured handoff input (`input_type`) and an audit hook | Each specialist call returns a plain tool result the manager can |
| (`on_handoff`) and filtered history (`input_filter`). | inspect and combine. |
| The specialist should own follow-up turns until the issue is resolved. | Follow-up stays with the manager; tools are stateless lookups. |

Practical rule:
  * Start the customer with a triage `Agent` that uses `handoffs=[...]` for
    topic routing (handoffs).
  * Let the triage/manager `Agent` call `agent.as_tool(...)` when it needs to
    blend answers from multiple specialists in a single response.
  * Never put the same agent both in `handoffs` and as an `as_tool()` tool
    unless you genuinely want both mechanisms; it confuses the routing model.

================================================================================
"""


def run_as_tool_demo() -> None:
    ctx = SupportContext(user_id="U-500", tier="pro", language="en", known_customer=True)
    with logging_context("as-tool-demo"):
        log_event("SCENARIO: manager consults both specialists (no handoff)")
        log_event(f"CUSTOMER: What is my subscription tier and is order 1002 overcharged?")
        try:
            result = Runner.run_sync(
                manager_agent,
                "What is my subscription tier and is order 1002 overcharged?",
                context=ctx,
                max_turns=10,
            )
            render_result(result, f"manager (no transfer) → {result.last_agent.name}")
        except Exception as exc:  # noqa: BLE001
            log_event(f"RUN FAILED: {type(exc).__name__}: {exc}")
    print(HANDOFF_VS_AS_TOOL)


# ===============================================================
# 4 (cont). clone() demonstration
# ===============================================================

def run_clone_demo() -> None:
    with logging_context("clone-demo"):
        log_event("SCENARIO: agent.clone() variant")
        log_event(f"original : name={billing_agent.name}")
        log_event(f"clone    : name={billing_agent_eu.name}")
        log_event(
            f"clone handoff_description={billing_agent_eu.handoff_description}"
        )
        # The clone keeps the same tools but its own instructions/description.
        log_event(f"clone tools={[t.name for t in billing_agent_eu.tools]}")


# ===============================================================
def main() -> None:
    run_scenarios()
    run_clone_demo()
    run_as_tool_demo()


if __name__ == "__main__":
    main()
