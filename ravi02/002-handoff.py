# In-depth handoffs with help of chatgpt
# function_tool - Dynamic tool availability with is_enabled, controlls visibility to LLM
# dynamic instructions based on context

# In openai agents sdk, I want to move beyond simple handoffs and agents as tools. I am now interested in following slightly advanced handoffs...
# - Callable instructions(ctx, agent) — e.g. personalize based on user context
# - Dynamic tool availability with is_enabled
# - Handoff on_handoff, input_filter, input_type, handoff_description
# - agent.clone() for variants
# - Clear rules for choosing handoff vs agent.as_tool()
# - nest_handoff_history

import asyncio
import logging
from dataclasses import dataclass
from typing import Literal

from agents import (
    Agent,
    ModelSettings,
    RunContextWrapper,
    Runner,
    function_tool,
    handoff,
)
from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv(override=True)
MODEL="gpt-6-luna"

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s",)
logger = logging.getLogger("handoffs")

@dataclass
class UserContext:
    user_id: str
    name  : str
    subscription : str
    suspended : bool
    can_refund : bool



#-----------------
# Billing Agent Related
#-----------------


class  BillingHandoffData(BaseModel):
    reason: str
    priority : Literal["low", "medium", "high"] = Field( description="Urgency of the billing issue" )


def on_billing_handoff(ctx, data:BillingHandoffData):
    logger.info(f"Reason: {data.reason}")
    logger.info(f"Priority: {data.priority}")


def can_process_refund(
        ctx: RunContextWrapper[UserContext],
        agent: Agent[UserContext]
) -> bool:
    user = ctx.context

    return (
        user.subscription == "Premium"
        and not user.suspended
        and user.can_refund
    )


@function_tool(is_enabled=True)
async def check_refund_eligibility(
        ctx: RunContextWrapper[UserContext],
        order_id: str) -> bool:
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
        order_id: str) -> str:
    """Process Customer Refund"""
    "Simulated refund for order 12345"

    user = ctx.context

    refund_approved = (
        order_id == "12345" 
        and user.subscription == "Premium"
        and not user.suspended
        and user.can_refund
    )

    if refund_approved:
        result = "Refund Processed"
    elif user.subscription != "Premium":
        result = "Subscription is not Premium. Refund declined"
    elif user.suspended:
        result = "User is suspended"
    elif not user.can_refund:
        result = "User is not eligible for refund"
    else:
        result = "Refund not processed"

    return result

def billing_instructions(
    ctx: RunContextWrapper[UserContext],
    agent: Agent[UserContext]
) -> str:
    
    user = ctx.context
    return f"""
    You are a billing specialist.

    Customer: {user.name}
    Subscription: {user.subscription}
    Suspended: {user.suspended}
    Can refund: {user.can_refund}

    The customer is eligible when:
    - Subscription is Premium
    - Suspended is False
    - Can refund is True

    If eligible and an order ID was provided, call process_refund.
    Do not ask the customer for information already provided above.
    """

billing_agent = Agent(
    name = "Billing Agent",
    model = MODEL,
    instructions=billing_instructions,
    tools = [process_refund],
    model_settings=ModelSettings(parallel_tool_calls=False),
)

agent = Agent (
    name = "Triage",
    model = MODEL,
    instructions="You are first contact with customer and his queries."
        +"If the customer has billing questions, hand those off to 'billing agent'"
        +"DO NOT MAKE UP answers if you don't know. Just say you don't know",
    handoffs=[
        handoff(
            billing_agent,
            on_handoff=on_billing_handoff,
            input_type=BillingHandoffData
        )
    ],
)


async def main():
    logger.info("---------------------------")
    cases = [
        "Am I eligilblefor refund? My order id is 12345 and Subscription is premium",
    ]

    user = UserContext( user_id="100", name = "John", subscription="Premium", 
                        suspended=False, can_refund=True)

    result = await Runner.run(agent, cases[0], context=user, max_turns=10) 
    logger.info(f"Result: {result.final_output}")
    logger.info("---------------------------")


if __name__=="__main__":
    asyncio.run(main())
