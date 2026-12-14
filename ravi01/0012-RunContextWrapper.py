# 1. Context is not sent to the LLM automatically.
# 2. Context is shared during the run.
# 3. Context can be mutable.

import asyncio
import logging
from dataclasses import dataclass

from agents import Agent, RunContextWrapper, Runner, function_tool
from dotenv import load_dotenv

load_dotenv(override=True)

MODEL = "gpt-5.5"

@dataclass
class CustomerContext:
    customer_id: int
    customer_name: str
    subscription: str
    account_balance: float

@function_tool
def get_customer_details(ctx: RunContextWrapper[CustomerContext])   ->str:
    customer = ctx.context
    return (f"Name: {customer.customer_name}\n"
            f"Subscription: {customer.subscription}\n"
            f"Balance: {customer.account_balance}"    )    


agent = Agent[CustomerContext](
    name="Customer Support Agent",
    instructions=(
        "You are a customer support assistant. "
        "Use get_customer_details when asked about "
        "the customer's account."
    ),
    tools=[get_customer_details],
    model=MODEL
)


async def main():

    customer = CustomerContext(
        customer_id=101,
        customer_name="John",
        subscription="Premium",
        account_balance=2500.00
    )
    try:
        result = await Runner.run(
            agent,
            "What is my subscription and account balance?",
            context=customer
        )
        print("\nFinal output:")
        print(result.final_output)

    except Exception as e:
        logger.exception(F"FAILED: {str(e)}")

if __name__=="__main__":
    print(">>>   START   <<<")
    asyncio.run(main())