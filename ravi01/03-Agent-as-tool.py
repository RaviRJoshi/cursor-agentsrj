import asyncio

from agents import Agent, Runner

MODEL = "gpt-5.6-luna"

# Specialist 1
billing_agent = Agent(
    name="Billing Agent",
    instructions="""
    You are a billing specialist.
    Answer questions about invoices, payments and overcharges.
    Be concise.
    """,
    model=MODEL,
)

# Specialist 2
account_agent = Agent(
    name="Account Agent",
    instructions="""
    You are an account specialist.
    Answer questions about account status and subscription details.
    Be concise.
    """,
    model=MODEL,
)

# Main agent (orchestrator)
manager_agent = Agent(
    name="Customer Support Manager",
    instructions="""
    You are a customer support manager.

    You have two specialist agents available as tools.

    - Use billing_expert for billing-related questions.
    - Use account_expert for account-related questions.

    If the user asks questions about both topics,
    call BOTH tools.

    After receiving their responses, combine them
    into one coherent answer for the user.
    """,
    model=MODEL,
    tools=[
        billing_agent.as_tool(
            tool_name="billing_expert",
            tool_description="Handles billing, invoices and payment questions.",
        ),
        account_agent.as_tool(
            tool_name="account_expert",
            tool_description="Handles account and subscription questions.",
        ),
    ],
)


async def main():
    result = await Runner.run(
        manager_agent,
        "I have a billing problem and also want to know my subscription status.",
    )

    print("Final Agent:", result.last_agent.name)
    print("Final Output:", result.final_output)


if __name__ == "__main__":
    asyncio.run(main())
