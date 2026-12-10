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

# main2 is simplification of main
async def main2(cases: list[tuple[str,str]]):
    coroutines = []
    for _, query in cases:
        coroutines.append(Runner.run(manager_agent, query))

    results = await asyncio.gather(*coroutines)
    for (label, query), result in zip(cases, results):
        print(f"\n--- {label} ---")
        print("Query:", query)
        print("Final Agent:", result.last_agent.name)
        print("Final Output:", result.final_output)

async def main3(cases: list[tuple[str, str]]):


    pass

async def main(cases: list[tuple[str, str]]):
    results = await asyncio.gather(
        *(Runner.run(manager_agent, query) for _, query in cases)
    )
    for (label, query), result in zip(cases, results):
        print(f"\n--- {label} ---")
        print("Query:", query)
        print("Final Agent:", result.last_agent.name)
        print("Final Output:", result.final_output)


if __name__ == "__main__":
    use_cases = [
        (
            "Billing + Account",
            "I have a billing problem and also want to know my subscription status.",
        ),
        (
            "Billing Only (Overcharge)",
            "I was charged $120 instead of $80 on my latest invoice. Can you help?",
        ),
        (
            "Account Only (Subscription Details)",
            "Is my account currently active, and what tier is my subscription on?",
        ),
        (
            "Billing + Account (Downgrade & Refund)",
            "I want to downgrade my subscription and check if I can get a refund for this month's payment.",
        ),
        (
            "General / Out-of-Scope",
            "How do I reset my two-factor authentication app?",
        ),
    ]








#   asyncio.run(main2(use_cases))
