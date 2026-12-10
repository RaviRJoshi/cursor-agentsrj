# multi-agent orchestration

# Consider this scenario:
# - A Triage Agent receives the user's request.
# - It delegates billing questions to a Billing Agent.
# - The Billing Agent discovers that the request actually requires account verification.
# - The Billing Agent hands off control to an Account Agent.
# - The Account Agent processes the request and returns its result.

import os

from agents import (
    Agent,
    AsyncOpenAI,
    OpenAIChatCompletionsModel,
    # OpenAIResponsesModel,
    Runner,
    handoff,
    # set_tracing_disabled,
)
from dotenv import load_dotenv

load_dotenv(override=True)

MODEL = "deepseek-flash"

MODEL = "deepseek-flash"

# Create DeepSeek client
deepseek_client = AsyncOpenAI(
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com"
)


# Configure model
deepseek_model = OpenAIChatCompletionsModel(
    model=MODEL,
    openai_client=deepseek_client
)



account_agent = Agent(
    name="Account Agent",
    model=deepseek_model,
    instructions="""
    You handle account verification.

    When you receive a request:
    - Explain that you are handling account verification.
    - Ask for the account ID if necessary.
    - Provide a short confirmation.
    """ )

billing_agent = Agent(
    name="Billing Agent",
    model=deepseek_model,
    instructions="""
    You handle billing issues.

    If a billing issue requires account verification,
    hand off to the Account Agent.

    Do not attempt account verification yourself.
    """,
    handoffs=[  handoff(account_agent)   ]  )

triage_agent = Agent(
    name="Triage Agent",
    model=deepseek_model,
    instructions="""
    You are the initial point of contact.

    Route billing-related questions to the Billing Agent.
    Route account-related questions to the Account Agent.
    """,
    handoffs=[billing_agent, account_agent]
)


if __name__ == "__main2__":
    use_cases = [
        (
            "Billing issue with account verification",
            "I was charged $100 instead of $50. My account ID is 12345. Can you help me?",
        ),
        (
            "Billing issue without account verification",
            "I was charged $100 instead of $50. Can you help me?",
        ),
        (
            "Account verification request",
            "I need to verify my account. My account ID is 12345.",
        ),
    ]

    for issueid, case in use_cases:
        print(f"=== Use case: {case} ===")


if __name__ == "__main__":

    result = Runner.run_sync(triage_agent, 
        "I have been locked out of my account. My account ID is A12345. Can you help me?"
        "and verify my account ID is A12345."
    )

    print(f"Last agent: {result.last_agent.name}")
    print(f"Final output: {result.final_output}")


