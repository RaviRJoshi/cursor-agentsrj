#  Agents, handoffs and tools
import os

from agents import (
    Agent,
    OpenAIResponsesModel,
    Runner,
    function_tool,
    handoff,
    set_default_openai_key,
)
from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv(override=True)
api_key = os.environ["OPENAI_API_KEY"]
set_default_openai_key(api_key)
MODEL_NAME="gpt-5.6-luna"
MODEL=OpenAIResponsesModel( model=MODEL_NAME, openai_client=AsyncOpenAI(api_key=api_key)        )


# ---------- Billinng Related

@function_tool
def billing_tool(account_id: str, issue: str) -> str:
    """Handle billing questions only."""
    print(f"   >>>>>>>>> Billing tool: {account_id} {issue}")
    return f"Account id {account_id}: How can I help you with your billing issue?"

@function_tool
def overcharge_tool(account_id: str, charged_amount: int, expected_amount: int) -> str:
#    """Handle overcharge issues only."""
    """Handle customer account queries."""
    print(f"   >>>>>>>>> Overcharge tool: {account_id} was {charged_amount} instead of {expected_amount}")
    return f"Account id {account_id}: We are helping you with the overcharge"

billing_instructions = "Handle billing questions for customers. Extract the user's account ID, any other numbers " \
    "mentioned in their query, and the billing issue from their query. " \
    "If this is an overcharge issue, pass it to overcharge_tool with account id, charged amount and expected amount. " \
    "All other billing issues route to billing_tool."


billing_agent = Agent(
    name="Billing Specialist",
    instructions=billing_instructions,
    model=MODEL,
    tools = [billing_tool, overcharge_tool],
)

# ------- External Tech Support related
@function_tool
def tech_support_tool(account_id: str, issue: str) -> str:
    """Handle technical issues only."""
    return "How can I help you with your technical issue?"

tech_support_agent = Agent(
    name="Tech Support",
    instructions="Handle technical issues only.",
    model=MODEL,
    tools = [tech_support_tool],
)

# ------- Internal IT Support related
@function_tool
def internal_IT_support_tool(empoyeeId: str, issue: str) -> str:
    """Handle internal IT issues only."""
    return "How can I help you with your internal IT issue?"


internal_IT_support_agent = Agent(
    name="Internal IT Support",
    instructions="Handle internal IT issues only.",
    model=MODEL,
    tools = [internal_IT_support_tool],
)

# Triage agent with handoffs
triage_agent = Agent(
    name="Triage",
    instructions="Route to billing or tech support based on query.",
    model=MODEL,
    handoffs=[
        handoff(billing_agent),
        handoff(internal_IT_support_agent),
        handoff(tech_support_agent),
    ],
)



if __name__ == "__main__":
    cases = [
        ("Billing case ", "I have been billed 300$ instead of 200. Please help. My account ID is 12345"),
        ("internal case ", "I cannot access my  email. My employee ID is 67890")
    ]
    print(">>>>  Starting Run\n")
    for caseid, case in cases:
        result = Runner.run_sync(triage_agent, caseid + " : " + case)
        print("---------------------")
        print(f"case: {case}")
        print(f"$$$$$ Final Agent: {result.last_agent.name}")
        print(f"$$$$$ Final Output: {result.final_output}")

    print("\n>>>> Run completed")
