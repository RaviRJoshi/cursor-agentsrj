import logging
import os
from dataclasses import dataclass

from agents import Agent, AsyncOpenAI, OpenAIResponsesModel, Runner, function_tool
from dotenv import load_dotenv

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

load_dotenv(override=True)

MODEL_NAME = "deepseek-flash"

# Create DeepSeek client
deepseek_client = AsyncOpenAI(
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com"
)

# Configure model
MODEL = OpenAIResponsesModel(
    model=MODEL_NAME,
    openai_client=deepseek_client
)

logging.basicConfig(level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)

logger = logging.getLogger("billing")

# --------------------------------------------------
# 2. Domain model
# --------------------------------------------------


@dataclass
class IncorrectBilling:
    orderid: str
    billed: float
    expected: float
    customer_reasoning: str
    cause: str = ""
 

@function_tool(failure_error_function=None)
def handle_incorrect_billing(orderid: str, billed: float, expected: float, issue: str)->IncorrectBilling:
    """Determine whether a customer was overcharged."""
    result = IncorrectBilling(orderid = orderid, billed = billed, expected = expected, customer_reasoning = issue)
    result.cause = "Customer is right" if billed > expected else "no overcharge"
    return result

billing_agent = Agent(
    name = "Billing Agent",
    instructions=(
        "Check whether the customer was overcharged. "
        "Use the billing tool to investigate. "
        "Do not claim that an adjustment was processed."
        "Be concise in your response"
    ),

    model = MODEL,
    tools = [ handle_incorrect_billing ],
)

if __name__=="__main__":

    case = "My order id is 12345, and I was billed 100 dollars instead of the expected 80 dollars."

    try:
        logger.info("Starting billing agent")

        result = Runner.run_sync(billing_agent, case)

        logger.info("Agent completed successfully")
        print(f"Result: {result.final_output}")
    except Exception as e:
        logger.exception(
            "Agent execution failed"
        )
        print("The request could not be completed.")


