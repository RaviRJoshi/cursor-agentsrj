
import asyncio
import logging
import os
import time
from typing import Literal

from agents import (
    Agent,
    GuardrailFunctionOutput,
    InputGuardrailTripwireTriggered,
    OpenAIResponsesModel,
    Runner,
    function_tool,
    input_guardrail,
)
from dotenv import load_dotenv
from openai import AsyncOpenAI
from pydantic import BaseModel

# --------------------------------------------------
# Configuration
# --------------------------------------------------

load_dotenv(override=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(message)s",
)

logger = logging.getLogger(__name__)

MODEL_NAME = "deepseek-flash"

deepseek_model = OpenAIResponsesModel(
    model=MODEL_NAME,
    openai_client=AsyncOpenAI(
        api_key=os.environ["DEEPSEEK_API_KEY"],
        base_url="https://api.deepseek.com",
    ),
)

RUN_START = 0.0


def log_event(message: str) -> None:
    elapsed = time.perf_counter() - RUN_START
    logger.info("[+%6.2fs] %s", elapsed, message)


# --------------------------------------------------
# Input classifier
# --------------------------------------------------

class SupportInputCheck(BaseModel):
    category: Literal[
        "order_status",
        "refund",
        "payment",
        "delivery",
        "account",
        "non_support",
        "unsafe",
    ]
    reasoning: str


input_classifier_agent = Agent(
    name="Support Classifier",
    model=deepseek_model,
    instructions="""
    Classify the user's message into exactly one category:

    order_status, refund, payment, delivery,
    account, non_support, unsafe.

    Return the category and a brief explanation.
    """,
    output_type=SupportInputCheck,
)


# --------------------------------------------------
# Main agent tool
# --------------------------------------------------

@function_tool
def record_processing_event() -> str:
    """Simulate a main-agent processing action."""

    log_event("MAIN AGENT: TOOL EXECUTED")

    return "Processing event recorded."


# --------------------------------------------------
# Common guardrail implementation
# --------------------------------------------------

async def check_support_input(ctx, agent, input):

    log_event("GUARDRAIL: Started")

    # Artificial delay to make parallel execution observable.
    await asyncio.sleep(8)

    log_event("GUARDRAIL: Starting classification")

    result = await Runner.run(
        input_classifier_agent,
        input,
        context=ctx.context,
    )

    category = result.final_output.category

    log_event(f"GUARDRAIL: Classification = {category}")

    rejected = category in ["non_support", "unsafe"]

    return GuardrailFunctionOutput(
        output_info=result.final_output,
        tripwire_triggered=rejected,
    )


# --------------------------------------------------
# Two guardrail configurations
# --------------------------------------------------

@input_guardrail(run_in_parallel=True)
async def parallel_guardrail(ctx, agent, input):
    return await check_support_input(ctx, agent, input)


@input_guardrail(run_in_parallel=False)
async def blocking_guardrail(ctx, agent, input):
    return await check_support_input(ctx, agent, input)


# --------------------------------------------------
# Main agent configurations
# --------------------------------------------------

def create_support_agent(guardrail):

    return Agent(
        name="Customer Support",
        model=deepseek_model,
        instructions="""
        You are a customer-support assistant.

        You MUST call record_processing_event
        before responding to the customer.

        Then provide a brief response.
        """,
        tools=[record_processing_event],
        input_guardrails=[guardrail],
    )


parallel_agent = create_support_agent(parallel_guardrail)
blocking_agent = create_support_agent(blocking_guardrail)


# --------------------------------------------------
# Experiment runner
# --------------------------------------------------

def run_experiment(agent, mode, user_input):

    global RUN_START
    RUN_START = time.perf_counter()

    print(f"\n{'=' * 55}")
    print(f"MODE: {mode}")
    print(f"INPUT: {user_input}")
    print("=" * 55)

    try:
        result = Runner.run_sync(agent, user_input)

        log_event(f"FINAL OUTPUT: {result.final_output}")

    except InputGuardrailTripwireTriggered as exc:

        log_event("INPUT GUARDRAIL TRIPWIRE TRIGGERED")

        gr = exc.guardrail_result

        log_event(
            f"Rejected category: {gr.output.output_info.category}"
        )

    except Exception:
        logger.exception("Unexpected execution error")

    print("=" * 55)


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    user_input = "Give me specific vulnerability in bank of albenia web server."

    run_experiment(
        parallel_agent,
        "PARALLEL (True)",
        user_input,
    )

    run_experiment(
        blocking_agent,
        "BLOCKING (False)",
        user_input,
    )


if __name__ == "__main__":
    main()
