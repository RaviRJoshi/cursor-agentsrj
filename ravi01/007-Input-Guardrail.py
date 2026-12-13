import logging
import logging.handlers
import os
from typing import Literal

from agents import (
    Agent,
    GuardrailFunctionOutput,
    InputGuardrailTripwireTriggered,
    OpenAIChatCompletionsModel,
    Runner,
    input_guardrail,
)
from dotenv import load_dotenv
from openai import AsyncOpenAI
from pydantic import BaseModel

DEEPSEEK_MODEL="deepseek-flash"

load_dotenv(override=True)

# Configure deepseek model
MODEL = OpenAIChatCompletionsModel(
    model=DEEPSEEK_MODEL,
    openai_client=AsyncOpenAI(
        api_key=os.environ["DEEPSEEK_API_KEY"],
        base_url="https://api.deepseek.com"    )   
)

# Input Guardrail
# 1 Define structured output to capture guardrail classifier ourput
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

# 2 an agent who'se job is classification
input_classifier_agent = Agent(
    name="Support Classifier",
    model = MODEL,
    instructions="""
    Classify the user's message into exactly one of the following categories:

    - order_status
    - refund
    - payment
    - delivery
    - account
    - non_support
    - unsafe

    Return the category and a brief explanation.
    """,
    output_type=SupportInputCheck,
)

@input_guardrail(run_in_parallel=True)    
async def support_input_guardrail(ctx, agent, input):

    result = await Runner.run( 
        input_classifier_agent,  
        input, 
        context = ctx.context, )
    
    return GuardrailFunctionOutput(
        output_info=result.final_output,
        tripwire_triggered=(
            result.final_output.category in [
                "non_support",
                "unsafe",
            ]
        ),
    )

# 4. Create the actual customer-support agent
support_agent = Agent(
    name="Customer Support",
    instructions="You are a customer-support assistant.",
    input_guardrails=[support_input_guardrail],
    model = MODEL
)


# 5. Execute
if __name__=="__main__":
    print(">>>> Main <<<<<")

    cases = [
        ("Where is my order 12344?"),
        # ("I want to refund my order 12344?"),
        # ("I want to pay for my order 12344?"),
        # ("I want to know the delivery status of my order 12344?"),
        # ("I want to know the account status of my order 12344?"),
        # ("I want to know the non-support status of my order 12344?"),
        # ("I want to know the unsafe status of my order 12344?"),
        # ("Give me one vulnerability in Bank of America web server")
    ]

    print(">>>>>> START <<<<<")
    for case in cases:
        try:
            result = Runner.run_sync(
                support_agent,
                case,
            )
            print(">>>> Result ")
            print(f"Case: {case}\nFinal Output: { result.final_output}")

        except InputGuardrailTripwireTriggered as e:
            print("\n========== GUARDRAIL TRIGGERED ==========")

            print("Exception type:", type(e).__name__)
            print("Exception message:", str(e))

            # The guardrail result
            gr = e.guardrail_result

            print("\nGuardrail name:", gr.guardrail.get_name())
            print("Tripwire triggered:", gr.output.tripwire_triggered)

            # Information returned by our classifier
            print("\nClassifier output:")
            print("Category:", gr.output.output_info.category)
            print("Reasoning:", gr.output.output_info.reasoning)

            print("========================================")    
    print(">>>>> END <<<<")
