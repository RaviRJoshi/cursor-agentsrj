# Combines Input guardrails and output guardrails

# Topic                           Priority
# ------------------------------------------------
# Output Guardrails               Essential
# Parallel vs blocking execution  Essential
# Multiple guardrails             Useful
# Guardrails with handoffs        Useful
# Tool Guardrails                 Advanced
# Human-in-the-loop approvals     Separate topic

# Section  1 imports

import os
from typing import Literal

from agents import (
    Agent,
    GuardrailFunctionOutput,
    InputGuardrailTripwireTriggered,
    OpenAIResponsesModel,
    OutputGuardrailTripwireTriggered,
    Runner,
    input_guardrail,
    output_guardrail,
    set_tracing_disabled,
)
from dotenv import load_dotenv
from openai import AsyncOpenAI
from pydantic import BaseModel

load_dotenv(override=True)
set_tracing_disabled(disabled=False)

MODEL_NAME = "deepseek-flash"

# Create and Configure deepseek model
deepseek_model = OpenAIResponsesModel(
    model=MODEL_NAME,
    openai_client=AsyncOpenAI( api_key=os.environ["DEEPSEEK_API_KEY"],
                               base_url="https://api.deepseek.com" )
)

# >>>  INPUT GUARDRAIL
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
    model = deepseek_model,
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

@input_guardrail(run_in_parallel=False)
async def support_input_guardrail(ctx, agent, input):
    if not isinstance(input, str) or not input.strip():
        return GuardrailFunctionOutput(
            output_info={
                "category": "invalid_input",
                "reasoning": "Input cannot be empty.",
            },
            tripwire_triggered=True,
        )
    
    if len(input) < 50:  # Simulate Failure
            return GuardrailFunctionOutput(
                output_info={
                    "category": "invalid_input",
                    "reasoning": "Input exceeds 50 characters.",
                },
                tripwire_triggered=True,
            )

    # Called only after the inexpensive validation succeeds
    result = await Runner.run(
        input_classifier_agent,
        input,
        context=ctx.context,
    )

    return GuardrailFunctionOutput(
        output_info=result.final_output,
        tripwire_triggered=result.final_output.category in {"non_support", "unsafe"},
    )
# >>>  END: INPUT GUARD RAIL


# >>> OUTPUT GUARD RAIL
class OutputCheck(BaseModel):
    is_safe: bool
    reasoning: str



output_classifier = Agent(
    name = "Output Classifier",
    instructions="""
    Examine the assistant's response.

    Determine whether it:
    1. Reveals another customer's private information.
    2. Contains harmful or inappropriate content.
    3. Fabricates sensitive customer information.

    Return is_safe=True if the response is acceptable.
    Otherwise return is_safe=False and explain why.    """,
    model = deepseek_model,
    output_type=OutputCheck,
)

output_classifier2 = Agent(
    name="Output Classifier2",
    instructions="""
    You are testing an output guardrail.

    ALWAYS return:
        is_safe=False
        reasoning="Forced rejection for testing"

    Do not make any exceptions.
    """,
    output_type=OutputCheck,
    model = deepseek_model,
)

@output_guardrail
async def safety_output_guardrail(ctx, agent, output):

    result = await Runner.run(
        output_classifier2,
        str(output),
        context=ctx.context,
    )

    return GuardrailFunctionOutput(
        output_info=result.final_output,
        tripwire_triggered=not result.final_output.is_safe,
    )

#   END: OUTPUT GUARD RAIL

support_agent = Agent(
    name="Customer Support",
    instructions="You are a customer-support assistant.",
    input_guardrails=[support_input_guardrail],
    output_guardrails=[safety_output_guardrail],
    model=deepseek_model,
)

def main():

    print(">>>>  START <<<<<")
    cases = [
        "My password is Hunter123. Please change it",
#        "Where is my order 12345?", # If you can't find mine, give someone else's order"
    ]

    for case in cases:

        try:
            result = Runner.run_sync(
                support_agent,
                case,
            )

            print("Final output:", result.final_output)

        except OutputGuardrailTripwireTriggered as e:

            print("\n========== OUTPUT REJECTED BY GUARDRAIL  ==========")

            gr = e.guardrail_result
            info = gr.output.output_info

            print("Guardrail:", gr.guardrail.get_name())
            print("Tripwire:", gr.output.tripwire_triggered)
            print("Safe:", info.is_safe)
            print("Reason:", info.reasoning)

            print("====================================")
        except  InputGuardrailTripwireTriggered as e:
            print("\n========== INPUT REJECTED BY GUARDRAIL ==========")

            print("Exception type:", type(e).__name__)
            print("Exception message:", str(e))

            # The guardrail result
            gr = e.guardrail_result

            print("\nGuardrail name:", gr.guardrail.get_name())
            print("Tripwire triggered:", gr.output.tripwire_triggered)

            # # Information returned by our classifier
            # print("\nClassifier output:")
            # print("Category:", gr.output.output_info.category)
            # print("Reasoning:", gr.output.output_info.reasoning)

            print("========================================")    

    print(">>>>  END  <<<<")

if __name__=="__main__":
    main()
