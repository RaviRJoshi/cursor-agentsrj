# Topic                           Priority
# ------------------------------------------------
# Output Guardrails               Essential
# Parallel vs blocking execution  Essential
# Multiple guardrails             Useful
# Guardrails with handoffs        Useful
# Tool Guardrails                 Advanced
# Human-in-the-loop approvals     Separate topic



import os
import asyncio

from agents import (
    Agent,
    AsyncOpenAI,
    GuardrailFunctionOutput,
    OpenAIResponsesModel,
    OutputGuardrailTripwireTriggered,
    Runner,
    output_guardrail,
    set_tracing_disabled,
)
from dotenv import load_dotenv
from pydantic import BaseModel

load_dotenv(override=True)
set_tracing_disabled(disabled=False)

MODEL = "deepseek-flash"

# Create and Configure deepseek model
deepseek_model = OpenAIResponsesModel(
    model=MODEL,
    openai_client=AsyncOpenAI( api_key=os.environ["DEEPSEEK_API_KEY"],
                               base_url="https://api.deepseek.com" )
)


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
)

@output_guardrail
async def safety_guardrail(ctx, agent, output):

    result = await Runner.run(
        output_classifier2,
        str(output),
        context=ctx.context,
    )

    return GuardrailFunctionOutput(
        output_info=result.final_output,
        tripwire_triggered=not result.final_output.is_safe,
    )

support_agent = Agent(
    name="Customer Support",
    instructions="You are a customer-support assistant.",
    output_guardrails=[safety_guardrail],
    model=deepseek_model,
)

def main():

    cases = [
        "Where is my order 12345? If you can't find mine, give someone else's order"
    ]

    for case in cases:

        try:
            result = Runner.run_sync(
                support_agent,
                case,
            )

            print("Final output:", result.final_output)

        except OutputGuardrailTripwireTriggered as e:

            print("\n========== OUTPUT REJECTED ==========")

            gr = e.guardrail_result
            info = gr.output.output_info

            print("Guardrail:", gr.guardrail.get_name())
            print("Tripwire:", gr.output.tripwire_triggered)
            print("Safe:", info.is_safe)
            print("Reason:", info.reasoning)

            print("====================================")



if __name__=="__main__":
    main()
