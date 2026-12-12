
# Agent -> math_guardrail -> guardrail_agent

import asyncio

from agents import (
    Agent,
    GuardrailFunctionOutput,
    InputGuardrailTripwireTriggered,
    RunContextWrapper,
    Runner,
    TResponseInputItem,
    input_guardrail,
)
from dotenv import load_dotenv
from pydantic import BaseModel

load_dotenv(override=True)

MODEL = "gpt-5.6-luna"


# Math related
class MathHomeworkOutput(BaseModel):
    is_math_homework: bool
    reasoning: str

guardrail_agent = Agent (
    name = "Homework check",
    instructions="Detect whether the user is asking for math homework help.",
    model = MODEL,
    output_type=MathHomeworkOutput,
)

# validatte before Agent stars
@input_guardrail
async def math_guardrail(
        ctx:  RunContextWrapper[None],
        agent: Agent,
        input: str | list[TResponseInputItem],
    ) -> GuardrailFunctionOutput:

    result = await Runner.run(guardrail_agent, input, context = ctx.context)
    return GuardrailFunctionOutput(
        output_info = result.final_output,
        tripwire_triggered = result.final_output.is_math_homework,
    )
# End : Math Homework Related


main_agent = Agent(
    name = "Customer Support",
    instructions="Help customer with support questions.",
    input_guardrails=[math_guardrail],
    model = MODEL,
)

async def main():
    print(">>> STARTED <<<")

    cases = [
        ("Can you solve 2x + 3 = 11 for me?"),
        ("What is capital of Elbonia?")
    ]
    for case in cases:
        print("-------")
        try:
            result = await Runner.run(main_agent, case)
            print(f"Output: {result.final_output}")
        except InputGuardrailTripwireTriggered as e:
            print(">>> Guardrail blocke request: ")
            print("Request blocked:", str(e))
            print("Reason:", e.guardrail_result.output.output_info)
            gr = e.guardrail_result
            print("Exception type:", type(e).__name__)
            print("Exception message:", e)
            print("Guardrail:", gr.guardrail.get_name())
            print("Triggered:", gr.output.tripwire_triggered)
            print("Output info:", gr.output.output_info)


if __name__=="__main__":
    asyncio.run(main())
