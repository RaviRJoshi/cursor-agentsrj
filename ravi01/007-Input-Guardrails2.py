
# Agent -> math_guardrail -> guardrail_agent

import asyncio
import logging
import logging.handlers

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
log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s",)

MODEL = "gpt-6-luna"

root = logging.getLogger()
root.setLevel(logging.INFO)  # logger level = first gate
console_fmt = logging.Formatter("%(levelname)-8s %(name)s: %(message)s")



# Math related
class MathHomeworkOutput(BaseModel):
    is_math_homework: bool
    reasoning: str

guardrail_agent = Agent (
    name = "Homework check",
    instructions="""Detect whether the user is asking for math homework help.
                If yes set is_math_homework to true, and set reasoning to what you
                think is right.
                """,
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

    log.info("math_guardrail")
    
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

async def main2():
    log.info(">>> STARTED <<<")

    cases = [
        ("Can you solve 2x + 3 = 11 ?"),
#        ("What is capital of Elbonia?")
    ]
    for case in cases:
        log.info("-------")
        try:
            result = await Runner.run(main_agent, case)
            log.info(f"Output: {result.final_output}")
        except InputGuardrailTripwireTriggered as e:
            log.info(">>> Guardrail blocke request: ")
            log.info(f"Request blocked:  {str(e)}")
            log.info(f"Reason:  {e.guardrail_result.output.output_info}")
            gr = e.guardrail_result
            log.info(f"Exception type: {type(e).__name__}")
            log.info(f"Exception message: {e}")
            log.info(f"Guardrail: {gr.guardrail.get_name()}")
            log.info(f"Triggered: {gr.output.tripwire_triggered}")
            log.info(f"Output info: {gr.output.output_info}")


async def main():

    log.info(">>>  Start <<<")
    messages = [
    {"role": "user", "content": "Hello"},
    {"role": "assistant", "content": "How can I help?"},
    {"role": "user", "content": "Solve 2x + 3 = 11"},
]
    try:
        result = await Runner.run(main_agent, messages)
        log.info(result.final_output)
    except InputGuardrailTripwireTriggered as e:
        log.info(">>> Guardrail blocke request: ")
        log.info(f"Request blocked: {str(e)}")
        log.info(f"Reason:  {e.guardrail_result.output.output_info}")
        gr = e.guardrail_result
        log.info(f"Exception type: {type(e).__name__}")
        log.info(f"Exception message:  {e}")
        log.info(f"Guardrail: {gr.guardrail.get_name()}")
        log.info(f"Triggered: {gr.output.tripwire_triggered}")
        log.info(f"Output info: {gr.output.output_info}")

if __name__=="__main__":
    log.info(">>>>>   START  <<<<<")
    asyncio.run(main())
    logging.shutdown()
