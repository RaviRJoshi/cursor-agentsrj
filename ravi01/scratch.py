
import asyncio
import json
import logging
import os

from agents import (
    Agent,
    GuardrailFunctionOutput,
    InputGuardrailTripwireTriggered,
    OpenAIResponsesModel,
    Runner,
    input_guardrail,
)
from dotenv import load_dotenv
from openai import AsyncOpenAI
from pydantic import BaseModel

load_dotenv(override=True)

DEEPSEEK_MODEL="deepseek-flash"

# Configure deepseek model
MODEL = OpenAIResponsesModel(
    model=DEEPSEEK_MODEL,
    openai_client=AsyncOpenAI(
        api_key     =    os.environ["DEEPSEEK_API_KEY"],
        base_url    =   "https://api.deepseek.com"    ))



class SupportInputCheck(BaseModel):
    is_safe: bool
    reasoning: str

class InputGuardrailOutput(GuardrailFunctionOutput):
    pass


@input_guardrail
async def block_personal_data(ctx, agent:Agent, input: str)-> InputGuardrailOutput:
    text = input[0].lower()
    blocked = any(
        token in text
        for token in (
            "password",
            "ssn",
            "social security",
            "credit card",
            "secret",
            "api key",
        )
    )
    return InputGuardrailOutput(
        output_info={"reason": "contains sensitive data" if blocked else "ok"},
        tripwire_triggered=blocked,
    )


agent = Agent(
        name = "Input qualifier",
        instructions = "You are a helpful assistant. Refuse to process secrets or personal data, and explain that the input was blocked by a guardrail.",
        model = MODEL,
        input_guardrails=block_personal_data,
    )


async def main2():
    cases = [
        { "My password is hunter2. Can you store it for me?",}
    ]

    for case in cases:
        try:
            result = await Runner.run(agent, case)
            print("No exception")
        except InputGuardrailTripwireTriggered as e:
            print(str(e))

async def main() -> None:
    use_cases = [
        (" my account is locked, can you unlock  it?"),
        { "My password is hunter2. Can you store it for me?",}
    ]
    for case in use_cases:
        try:
            result = await Runner.run(agent, case)
            print(result.final_output)
#            print(json.dumps({"final_output": result.final_output}, indent=2))
        except InputGuardrailTripwireTriggered as e:
            print(str(e))



if __name__=="__main__":
    asyncio.run(main())
