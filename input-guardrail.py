from __future__ import annotations

import json

from agents import (
    Agent,
    GuardrailFunctionOutput,
    InputGuardrailTripwireTriggered,
    Runner,
    input_guardrail,
)


class InputGuardrailOutput(GuardrailFunctionOutput):
    pass


@input_guardrail
async def block_personal_data(ctx, agent: Agent, input_text: str) -> InputGuardrailOutput:
    text = input_text[0].lower()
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
    name="Guardrail Demo",
    model="gpt-5.6-luna",
    instructions=(
        "You are a helpful assistant. Refuse to process secrets or personal data, "
        "and explain that the input was blocked by a guardrail."
    ),
    input_guardrails=[block_personal_data],
)


async def main() -> None:
    use_cases = [
        { "My password is hunter2. Can you store it for me?",}
    ]
    for case in use_cases:
        try:
            result = await Runner.run(agent, case)
            print(json.dumps({"final_output": result.final_output}, indent=2))
        except InputGuardrailTripwireTriggered as e:
            print(str(e))

if __name__ == "__main__":
    import asyncio

    asyncio.run(main())
