import asyncio

from agents import (
    Agent,
    GuardrailFunctionOutput,
    HandoffCallItem,
    HandoffOutputItem,
    InputGuardrailTripwireTriggered,
    ItemHelpers,
    MessageOutputItem,
    Runner,
    ToolCallItem,
    ToolCallOutputItem,
    function_tool,
    input_guardrail,
)
from pydantic import BaseModel


class Resolution(BaseModel):
    order_id: str
    status: str
    reply: str

MODEL = "gpt-6-luna"

@function_tool
def lookup_order(order_id: str) -> str:
    """Look up an order's status."""
    print("in lookup_order")
    return f"Order {order_id}: shipped"

@input_guardrail
async def block_secrets(ctx, agent, user_input) -> GuardrailFunctionOutput:
    print("in block_secrets")
    flagged = "password" in str(user_input).lower()
    return GuardrailFunctionOutput(output_info={"flagged": flagged},
                                   tripwire_triggered=flagged)

orders = Agent(name="Orders", model=MODEL, instructions="Use lookup_order, then answer.",
               tools=[lookup_order], output_type=Resolution)
triage = Agent(name="Triage", model=MODEL, instructions="Hand off order questions to Orders.",
               handoffs=[orders], input_guardrails=[block_secrets])

async def main():
    print(">>>>> START <<<<<<")
    try:
        result = await Runner.run(triage, "Where is order A123?")
    except InputGuardrailTripwireTriggered as e:
        print("Blocked:", e.guardrail_result.output.output_info)
        return

    # 1. new_items
    for item in result.new_items:
        match item:
            case MessageOutputItem():
                print("MESSAGE", ItemHelpers.text_message_output(item))
            case HandoffCallItem():
                print("HANDOFF REQUEST", item.raw_item.name)
            case HandoffOutputItem():
                print("HANDOFF", item.source_agent.name, "->", item.target_agent.name)
            case ToolCallItem():
                print("TOOL CALL", getattr(item.raw_item, "name", item.type))
            case ToolCallOutputItem():
                print("TOOL RESULT", item.output)
            case _:
                print("OTHER", item.type)

    # 2. typed output
    print("final_output_as")
    res = result.final_output_as(Resolution, raise_if_incorrect_type=True)
    print(res.status)

    # 3. next turn
    print("to_input_list()")
    next_input = result.to_input_list() + [{"role": "user", "content": "When will it arrive?"}]

    # 4. who finished, and the response ID
    print("last_agent_name, last_response_id")
    print(result.last_agent.name, result.last_response_id)

    # 5. usage
    print("Token Usage")
    u = result.context_wrapper.usage
    print(u.requests, u.input_tokens, u.output_tokens, u.total_tokens)

    # 6. guardrails
    print("Guardrails")
    for g in result.input_guardrail_results:
        print(g.guardrail.get_name(), g.output.tripwire_triggered, g.output.output_info)

    print(">> Follow up")
    followup = await Runner.run(result.last_agent, next_input)
    print("followup.final_output")
    print(followup.final_output)

    print(">>>>> END <<<<<")

asyncio.run(main())