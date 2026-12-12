
import asyncio

from agents import Agent, RunHooks, Runner, function_tool, handoff
from dotenv import load_dotenv

load_dotenv(override=True)

MODEL = "gpt-5.6-luna"


# --------------------------------------------------
# 1. Tools
# --------------------------------------------------

@function_tool
def check_invoice(order_id: str) -> str:
    print(f"       >>> Executing invoice lookup: {order_id}")
    return f"Invoice {order_id}: charged twice. Duplicate charge confirmed."


@function_tool
def track_shipment(order_id: str) -> str:
    print(f"       >>> Executing shipment lookup: {order_id}")
    return f"Shipment {order_id}: currently in transit."


# --------------------------------------------------
# 2. Specialist agents
# --------------------------------------------------

billing_agent = Agent(
    name="Billing Specialist",
    model=MODEL,
    instructions="Handle billing questions. Use check_invoice to investigate.",
    tools=[check_invoice],
)

shipping_agent = Agent(
    name="Shipping Specialist",
    model=MODEL,
    instructions="Handle shipping questions. Use track_shipment to investigate.",
    tools=[track_shipment],
)


# --------------------------------------------------
# 3. Triage agent
# --------------------------------------------------

triage_agent = Agent(
    name="Triage Agent",
    model=MODEL,
    instructions="""
    You are a triage agent.

    If the request concerns billing, hand off to Billing Specialist.
    If the request concerns shipping, hand off to Shipping Specialist.
    """,
    handoffs=[ 
        handoff(billing_agent), 
        handoff(shipping_agent)
        ],
)


# --------------------------------------------------
# 4. Logging hooks
# --------------------------------------------------

class LoggingHooks(RunHooks):

    def __init__(self):
        self.active_agent = None
        self.model_call_count = 0

    async def on_agent_start(self, context, agent):
        self.active_agent = agent.name
        print(f"\n{'='*55}")
        print(f"ACTIVE AGENT: {agent.name}")
        print(f"{'='*55}")

    async def on_agent_end(self, context, agent, output):
        print(f"[AGENT END] {agent.name}")
        print(f"[OUTPUT] {output}")

    async def on_llm_start(
        self, context, agent, system_prompt, input_items
    ):
        self.model_call_count += 1
        print(
            f"\n[MODEL CALL #{self.model_call_count}] "
            f"Agent: {agent.name}"
        )

    async def on_llm_end(self, context, agent, response):
        print(
            f"[MODEL RESPONSE] Agent: {agent.name} | "
            f"Output items: {len(response.output)}"
        )

    async def on_tool_start(self, context, agent, tool):
        print(
            f"[TOOL START] Agent: {agent.name} | "
            f"Tool: {tool.name}"
        )

    async def on_tool_end(self, context, agent, tool, result):
        print(
            f"[TOOL END] Agent: {agent.name} | "
            f"Tool: {tool.name} | Result: {result}"
        )

    async def on_handoff(self, context, from_agent, to_agent):
        print(
            f"\n[HANDOFF] {from_agent.name} "
            f"--> {to_agent.name}"
        )


# --------------------------------------------------
# 5. Execute
# --------------------------------------------------

async def main():

    hooks = LoggingHooks()

    result = await Runner.run(
        triage_agent,
        "My order 12345 was charged twice. Please investigate.",
        hooks=hooks,
    )

    print("\n" + "="*55)
    print("FINAL RESULT")
    print("="*55)
    print("Final agent:", hooks.active_agent)
    print("Model calls:", hooks.model_call_count)
    print("Final output:", result.final_output)


if __name__ == "__main__":
    asyncio.run(main())
