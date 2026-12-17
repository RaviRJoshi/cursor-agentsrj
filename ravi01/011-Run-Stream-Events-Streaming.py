
import asyncio

from agents import Agent, Runner

shipping_agent = Agent(
    name="Shipping Agent",
    instructions="You handle shipping-related questions."
)

billing_agent = Agent(
    name="Billing Agent",
    instructions="You handle billing-related questions."
)

triage_agent = Agent(
    name="Triage Agent",
    instructions=(
        "You are the initial point of contact. "
        "For shipping questions, hand off to Shipping Agent. "
        "For billing questions, hand off to Billing Agent."
    ),
    handoffs=[shipping_agent, billing_agent]
)


async def main():

    result = Runner.run_streamed(
        triage_agent,
        input="Where is my shipment?"
    )

    print("\n=== STREAM STARTED ===\n")

    async for event in result.stream_events():

        # if event.type == "agent_updated_stream_event":
        #     print(
        #         f"Active agent: {event.new_agent.name}"
        #     )

        # if event.type == "run_item_stream_event":
        #     print(
        #         f"Run item event: {event.name}"
        #     )

        print(f"{event.type}")

    print("\n=== STREAM COMPLETED ===")
    print("Final output:", result.final_output)


if __name__ == "__main__":
    asyncio.run(main())


#--------------------------------
    # Old - Just capture stream
    # async def main():
    # agent = Agent(
    #     name="Streaming Agent",
    #     instructions="You are a helpful assistant."
    # )

    # result = Runner.run_streamed(
    #     agent,
    #     input="Explain how a CPU executes an instruction."
    # )

    # async for event in result.stream_events():
    #     if (
    #         event.type == "raw_response_event"
    #         and isinstance(event.data, ResponseTextDeltaEvent)
    #     ):
    #         print(event.data.delta, end="", flush=True)

    # print("\n\nStreaming completed.")
    # print("Final output:", result.final_output)
#--------------------------------

# Stream level stream_events
# Run level events
# Agent level events