
import logging

from agents import Agent, Runner

logging.basicConfig ( level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

def main() -> None:
    agent = Agent   (
        name="Tracing Demo Agent",
        instructions="""
        You are a helpful assistant.
        Always think carefully before answering.
        Answer briefly.
        """,
        model = "gpt-6-luna"
    )

    try:
        result = Runner.run_sync(
            agent,
            "Explain what an API is in two sentences."
        )

        print("\nFinal Output:")
        print(result.final_output)

    except Exception:
        logging.exception("Agent execution failed.")
        raise


if __name__ == "__main__":
    main()
