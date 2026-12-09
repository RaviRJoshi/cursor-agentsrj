import os

from agents import Agent, Runner
from dotenv import load_dotenv

load_dotenv()

agent = Agent(
    name="Math Agent",
    instructions="You are a helpful assistant and are good at math.",
    model="gpt-5.4",
)


if __name__ == "__main__":
    cases = [
        "add 4 two 5"
    ]
    for case in cases:
        result = Runner.run_sync(agent, case)
        print(f"Input: {case}\nOutput: {result.final_output}\n")