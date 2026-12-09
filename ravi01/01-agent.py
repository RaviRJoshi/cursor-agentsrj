import os

from agents import Agent, Runner, function_tool
from dotenv import load_dotenv

load_dotenv()


@function_tool
def multiply_tool(a: float, b: float) -> float:
    """Multiply two numbers and return their product."""
    return a * b


agent = Agent(
    name="Math Agent",
    instructions="You are a helpful assistant and are good at math. "\
        "Watch instructions carefully",
    model="gpt-5.5",
    tools=[multiply_tool],
)


if __name__ == "__main__":
    cases = [
        "add 4 two 5",
        "multiply 4 by 5",
    ]
    for case in cases:
        result = Runner.run_sync(agent, case)
        print(f"Input: {case}\nOutput: {result.final_output}\n")
