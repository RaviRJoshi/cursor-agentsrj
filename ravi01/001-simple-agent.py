
from agents import Agent, Runner, function_tool
from dotenv import load_dotenv

load_dotenv(override=True)

@function_tool
def multiply_tool(a: float, b: float) -> float:
    """Multiply two numbers and return their product."""
    return a * b

@function_tool
def add_tool(a: float, b: float) -> float:
    """Add two numbers and return their sum."""
    return a + b

@function_tool
def subtract_tool(a: float, b: float) -> float:
    """Subtract two numbers and return their difference."""
    return a - b

@function_tool
def divide_tool(a: float, b: float) -> float:
    """Divide two numbers and return their quotient."""
    return a / b

agent = Agent(
    name="Math Agent",
    instructions="You are a helpful assistant and are good at math. "\
        "Watch instructions carefully",
    model="gpt-5.6-luna",
    tools=[multiply_tool, add_tool, subtract_tool, divide_tool],
)


if __name__ == "__main__":
    print("  >>> starting")
    cases = [
        "add 4 by 5",
        "multiply 4 by 5",
    ]
    for case in cases:
        result = Runner.run_sync(agent, case)
        print(f"Input: {case}\nOutput: {result.final_output}\n")
