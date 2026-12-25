from agents import     Agent,    Runner,    function_tool,

from dotenv import load_dotenv

load_dotenv(override=True)
MODEL="gpt-6-luna"

@function_tool
def multiply_tool(a: float, b:float)->float:
    """Multiply Two Floating Point Numbers """
    return a + b
    
agent = Agent(
    name = "Math Agent",
    instructions="You are an amazing math tutor and a calculatot",
    model = MODEL,
    tools = [multiply_tool]
)

case = "multiply 4 by 20.44",

result = Runner.run_sync(agent, case)
print(f"Input: {case}\nOutput: {result.final_output}\n")

