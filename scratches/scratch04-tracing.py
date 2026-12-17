
import logging
import asyncio

from agents import Agent, ModelSettings, RunConfig, Runner, ToolExecutionConfig
from dotenv import load_dotenv

load_dotenv(override=True)

logging.basicConfig(level=logging.INFO)

MODEL = "gpt-6-luna"

async def main():
    agent = Agent(
            name = "Tracing Demo Agent",
            instructions = "You are a helpful assistaant. Answer briefly",
            model = MODEL,        )

    run_config = RunConfig (
        # Model generaation and settings
        model = "gpt-6-luna",
        model_settings = ModelSettings(temperature=0.2, max_tokens=500),

        #observability and overrides
        workflow_name  = "Research Pipiline",
        trace_include_sensitive_data=False,
        group_id = "session 42",
        tool_not_found_behavior = "return_error_to_model",
        trace_metadata= {"environment": "production"},
        tool_execution=ToolExecutionConfig(max_function_tool_concurrency=2),        )

    result = await Runner.run( agent,
        input = "Summarize the key differences between TCP and UDP",
        run_config = run_config        )

    print(result.final_output)

if __name__=="__main__":
    asyncio.run(main())


