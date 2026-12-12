import asyncio
import os

from agents import (
    Agent,
    OpenAIResponsesModel,
    Runner,
    SQLiteSession,
    set_default_openai_key,
)
from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv(override=True)
api_key = os.environ["OPENAI_API_KEY"]
set_default_openai_key(api_key)
MODEL_NAME="gpt-5.6-luna"
MODEL=OpenAIResponsesModel( model=MODEL_NAME, openai_client=AsyncOpenAI(api_key=api_key)  )

python_agent = Agent ( name = "Python Agent",
                model = MODEL,
                instructions = "You are a helpful personal assistant and are good at Python", )

cpp_agent = Agent ( name = "C++ Agent",
                model = MODEL,
                instructions = "You are a helpful personal assistant and are good at C++", )



def extract_message_from_get_items(item: dict) -> tuple[str, str]:
    role = item.get("role") or item.get("type", "unknown")
    content = item.get("content")

    # Case 1: plain string (e.g. from Runner.run string input or add_items)
    if isinstance(content, str):
        return role, content

    # Case 2: list of content parts (e.g. assistant output_text blocks)
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict):
                if "text" in part:
                    parts.append(part["text"])
                elif "refusal" in part:
                    parts.append(part["refusal"])
        return role, "\n".join(parts)

    # Case 3: non-message item (e.g. function_call / function_call_output)
    return role, str(item)


async def main():
    print(">>>> Start")

    session = SQLiteSession("ravi session", db_path=":memory:")

    await session.add_items([
        {"role": "system","content":"you are a helpful person"},
        {"role": "user", "content": "My name is Ravi."},
        {"role": "assistant", "content": "Nice to meet you, Ravi!"},
    ])

    await Runner.run(python_agent, "My name is Ravi. I am learning Python.", session=session, )
    await Runner.run(cpp_agent, "I also work with C++", session=session, )
    await Runner.run(python_agent, "Which two programming languages do I work with?", session=session, )
    await Runner.run(cpp_agent, "What is my name?", session=session, )

    all_items = await session.get_items()

    for item in all_items:
        role, content = extract_message_from_get_items(item)
        print("--------------------------------")
        print (f"Role: {role}")
        print (f"Content: {content}")

    print(">>>> End")

if __name__=="__main__":
    asyncio.run(main())
