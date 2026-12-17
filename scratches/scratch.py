# def extract_message(item: dict) -> tuple[str, str]:
#     role = item.get("role") or item.get("type", "unknown")
#     content = item.get("content")

#     # Case 1: plain string (e.g. from Runner.run string input or add_items)
#     if isinstance(content, str):
#         return role, content

#     # Case 2: list of content parts (e.g. assistant output_text blocks)
#     if isinstance(content, list):
#         parts = []
#         for part in content:
#             if isinstance(part, dict):
#                 if "text" in part:
#                     parts.append(part["text"])
#                 elif "refusal" in part:
#                     parts.append(part["refusal"])
#         return role, "\n".join(parts)

#     # Case 3: non-message item (e.g. function_call / function_call_output)
#     return role, str(item)
    # for item in all_items:
    #     print("----------")
    #     role,content = extract_message(item)
    #     print (f"Role: {role}")
    #     print (f"Content: {content}")

# Continue Autocomplete Error: {"error":{"message":"Not Found (request_id: 80a773be-e927-49ee-9ccf-13a49f901f59)","type":"not_found_error","param":null,"code":"not_found_error"}}

# Using DeepSeek an an alternate to OpenAI Models
# Examples include using the Responses API, Chat Completions API, and the Agent API.

# import os

# from agents import (
#     Agent,
#     AsyncOpenAI,
#     OpenAIChatCompletionsModel,
#     OpenAIResponsesModel,
#     Runner,
#     set_tracing_disabled,
# )

# MODEL = "deepseek-flash"

# instructions = "You are a helpful assistant with an uncanny ability to tell jokes"

# # Disable OpenAI tracing (optional, but useful when using another provider)
# set_tracing_disabled(disabled=True)

# # Create DeepSeek client
# deepseek_client = AsyncOpenAI(
#     api_key=os.environ["DEEPSEEK_API_KEY"],
#     base_url="https://api.deepseek.com"
# )
# # Configure model
# deepseek_model = OpenAIChatCompletionsModel(
#     model=MODEL,
#     openai_client=deepseek_client
# )

# agent = Agent(
#     name="Haiku Agent",
#     instructions=instructions,
#     model=deepseek_model,
# )
