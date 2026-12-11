import os

from dotenv import load_dotenv

load_dotenv(override=True)

api_key = os.environ["OPENAI_API_KEY"]

print(api_key)
