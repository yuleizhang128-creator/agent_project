import os
from dotenv import load_dotenv
from openai import OpenAI
import os
from dotenv import load_dotenv

load_dotenv()
print("API_KEY:", os.getenv("API_KEY"))
print("OPENAI_API_KEY:", os.getenv("OPENAI_API_KEY"))

from openai import OpenAI

client = OpenAI(
    api_key=os.getenv("API_KEY"),
    base_url="https://api.deepseek.com/v1"
)

response = client.chat.completions.create(
    model="deepseek-chat",
    messages=[{"role": "user", "content": "你好"}]
)

print(response.choices[0].message.content)