
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(override=True)

client = OpenAI(
    base_url=os.environ["QWEN_BASE_URL"].strip(),
    api_key=os.environ["QWEN_API_KEY"].strip(),
    timeout=600
)

# Verify model endpoint
models = client.models.list()

print("Available models:")
for model in models.data:
    print("-", model.id)

# Test generation
model_name = models.data[0].id

response = client.chat.completions.create(
    model=model_name,
    messages=[
        {
            "role": "system",
            "content": "You are a precise tender analysis assistant."
        },
        {
            "role": "user",
            "content": "Explain the difference between EMD and bid validity."
        }
    ],
    temperature=0.2,
    max_tokens=512,
    extra_body={
        "chat_template_kwargs": {
            "enable_thinking": False
        }
    }
)

print("\nQWEN RESPONSE:")
print(response.choices[0].message.content)

print("\nTokens:", response.usage.total_tokens)
print("Finish:", response.choices[0].finish_reason)
