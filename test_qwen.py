
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(override=True)

client = OpenAI(
    base_url=os.getenv("QWEN_BASE_URL").strip(),
    api_key=os.getenv("QWEN_API_KEY").strip(),
    timeout=600
)

response = client.chat.completions.create(
    model="/tmp/models/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-Q4_K_P.gguf",
    messages=[
        {"role": "user", "content": "Reply with exactly: Hello from Qwen!"}
    ],
    temperature=0.2,
    max_tokens=128
)

print("\n========== FULL RESPONSE ==========")
print(response.model_dump_json(indent=2))
print("\n========== MESSAGE ==========")
print(repr(response.choices[0].message.content))
print("\n========== REASONING ==========")
print(repr(response.choices[0].message.model_extra))
print("\n========== FINISH REASON ==========")
print(response.choices[0].finish_reason)
