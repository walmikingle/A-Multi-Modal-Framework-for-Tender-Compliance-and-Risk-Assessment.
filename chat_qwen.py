
import os
from dotenv import load_dotenv
from openai import OpenAI

# Load API configuration
load_dotenv(override=True)

BASE_URL = os.getenv("QWEN_BASE_URL")
API_KEY = os.getenv("QWEN_API_KEY")

if not BASE_URL or not API_KEY:
    raise ValueError("Missing QWEN_BASE_URL or QWEN_API_KEY in .env")

# Connect to Qwen
client = OpenAI(
    base_url=BASE_URL.strip(),
    api_key=API_KEY.strip(),
    timeout=600
)

MODEL = "/tmp/models/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-Q4_K_P.gguf"

print("=" * 55)
print("          QWEN 27B - LOCAL VS CODE CHAT")
print("=" * 55)
print("Connected through Kaggle GPU + llama.cpp")
print("Type 'exit' to quit.\n")

while True:
    prompt = input("You: ").strip()

    if prompt.lower() in ["exit", "quit"]:
        print("Chat ended.")
        break

    if not prompt:
        continue

    try:
        response = client.chat.completions.create(
    model=MODEL,
    messages=[
        {
            "role": "user",
            "content": prompt
        }
    ],
    temperature=0.7,
    max_tokens=1024,

    # Disable Qwen's extended thinking mode
    extra_body={
        "chat_template_kwargs": {
            "enable_thinking": False
        }
    }
)

        answer = response.choices[0].message.content

        print("\nQwen:", answer or "[No visible answer]")

        print(
            f"\nTokens used: {response.usage.total_tokens}"
        )

        if response.choices[0].finish_reason == "length":
            print("Note: Output reached the token limit.")

        print("\n" + "-" * 55 + "\n")

    except Exception as e:
        print("\nAPI Error:", str(e))
        print()
