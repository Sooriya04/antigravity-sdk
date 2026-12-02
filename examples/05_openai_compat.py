#!/usr/bin/env python3
"""Example 5: Using standard OpenAI client against the Antigravity Bridge Server"""

import sys

try:
    from openai import OpenAI
except ImportError:
    print("Please install openai: pip install openai")
    sys.exit(1)

def main():
    # Point client to local Antigravity Bridge
    client = OpenAI(
        base_url="http://127.0.0.1:18790/v1",
        api_key="not-needed",
    )

    print("--- 1. Listing models from Antigravity Bridge ---")
    models = client.models.list()
    for m in models.data[:5]:
        print(f"  - {m.id}")

    print("\n--- 2. Streaming completion via standard OpenAI SDK ---")
    stream = client.chat.completions.create(
        model="gemini-3.8-flash-high",
        messages=[
            {"role": "user", "content": "Tell me a 1-sentence joke about debugging at midnight."}
        ],
        stream=True,
    )

    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            sys.stdout.write(delta)
            sys.stdout.flush()
    print("\n")

if __name__ == "__main__":
    main()
