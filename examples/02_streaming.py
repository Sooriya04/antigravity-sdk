#!/usr/bin/env python3
"""Example 2: Real-time Token Streaming with Antigravity SDK"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from antigravity_sdk import Antigravity

def main():
    client = Antigravity()
    prompt = "Write a short haiku about hacking in the dark at 2 AM."

    print(f"Prompt: {prompt}\n")
    print("--- Streaming Output ---")
    for token in client.stream(prompt):
        sys.stdout.write(token)
        sys.stdout.flush()
    print("\n------------------------")

if __name__ == "__main__":
    main()
