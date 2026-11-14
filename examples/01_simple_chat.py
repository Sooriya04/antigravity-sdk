#!/usr/bin/env python3
"""Example 1: Simple Synchronous Chat with Antigravity SDK"""

import sys
from pathlib import Path

# Add project root to path for local runs
sys.path.insert(0, str(Path(__file__).parent.parent))

from antigravity_sdk import Antigravity

def main():
    client = Antigravity()
    print("Sending prompt to Antigravity...")
    response = client.chat("Explain the significance of the number 42 in one sentence.")
    
    print("\n--- Response ---")
    print(response.text.strip())
    print("\n--- Metadata ---")
    print(f"Conversation ID: {response.conversation_id}")
    print(f"Duration: {response.duration_seconds:.2f}s")
    print(f"Total Tokens: {response.usage.total_tokens} (Input: {response.usage.input_tokens}, Output: {response.usage.output_tokens})")

if __name__ == "__main__":
    main()
