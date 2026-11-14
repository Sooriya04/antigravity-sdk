#!/usr/bin/env python3
"""Example 4: Stateful Multi-Turn Conversation with Antigravity SDK"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from antigravity_sdk import Antigravity

def main():
    client = Antigravity()
    conv = client.conversation()
    print(f"Started Conversation Session: {conv.conversation_id}\n")

    turns = [
        "Remember this secret codeword: 'PHOENIX-99'. Reply 'ACK'.",
        "What was the secret codeword I just told you?",
    ]

    for turn in turns:
        print(f"User: {turn}")
        resp = conv.say(turn)
        print(f"Assistant: {resp.text.strip()}\n")

    print(f"Total Session Tokens: {conv.cumulative_usage.total_tokens}")

if __name__ == "__main__":
    main()
