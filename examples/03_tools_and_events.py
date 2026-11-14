#!/usr/bin/env python3
"""Example 3: Inspecting Agent Tool Execution and Lifecycle Events"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from antigravity_sdk import Antigravity, ToolCallEvent, ToolResultEvent, TextDeltaEvent, ResultEvent

def main():
    client = Antigravity()
    prompt = "Check what operating system we are running using run_command."

    print(f"Prompt: {prompt}\n")
    for event in client.stream_events(prompt):
        if isinstance(event, ToolCallEvent):
            print(f"\n[TOOL CALL] {event.tool_name} with params: {event.parameters}")
        elif isinstance(event, ToolResultEvent):
            print(f"[TOOL RESULT] ({event.duration_seconds:.2f}s):\n{event.output.strip()}")
        elif isinstance(event, TextDeltaEvent):
            sys.stdout.write(event.text)
            sys.stdout.flush()
        elif isinstance(event, ResultEvent):
            print(f"\n\n[COMPLETED] Status: {event.status} in {event.duration_seconds:.2f}s")
            print(f"Tokens: {event.usage.total_tokens}")

if __name__ == "__main__":
    main()
