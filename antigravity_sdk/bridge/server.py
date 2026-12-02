"""Uvicorn entrypoint (`agy-bridge`) for running the Antigravity OpenAI Bridge server."""

from __future__ import annotations

import argparse
import sys
import uvicorn


def main():
    parser = argparse.ArgumentParser(description="Antigravity OpenAI Bridge Server")
    parser.add_argument("--host", default="127.0.0.1", help="Host address to bind (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8090, help="Port to listen on (default: 8090)")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload for development")
    args = parser.parse_args()

    print(f"🚀 Starting Antigravity OpenAI Bridge on http://{args.host}:{args.port}")
    uvicorn.run("antigravity_sdk.bridge.app:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
