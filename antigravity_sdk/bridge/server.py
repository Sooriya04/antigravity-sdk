"""Uvicorn entrypoint (`agy-bridge`) for running the Antigravity OpenAI Bridge server."""

from __future__ import annotations

import argparse
import os
from typing import Optional
import uvicorn


def main(
    host: Optional[str] = None,
    port: Optional[int] = None,
    reload: bool = False,
    home: Optional[str] = None,
    no_auth: bool = False,
):
    if host is None or port is None:
        parser = argparse.ArgumentParser(description="Antigravity OpenAI Bridge Server")
        parser.add_argument("--host", default="127.0.0.1", help="Host address to bind (default: 127.0.0.1)")
        parser.add_argument("--port", type=int, default=18790, help="Port to listen on (default: 18790)")
        parser.add_argument("--reload", action="store_true", help="Enable auto-reload for development")
        parser.add_argument(
            "--home",
            default=None,
            help="Isolated home directory for agy credentials/config (defaults to AGY_BRIDGE_HOME or user home)",
        )
        parser.add_argument(
            "--no-auth",
            action="store_true",
            help="Disable Bearer API key authentication (not recommended)",
        )
        args = parser.parse_args()
        host = host or args.host
        port = port or args.port
        reload = reload or args.reload
        home = home or args.home
        no_auth = no_auth or args.no_auth

    if home:
        os.environ["AGY_BRIDGE_HOME"] = home
    if no_auth:
        os.environ["AGY_BRIDGE_NO_AUTH"] = "1"

    print(f"🚀 Starting Antigravity OpenAI Bridge on http://{host}:{port}")
    uvicorn.run("antigravity_sdk.bridge.app:app", host=host, port=port, reload=reload)


if __name__ == "__main__":
    main()
