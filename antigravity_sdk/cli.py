"""Command-line interface (`agy-sdk`) for chatting, listing models, and launching the bridge."""

from __future__ import annotations

import argparse
import sys
from .client import Antigravity
from .errors import AntigravityError


def main():
    parser = argparse.ArgumentParser(description="Antigravity Python SDK & CLI")
    subparsers = parser.add_subparsers(dest="subcommand", help="Subcommand to run")

    # chat
    chat_parser = subparsers.add_parser("chat", help="Run a prompt turn and stream text")
    chat_parser.add_argument("prompt", help="Prompt text to send")
    chat_parser.add_argument("-m", "--model", default=None, help="Model name")
    chat_parser.add_argument("-c", "--conversation", default=None, help="Conversation ID to resume")
    chat_parser.add_argument("--effort", default=None, help="Reasoning effort level")
    chat_parser.add_argument("--add-dir", action="append", dest="add_dirs", default=None, help="Additional directory to grant read access")
    chat_parser.add_argument("--no-stream", action="store_true", help="Wait for full response instead of streaming")

    # models
    subparsers.add_parser("models", help="List available Antigravity models")

    # serve
    serve_parser = subparsers.add_parser("serve", help="Start the OpenAI-compatible HTTP bridge server")
    serve_parser.add_argument("--host", default="127.0.0.1", help="Host to bind (default: 127.0.0.1)")
    serve_parser.add_argument("--port", type=int, default=18790, help="Port to listen on (default: 18790)")
    serve_parser.add_argument("--home", default=None, help="Isolated home directory for agy credentials/config")

    args = parser.parse_args()

    try:
        if args.subcommand == "chat":
            client = Antigravity(default_model=args.model)
            if args.no_stream:
                resp = client.chat(
                    prompt=args.prompt,
                    conversation_id=args.conversation,
                    effort=args.effort,
                    add_dirs=args.add_dirs,
                )
                print(resp.text)
            else:
                for token in client.stream(
                    prompt=args.prompt,
                    conversation_id=args.conversation,
                    effort=args.effort,
                    add_dirs=args.add_dirs,
                ):
                    sys.stdout.write(token)
                    sys.stdout.flush()
                sys.stdout.write("\n")

        elif args.subcommand == "models":
            client = Antigravity()
            models = client.list_models()
            print("Available Antigravity Models:")
            for m in models:
                print(f"  - {m}")

        elif args.subcommand == "serve":
            from .bridge.server import main as run_server
            run_server(host=args.host, port=args.port, home=args.home)

        else:
            parser.print_help()
    except AntigravityError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        if exc.hint:
            print(f"Hint: {exc.hint}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(130)


if __name__ == "__main__":
    main()
