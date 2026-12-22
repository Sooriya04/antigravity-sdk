# Antigravity SDK (`antigravity-sdk`)

[README](README.md) | [Installation](docs/installation.md) | [SDK Docs](docs/sdk.md) | [Bridge Docs](docs/bridge.md) | [License](LICENSE) | [Terms and Conditions](TERMS.md)

> [!IMPORTANT]
> **Terms & Acceptable Use:** This SDK wraps the official, unmodified **Antigravity (`agy`) CLI**. You are responsible for complying with **Google Antigravity's Terms of Service** ([antigravity.google/terms](https://antigravity.google/terms/), enforced by Antigravity, not this project)—violating them can result in account suspension or ban. See [TERMS.md](TERMS.md) for details.

> [!NOTE]
> **Latency & Token Overhead:** Every turn spawns the full `agy` agent CLI, which loads its own system prompt, tool schemas, and any configured skills/MCPs (~36k prompt tokens observed even for a one-word `"PONG"` reply). Calls will be noticeably slower and use more input tokens than a raw stateless LLM API.

A lightweight, powerful Python SDK and drop-in OpenAI-compatible bridge server wrapping the **Antigravity (`agy`) CLI** in headless mode.

Bring the full agentic capabilities of Antigravity—including Gemini 3.8 Flash, Claude Sonnet 4.6, subagents, and filesystem/terminal tools—into any Python application, agentic workflow, or standard OpenAI client.

---

## Features

- **Native Python SDK**: Idiomatic `Antigravity` (sync) and `AsyncAntigravity` (async) clients.
- **Real-Time Token Streaming**: True SSE and generator streaming directly from `agy`'s NDJSON output.
- **Agent Tool Interception**: Inspect and react to tool execution events (`run_command`, `view_file`, etc.) in real time.
- **Multi-Turn Sessions**: Stateful `Conversation` tracking with automatic UUID mapping and token accounting.
- **Drop-in OpenAI Bridge Server**: Run `agy-bridge --port 18790` to expose `/v1/chat/completions` and `/v1/models` to any OpenAI client or router.

---

## Quickstart

### 1. Installation

```bash
pip install antigravity-sdk
# Or with bridge server dependencies:
pip install "antigravity-sdk[bridge]"
# Or with bridge + openai client:
pip install "antigravity-sdk[all]"
```

*(Ensure `agy` is installed and authenticated on your machine: run `agy --version` to verify. **Platform support:** POSIX only — Linux and macOS. See [Installation Guide](docs/installation.md) for source installs and authentication details.)*

---

### 2. Python SDK Usage

#### Simple Chat

```python
from antigravity_sdk import Antigravity

client = Antigravity()
response = client.chat("Explain quantum entanglement in one sentence.")

print(response.text)
print(f"Tokens used: {response.usage.total_tokens}")
```

#### Real-Time Streaming

```python
import sys
from antigravity_sdk import Antigravity

client = Antigravity()

for token in client.stream("Write a haiku about midnight hacking."):
    sys.stdout.write(token)
    sys.stdout.flush()
print()
```

#### Async Client

```python
import asyncio
from antigravity_sdk import AsyncAntigravity

async def main():
    client = AsyncAntigravity()
    resp = await client.chat("Summarize what this repo does in one sentence.")
    print(resp.text)

asyncio.run(main())
```

#### CLI (`agy-sdk`)

```bash
agy-sdk chat "Explain this repository"
agy-sdk serve --port 18790
```

```python
from antigravity_sdk import Antigravity

client = Antigravity()
conv = client.conversation()

# Turn 1
r1 = conv.say("My name is Sooriya. Remember that.")
print(r1.text)

# Turn 2 (Context is maintained by agy conversation session)
r2 = conv.say("What is my name?")
print(r2.text)
```

#### Inspecting Tool Executions

```python
from antigravity_sdk import Antigravity, ToolCallEvent, ToolResultEvent

client = Antigravity()

for event in client.stream_events("List the current directory contents."):
    if isinstance(event, ToolCallEvent):
        print(f"Tool Invoked: {event.tool_name} -> {event.parameters}")
    elif isinstance(event, ToolResultEvent):
        print(f"Tool Output ({event.duration_seconds:.2f}s):\n{event.output}")
```

---

## OpenAI Bridge Server

Start the local bridge to expose an OpenAI-compatible REST API:

```bash
# Start server on default port 18790
agy-bridge --port 18790

# Or via python module:
python3 -m antigravity_sdk.bridge.server --port 18790
```

### Supported Endpoints

- `GET /v1/models` — Returns available models (`gemini-3.8-flash-high`, `claude-sonnet-4-6`, `auto`, etc.)
- `POST /v1/chat/completions` — Standard OpenAI completions endpoint (supports `stream: true` via SSE)
- `GET /v1/conversations` — Active conversation session mappings
- `GET /health` — Health check status

### Using with OpenAI Python Client

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:18790/v1",
    api_key="not-needed",
)

stream = client.chat.completions.create(
    model="antigravity/gemini-3.8-flash-high",
    messages=[{"role": "user", "content": "Hello Antigravity!"}],
    stream=True,
)

for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
print()
```

---

## Optional Dual-Account / Isolated Home Setup

By default, `antigravity-sdk` and `agy-bridge` inherit your current OS environment and use your primary `agy` account.

If you want `agy-bridge` (or an SDK client) to use a **separate Antigravity account** with its own credentials and quotas—while keeping your main `agy` terminal on your primary account—sign in manually using `agy` in an isolated home directory, then point the bridge or SDK at that directory:

### 1. Sign in manually with `agy` (one-time per isolated directory)

- **Linux:**
  ```bash
  HOME=~/.antigravity-bridge DBUS_SESSION_BUS_ADDRESS= agy
  ```
- **macOS:**
  ```bash
  HOME=~/.antigravity-bridge agy
  ```
- **Windows (PowerShell):**
  ```powershell
  $env:USERPROFILE="$HOME\.antigravity-bridge"; $env:HOME="$HOME\.antigravity-bridge"; agy
  ```

### 2. Run `agy-bridge` or the Python SDK against that directory

- **Bridge CLI:**
  ```bash
  agy-bridge --home ~/.antigravity-bridge --port 18790
  # Or via agy-sdk:
  agy-sdk serve --home ~/.antigravity-bridge --port 18790
  # Or via environment variable:
  AGY_BRIDGE_HOME=~/.antigravity-bridge agy-bridge --port 18790
  ```
- **Python SDK:**
  ```python
  from antigravity_sdk import Antigravity

  client = Antigravity(home="~/.antigravity-bridge")
  resp = client.chat("Hello from the isolated account!")
  ```

*(When `home` is set, the SDK sets `HOME`—plus `USERPROFILE` on Windows and `DBUS_SESSION_BUS_ADDRESS=""` on Linux—for the spawned `agy` subprocess. If the isolated session is not signed in, `/v1/models` and `/v1/chat/completions` return `401 Unauthorized` with `"Run 'agy' to sign in."` and the bridge logs a startup warning.)*

### Bridge Configuration Environment Variables

| Variable | Default | Description |
|---|---|---|
| `AGY_BRIDGE_HOME` / `AGY_HOME` | *(unset — uses OS home)* | Optional isolated home directory for `agy` credentials/config |
| `AGY_BRIDGE_SESSION_FILE` | `~/.antigravity-sdk/bridge_sessions.json` | Path for persisting bridge session-to-conversation mappings |
| `AGY_BRIDGE_STRICT_PARAMS` | `false` | Set to `1`/`true` to reject unsupported OpenAI params (`tools`, `temperature`, etc.) with `400` |
| `AGY_BRIDGE_API_KEY` | *(unset)* | Optional Bearer token required on `/v1/*` requests |
| `AGY_BRIDGE_SKIP_PERMISSIONS` | `false` | Set to `1`/`true` to pass `--dangerously-skip-permissions` to `agy` |
| `AGY_TIMEOUT` | `300` | Per-line/command timeout in seconds for `agy` subprocesses |

---

## Repository Structure

```
antigravity-sdk/
├── pyproject.toml
├── README.md
├── docs/
│   ├── installation.md      # Installation, auth, and quickstart guide
│   ├── sdk.md               # Python SDK & CLI reference
│   └── bridge.md            # OpenAI bridge API & configuration reference
├── antigravity_sdk/
│   ├── __init__.py          # Public exports
│   ├── client.py            # Antigravity & AsyncAntigravity clients
│   ├── conversation.py      # Stateful Conversation classes
│   ├── errors.py            # Typed exception hierarchy
│   ├── process.py           # Subprocess & stream-json NDJSON parser
│   ├── types.py             # Event, Usage, and Response dataclasses
│   ├── cli.py               # agy-sdk CLI entrypoint
│   └── bridge/              # OpenAI Bridge server
│       ├── app.py           # FastAPI application
│       ├── jobs.py          # Background job runner & pruning
│       ├── models.py        # Pydantic OpenAI schemas
│       ├── prompting.py     # Prompt & image extraction
│       ├── routes.py        # /v1 API routes
│       ├── server.py        # Uvicorn launcher
│       ├── sessions.py      # Session persistence, locks, TTL/LRU pruning
│       └── sse.py           # SSE formatter
├── examples/
│   ├── 01_simple_chat.py
│   ├── 02_streaming.py
│   ├── 03_tools_and_events.py
│   ├── 04_multi_turn.py
│   └── 05_openai_compat.py
└── tests/
    ├── test_client.py
    ├── test_edge_cases.py
    └── test_errors.py
```

---

## License
MIT License. See [LICENSE](LICENSE) for details.
