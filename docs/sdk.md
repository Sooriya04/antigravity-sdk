# Python SDK Reference (`antigravity_sdk`)

Install the core SDK:

```bash
pip install antigravity-sdk
```

---

## Clients: `Antigravity` and `AsyncAntigravity`

```python
from antigravity_sdk import Antigravity, AsyncAntigravity
```

Both clients share the same constructor signature and methods (`AsyncAntigravity` methods are `async` / `async for`).

### Constructor

```python
client = Antigravity(
    default_model=None,              # Default model ID (e.g. "gemini-3.8-flash-high")
    default_cwd=None,                # Default working directory (defaults to os.getcwd())
    agy_path=None,                   # Explicit path to `agy` binary (auto-detected if None)
    dangerously_skip_permissions=False, # Breaking change: opt-in required to pass --dangerously-skip-permissions
    home=None,                       # Optional isolated HOME dir (falls back to AGY_HOME env var)
)
```

> [!WARNING]
> **Headless `agy` ignores `dangerously_skip_permissions=False`:** Even when `dangerously_skip_permissions=False` (and `--dangerously-skip-permissions` is omitted), headless `agy` in `stream-json` mode still executes `read_file`, `write_file`, and `run_command` in `cwd` without prompting. Do not treat `dangerously_skip_permissions=False` as a sandbox.

### `chat(...) -> ChatResponse`

Run a full turn and return the aggregated response:

```python
resp = client.chat(
    prompt="Summarize this repo.",
    conversation_id=None,
    model=None,
    cwd=None,
    effort=None,                     # e.g. "low", "medium", "high"
    add_dirs=None,                   # List[str] of extra directories passed via --add-dir
    home=None,                       # Per-call isolated home override
)

print(resp.text)
print(resp.conversation_id)
print(resp.usage.total_tokens)
print(resp.tool_calls)
```

### `stream(...)`

Yield text chunks as they arrive:

```python
for chunk in client.stream("Write a haiku about terminals."):
    print(chunk, end="", flush=True)
```

Async:

```python
async for chunk in async_client.stream("Write a haiku about terminals."):
    print(chunk, end="", flush=True)
```

### `stream_events(...)`

Yield typed events (`InitEvent`, `TextDeltaEvent`, `ToolCallEvent`, `ToolResultEvent`, `ResultEvent`):

```python
from antigravity_sdk import (
    Antigravity,
    InitEvent,
    TextDeltaEvent,
    ToolCallEvent,
    ToolResultEvent,
    ResultEvent,
)

client = Antigravity()
for event in client.stream_events("List files in the current directory."):
    if isinstance(event, InitEvent):
        print("CWD:", event.cwd, "Tools:", event.tools)
    elif isinstance(event, TextDeltaEvent):
        print(event.text, end="", flush=True)
    elif isinstance(event, ToolCallEvent):
        print(f"\n[tool call] {event.tool_name}({event.parameters})")
    elif isinstance(event, ToolResultEvent):
        print(f"[tool done] {event.tool_name} ({event.duration_seconds:.2f}s)")
    elif isinstance(event, ResultEvent):
        print(f"\n[result] status={event.status} tokens={event.usage.total_tokens}")
```

### `list_models(home=None) -> List[str]`

Fetch available model IDs from `agy models`:

```python
models = client.list_models()
# Or for an isolated account:
models = client.list_models(home="~/.antigravity-bridge")
```

---

## Stateful Conversations: `Conversation` & `AsyncConversation`

Use `client.conversation(...)` to track `conversation_id`, `history`, `cumulative_usage`, and `tool_calls` across turns:

```python
conv = client.conversation(
    conversation_id=None,            # Optional existing conversation UUID to resume
    model="gemini-3.8-flash-high",
    cwd=None,
)

r1 = conv.say("My project uses FastAPI.", effort=None)
r2 = conv.say("What framework did I just mention?")
print(r2.text)
print("Total tokens:", conv.cumulative_usage.total_tokens)
```

Streaming on a conversation:

```python
for chunk in conv.stream("Give me 3 next steps."):
    print(chunk, end="", flush=True)
```

Async:

```python
conv = async_client.conversation()
r1 = await conv.say("Hello!")
async for chunk in conv.stream("Continue."):
    print(chunk, end="", flush=True)
```

---

## Data Types (`antigravity_sdk.types`)

| Type | Fields |
|---|---|
| `ChatResponse` | `text`, `conversation_id`, `usage`, `duration_seconds`, `tool_calls`, `status` |
| `Usage` | `input_tokens`, `output_tokens`, `thinking_tokens`, `cache_read_tokens`, `total_tokens` |
| `ToolCall` | `name`, `parameters`, `output`, `duration_seconds` |
| `InitEvent` | `event_type`, `conversation_id`, `raw`, `cwd`, `tools`, `permission_mode` |
| `TextDeltaEvent` | `event_type`, `conversation_id`, `raw`, `text`, `step_index` |
| `ToolCallEvent` | `event_type`, `conversation_id`, `raw`, `tool_name`, `parameters`, `step_index` |
| `ToolResultEvent` | `event_type`, `conversation_id`, `raw`, `tool_name`, `output`, `duration_seconds`, `step_index` |
| `ResultEvent` | `event_type`, `conversation_id`, `raw`, `status`, `response`, `duration_seconds`, `num_turns`, `usage` |

---

## Exceptions (`antigravity_sdk.errors`)

All SDK errors inherit from `AntigravityError` (with `.http_status`, `.error_type`, `.error_code`, `.public_message`, `.detail`, `.hint`, and `.to_openai_error()`):

| Exception | HTTP Status | When Raised |
|---|---|---|
| `BinaryNotFoundError` | `503` | `agy` binary cannot be found or executed |
| `InvalidConfigurationError` | `400` | Invalid `cwd` or `AGY_TIMEOUT` |
| `UnsupportedParameterError` | `400` | Unsupported OpenAI param when `AGY_BRIDGE_STRICT_PARAMS=1` |
| `ProcessStartError` | `502` | Spawning `agy` subprocess failed |
| `ProcessTimeoutError` | `504` | `agy` exceeded `AGY_TIMEOUT` |
| `AuthenticationError` | `401` | `agy` is signed out or auth failed (`Run 'agy' to sign in.`) |
| `AuthorizationError` | `403` | Permission/access denied |
| `RateLimitError` | `429` | Upstream quota or rate limit exceeded |
| `ModelNotFoundError` | `404` | Requested model rejected by `agy` |
| `UpstreamServiceError` | `502` | Upstream network/gateway failure |
| `ProcessExitError` | `502` | Other non-zero `agy` exit |
| `StreamProtocolError` | `502` | Malformed or oversized stream output |
| `AgentExecutionError` | `502` | Turn ended with non-`SUCCESS` status |
| `EmptyResponseError` | `502` | Turn completed with empty response text |

---

## Dual-Account / Isolated Home Usage

By default, the SDK inherits your current OS environment and uses your primary `agy` account. To run against a second account with separate credentials and quotas:

1. Sign in manually in a separate directory using `agy`:
   - **Linux:** `HOME=~/.antigravity-bridge DBUS_SESSION_BUS_ADDRESS= agy`
   - **macOS:** `HOME=~/.antigravity-bridge agy`
   - **Windows (PowerShell):** `$env:USERPROFILE="$HOME\.antigravity-bridge"; $env:HOME="$HOME\.antigravity-bridge"; agy`
2. Pass `home="~/.antigravity-bridge"` to `Antigravity(...)` / `AsyncAntigravity(...)`, or set `AGY_HOME=~/.antigravity-bridge`.

---

## CLI (`agy-sdk`)

```bash
agy-sdk chat "Explain this codebase"
agy-sdk chat -m gemini-3.8-flash-high -c <conv-id> --effort high --add-dir /tmp/extra --no-stream "Hello"
agy-sdk models
agy-sdk serve --host 127.0.0.1 --port 18790 --home ~/.antigravity-bridge
```
