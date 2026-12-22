# Installation & Authentication Guide

## 1. Prerequisites

- **POSIX OS (Linux or macOS)** — Process-group isolation/cleanup (`start_new_session` / `killpg`) and fallback binary paths are **POSIX only** (Windows is not supported).
- **Python 3.10+**
- **Antigravity CLI (`agy`)** installed and available on your `PATH` (or in `~/.local/bin/agy`, `~/bin/agy`, `/usr/local/bin/agy`, `/usr/bin/agy`).

Verify `agy` is installed:

```bash
agy --version
```

---

## 2. Install `antigravity-sdk`

Choose the install flavor you need:

```bash
# Python SDK + CLI (agy-sdk) only
pip install antigravity-sdk

# Python SDK + OpenAI-compatible HTTP Bridge (agy-bridge)
pip install "antigravity-sdk[bridge]"

# Everything + official openai Python client
pip install "antigravity-sdk[all]"
```

From source (for development):

```bash
git clone https://github.com/Sooriya04/antigravity-sdk.git
cd antigravity-sdk
pip install -e ".[bridge,dev]"
```

---

## 3. Authenticate `agy`

`antigravity-sdk` does **not** handle login or store credentials—it wraps your local `agy` CLI session directly.

### Option A: Primary Account (Default)

Sign in once using the official `agy` CLI:

```bash
agy
```

Follow the interactive sign-in prompt. Once signed in, both `antigravity-sdk` and `agy-bridge` automatically use that session.

### Option B: Separate Isolated Account (Optional)

If you want `agy-bridge` or an SDK script to use a **second Google/Antigravity account** (separate credentials, usage, and quotas) without touching your main `agy` login:

1. **Sign in manually inside a separate directory** using your OS shell:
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

2. **Point the SDK or Bridge at that directory:**
   - **Bridge CLI:**
     ```bash
     agy-bridge --home ~/.antigravity-bridge --port 18790
     # Or via env var:
     AGY_BRIDGE_HOME=~/.antigravity-bridge agy-bridge --port 18790
     ```
   - **Python SDK:**
     ```python
     from antigravity_sdk import Antigravity

     client = Antigravity(home="~/.antigravity-bridge")
     ```

If an isolated (or primary) `agy` session is signed out or expired, the SDK raises `AuthenticationError` and the bridge logs a startup warning and returns `401 Unauthorized` (`Run 'agy' to sign in.`).

---

## 4. Quick Usage

### Python SDK

```python
from antigravity_sdk import Antigravity

client = Antigravity()

# Single turn
resp = client.chat("Explain this repo in one sentence.")
print(resp.text)

# Streaming
for chunk in client.stream("Write a haiku about coding."):
    print(chunk, end="", flush=True)
print()

# Multi-turn conversation
conv = client.conversation()
conv.say("My name is Sooriya.")
print(conv.say("What is my name?").text)
```

### CLI (`agy-sdk`)

```bash
agy-sdk chat "Summarize what this directory contains"
agy-sdk models
agy-sdk serve --port 18790
```

### OpenAI-Compatible Bridge (`agy-bridge`)

Start the server:

```bash
agy-bridge --port 18790
```

Then connect any OpenAI client:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:18790/v1", api_key="not-needed")

stream = client.chat.completions.create(
    model="antigravity/gemini-3.8-flash-high",
    messages=[{"role": "user", "content": "Hello!"}],
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
print()
```

For full API details, see [SDK Docs](sdk.md) and [Bridge Docs](bridge.md).
