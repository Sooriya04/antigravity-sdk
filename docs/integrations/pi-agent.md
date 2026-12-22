# Pi Agent & Coding Harnesses (`agy-bridge`)

Coding agents like **Pi Agent** (and similar harnesses like Cline or Roo Code) can connect to `http://127.0.0.1:18790/v1`, **with an important limitation**.

## Connection Settings

```bash
AGY_BRIDGE_API_KEY="my-local-key" agy-bridge --port 18790
```

- **Base URL:** `http://127.0.0.1:18790/v1`
- **API Key:** `my-local-key`
- **Model:** `gemini-helium-high` (or `auto`)

## Why Pi Agent's Own Tools Won't Run
Pi Agent works by sending an OpenAI `tools: [...]` array in `POST /v1/chat/completions` and expecting structured `tool_calls` back so Pi can execute those tools itself.

- `agy-bridge` ignores `tools` / `tool_choice` by default (or rejects them with `400` if `AGY_BRIDGE_STRICT_PARAMS=1`).
- `agy-bridge` only returns text (`choices[0].message.content`), never `tool_calls`.
- If you need `agy`'s own filesystem/terminal tools in a workspace, use [`antigravity-sdk`](../sdk.md) (`stream_events()`) or [`POST /v1/jobs`](../bridge.md) instead of routing through another coding harness.
