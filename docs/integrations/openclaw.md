# Connecting OpenClaw to `agy-bridge`

OpenClaw can connect to `agy-bridge` as a custom OpenAI-compatible model endpoint.

## 1. Start `agy-bridge`

```bash
AGY_BRIDGE_API_KEY="my-local-key" agy-bridge --port 18790
```

## 2. Provider Settings

- **Base URL:** `http://127.0.0.1:18790/v1`
- **API Key:** `my-local-key` (matches `AGY_BRIDGE_API_KEY`)
- **Model:** `gemini-helium-high` (or `auto`, or any ID from `GET /v1/models`)
- **Session header (optional):** `x-session-id: <session-id>`

## 3. Limitations for OpenClaw Tool Loops
`agy-bridge` drops incoming OpenAI `tools` / `tool_choice` parameters (unless `AGY_BRIDGE_STRICT_PARAMS=1`, which returns `400`) and never emits OpenAI `tool_calls` JSON.
- OpenClaw can use `agy-bridge` for **chat and text generation**.
- OpenClaw **cannot** trigger its own bash/file tools through `/v1/chat/completions` because `agy` runs its own internal agent loop instead. For delegated `agy` execution in an allowed workspace, use `POST /v1/jobs`.
