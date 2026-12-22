# Connecting Hermes to `agy-bridge`

Hermes can use `agy-bridge` as a custom OpenAI-compatible provider.

## 1. Start `agy-bridge`

```bash
AGY_BRIDGE_API_KEY="my-local-key" agy-bridge --port 18790
```

## 2. Configure Hermes Provider

Point Hermes's OpenAI-compatible provider config at:

- **Base URL:** `http://127.0.0.1:18790/v1`
- **API Key:** `my-local-key` (matches `AGY_BRIDGE_API_KEY`)
- **Model:** `gemini-helium-high` (or `auto`, or any model from `GET /v1/models`)

### Multi-Turn Sessions
Send `x-session-id: <thread-id>` (or `session_id` in the JSON body) so Hermes threads map to persistent `agy` conversations. (`user` and `prompt_cache_key` are not used for session persistence.)

## 3. Tool Behavior Note
`agy-bridge` ignores incoming OpenAI `tools` / `tool_choice` and does not return `tool_calls`. Hermes works best with `agy-bridge` when `agy` handles the response (or delegated tasks via `POST /v1/jobs`).
