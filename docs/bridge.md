# OpenAI Bridge Reference (`agy-bridge`)

Install with bridge dependencies:

```bash
pip install "antigravity-sdk[bridge]"
# Or with openai client included:
pip install "antigravity-sdk[all]"
```

## Starting the Server

```bash
agy-bridge --host 127.0.0.1 --port 18790
# With an isolated account directory:
agy-bridge --home ~/.antigravity-bridge --port 18790
# Or via Python module / agy-sdk CLI:
python3 -m antigravity_sdk.bridge.server --port 18790
agy-sdk serve --host 127.0.0.1 --port 18790 --home ~/.antigravity-bridge
```

---

## Endpoints

| Method & Path | Description |
|---|---|
| `GET /health` | Health check (`{"status": "ok", "service": "antigravity-bridge"}`) |
| `GET /` | Service info and endpoint directory |
| `GET /v1/models` | List available `agy` models (`401` if `agy` is signed out) |
| `GET /v1/models/{model_id}` | Retrieve a single model card (`404` if missing, `401` if signed out) |
| `POST /v1/chat/completions` | OpenAI-compatible chat completions (`stream: true` SSE or JSON) |
| `GET /v1/conversations` | List active session-to-conversation mappings |
| `POST /v1/conversations/reset` | Clear all mapped sessions and purge artifacts |
| `DELETE /v1/conversations/{session_key}` | Delete a single session mapping and purge artifacts |
| `POST /v1/jobs` | Spawn a background `agy` job (`prompt`, optional `model`, `cwd`, `effort`, `conversation_id`, `callback_url`) |
| `GET /v1/jobs/{job_id}` | Check background job status/result |

---

## Request Parameters & Session Affinity

### Session Key Resolution
`POST /v1/chat/completions` maps requests to persistent `agy` conversations using the first present value in:
1. Header `x-conversation-id`
2. Header `x-session-id`
3. Header `session-id`
4. Body field `session_id`
5. Body field `prompt_cache_key`
6. Body field `user`

If none are provided, an isolated per-request key (`auto_<hex>`) is generated. Switching `model`, `cwd`, `effort`, `home`, or `system` prompt on an active session automatically rotates to a fresh `agy` conversation.

### Bridge-Specific Request Fields
In addition to standard OpenAI fields (`model`, `messages`, `stream`, `stream_options.include_usage`, `user`), `POST /v1/chat/completions` accepts:
- `session_id` (`str`) — Explicit session affinity key
- `prompt_cache_key` (`str`) — Alternate session affinity key
- `effort` (`str`) — Reasoning effort passed to `agy --effort`
- `cwd` (`str`) — Working directory passed to `agy`
- `home` (`str`) — Per-request isolated home directory

By default, unsupported OpenAI sampling/tool fields (`temperature`, `max_tokens`, `tools`, `tool_choice`, etc.) are tolerated and ignored. Set `AGY_BRIDGE_STRICT_PARAMS=1` to reject them with HTTP `400` (`unsupported_parameter`).

### Model Aliases & Prefixes
- Known prefixes stripped automatically: `antigravity-bridge/`, `antigravity/`, `ag/`
- Alias: `auto` → `gemini-4-hydrogen-high`

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `AGY_BRIDGE_HOME` / `AGY_HOME` | *(unset)* | Isolated home directory for `agy` credentials/config |
| `AGY_BRIDGE_SESSION_FILE` | `~/.antigravity-sdk/bridge_sessions.json` | Session-to-conversation persistence file |
| `AGY_BRIDGE_SESSION_TTL` | `86400` | Idle session expiry in seconds |
| `AGY_BRIDGE_MAX_SESSIONS` | `100` | Max cached sessions before LRU eviction |
| `AGY_BRIDGE_STRICT_PARAMS` | `false` | Set `1`/`true`/`yes` to reject unsupported OpenAI params with `400` |
| `AGY_BRIDGE_API_KEY` | *(auto-generated)* | Bearer token required on `/v1/*` routes (unless `--no-auth` / `AGY_BRIDGE_NO_AUTH=1`) |
| `AGY_BRIDGE_SKIP_PERMISSIONS` | `false` | Pass `--dangerously-skip-permissions` to `agy` (**cosmetic in headless mode**: `agy` still runs tools in `cwd` even when `false`) |
| `AGY_BRIDGE_CORS_ORIGINS` | `*` | Comma-separated allowed CORS origins |
| `AGY_BRIDGE_JOB_TTL` | `3600` | Completed `/v1/jobs` retention in seconds |
| `AGY_BRIDGE_MAX_JOBS` | `200` | Max completed jobs retained in memory |
| `AGY_BRIDGE_SHUTDOWN_GRACE` | `5.0` | Seconds to wait for running jobs during shutdown |
| `AGY_BRIDGE_DISCONNECT_POLL` | `0.25` | Poll interval (seconds) when checking mocked disconnects |
| `AGY_TIMEOUT` | `300` | Subprocess timeout in seconds |
