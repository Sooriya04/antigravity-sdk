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

If none are provided, an isolated per-request key (`auto_<hex>`) is generated and its `agy` conversation artifacts are purged after the turn finishes. Switching `model`, `cwd`, `effort`, `home`, or `system` prompt—or editing earlier message history—on an active session automatically rotates to a fresh `agy` conversation.

### Bridge-Specific Request Fields & Tools Passthrough
In addition to standard OpenAI fields (`model`, `messages`, `stream`, `stream_options.include_usage`, `tools`, `tool_choice`), `POST /v1/chat/completions` accepts:
- `session_id` (`str`) — Explicit session affinity key
- `effort` (`str`) — Reasoning effort passed to `agy --effort`
- `cwd` (`str`) — Working directory passed to `agy` (requires `AGY_BRIDGE_ALLOW_CWD_OVERRIDE=1`)
- `home` (`str`) — Per-request isolated home directory (requires `AGY_BRIDGE_ALLOW_HOME_OVERRIDE=1`)

When `tools` are provided, the bridge switches `agy` to read-only `mode="plan"` (`dangerously_skip_permissions=False`) and translates structured `<tool_calls>` JSON into standard OpenAI `tool_calls` responses. Unsupported OpenAI sampling parameters (`temperature`, `max_tokens`, `top_p`, etc.) are tolerated and ignored unless `AGY_BRIDGE_STRICT_PARAMS=1` is set (which rejects them with HTTP `400` `unsupported_parameter`).

### Model Aliases & Prefixes
- Known prefixes stripped automatically: `antigravity-bridge/`, `antigravity/`, `ag/`
- Alias: `auto` → first available model from `agy models` (falling back to `gemini-4-hydrogen-high`)

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `AGY_BRIDGE_HOME` / `AGY_HOME` | *(unset)* | Isolated home directory for `agy` credentials/config |
| `AGY_BRIDGE_SESSION_FILE` | `~/.antigravity-sdk/bridge_sessions.json` | Session-to-conversation persistence file |
| `AGY_BRIDGE_SESSION_TTL` | `86400` | Idle session expiry in seconds |
| `AGY_BRIDGE_MAX_SESSIONS` | `100` | Max cached sessions before LRU eviction |
| `AGY_BRIDGE_MAX_SESSION_TURNS` | `40` | Max turns per conversation before automatic rotation |
| `AGY_BRIDGE_MAX_SESSION_INPUT_TOKENS` | `200000` | Max cumulative input tokens before automatic rotation |
| `AGY_BRIDGE_MAX_PROMPT_CHARS` | `180000` | Max chars for flattened multi-turn prompts before clipping old tool outputs and dropping oldest history (`0` disables) |
| `AGY_BRIDGE_MAX_CONCURRENT` | `4` | Max concurrent `agy` turns |
| `AGY_BRIDGE_MODELS_TTL` | `300` | Model list cache TTL in seconds |
| `AGY_BRIDGE_STRICT_PARAMS` | `false` | Set `1`/`true`/`yes` to reject unsupported OpenAI params with `400` |
| `AGY_BRIDGE_API_KEY` | *(auto-generated)* | Bearer token required on `/v1/*` routes (unless `--no-auth` / `AGY_BRIDGE_NO_AUTH=1`) |
| `AGY_BRIDGE_ALLOWED_HOSTS` | *(localhost/127.0.0.1/::1)* | Comma-separated extra allowed `Host` headers |
| `AGY_BRIDGE_CORS_ORIGINS` | *(disabled)* | Comma-separated allowed CORS origins (requests with `Origin` return `403` when unset) |
| `AGY_BRIDGE_ALLOW_CWD_OVERRIDE` | `false` | Allow per-request `cwd` overrides |
| `AGY_BRIDGE_ALLOWED_CWDS` | *(unset)* | Comma-separated root allowlist for `cwd` overrides |
| `AGY_BRIDGE_ALLOW_HOME_OVERRIDE` | `false` | Allow per-request `home` overrides |
| `AGY_BRIDGE_ALLOWED_HOMES` | *(unset)* | Comma-separated root allowlist for `home` overrides |
| `AGY_BRIDGE_SKIP_PERMISSIONS` | `false` | Pass `--dangerously-skip-permissions` to `agy` (**cosmetic in headless mode**: `agy` still runs tools in `cwd` even when `false`) |
| `AGY_BRIDGE_JOB_TTL` | `3600` | Completed `/v1/jobs` retention in seconds |
| `AGY_BRIDGE_MAX_JOBS` | `200` | Max completed jobs retained in memory |
| `AGY_BRIDGE_SHUTDOWN_GRACE` | `5.0` | Seconds to wait for running jobs during shutdown |
| `AGY_BRIDGE_DISCONNECT_POLL` | `0.25` | Poll interval (seconds) when checking mocked disconnects |
| `AGY_TIMEOUT` | `300` | Subprocess timeout in seconds |
