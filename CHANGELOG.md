# Changelog

## [0.2.0] - 2026-12-22

### Breaking Changes
- **Bridge authentication enabled by default:** `/v1/*` routes now require `Authorization: Bearer <key>` (`AGY_BRIDGE_API_KEY`, or an auto-generated per-process key) unless `--no-auth` / `AGY_BRIDGE_NO_AUTH=1` is set.
- **CORS disabled by default & header enforcement:** `AGY_BRIDGE_CORS_ORIGINS` defaults to empty; `Host` and `Origin` headers are validated (`403` on mismatch) and `POST` requests require `Content-Type: application/json` (`415` otherwise).
- **HTTP `cwd`/`home` overrides rejected by default:** Requests supplying `cwd` or `home` return `403` unless explicitly enabled via `AGY_BRIDGE_ALLOW_CWD_OVERRIDE=1` + `AGY_BRIDGE_ALLOWED_CWDS` (or `AGY_BRIDGE_ALLOW_HOME_OVERRIDE=1` + `AGY_BRIDGE_ALLOWED_HOMES`).
- **SDK `dangerously_skip_permissions=False` by default:** `Antigravity()`, `AsyncAntigravity()`, and `run_agy_stream()` no longer pass `--dangerously-skip-permissions` unless opted in.
- **Stricter session identity:** Removed `user` and `prompt_cache_key` from session-key resolution; only explicit `x-conversation-id`, `x-session-id`, `session-id`, or `session_id` persist.

### Added
- **Isolated per-session temp workdirs:** When no `cwd` is provided, sessions and `/v1/jobs` run in fresh empty temp directories that are cleaned up on expiry, deletion, reset, or ephemeral turn completion.
- **Dynamic model discovery & `auto` resolution:** `/v1/models` and the `auto` alias are built dynamically from `agy models` with a configurable TTL cache (`AGY_BRIDGE_MODELS_TTL`, default `300s`) and updated static fallback IDs.
- **History edit/regeneration detection:** Tracks message prefix hashes per session and automatically rotates & replays full history if earlier turns are edited or truncated.
- **Global concurrency cap:** Added `AGY_BRIDGE_MAX_CONCURRENT` (default `4`) semaphore across bridge completions and background jobs.
- **Hardened deployment guide:** Added `docs/deploy.md` with non-root, read-only rootfs Docker/Podman recipe.

### Fixed
- `auto_*` stateless requests are marked ephemeral and never saved to `_session_map` or allowed to evict persistent sessions.
- `purge_conversation_artifacts()` now receives the session's `home` directory on delete, reset, and eviction.
- `/v1/jobs` `callback_url` re-validates DNS at delivery time and pins the TCP/TLS connection to the validated IP to prevent DNS rebinding and HTTP redirects.
- Bridge startup logs `"Anyone with this key can run commands as <user>"` and docs note that headless `agy` still runs tools in `cwd` even with `skip_permissions=false`.

## [0.1.2] - 2026-12-13
- Initial PyPI-ready release with `Antigravity`, `AsyncAntigravity`, `Conversation`, `agy-sdk` CLI, and `agy-bridge` OpenAI-compatible server.
