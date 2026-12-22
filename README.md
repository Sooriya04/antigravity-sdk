# Antigravity SDK (`antigravity-sdk`)

[README](README.md) | [Installation](docs/installation.md) | [SDK Docs](docs/sdk.md) | [Bridge Docs](docs/bridge.md) | [Deploy](docs/deploy.md) | [License](LICENSE) | [Terms and Conditions](TERMS.md)

> [!IMPORTANT]
> **Terms & Acceptable Use:** This SDK wraps the official, unmodified **Antigravity (`agy`) CLI**. You are responsible for complying with **Google Antigravity's Terms of Service** ([antigravity.google/terms](https://antigravity.google/terms/), enforced by Antigravity, not this project)—violating them can result in account suspension or ban. See [TERMS.md](TERMS.md) for details.

A lightweight Python SDK and OpenAI-compatible HTTP bridge (`agy-bridge`) wrapping the **Antigravity (`agy`) CLI** in headless streaming mode.

Bring Antigravity's models, multi-turn sessions, and internal agentic tools into Python applications, agentic workflows, or standard OpenAI-compatible clients.

---

## Features

- **Native Python SDK**: Sync (`Antigravity`) and async (`AsyncAntigravity`) clients with generator/SSE streaming (`docs/sdk.md`).
- **Agent Tool Interception**: Inspect `InitEvent`, `TextDeltaEvent`, `ToolCallEvent`, `ToolResultEvent`, and `ResultEvent` in real time.
- **Multi-Turn Sessions**: Stateful `Conversation` tracking with automatic UUID mapping, context rotation, and history edit detection.
- **OpenAI-Compatible Bridge (`agy-bridge`)**: Exposes `/v1/chat/completions`, `/v1/models` (cached dynamically from `agy models`), `/v1/conversations`, and `/v1/jobs` (`docs/bridge.md`).
- **Hardened Local Defaults**: Bearer auth enabled by default, CORS disabled by default, `Host`/`Origin` validation, isolated empty temp workdirs per session, and global concurrency capping.

---

## Quickstart

```bash
pip install antigravity-sdk
# With OpenAI-compatible bridge server:
pip install "antigravity-sdk[bridge]"
# With bridge + official openai Python client:
pip install "antigravity-sdk[all]"
```

*(Ensure `agy` is installed and authenticated: run `agy --version` to verify. **Platform support:** POSIX only — Linux and macOS.)*

---

## Documentation

- **[Installation & Auth Guide](docs/installation.md)** — Prerequisites, `agy` login, and isolated multi-account setup.
- **[Python SDK & CLI Reference](docs/sdk.md)** — Code examples for `chat()`, `stream()`, `stream_events()`, `Conversation`, data types, exceptions, and `agy-sdk`.
- **[OpenAI Bridge Reference](docs/bridge.md)** — Endpoints, session affinity, and request fields.
- **Provider & Agent Integrations:**
  - [Hermes](docs/integrations/hermes.md)
  - [OpenClaw](docs/integrations/openclaw.md)
  - [Pi Agent & Coding Harnesses](docs/integrations/pi-agent.md)
  - [OpenAI Python SDK](docs/integrations/openai-sdk.md)
  - [LangChain](docs/integrations/langchain.md)
  - [LiteLLM](docs/integrations/litellm.md)
  - [Open WebUI](docs/integrations/open-webui.md)
- **[Container Deployment Guide](docs/deploy.md)** — Hardened Docker/Podman recipe (non-root, read-only rootfs, loopback-bound).

---

## Bridge Configuration

| Variable | Default | Description |
|---|---|---|
| `AGY_BRIDGE_API_KEY` | *(auto-generated)* | Bearer token required on `/v1/*` routes (unless `--no-auth` / `AGY_BRIDGE_NO_AUTH=1`) |
| `AGY_BRIDGE_NO_AUTH` | `false` | Set `1`/`true` (or pass `--no-auth`) to disable Bearer auth |
| `AGY_BRIDGE_CORS_ORIGINS` | *(disabled)* | Comma-separated allowed CORS origins (browser `Origin` rejected when unset) |
| `AGY_BRIDGE_ALLOWED_HOSTS` | *(local hosts)* | Extra `Host` headers allowed beyond `127.0.0.1`, `localhost`, `::1`, `testserver` |
| `AGY_BRIDGE_ALLOW_CWD_OVERRIDE` | `false` | Set `1`/`true` to allow HTTP `cwd` overrides within `AGY_BRIDGE_ALLOWED_CWDS` |
| `AGY_BRIDGE_ALLOWED_CWDS` | *(unset)* | Comma-separated allowed root directories for HTTP `cwd` overrides |
| `AGY_BRIDGE_ALLOW_HOME_OVERRIDE` | `false` | Set `1`/`true` to allow HTTP `home` overrides within `AGY_BRIDGE_ALLOWED_HOMES` |
| `AGY_BRIDGE_ALLOWED_HOMES` | *(unset)* | Comma-separated allowed root directories for HTTP `home` overrides |
| `AGY_BRIDGE_MAX_CONCURRENT` | `4` | Max concurrent `agy` subprocesses across bridge requests and jobs |
| `AGY_BRIDGE_MODELS_TTL` | `300` | Cache TTL in seconds for `agy models` output |
| `AGY_BRIDGE_HOME` / `AGY_HOME` | *(unset)* | Isolated home directory for `agy` credentials/config |
| `AGY_BRIDGE_SESSION_FILE` | `~/.antigravity-sdk/bridge_sessions.json` | Session-to-conversation persistence file |
| `AGY_BRIDGE_STRICT_PARAMS` | `false` | Set `1`/`true` to reject unsupported OpenAI params (`tools`, `temperature`, etc.) with `400` |
| `AGY_BRIDGE_SKIP_PERMISSIONS` | `false` | Pass `--dangerously-skip-permissions` to `agy` (headless `agy` still runs tools in `cwd` when `false`) |
| `AGY_TIMEOUT` | `300` | Per-line timeout in seconds for `agy` subprocesses |

---

## License

MIT License. See [LICENSE](LICENSE) for details.
