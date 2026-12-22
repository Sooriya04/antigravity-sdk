# Hardened Container Deployment (`agy-bridge`)

Because headless `agy` executes `read_file`, `write_file`, and `run_command` inside its working directory even when `AGY_BRIDGE_SKIP_PERMISSIONS=false`, you should isolate `agy-bridge` in a container when exposing it to untrusted prompts or other users.

## Recommended Docker / Podman Recipe

- **Non-root user** (`--user 1000:1000`)
- **Read-only root filesystem** (`--read-only`)
- **Writable `/tmp` only** (`--tmpfs /tmp:rw,noexec,nosuid,size=512m`)
- **Explicitly mounted workspace** (only the directory `agy` is allowed to touch)
- **Bound strictly to loopback** (`-p 127.0.0.1:18790:18790`)

### Example (`podman` or `docker`)

```bash
docker run --rm -it \
  --name agy-bridge \
  --user 1000:1000 \
  --read-only \
  --cap-drop=ALL \
  --security-opt=no-new-privileges:true \
  --tmpfs /tmp:rw,noexec,nosuid,size=512m \
  -p 127.0.0.1:18790:18790 \
  -v "$HOME/.antigravity-bridge:/home/agy/.antigravity-bridge:rw" \
  -v "/path/to/allowed-workdir:/workspace:rw" \
  -e HOME=/home/agy \
  -e AGY_BRIDGE_HOME=/home/agy/.antigravity-bridge \
  -e AGY_BRIDGE_API_KEY="replace-with-strong-random-key" \
  -e AGY_BRIDGE_ALLOW_CWD_OVERRIDE=1 \
  -e AGY_BRIDGE_ALLOWED_CWDS=/workspace \
  your-agy-bridge-image \
  agy-bridge --host 0.0.0.0 --port 18790
```

> [!NOTE]
> Inside the container `--host 0.0.0.0` is required for port-forwarding, while `-p 127.0.0.1:18790:18790` keeps it reachable only from your host's loopback interface. If you also allow `Host` headers from a container gateway, add them to `AGY_BRIDGE_ALLOWED_HOSTS`.
