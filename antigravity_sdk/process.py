"""Subprocess runner and NDJSON stream parser for the Antigravity (agy) CLI.

Key functions:
- `find_agy_binary()`: Locate the `agy` executable on PATH or standard install paths.
- `run_agy_stream()`: Spawn `agy` in headless `--output-format stream-json` mode and yield typed Event objects.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import signal
from typing import AsyncGenerator, Dict, List, Optional

from .errors import (
    BinaryNotFoundError,
    InvalidConfigurationError,
    ProcessStartError,
    ProcessTimeoutError,
    StreamProtocolError,
    classify_process_exit,
)
from .types import (
    Event,
    InitEvent,
    ResultEvent,
    TextDeltaEvent,
    ToolCallEvent,
    ToolResultEvent,
    Usage,
)

logger = logging.getLogger("antigravity.process")

_active_processes: Dict[int, tuple[asyncio.subprocess.Process, Optional[int]]] = {}


def register_active_process(
    proc: asyncio.subprocess.Process,
    pgid: Optional[int] = None,
) -> None:
    """Register an active bridge/SDK-owned subprocess for shutdown tracking."""
    _active_processes[id(proc)] = (proc, pgid)


def unregister_active_process(proc: asyncio.subprocess.Process) -> None:
    """Remove a subprocess from the active registry after cleanup."""
    _active_processes.pop(id(proc), None)


def get_active_processes() -> List[tuple[asyncio.subprocess.Process, Optional[int]]]:
    """Return a snapshot of currently tracked active subprocesses."""
    return list(_active_processes.values())


async def terminate_all_active_processes(grace_seconds: float = 1.5) -> int:
    """Terminate and reap all tracked active subprocesses concurrently."""
    snapshot = get_active_processes()
    if not snapshot:
        return 0
    await asyncio.gather(
        *(terminate_process_tree(proc, pgid, grace_seconds=grace_seconds) for proc, pgid in snapshot),
        return_exceptions=True,
    )
    for proc, _ in snapshot:
        unregister_active_process(proc)
    return len(snapshot)


_STDERR_MAX_BYTES = 64 * 1024


async def _read_stderr_bounded(
    stream: asyncio.StreamReader,
    max_bytes: int = _STDERR_MAX_BYTES,
) -> bytes:
    """Drain stderr while keeping only the last `max_bytes` in memory."""
    if not isinstance(stream, asyncio.StreamReader):
        data = await stream.read()
        return data[-max_bytes:] if len(data) > max_bytes else data

    buf = bytearray()
    while True:
        chunk = await stream.read(8192)
        if not chunk:
            break
        buf.extend(chunk)
        if len(buf) > max_bytes:
            del buf[:-max_bytes]
    return bytes(buf)


def get_process_group_id(proc: asyncio.subprocess.Process) -> Optional[int]:
    """Return the POSIX process group ID for `proc` if available."""
    if os.name != "posix":
        return None
    pid = getattr(proc, "pid", None)
    if not isinstance(pid, int) or pid <= 0:
        return None
    try:
        return os.getpgid(pid)
    except OSError:
        return None


def _signal_process_tree(
    proc: asyncio.subprocess.Process,
    pgid: Optional[int],
    sig: int,
) -> None:
    """Send `sig` to the process group when isolated, falling back to `proc`."""
    if pgid is not None and os.name == "posix":
        try:
            os.killpg(pgid, sig)
            return
        except ProcessLookupError:
            return
        except OSError:
            pass
    try:
        if sig == signal.SIGTERM:
            proc.terminate()
        else:
            proc.kill()
    except ProcessLookupError:
        pass
    except OSError:
        pass


async def _reap_process(
    proc: asyncio.subprocess.Process,
    timeout: float = 1.5,
) -> None:
    """Await `proc.wait()` with bounded shield against repeated cancellation."""
    if proc.returncode is not None:
        return
    wait_task = asyncio.ensure_future(proc.wait())
    pending_cancel: Optional[asyncio.CancelledError] = None
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    try:
        while not wait_task.done():
            remaining = deadline - loop.time()
            if remaining <= 0:
                break
            try:
                await asyncio.wait_for(asyncio.shield(wait_task), timeout=remaining)
            except asyncio.CancelledError as exc:
                pending_cancel = exc
            except asyncio.TimeoutError:
                break
    finally:
        if not wait_task.done():
            wait_task.cancel()
    if pending_cancel is not None:
        raise pending_cancel


async def terminate_process_tree(
    proc: asyncio.subprocess.Process,
    pgid: Optional[int] = None,
    grace_seconds: float = 1.5,
) -> None:
    """Terminate a subprocess (and its POSIX process group), escalating to SIGKILL and reaping."""
    if proc.returncode is not None:
        await _reap_process(proc, timeout=grace_seconds)
        return

    _signal_process_tree(proc, pgid, signal.SIGTERM)
    wait_task = asyncio.ensure_future(proc.wait())
    pending_cancel: Optional[asyncio.CancelledError] = None
    try:
        await asyncio.wait_for(asyncio.shield(wait_task), timeout=grace_seconds)
    except asyncio.CancelledError as exc:
        pending_cancel = exc
        _signal_process_tree(proc, pgid, signal.SIGKILL)
        if not wait_task.done():
            try:
                await _reap_process(proc, timeout=grace_seconds)
            except asyncio.CancelledError as exc2:
                pending_cancel = exc2
    except asyncio.TimeoutError:
        _signal_process_tree(proc, pgid, signal.SIGKILL)
        if not wait_task.done():
            wait_task.cancel()
        await _reap_process(proc, timeout=grace_seconds)
    except Exception:
        _signal_process_tree(proc, pgid, signal.SIGKILL)
        if not wait_task.done():
            wait_task.cancel()
        await _reap_process(proc, timeout=grace_seconds)
    finally:
        if not wait_task.done():
            wait_task.cancel()

    if pending_cancel is not None:
        raise pending_cancel


def build_agy_env(home: Optional[str] = None) -> Optional[Dict[str, str]]:
    """Build an isolated subprocess environment when a custom home directory is requested."""
    if not home:
        return None
    resolved = os.path.abspath(os.path.expanduser(home))
    try:
        os.makedirs(resolved, exist_ok=True)
    except OSError as exc:
        raise InvalidConfigurationError(
            f"Cannot initialize isolated AGY home directory '{resolved}': {exc}"
        ) from exc
    env = os.environ.copy()
    env["HOME"] = resolved
    if os.name == "nt":
        env["USERPROFILE"] = resolved
    else:
        env["DBUS_SESSION_BUS_ADDRESS"] = ""
    return env


def get_agy_timeout() -> float:
    """Parse and validate AGY_TIMEOUT from the environment."""
    raw = os.environ.get("AGY_TIMEOUT", "300")
    try:
        timeout = float(raw)
    except ValueError as exc:
        raise InvalidConfigurationError(f"Invalid AGY_TIMEOUT value: {raw}") from exc
    if timeout <= 0:
        raise InvalidConfigurationError("AGY_TIMEOUT must be greater than 0.")
    return timeout


def find_agy_binary() -> str:
    binary = shutil.which("agy")
    if not binary:
        # Fallback to standard locations
        home = os.path.expanduser("~")
        candidates = [
            os.path.join(home, ".local", "bin", "agy"),
            os.path.join(home, "bin", "agy"),
            "/usr/local/bin/agy",
            "/usr/bin/agy",
        ]
        for c in candidates:
            if os.path.isfile(c) and os.access(c, os.X_OK):
                return c
        raise BinaryNotFoundError(searched_paths=candidates)
    return binary


async def run_agy_stream(
    prompt: str,
    conversation_id: Optional[str] = None,
    model: Optional[str] = None,
    cwd: Optional[str] = None,
    dangerously_skip_permissions: bool = False,
    add_dirs: Optional[List[str]] = None,
    effort: Optional[str] = None,
    agy_path: Optional[str] = None,
    home: Optional[str] = None,
    mode: Optional[str] = None,
    continue_recent: bool = False,
) -> AsyncGenerator[Event, None]:
    """Execute agy in headless mode with stream-json output and yield typed Event objects."""
    executable = agy_path or find_agy_binary()

    cmd: List[str] = [
        executable,
        "--input-format",
        "stream-json",
        "--output-format",
        "stream-json",
    ]

    if dangerously_skip_permissions:
        cmd.append("--dangerously-skip-permissions")

    if mode:
        cmd.extend(["--mode", mode])

    if conversation_id:
        cmd.extend(["--conversation", conversation_id])
    elif continue_recent:
        cmd.append("-c")

    if model:
        cmd.extend(["--model", model])

    if effort:
        cmd.extend(["--effort", effort])

    if add_dirs:
        for d in add_dirs:
            cmd.extend(["--add-dir", d])

    work_dir = cwd or os.getcwd()
    if cwd and not os.path.isdir(work_dir):
        raise InvalidConfigurationError(
            f"Working directory does not exist: {work_dir}",
            hint="Pass an existing directory to `cwd`.",
        )

    line_timeout = get_agy_timeout()

    logger.debug("Spawning agy: %s (cwd=%s)", " ".join(cmd), work_dir)

    try:
        spawn_kwargs: Dict[str, object] = {
            "stdin": asyncio.subprocess.PIPE,
            "stdout": asyncio.subprocess.PIPE,
            "stderr": asyncio.subprocess.PIPE,
            "cwd": work_dir,
            "limit": 10 * 1024 * 1024,
        }
        if os.name == "posix":
            spawn_kwargs["start_new_session"] = True
        proc_env = build_agy_env(home)
        if proc_env is not None:
            spawn_kwargs["env"] = proc_env
        proc = await asyncio.create_subprocess_exec(*cmd, **spawn_kwargs)
    except FileNotFoundError as exc:
        raise BinaryNotFoundError(f"Could not execute agy binary at '{executable}'.") from exc
    except OSError as exc:
        raise ProcessStartError(f"Failed to start agy subprocess: {exc}") from exc

    pgid = get_process_group_id(proc)
    register_active_process(proc, pgid)
    stderr_task: Optional[asyncio.Task[bytes]] = None
    current_conv_id: Optional[str] = conversation_id
    body_exc: Optional[BaseException] = None
    malformed_lines = 0
    valid_events = 0

    try:
        if proc.stdin is not None:
            payload = json.dumps({"event": "user", "message": {"role": "user", "content": prompt}}) + "\n"
            try:
                proc.stdin.write(payload.encode("utf-8"))
                await proc.stdin.drain()
                proc.stdin.close()
            except (BrokenPipeError, ConnectionResetError):
                if not isinstance(proc.stdout, asyncio.StreamReader):
                    raise

        stderr_task = asyncio.create_task(_read_stderr_bounded(proc.stderr)) if proc.stderr is not None else None
        assert proc.stdout is not None
        while True:
            try:
                line_bytes = await asyncio.wait_for(proc.stdout.readline(), timeout=line_timeout)
            except asyncio.TimeoutError as exc:
                raise ProcessTimeoutError(
                    f"agy timed out after {line_timeout:g}s waiting for output",
                    timeout_seconds=line_timeout,
                    conversation_id=current_conv_id,
                ) from exc
            except (asyncio.LimitOverrunError, ValueError) as exc:
                raise StreamProtocolError(
                    f"agy stream output exceeded buffer limit or failed to read: {exc}",
                    conversation_id=current_conv_id,
                ) from exc
            if not line_bytes:
                break

            line = line_bytes.decode("utf-8", errors="replace").strip()
            if not line:
                continue

            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                malformed_lines += 1
                logger.warning("Unparseable output from agy: %s", line)
                continue

            if not isinstance(data, dict):
                malformed_lines += 1
                logger.warning("Unexpected non-object JSON output from agy")
                continue

            event_type = data.get("event")
            conv_id = data.get("conversation_id") or current_conv_id
            if conv_id:
                current_conv_id = conv_id

            if event_type == "init":
                valid_events += 1
                init_info = data.get("init") or {}
                yield InitEvent(
                    event_type="init",
                    conversation_id=current_conv_id,
                    raw=data,
                    cwd=init_info.get("cwd", ""),
                    tools=init_info.get("tools", []),
                    permission_mode=init_info.get("permission_mode", ""),
                )

            elif event_type == "step_update":
                valid_events += 1
                update = data.get("step_update") or {}
                step_type = update.get("step_type")
                state = update.get("state")
                step_idx = update.get("step_index", 0)
                update_conv_id = update.get("conversation_id") or current_conv_id
                if update_conv_id:
                    current_conv_id = update_conv_id

                if step_type == "agent_response":
                    text_delta = update.get("text_delta")
                    if text_delta:
                        yield TextDeltaEvent(
                            event_type="text_delta",
                            conversation_id=current_conv_id,
                            raw=data,
                            text=text_delta,
                            step_index=step_idx,
                        )

                elif step_type == "tool":
                    tool_name = update.get("tool_name", "")
                    tool_info = update.get("tool_info") or {}

                    if state == "ACTIVE":
                        yield ToolCallEvent(
                            event_type="tool_call",
                            conversation_id=current_conv_id,
                            raw=data,
                            tool_name=tool_name,
                            parameters=tool_info.get("parameters", {}),
                            step_index=step_idx,
                        )
                    elif state == "DONE":
                        yield ToolResultEvent(
                            event_type="tool_result",
                            conversation_id=current_conv_id,
                            raw=data,
                            tool_name=tool_name,
                            output=tool_info.get("output", ""),
                            duration_seconds=update.get("duration_seconds", 0.0),
                            step_index=step_idx,
                        )

            elif event_type == "result":
                valid_events += 1
                res = data.get("result") or {}
                res_conv_id = res.get("conversation_id") or current_conv_id
                yield ResultEvent(
                    event_type="result",
                    conversation_id=res_conv_id,
                    raw=data,
                    status=res.get("status", "SUCCESS"),
                    response=res.get("response", ""),
                    duration_seconds=res.get("duration_seconds", 0.0),
                    num_turns=res.get("num_turns", 1),
                    usage=Usage.from_dict(res.get("usage")),
                )
                break

    except BaseException as exc:
        body_exc = exc
        raise
    finally:
        cleanup_cancel: Optional[asyncio.CancelledError] = None
        try:
            await terminate_process_tree(proc, pgid)
        except asyncio.CancelledError as exc:
            cleanup_cancel = exc
        except Exception as exc:
            logger.debug("Ignoring cleanup error for agy process: %s", exc)
        finally:
            unregister_active_process(proc)

        stderr_bytes = b""
        if stderr_task is not None:
            try:
                stderr_bytes = await asyncio.wait_for(stderr_task, timeout=2.0)
            except BaseException:
                stderr_task.cancel()

        if cleanup_cancel is not None and body_exc is None:
            raise cleanup_cancel

        if body_exc is None and proc.returncode and proc.returncode not in (0, -15, -9):
            stderr_msg = stderr_bytes.decode("utf-8", errors="replace").strip()
            logger.debug("agy exited with %d: %s", proc.returncode, stderr_msg)
            raise classify_process_exit(
                proc.returncode,
                stderr_msg,
                conversation_id=current_conv_id,
            )

        if body_exc is None and malformed_lines > 0 and valid_events == 0:
            raise StreamProtocolError(
                "agy exited without valid stream events after emitting malformed stdout",
                detail=f"{malformed_lines} malformed stdout line(s) with 0 valid events",
                conversation_id=current_conv_id,
            )
