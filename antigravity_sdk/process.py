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
    dangerously_skip_permissions: bool = True,
    add_dirs: Optional[List[str]] = None,
    effort: Optional[str] = None,
    agy_path: Optional[str] = None,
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

    if conversation_id:
        cmd.extend(["--conversation", conversation_id])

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

    try:
        line_timeout = float(os.environ.get("AGY_TIMEOUT", "300"))
    except ValueError as exc:
        raise InvalidConfigurationError(f"Invalid AGY_TIMEOUT value: {os.environ.get('AGY_TIMEOUT')}") from exc
    if line_timeout <= 0:
        raise InvalidConfigurationError("AGY_TIMEOUT must be greater than 0.")

    logger.debug("Spawning agy: %s (cwd=%s)", " ".join(cmd), work_dir)

    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=work_dir,
            limit=10 * 1024 * 1024,
        )
    except FileNotFoundError as exc:
        raise BinaryNotFoundError(f"Could not execute agy binary at '{executable}'.") from exc
    except OSError as exc:
        raise ProcessStartError(f"Failed to start agy subprocess: {exc}") from exc

    if proc.stdin is not None:
        payload = json.dumps({"event": "user", "message": {"role": "user", "content": prompt}}) + "\n"
        proc.stdin.write(payload.encode("utf-8"))
        await proc.stdin.drain()
        proc.stdin.close()

    stderr_task = asyncio.create_task(proc.stderr.read()) if proc.stderr is not None else None
    current_conv_id: Optional[str] = conversation_id
    timed_out = False
    stream_failed = False

    try:
        assert proc.stdout is not None
        while True:
            try:
                line_bytes = await asyncio.wait_for(proc.stdout.readline(), timeout=line_timeout)
            except asyncio.TimeoutError as exc:
                timed_out = True
                raise ProcessTimeoutError(
                    f"agy timed out after {line_timeout:g}s waiting for output",
                    timeout_seconds=line_timeout,
                    conversation_id=current_conv_id,
                ) from exc
            except (asyncio.LimitOverrunError, ValueError) as exc:
                stream_failed = True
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
                logger.warning("Unparseable output from agy: %s", line)
                continue

            event_type = data.get("event")
            conv_id = data.get("conversation_id") or current_conv_id
            if conv_id:
                current_conv_id = conv_id

            if event_type == "init":
                init_info = data.get("init", {})
                yield InitEvent(
                    event_type="init",
                    conversation_id=current_conv_id,
                    raw=data,
                    cwd=init_info.get("cwd", ""),
                    tools=init_info.get("tools", []),
                    permission_mode=init_info.get("permission_mode", ""),
                )

            elif event_type == "step_update":
                update = data.get("step_update", {})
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
                    tool_info = update.get("tool_info", {})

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
                res = data.get("result", {})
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

    finally:
        if proc.returncode is None:
            try:
                proc.terminate()
                await asyncio.wait_for(proc.wait(), timeout=1.5)
            except Exception:
                try:
                    proc.kill()
                    await proc.wait()
                except Exception:
                    pass
        else:
            await proc.wait()

        stderr_bytes = b""
        if stderr_task is not None:
            try:
                stderr_bytes = await asyncio.wait_for(stderr_task, timeout=2.0)
            except Exception:
                stderr_task.cancel()
        if not timed_out and not stream_failed and proc.returncode and proc.returncode not in (0, -15, -9):
            stderr_msg = stderr_bytes.decode("utf-8", errors="replace").strip()
            logger.error("agy exited with %d: %s", proc.returncode, stderr_msg)
            raise classify_process_exit(
                proc.returncode,
                stderr_msg,
                conversation_id=current_conv_id,
            )
