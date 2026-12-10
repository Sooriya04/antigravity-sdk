from __future__ import annotations

import asyncio
import json
import os
import stat
import sys
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from antigravity_sdk.client import AsyncAntigravity
from antigravity_sdk.errors import AuthenticationError, ProcessTimeoutError
from antigravity_sdk.process import run_agy_stream
from antigravity_sdk.types import InitEvent, ResultEvent, TextDeltaEvent


def _write_fake_agy(tmp_path: Path, body: str) -> str:
    script = tmp_path / "fake_agy.py"
    script.write_text(f"#!{sys.executable}\n{body}\n", encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return str(script)


def _is_pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _wait_pid_gone(pid: int, timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _is_pid_alive(pid):
            return True
        time.sleep(0.02)
    return not _is_pid_alive(pid)


def test_parent_and_child_processes_are_terminated_and_reaped(tmp_path):
    pid_file = tmp_path / "pids.json"
    fake_agy = _write_fake_agy(
        tmp_path,
        f"""
import json, os, subprocess, sys, time
_ = sys.stdin.readline()
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
with open({str(pid_file)!r}, "w") as f:
    json.dump({{"parent": os.getpid(), "child": child.pid}}, f)
print(json.dumps({{"event": "init", "conversation_id": "c1", "init": {{}}}}), flush=True)
time.sleep(60)
""",
    )

    async def _run():
        gen = run_agy_stream("hello", agy_path=fake_agy)
        ev = await gen.__anext__()
        assert isinstance(ev, InitEvent)
        await gen.aclose()

    asyncio.run(_run())
    pids = json.loads(pid_file.read_text(encoding="utf-8"))
    assert _wait_pid_gone(pids["parent"])
    assert _wait_pid_gone(pids["child"])

    # Parent must already be reaped (waitpid raises ChildProcessError)
    with pytest.raises(ChildProcessError):
        os.waitpid(pids["parent"], os.WNOHANG)


def test_sigterm_timeout_falls_back_to_sigkill(tmp_path, monkeypatch):
    pid_file = tmp_path / "pid.txt"
    fake_agy = _write_fake_agy(
        tmp_path,
        f"""
import json, os, signal, sys, time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
_ = sys.stdin.readline()
with open({str(pid_file)!r}, "w") as f:
    f.write(str(os.getpid()))
print(json.dumps({{"event": "init", "conversation_id": "c1", "init": {{}}}}), flush=True)
time.sleep(60)
""",
    )

    # Shorten grace period via terminate_process_tree default patch
    import antigravity_sdk.process as proc_mod

    orig_terminate = proc_mod.terminate_process_tree

    async def fast_terminate(proc, pgid=None, grace_seconds=0.15):
        return await orig_terminate(proc, pgid=pgid, grace_seconds=0.15)

    monkeypatch.setattr(proc_mod, "terminate_process_tree", fast_terminate)

    async def _run():
        gen = run_agy_stream("hello", agy_path=fake_agy)
        await gen.__anext__()
        await gen.aclose()

    asyncio.run(_run())
    pid = int(pid_file.read_text(encoding="utf-8"))
    assert _wait_pid_gone(pid)


def test_broken_pipe_during_stdin_drain_triggers_cleanup():
    proc = MagicMock()
    proc.pid = None
    proc.returncode = None
    proc.stdin = MagicMock()
    proc.stdin.drain = AsyncMock(side_effect=BrokenPipeError("broken pipe"))
    proc.stdout = MagicMock()
    proc.stderr = MagicMock()
    proc.terminate = MagicMock(side_effect=lambda: setattr(proc, "returncode", -15))
    proc.kill = MagicMock()
    proc.wait = AsyncMock(return_value=-15)

    async def _run():
        with patch("asyncio.create_subprocess_exec", AsyncMock(return_value=proc)):
            async for _ in run_agy_stream("hello", agy_path="/usr/bin/agy"):
                pass

    with pytest.raises(BrokenPipeError):
        asyncio.run(_run())

    proc.terminate.assert_called_once()
    proc.wait.assert_awaited()


def test_cancellation_during_stdin_drain_triggers_cleanup():
    proc = MagicMock()
    proc.pid = None
    proc.returncode = None
    proc.stdin = MagicMock()
    proc.stdin.drain = AsyncMock(side_effect=asyncio.CancelledError())
    proc.stdout = MagicMock()
    proc.stderr = MagicMock()
    proc.terminate = MagicMock(side_effect=lambda: setattr(proc, "returncode", -15))
    proc.kill = MagicMock()
    proc.wait = AsyncMock(return_value=-15)

    async def _run():
        with patch("asyncio.create_subprocess_exec", AsyncMock(return_value=proc)):
            async for _ in run_agy_stream("hello", agy_path="/usr/bin/agy"):
                pass

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(_run())

    proc.terminate.assert_called_once()
    proc.wait.assert_awaited()


def test_repeated_cancellation_during_cleanup_kills_orphans(tmp_path):
    pid_file = tmp_path / "pids.json"
    fake_agy = _write_fake_agy(
        tmp_path,
        f"""
import json, os, signal, subprocess, sys, time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
_ = sys.stdin.readline()
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
with open({str(pid_file)!r}, "w") as f:
    json.dump({{"parent": os.getpid(), "child": child.pid}}, f)
print(json.dumps({{"event": "init", "conversation_id": "c1", "init": {{}}}}), flush=True)
time.sleep(60)
""",
    )

    async def _run():
        started = asyncio.Event()

        async def worker():
            async for ev in run_agy_stream("hello", agy_path=fake_agy):
                if isinstance(ev, InitEvent):
                    started.set()

        task = asyncio.create_task(worker())
        await started.wait()
        # Fire repeated cancellations while cleanup is running
        task.cancel()
        await asyncio.sleep(0.01)
        task.cancel()
        await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(_run())
    pids = json.loads(pid_file.read_text(encoding="utf-8"))
    assert _wait_pid_gone(pids["parent"])
    assert _wait_pid_gone(pids["child"])


def test_list_models_cancellation_terminates_subprocess(tmp_path):
    pid_file = tmp_path / "models_pid.txt"
    fake_agy = _write_fake_agy(
        tmp_path,
        f"""
import os, sys, time
with open({str(pid_file)!r}, "w") as f:
    f.write(str(os.getpid()))
time.sleep(60)
""",
    )

    async def _run():
        client = AsyncAntigravity(agy_path=fake_agy)
        task = asyncio.create_task(client.list_models())
        deadline = time.monotonic() + 2.0
        while not pid_file.exists() and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        assert pid_file.exists()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(_run())
    pid = int(pid_file.read_text(encoding="utf-8"))
    assert _wait_pid_gone(pid)


def test_list_models_timeout_and_failure_preserve_exceptions(tmp_path, monkeypatch):
    slow_agy = _write_fake_agy(tmp_path, "import time; time.sleep(60)")
    monkeypatch.setenv("AGY_TIMEOUT", "0.05")
    client_slow = AsyncAntigravity(agy_path=slow_agy)
    with pytest.raises(ProcessTimeoutError):
        asyncio.run(client_slow.list_models())

    fail_agy = _write_fake_agy(
        tmp_path,
        "import sys; sys.stderr.write('unauthorized: please login\\n'); sys.exit(1)",
    )
    monkeypatch.setenv("AGY_TIMEOUT", "5")
    client_fail = AsyncAntigravity(agy_path=fail_agy)
    with pytest.raises(AuthenticationError):
        asyncio.run(client_fail.list_models())


def test_normal_successful_execution_unaffected(tmp_path):
    fake_agy = _write_fake_agy(
        tmp_path,
        """
import json, sys
if len(sys.argv) > 1 and sys.argv[1] == "models":
    print("gemini-3.8-flash-high")
    print("claude-sonnet-4-6")
    sys.exit(0)
_ = sys.stdin.readline()
print(json.dumps({"event": "init", "conversation_id": "conv-ok", "init": {"cwd": "."}}), flush=True)
print(json.dumps({
    "event": "step_update",
    "step_update": {"step_type": "agent_response", "text_delta": "hello world", "step_index": 0},
}), flush=True)
print(json.dumps({
    "event": "result",
    "result": {"status": "SUCCESS", "response": "hello world", "usage": {"total_tokens": 10}},
}), flush=True)
""",
    )

    async def _run():
        client = AsyncAntigravity(agy_path=fake_agy)
        models = await client.list_models()
        assert models == ["gemini-3.8-flash-high", "claude-sonnet-4-6"]
        resp = await client.chat("hi")
        assert resp.text == "hello world"
        assert resp.conversation_id == "conv-ok"
        assert resp.usage.total_tokens == 10

    asyncio.run(_run())
