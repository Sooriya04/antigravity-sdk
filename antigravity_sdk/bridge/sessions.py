"""Session persistence, per-session locking, and artifact cleanup.

Use case:
Maintains conversation-to-session mappings and isolation across bridge requests.

Functions:
- save_session_map_async(): Snapshots and atomically persists session mappings.
- touch_session() / prune_stale_sessions(): Updates timestamps and evicts stale sessions.
- get_reset_epoch() / bump_reset_epoch(): Coordinates resets with in-flight turns.
"""

from __future__ import annotations

import asyncio
import glob
import json
import logging
import os
import shutil
import sqlite3
import tempfile
import threading
import time
import weakref
from typing import Any, Dict, List, Optional

logger = logging.getLogger("antigravity.bridge.sessions")

def resolve_session_file() -> str:
    """Resolve the session persistence file path from env or PyPI-neutral default."""
    return os.path.expanduser(
        os.environ.get("AGY_BRIDGE_SESSION_FILE", "~/.antigravity-sdk/bridge_sessions.json")
    )


SESSION_FILE = resolve_session_file()
SESSION_TTL_SECONDS = float(os.environ.get("AGY_BRIDGE_SESSION_TTL", "86400"))
SESSION_MAX_ENTRIES = int(os.environ.get("AGY_BRIDGE_MAX_SESSIONS", "100"))
SESSION_MAX_TURNS = int(os.environ.get("AGY_BRIDGE_MAX_SESSION_TURNS", "40"))
SESSION_MAX_INPUT_TOKENS = int(os.environ.get("AGY_BRIDGE_MAX_SESSION_INPUT_TOKENS", "200000"))
_session_lock = asyncio.Lock()


def load_session_map() -> Dict[str, str]:
    """Load persisted session-to-conversation ID mappings from disk."""
    if os.path.exists(SESSION_FILE):
        try:
            with open(SESSION_FILE, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def save_session_map(m: Dict[str, str]):
    """Atomically write the session map to disk."""
    temp_name: Optional[str] = None
    try:
        dir_name = os.path.dirname(SESSION_FILE) or "."
        os.makedirs(dir_name, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", dir=dir_name, delete=False) as tf:
            temp_name = tf.name
            json.dump(m, tf, indent=2)
        os.replace(temp_name, SESSION_FILE)
    except Exception as e:
        if temp_name and os.path.exists(temp_name):
            try:
                os.remove(temp_name)
            except OSError:
                pass
        logger.warning("Failed to save session map: %s", e)


async def save_session_map_async(m: Optional[Dict[str, str]] = None):
    """Snapshot the session map on the event loop and persist off-thread under _session_lock."""
    async with _session_lock:
        snapshot = dict(_session_map if m is None else m)
        await asyncio.to_thread(save_session_map, snapshot)


_session_map: Dict[str, str] = load_session_map()
_system_hashes: Dict[str, str] = {}
_session_history_hashes: Dict[str, List[str]] = {}
_session_locks: Dict[str, asyncio.Lock] = {}
_session_last_used: Dict[str, float] = {k: time.time() for k in _session_map}
_session_configs: Dict[str, Dict[str, Optional[str]]] = {}
_cid_homes: Dict[str, Optional[str]] = {}
_cid_usage: Dict[str, tuple[int, int, int]] = {}
_cid_turns: Dict[str, int] = {}
_session_temp_cwds: Dict[str, str] = {}


def compute_usage_delta(
    cid: Optional[str],
    input_tokens: int,
    output_tokens: int,
    total_tokens: int,
) -> tuple[int, int, int]:
    """Convert agy's cumulative per-conversation usage into per-turn deltas."""
    if not cid:
        return input_tokens, output_tokens, total_tokens
    _cid_turns[cid] = _cid_turns.get(cid, 0) + 1
    prev = _cid_usage.get(cid)
    _cid_usage[cid] = (input_tokens, output_tokens, total_tokens)
    if prev is None:
        return input_tokens, output_tokens, total_tokens
    prev_in, prev_out, prev_total = prev
    if input_tokens >= prev_in and output_tokens >= prev_out and total_tokens >= prev_total:
        return input_tokens - prev_in, output_tokens - prev_out, total_tokens - prev_total
    return input_tokens, output_tokens, total_tokens


def should_rotate_session(cid: Optional[str]) -> bool:
    """Return True if a conversation has hit the configured turn or cumulative input-token cap."""
    if not cid:
        return False
    max_turns = SESSION_MAX_TURNS
    max_in = SESSION_MAX_INPUT_TOKENS
    if max_turns > 0 and _cid_turns.get(cid, 0) >= max_turns:
        return True
    if max_in > 0:
        usage = _cid_usage.get(cid)
        if usage is not None and usage[0] >= max_in:
            return True
    return False


def get_or_create_session_workdir(session_key: str) -> str:
    """Return a per-session empty temporary working directory, creating one if needed."""
    existing = _session_temp_cwds.get(session_key)
    if existing and os.path.isdir(existing):
        return existing
    path = tempfile.mkdtemp(prefix="agy_sess_")
    _session_temp_cwds[session_key] = path
    return path


def cleanup_session_workdir(session_key: str) -> None:
    """Remove any temporary working directory created for `session_key`."""
    path = _session_temp_cwds.pop(session_key, None)
    if path:
        shutil.rmtree(path, ignore_errors=True)
_reset_epoch: int = 0
_metadata_lock = threading.Lock()
_concurrency_semaphores: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, tuple[int, asyncio.Semaphore]]" = weakref.WeakKeyDictionary()


def get_concurrency_semaphore() -> asyncio.Semaphore:
    """Return the per-event-loop global concurrency semaphore (AGY_BRIDGE_MAX_CONCURRENT, default 4)."""
    try:
        limit = max(1, int(os.environ.get("AGY_BRIDGE_MAX_CONCURRENT", "4")))
    except ValueError:
        limit = 4
    loop = asyncio.get_running_loop()
    entry = _concurrency_semaphores.get(loop)
    if entry is None or entry[0] != limit:
        sem = asyncio.Semaphore(limit)
        _concurrency_semaphores[loop] = (limit, sem)
        return sem
    return entry[1]


def get_reset_epoch() -> int:
    """Return the current global session-reset generation."""
    return _reset_epoch


def bump_reset_epoch() -> int:
    """Increment and return the global session-reset generation."""
    global _reset_epoch
    _reset_epoch += 1
    return _reset_epoch


def touch_session(
    session_key: str,
    cid: Optional[str] = None,
    *,
    cwd: Optional[str] = None,
    effort: Optional[str] = None,
    home: Optional[str] = None,
) -> List[str]:
    """Update session timestamp/config and prune expired or excess LRU sessions, returning evicted cids."""
    now = time.time()
    if cid is not None:
        _session_map[session_key] = cid
    _session_last_used[session_key] = now
    if any(v is not None for v in (cwd, effort, home)):
        cfg = _session_configs.setdefault(session_key, {})
        if cwd is not None:
            cfg["cwd"] = cwd
        if effort is not None:
            cfg["effort"] = effort
        if home is not None:
            cfg["home"] = home
            if cid is not None:
                _cid_homes[cid] = home
    elif cid is not None:
        existing_home = _session_configs.get(session_key, {}).get("home")
        if existing_home is not None:
            _cid_homes[cid] = existing_home
    return prune_stale_sessions(now=now)


def prune_stale_sessions(now: Optional[float] = None) -> List[str]:
    """Expire sessions past SESSION_TTL_SECONDS and evict oldest beyond SESSION_MAX_ENTRIES."""
    current = now if now is not None else time.time()
    evicted_cids: List[str] = []

    if SESSION_TTL_SECONDS > 0:
        expired = [
            k for k in list(_session_map)
            if current - _session_last_used.get(k, current) > SESSION_TTL_SECONDS
        ]
        for k in expired:
            cid = _session_map.pop(k, None)
            _system_hashes.pop(k, None)
            _session_history_hashes.pop(k, None)
            _session_last_used.pop(k, None)
            _session_configs.pop(k, None)
            cleanup_session_workdir(k)
            cleanup_session_lock(k)
            if cid:
                _cid_usage.pop(cid, None)
                _cid_turns.pop(cid, None)
                evicted_cids.append(cid)

    if SESSION_MAX_ENTRIES > 0 and len(_session_map) > SESSION_MAX_ENTRIES:
        ordered = sorted(_session_map.keys(), key=lambda k: _session_last_used.get(k, 0.0))
        excess = len(_session_map) - SESSION_MAX_ENTRIES
        for k in ordered[:excess]:
            cid = _session_map.pop(k, None)
            _system_hashes.pop(k, None)
            _session_history_hashes.pop(k, None)
            _session_last_used.pop(k, None)
            _session_configs.pop(k, None)
            cleanup_session_workdir(k)
            cleanup_session_lock(k)
            if cid:
                _cid_usage.pop(cid, None)
                _cid_turns.pop(cid, None)
                evicted_cids.append(cid)

    return evicted_cids


def cleanup_session_lock(session_key: str) -> bool:
    """Remove an idle, unawaited session lock; return True if removed."""
    lock = _session_locks.get(session_key)
    if lock is not None and not lock.locked() and not getattr(lock, "_waiters", None):
        _session_locks.pop(session_key, None)
        return True
    return False


def _get_session_lock(session_key: str) -> asyncio.Lock:
    """Return (or create) the asyncio.Lock for a given session key."""
    lock = _session_locks.get(session_key)
    if lock is None:
        lock = asyncio.Lock()
        _session_locks[session_key] = lock
    return lock


def _resolve_cli_base_dir(home: Optional[str] = None) -> str:
    effective_home = home or os.environ.get("AGY_BRIDGE_HOME") or os.environ.get("AGY_HOME")
    if effective_home:
        base_home = os.path.abspath(os.path.expanduser(effective_home))
        return os.path.join(base_home, ".gemini", "antigravity-cli")
    return os.path.expanduser("~/.gemini/antigravity-cli")


def purge_conversation_artifacts(cid: str, home: Optional[str] = None):
    """Purge temporary bridge conversation from agy's database and storage to keep CLI list clean."""
    if not cid:
        return
    cli_base = _resolve_cli_base_dir(home)
    try:
        db_path = os.path.join(cli_base, "conversation_summaries.db")
        if os.path.exists(db_path):
            with sqlite3.connect(db_path) as conn:
                cur = conn.cursor()
                cur.execute("DELETE FROM conversation_summaries WHERE conversation_id = ?", (cid,))
                try:
                    cur.execute("DELETE FROM conversations_fts WHERE conversation_id = ?", (cid,))
                except Exception:
                    pass
                conn.commit()
    except Exception as e:
        logger.debug("Failed to remove cid %s from db: %s", cid, e)

    try:
        pattern = os.path.join(cli_base, "conversations", f"{cid}.db*")
        for f in glob.glob(pattern):
            try:
                os.remove(f)
            except Exception:
                pass
    except Exception as e:
        logger.debug("Failed to remove cid %s files: %s", cid, e)

    try:
        meta_path = os.path.join(cli_base, "cache", "conversation_metadata.json")
        with _metadata_lock:
            if os.path.exists(meta_path):
                with open(meta_path, "r") as f:
                    d = json.load(f)
                convs = d.get("conversations", {})
                if cid in convs:
                    del convs[cid]
                    meta_dir = os.path.dirname(meta_path)
                    tmp_name: Optional[str] = None
                    try:
                        with tempfile.NamedTemporaryFile("w", dir=meta_dir, delete=False) as tf:
                            tmp_name = tf.name
                            json.dump(d, tf, indent=2)
                        os.replace(tmp_name, meta_path)
                    except Exception:
                        if tmp_name and os.path.exists(tmp_name):
                            os.remove(tmp_name)
                        raise
    except Exception:
        pass
    try:
        brain_dir = os.path.join(cli_base, "brain", cid)
        if os.path.isdir(brain_dir):
            shutil.rmtree(brain_dir, ignore_errors=True)
    except Exception:
        pass
