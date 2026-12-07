"""Bridge session persistence, per-session locking, and artifact cleanup.

Manages:
- `load_session_map()` / `save_session_map_async()`: Atomic JSON persistence of session-to-conversation mappings.
- `_get_session_lock(session_key)`: Per-session asyncio.Lock to serialize concurrent turns.
- `purge_conversation_artifacts(cid)`: Cleans up temporary/ephemeral agy CLI conversation files and DB entries.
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
from typing import Dict

logger = logging.getLogger("antigravity.bridge.sessions")

SESSION_FILE = os.path.expanduser(
    os.environ.get("AGY_BRIDGE_SESSION_FILE", "~/.antigravity/bridge_sessions.json")
)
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
    try:
        os.makedirs(os.path.dirname(SESSION_FILE), exist_ok=True)
        dir_name = os.path.dirname(SESSION_FILE)
        with tempfile.NamedTemporaryFile("w", dir=dir_name, delete=False) as tf:
            json.dump(m, tf, indent=2)
            temp_name = tf.name
        os.replace(temp_name, SESSION_FILE)
    except Exception as e:
        logger.warning("Failed to save session map: %s", e)


async def save_session_map_async(m: Dict[str, str]):
    """Persist the session map off the event loop under _session_lock."""
    async with _session_lock:
        await asyncio.to_thread(save_session_map, m)


_session_map: Dict[str, str] = load_session_map()
_system_hashes: Dict[str, str] = {}
_session_locks: Dict[str, asyncio.Lock] = {}


def _get_session_lock(session_key: str) -> asyncio.Lock:
    """Return (or create) the asyncio.Lock for a given session key."""
    lock = _session_locks.get(session_key)
    if lock is None:
        lock = asyncio.Lock()
        _session_locks[session_key] = lock
    return lock


def purge_conversation_artifacts(cid: str):
    """Purge temporary bridge conversation from agy's database and storage to keep CLI list clean."""
    if not cid:
        return
    try:
        db_path = os.path.expanduser("~/.gemini/antigravity-cli/conversation_summaries.db")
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
        pattern = os.path.expanduser(f"~/.gemini/antigravity-cli/conversations/{cid}.db*")
        for f in glob.glob(pattern):
            try:
                os.remove(f)
            except Exception:
                pass
    except Exception as e:
        logger.debug("Failed to remove cid %s files: %s", cid, e)

    try:
        meta_path = os.path.expanduser("~/.gemini/antigravity-cli/cache/conversation_metadata.json")
        if os.path.exists(meta_path):
            with open(meta_path, "r") as f:
                d = json.load(f)
            convs = d.get("conversations", {})
            if cid in convs:
                del convs[cid]
                with open(meta_path, "w") as f:
                    json.dump(d, f, indent=2)
    except Exception:
        pass
    try:
        brain_dir = os.path.expanduser(f"~/.gemini/antigravity-cli/brain/{cid}")
        if os.path.isdir(brain_dir):
            shutil.rmtree(brain_dir, ignore_errors=True)
    except Exception:
        pass
