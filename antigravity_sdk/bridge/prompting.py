"""Prompt extraction, image attachment decoding, and session-key resolution.

Use case:
Converts OpenAI chat completion requests into agy prompts and resolves session affinity.

Functions:
- resolve_session_key(): Derives the session key without mutating session state.
- extract_prompt_and_conversation(): Builds the prompt and rotates context when needed.
- extract_content_with_images(): Decodes base64 images into a temp directory safely.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import os
import re
import shutil
import tempfile
import uuid
from typing import Any, Dict, List, Optional

from fastapi import HTTPException

from ..errors import UnsupportedParameterError
from .models import ChatCompletionRequest
from .sessions import _session_history_hashes, _session_map, _system_hashes

_KNOWN_MODEL_PREFIXES = ("antigravity-bridge/", "antigravity/", "ag/")
_MODEL_ALIASES = {
    "auto": "gemini-4-hydrogen-high",
}
_UNSUPPORTED_PARAMETERS = (
    "temperature",
    "max_tokens",
    "max_completion_tokens",
    "top_p",
    "stop",
    "n",
    "seed",
    "presence_penalty",
    "frequency_penalty",
    "response_format",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
)

_DATA_IMAGE_RE = re.compile(
    r"^data:image/(png|jpeg|jpg|webp|gif);base64,(.+)$",
    re.IGNORECASE | re.DOTALL,
)
_MAX_IMAGE_BYTES = 20 * 1024 * 1024


def cleanup_image_dir(image_dir_holder: Optional[List[str]]) -> None:
    """Remove any temporary image directory tracked in `image_dir_holder`."""
    if image_dir_holder:
        shutil.rmtree(image_dir_holder[0], ignore_errors=True)
        image_dir_holder.clear()


def validate_path_override(
    value: Optional[str],
    *,
    allow_env: str,
    allowlist_env: str,
    label: str,
) -> Optional[str]:
    """Validate an HTTP-supplied directory override against an opt-in env var and allowlist."""
    if value is None:
        return None
    if os.environ.get(allow_env, "").lower() not in ("1", "true", "yes"):
        raise HTTPException(status_code=403, detail=f"{label} override is not allowed")
    raw_list = [
        p.strip()
        for p in os.environ.get(allowlist_env, "").split(",")
        if p.strip()
    ]
    if not raw_list:
        raise HTTPException(status_code=403, detail=f"{label} override is not allowed (empty allowlist)")
    target = os.path.realpath(os.path.expanduser(value))
    for allowed in raw_list:
        root = os.path.realpath(os.path.expanduser(allowed))
        try:
            if os.path.commonpath([root, target]) == root:
                return value
        except ValueError:
            continue
    raise HTTPException(status_code=403, detail=f"{label} override is outside allowed paths")


def validate_request_parameters(req: ChatCompletionRequest) -> None:
    """Reject unsupported OpenAI parameters only when AGY_BRIDGE_STRICT_PARAMS is enabled.

    By default, standard OpenAI client parameters (such as ``tools``, ``temperature``,
    ``max_tokens``) are tolerated and ignored so agent clients like Hermes work out of
    the box.
    """
    if os.environ.get("AGY_BRIDGE_STRICT_PARAMS", "").lower() not in ("1", "true", "yes"):
        return
    for param in _UNSUPPORTED_PARAMETERS:
        val = getattr(req, param, None)
        if val is None:
            continue
        if param == "n" and val == 1:
            continue
        raise UnsupportedParameterError(
            f"Unsupported parameter: '{param}' is not supported by agy-bridge.",
            hint="Remove unsupported sampling/tool parameters and retry.",
        )


def clean_model_name(model_name: str, available_models: Optional[List[str]] = None) -> str:
    """Strip known bridge provider prefixes and resolve documented aliases."""
    cleaned = model_name.strip()
    for prefix in _KNOWN_MODEL_PREFIXES:
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix):]
            break
    if cleaned == "auto" and available_models:
        if "gemini-4-hydrogen-high" in available_models:
            return "gemini-4-hydrogen-high"
        return available_models[0]
    return _MODEL_ALIASES.get(cleaned, cleaned)


def extract_content_text(content: Any) -> str:
    """Extract plain text string from str or OpenAI content blocks list (pure, no disk I/O)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if item.get("type") == "text" and "text" in item:
                    parts.append(str(item["text"]))
                elif item.get("type") == "image_url":
                    parts.append("[Image]")
                elif "content" in item:
                    parts.append(str(item["content"]))
                else:
                    parts.append(str(item))
            else:
                parts.append(str(item))
        return " ".join(parts)
    return str(content) if content is not None else ""


def _decode_data_image_url(url: str) -> Optional[tuple[str, bytes]]:
    m = _DATA_IMAGE_RE.match(url.strip())
    if not m:
        return None
    ext = "jpg" if m.group(1).lower() == "jpeg" else m.group(1).lower()
    b64_data = m.group(2).strip()
    if len(b64_data) * 3 // 4 > _MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds 20 MB limit")
    try:
        raw = base64.b64decode(b64_data, validate=True)
    except (binascii.Error, ValueError):
        raise HTTPException(status_code=400, detail="Invalid base64 image data")
    return ext, raw


def validate_request_images(req: ChatCompletionRequest) -> None:
    """Validate base64 image payloads in `req.messages` without writing temp files."""
    for msg in req.messages:
        if not isinstance(msg.content, list):
            continue
        for item in msg.content:
            if isinstance(item, dict) and item.get("type") == "image_url":
                url = (item.get("image_url") or {}).get("url", "")
                _decode_data_image_url(url)


def extract_content_with_images(content: Any, image_dir_holder: List[str]) -> str:
    """Extract text and decode base64 image_url blocks into a per-request temp directory."""
    if not isinstance(content, list):
        return extract_content_text(content)

    parts = []
    try:
        for item in content:
            if isinstance(item, dict) and item.get("type") == "image_url":
                url = (item.get("image_url") or {}).get("url", "")
                decoded = _decode_data_image_url(url)
                if decoded is not None:
                    ext, raw = decoded
                    if not image_dir_holder:
                        image_dir_holder.append(tempfile.mkdtemp(prefix="agy_img_"))
                    img_path = os.path.join(image_dir_holder[0], f"img_{len(parts)}.{ext}")
                    with open(img_path, "wb") as f:
                        f.write(raw)
                    parts.append(f"[Attached image: {img_path}]")
                elif url.startswith(("http://", "https://")):
                    parts.append(f"[Image URL: {url}]")
                else:
                    parts.append("[Image]")
            else:
                parts.append(extract_content_text([item]) if isinstance(item, dict) else str(item))
    except BaseException:
        cleanup_image_dir(image_dir_holder)
        raise
    return " ".join(parts)


def is_ephemeral_request(req: ChatCompletionRequest) -> bool:
    """Detect one-off auxiliary requests like summarization or checkpoints that should not be saved."""
    for m in req.messages:
        content = extract_content_text(m.content)
        if any(w in content for w in [
            "summarization agent",
            "context checkpoint",
            "compress the following conversation",
            "summarize the dialogue",
        ]):
            return True
    return False


def _compute_system_hash(req: ChatCompletionRequest) -> str:
    system_prompts = [
        extract_content_text(m.content)
        for m in req.messages
        if m.role.lower() == "system"
    ]
    sys_text = "\n\n".join(system_prompts) if system_prompts else ""
    return hashlib.sha256(sys_text.encode("utf-8")).hexdigest() if sys_text else ""


def _compute_message_hashes(req: ChatCompletionRequest) -> List[str]:
    return [
        hashlib.sha256(
            f"{m.role.lower()}:{extract_content_text(m.content)}".encode("utf-8")
        ).hexdigest()
        for m in req.messages
    ]


def resolve_session_key(req: ChatCompletionRequest, headers: Dict[str, str]) -> str:
    """Resolve explicit session affinity or generate an isolated per-request key."""
    if not req.messages:
        raise HTTPException(status_code=400, detail="Messages array cannot be empty")

    explicit = (
        headers.get("x-conversation-id")
        or headers.get("x-session-id")
        or headers.get("session-id")
        or req.session_id
    )
    if explicit:
        return explicit

    return f"auto_{uuid.uuid4().hex[:16]}"


def extract_prompt_and_conversation(
    req: ChatCompletionRequest,
    headers: Dict[str, str],
    image_dir_holder: Optional[List[str]] = None,
    session_key: Optional[str] = None,
    effective_cwd: Optional[str] = None,
    effective_effort: Optional[str] = None,
    effective_home: Optional[str] = None,
    rotated_cid_holder: Optional[List[str]] = None,
) -> tuple[str, Optional[str], str, bool, str]:
    """Build the agy prompt and resolve/rotate session state.

    Note: When resuming an existing agy conversation (`target_conv_id` is set),
    only `req.messages[-1]` is forwarded; edits or truncations to earlier history
    are not replayed unless the system prompt, model, cwd, effort, or home changes.
    """
    resolved_key = session_key or resolve_session_key(req, headers)
    ephemeral = is_ephemeral_request(req) or resolved_key.startswith("auto_")
    sys_hash = _compute_system_hash(req)
    cwd_val = req.cwd if req.cwd is not None else (effective_cwd or "")
    effort_val = req.effort if req.effort is not None else (effective_effort or "")
    home_val = req.home if req.home is not None else (effective_home or "")
    context_hash = f"{sys_hash}|{clean_model_name(req.model)}|{cwd_val}|{effort_val}|{home_val}"

    if ephemeral:
        target_conv_id = None
    else:
        target_conv_id = _session_map.get(resolved_key)
        prev_hash = _system_hashes.get(resolved_key)
        prev_history = _session_history_hashes.get(resolved_key)
        current_history = _compute_message_hashes(req)
        history_diverged = False
        if prev_history:
            if len(current_history) > 1:
                if (
                    len(current_history) <= len(prev_history)
                    or current_history[: len(prev_history)] != prev_history
                ):
                    history_diverged = True
            elif len(current_history) == 1 and len(prev_history) == 1:
                if current_history[0] == prev_history[0]:
                    history_diverged = True

        if target_conv_id and ((prev_hash and prev_hash != context_hash) or history_diverged):
            if rotated_cid_holder is not None:
                rotated_cid_holder.append(target_conv_id)
            _session_map.pop(resolved_key, None)
            _system_hashes.pop(resolved_key, None)
            _session_history_hashes.pop(resolved_key, None)
            target_conv_id = None

    pending_sys_hash = ""
    try:
        if target_conv_id:
            last_msg = req.messages[-1]
            prompt = (
                extract_content_with_images(last_msg.content, image_dir_holder)
                if image_dir_holder is not None
                else extract_content_text(last_msg.content)
            )
        else:
            if not ephemeral:
                pending_sys_hash = context_hash
            if len(req.messages) == 1:
                prompt = (
                    extract_content_with_images(req.messages[0].content, image_dir_holder)
                    if image_dir_holder is not None
                    else extract_content_text(req.messages[0].content)
                )
            else:
                parts = []
                for msg in req.messages:
                    role = msg.role.capitalize()
                    content = (
                        extract_content_with_images(msg.content, image_dir_holder)
                        if image_dir_holder is not None
                        else extract_content_text(msg.content)
                    )
                    parts.append(f"{role}: {content}")
                prompt = "\n".join(parts)
    except BaseException:
        cleanup_image_dir(image_dir_holder)
        raise

    return prompt, target_conv_id, resolved_key, ephemeral, pending_sys_hash
