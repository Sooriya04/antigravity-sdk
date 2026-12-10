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
from typing import Any, Dict, List, Optional

from fastapi import HTTPException

from .models import ChatCompletionRequest
from .sessions import _session_map, _system_hashes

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


def clean_model_name(model_name: str) -> str:
    """Strip provider prefixes such as 'antigravity-bridge/', 'antigravity/', or 'ag/'."""
    cleaned = model_name
    if "/" in cleaned:
        cleaned = cleaned.split("/")[-1]
    if cleaned in ("auto", "default", "standard"):
        return "gemini-4-hydrogen-high"
    return cleaned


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


def extract_content_with_images(content: Any, image_dir_holder: List[str]) -> str:
    """Extract text and decode base64 image_url blocks into a per-request temp directory."""
    if not isinstance(content, list):
        return extract_content_text(content)

    parts = []
    try:
        for item in content:
            if isinstance(item, dict) and item.get("type") == "image_url":
                url = (item.get("image_url") or {}).get("url", "")
                m = _DATA_IMAGE_RE.match(url.strip())
                if m:
                    ext = "jpg" if m.group(1).lower() == "jpeg" else m.group(1).lower()
                    b64_data = m.group(2).strip()
                    if len(b64_data) * 3 // 4 > _MAX_IMAGE_BYTES:
                        raise HTTPException(status_code=413, detail="Image exceeds 20 MB limit")
                    try:
                        raw = base64.b64decode(b64_data, validate=True)
                    except (binascii.Error, ValueError):
                        raise HTTPException(status_code=400, detail="Invalid base64 image data")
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


def resolve_session_key(req: ChatCompletionRequest, headers: Dict[str, str]) -> str:
    """Resolve the session affinity key without mutating session state or writing temp files."""
    if not req.messages:
        raise HTTPException(status_code=400, detail="Messages array cannot be empty")

    explicit = (
        headers.get("x-conversation-id")
        or headers.get("x-session-id")
        or headers.get("session-id")
        or req.session_id
        or req.prompt_cache_key
        or req.user
    )
    if explicit:
        return explicit

    sys_hash = _compute_system_hash(req)
    first_user_text = next(
        (extract_content_text(m.content) for m in req.messages if m.role.lower() == "user"),
        "",
    )
    first_user_hash = hashlib.sha256(first_user_text.encode("utf-8")).hexdigest() if first_user_text else ""
    return f"auto_{hashlib.sha256(f'{sys_hash}:{first_user_hash}'.encode('utf-8')).hexdigest()[:16]}"


def extract_prompt_and_conversation(
    req: ChatCompletionRequest,
    headers: Dict[str, str],
    image_dir_holder: Optional[List[str]] = None,
) -> tuple[str, Optional[str], str, bool, str]:
    """Determine the prompt string, target conversation ID, session key, ephemeral flag, and pending system hash."""
    session_key = resolve_session_key(req, headers)
    ephemeral = is_ephemeral_request(req)
    sys_hash = _compute_system_hash(req)
    context_hash = f"{sys_hash}|{clean_model_name(req.model)}|{req.cwd or ''}"

    if ephemeral:
        target_conv_id = None
    else:
        target_conv_id = _session_map.get(session_key)
        prev_hash = _system_hashes.get(session_key)
        if target_conv_id and prev_hash and prev_hash != context_hash:
            _session_map.pop(session_key, None)
            _system_hashes.pop(session_key, None)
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
            if not ephemeral and sys_hash:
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

    return prompt, target_conv_id, session_key, ephemeral, pending_sys_hash
