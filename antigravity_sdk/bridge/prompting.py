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
import json
import logging
import os
import re
import shutil
import tempfile
import uuid
from typing import Any, Dict, List, Optional

from fastapi import HTTPException

from ..errors import UnsupportedParameterError
from .models import ChatCompletionRequest, ChatMessage
from .sessions import _cid_turns, _cid_usage, _session_history_hashes, _session_map, _system_hashes, should_rotate_session

logger = logging.getLogger("antigravity.bridge.prompting")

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
_DEFAULT_MAX_PROMPT_CHARS = 180_000
_TOOL_CLIP_CHARS = 600
_TOOL_CLIP_SUFFIX = "\n[... tool output truncated ...]"


def _get_max_prompt_chars() -> int:
    raw = os.environ.get("AGY_BRIDGE_MAX_PROMPT_CHARS")
    if raw is None or not raw.strip():
        return _DEFAULT_MAX_PROMPT_CHARS
    try:
        return int(raw)
    except ValueError:
        logger.warning("Invalid AGY_BRIDGE_MAX_PROMPT_CHARS=%r, using default %d", raw, _DEFAULT_MAX_PROMPT_CHARS)
        return _DEFAULT_MAX_PROMPT_CHARS


def _omission_marker(count: int) -> str:
    word = "message" if count == 1 else "messages"
    return f"[... {count} earlier {word} omitted to fit prompt budget ...]"


def _trim_flattened_prompt(
    prefix_parts: List[str],
    messages: List[ChatMessage],
    formatted_msgs: List[str],
    session_key: str,
) -> str:
    """Join flattened prompt parts, clipping old tool outputs and dropping oldest history while pinning system + latest user ask."""
    full_prompt = "\n".join(prefix_parts + formatted_msgs)
    max_chars = _get_max_prompt_chars()
    if max_chars <= 0 or len(full_prompt) <= max_chars:
        return full_prompt

    lead_end = 0
    while lead_end < len(messages) - 1 and messages[lead_end].role.lower() == "system":
        lead_end += 1

    fixed_prefix = prefix_parts + formatted_msgs[:lead_end]
    body_msgs = messages[lead_end:]
    body_parts = list(formatted_msgs[lead_end:])

    # 1. Clip older role="tool" outputs first (oldest -> newest, preserving body_parts[-1] full).
    clipped_tools = 0
    total_chars = len(full_prompt)
    clip_limit = _TOOL_CLIP_CHARS + len(_TOOL_CLIP_SUFFIX)
    for i in range(len(body_parts) - 1):
        if total_chars <= max_chars:
            break
        if body_msgs[i].role.lower() == "tool" and len(body_parts[i]) > clip_limit:
            clipped = body_parts[i][:_TOOL_CLIP_CHARS] + _TOOL_CLIP_SUFFIX
            total_chars -= len(body_parts[i]) - len(clipped)
            body_parts[i] = clipped
            clipped_tools += 1

    if total_chars <= max_chars:
        trimmed = "\n".join(fixed_prefix + body_parts)
        logger.warning(
            "Trimmed flattened prompt for session %s: %d -> %d chars (clipped %d tool outputs, budget=%d)",
            session_key,
            len(full_prompt),
            len(trimmed),
            clipped_tools,
            max_chars,
        )
        return trimmed

    # 2. Pin the latest role="user" message (if before body_parts[-1]) and keep newest tail.
    last_user_idx: Optional[int] = None
    for i in range(len(body_msgs) - 1, -1, -1):
        if body_msgs[i].role.lower() == "user":
            last_user_idx = i
            break

    pin_user = last_user_idx is not None and last_user_idx < len(body_parts) - 1
    tail_start = (last_user_idx + 1) if pin_user else 0
    fixed_chars = sum(len(p) + 1 for p in fixed_prefix)
    if pin_user:
        assert last_user_idx is not None
        fixed_chars += len(body_parts[last_user_idx]) + 1
        if last_user_idx > 0:
            fixed_chars += len(_omission_marker(last_user_idx)) + 1

    tail_slice = body_parts[tail_start:]
    kept_tail = [tail_slice[-1]]
    tail_chars = len(tail_slice[-1])
    for i in range(len(tail_slice) - 2, -1, -1):
        candidate_tail_chars = tail_chars + 1 + len(tail_slice[i])
        dropped_in_slice = i
        marker_chars = (len(_omission_marker(dropped_in_slice)) + 1) if dropped_in_slice > 0 else 0
        if fixed_chars + marker_chars + candidate_tail_chars <= max_chars:
            kept_tail.append(tail_slice[i])
            tail_chars = candidate_tail_chars
        else:
            break

    kept_tail.reverse()
    mid_dropped = len(tail_slice) - len(kept_tail)

    # If pinned user ask + full tail_slice fit together, try pulling in messages before last_user_idx too.
    pre_kept: List[str] = []
    pre_dropped = 0
    if pin_user and mid_dropped == 0 and last_user_idx is not None and last_user_idx > 0:
        pre_slice = body_parts[:last_user_idx]
        used_chars = sum(len(p) + 1 for p in fixed_prefix) + len(body_parts[last_user_idx]) + 1 + tail_chars
        pre_chars = 0
        for i in range(len(pre_slice) - 1, -1, -1):
            candidate_pre = pre_chars + len(pre_slice[i]) + 1
            dropped_before = i
            marker_chars = (len(_omission_marker(dropped_before)) + 1) if dropped_before > 0 else 0
            if used_chars + marker_chars + candidate_pre <= max_chars:
                pre_kept.append(pre_slice[i])
                pre_chars = candidate_pre
            else:
                break
        pre_kept.reverse()
        pre_dropped = len(pre_slice) - len(pre_kept)
    elif pin_user and last_user_idx is not None:
        pre_dropped = last_user_idx

    total_dropped = pre_dropped + mid_dropped
    if total_dropped > 0 or clipped_tools > 0:
        out_parts = list(fixed_prefix)
        if pin_user and last_user_idx is not None:
            if pre_dropped > 0:
                out_parts.append(_omission_marker(pre_dropped))
            out_parts.extend(pre_kept)
            out_parts.append(body_parts[last_user_idx])
            if mid_dropped > 0:
                out_parts.append(_omission_marker(mid_dropped))
            out_parts.extend(kept_tail)
        else:
            if mid_dropped > 0:
                out_parts.append(_omission_marker(mid_dropped))
            out_parts.extend(kept_tail)
        trimmed = "\n".join(out_parts)
        word = "message" if total_dropped == 1 else "messages"
        logger.warning(
            "Trimmed flattened prompt for session %s: %d -> %d chars (dropped %d earlier %s, clipped %d tool outputs, budget=%d)",
            session_key,
            len(full_prompt),
            len(trimmed),
            total_dropped,
            word,
            clipped_tools,
            max_chars,
        )
        return trimmed

    logger.warning(
        "Flattened prompt for session %s exceeds budget (%d > %d chars) with no earlier messages to drop",
        session_key,
        len(full_prompt),
        max_chars,
    )
    return full_prompt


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


def _extract_image_url(item: Dict[str, Any]) -> str:
    img_obj = item.get("image_url")
    if not isinstance(img_obj, dict):
        raise HTTPException(status_code=400, detail="image_url must be an object with a string url")
    url = img_obj.get("url", "")
    if not isinstance(url, str):
        raise HTTPException(status_code=400, detail="image_url.url must be a string")
    return url


def validate_request_images(req: ChatCompletionRequest) -> None:
    """Validate base64 image payloads in `req.messages` without writing temp files."""
    for msg in req.messages:
        if not isinstance(msg.content, list):
            continue
        for item in msg.content:
            if isinstance(item, dict) and item.get("type") == "image_url":
                _decode_data_image_url(_extract_image_url(item))


def extract_content_with_images(content: Any, image_dir_holder: List[str]) -> str:
    """Extract text and decode base64 image_url blocks into a per-request temp directory."""
    if not isinstance(content, list):
        return extract_content_text(content)

    parts = []
    try:
        for item in content:
            if isinstance(item, dict) and item.get("type") == "image_url":
                url = _extract_image_url(item)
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


_TOOL_CALLS_TAG_RE = re.compile(r"<tool_calls>\s*(.*?)\s*</tool_calls>", re.DOTALL | re.IGNORECASE)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def format_tools_instruction(tools: Any, tool_choice: Any = None) -> str:
    """Build a compact system instruction exposing OpenAI tools for structured JSON calling."""
    if not tools or not isinstance(tools, list):
        return ""

    compact_tools: List[Dict[str, Any]] = []
    for t in tools:
        if not isinstance(t, dict):
            continue
        fn = t.get("function") if t.get("type") == "function" and isinstance(t.get("function"), dict) else t
        if not isinstance(fn, dict) or not fn.get("name"):
            continue
        desc = str(fn.get("description") or "").strip()
        if len(desc) > 200:
            desc = desc[:197] + "..."
        entry: Dict[str, Any] = {"name": fn["name"]}
        if desc:
            entry["description"] = desc
        if "parameters" in fn:
            entry["parameters"] = fn["parameters"]
        compact_tools.append(entry)

    if not compact_tools:
        return ""

    if tool_choice == "none":
        choice_rule = "Tool choice is 'none': do NOT call any tools; reply in plain text."
    elif tool_choice == "required":
        choice_rule = "Tool choice is 'required': you MUST emit at least one tool call."
    elif isinstance(tool_choice, dict) and isinstance(tool_choice.get("function"), dict) and tool_choice["function"].get("name"):
        forced = tool_choice["function"]["name"]
        choice_rule = f"Tool choice is forced: you MUST call the tool '{forced}'."
    else:
        choice_rule = "Call tools when needed; otherwise reply normally in plain text."

    tools_json = json.dumps(compact_tools, separators=(",", ":"), ensure_ascii=False)
    return (
        "[EXTERNAL TOOLS — IMPORTANT]\n"
        "Do NOT run your own internal shell, filesystem, or MCP tools on this turn.\n"
        f"{choice_rule}\n"
        "To call one or more external tools, respond ONLY with:\n"
        '<tool_calls>{"tool_calls":[{"name":"<tool_name>","arguments":{...}}]}</tool_calls>\n'
        f"Available tools: {tools_json}"
    )


def _format_message_text(msg: ChatMessage, image_dir_holder: Optional[List[str]] = None) -> str:
    content_text = (
        extract_content_with_images(msg.content, image_dir_holder)
        if image_dir_holder is not None
        else extract_content_text(msg.content)
    )
    role = msg.role.lower()
    if role == "assistant" and msg.tool_calls:
        calls_json = json.dumps(msg.tool_calls, separators=(",", ":"), ensure_ascii=False)
        if content_text:
            return f"Assistant: {content_text}\nAssistant tool_calls: {calls_json}"
        return f"Assistant tool_calls: {calls_json}"
    if role == "tool":
        meta_parts = []
        if msg.tool_call_id:
            meta_parts.append(f"id={msg.tool_call_id}")
        if msg.name:
            meta_parts.append(f"name={msg.name}")
        meta = f" ({', '.join(meta_parts)})" if meta_parts else ""
        return f"Tool result{meta}: {content_text}"
    return f"{msg.role.capitalize()}: {content_text}"


def _normalize_tool_calls_payload(data: Any) -> Optional[List[Dict[str, Any]]]:
    raw_calls = None
    if isinstance(data, dict) and isinstance(data.get("tool_calls"), list):
        raw_calls = data["tool_calls"]
    elif isinstance(data, list):
        raw_calls = data
    if not raw_calls:
        return None

    normalized: List[Dict[str, Any]] = []
    for item in raw_calls:
        if not isinstance(item, dict):
            continue
        fn = item.get("function") if isinstance(item.get("function"), dict) else item
        name = fn.get("name")
        if not name or not isinstance(name, str):
            continue
        raw_args = fn.get("arguments", {})
        if isinstance(raw_args, str):
            arguments = raw_args
        else:
            arguments = json.dumps(raw_args if raw_args is not None else {}, ensure_ascii=False)
        call_id = item.get("id") if isinstance(item.get("id"), str) and item.get("id") else f"call_{uuid.uuid4().hex[:12]}"
        normalized.append({
            "id": call_id,
            "type": "function",
            "function": {"name": name, "arguments": arguments},
        })
    return normalized or None


def parse_tool_calls(text: str) -> Optional[List[Dict[str, Any]]]:
    """Parse structured `<tool_calls>...</tool_calls>` JSON output into OpenAI tool_calls."""
    if not text:
        return None
    candidates: List[str] = []
    m = _TOOL_CALLS_TAG_RE.search(text)
    if m:
        candidates.append(m.group(1).strip())
    for fm in _JSON_FENCE_RE.finditer(text):
        candidates.append(fm.group(1).strip())
    stripped = text.strip()
    if stripped.startswith("{") and '"tool_calls"' in stripped:
        candidates.append(stripped)

    for raw in candidates:
        try:
            data = json.loads(raw)
        except (json.JSONDecodeError, ValueError):
            continue
        calls = _normalize_tool_calls_payload(data)
        if calls:
            return calls
    return None


def _compute_message_hashes(req: ChatCompletionRequest) -> List[str]:
    return [
        hashlib.sha256(
            f"{m.role.lower()}:{extract_content_text(m.content)}:{json.dumps(m.tool_calls, sort_keys=True) if m.tool_calls else ''}:{m.tool_call_id or ''}".encode("utf-8")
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
    resolved_model: Optional[str] = None,
) -> tuple[str, Optional[str], str, bool, str]:
    """Build the agy prompt and resolve/rotate session state.

    Note: When resuming an existing agy conversation (`target_conv_id` is set),
    only `req.messages[-1]` is forwarded; edits or truncations to earlier history
    are not replayed unless the system prompt, model, cwd, effort, or home changes.
    """
    resolved_key = session_key or resolve_session_key(req, headers)
    has_tools = bool(req.tools)
    ephemeral = has_tools or is_ephemeral_request(req) or resolved_key.startswith("auto_")
    sys_hash = _compute_system_hash(req)
    model_val = resolved_model or clean_model_name(req.model)
    cwd_val = req.cwd if req.cwd is not None else (effective_cwd or "")
    effort_val = req.effort if req.effort is not None else (effective_effort or "")
    home_val = req.home if req.home is not None else (effective_home or "")
    context_hash = f"{sys_hash}|{model_val}|{cwd_val}|{effort_val}|{home_val}"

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

        over_limit = should_rotate_session(target_conv_id)
        if target_conv_id and ((prev_hash and prev_hash != context_hash) or history_diverged or over_limit):
            if rotated_cid_holder is not None:
                rotated_cid_holder.append(target_conv_id)
            _session_map.pop(resolved_key, None)
            _system_hashes.pop(resolved_key, None)
            _session_history_hashes.pop(resolved_key, None)
            _cid_usage.pop(target_conv_id, None)
            _cid_turns.pop(target_conv_id, None)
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
            parts: List[str] = []
            if has_tools:
                tools_block = format_tools_instruction(req.tools, req.tool_choice)
                if tools_block:
                    parts.append(tools_block)
            if len(req.messages) == 1 and not parts:
                prompt = (
                    extract_content_with_images(req.messages[0].content, image_dir_holder)
                    if image_dir_holder is not None
                    else extract_content_text(req.messages[0].content)
                )
            else:
                formatted_msgs = [_format_message_text(msg, image_dir_holder) for msg in req.messages]
                prompt = _trim_flattened_prompt(parts, req.messages, formatted_msgs, resolved_key)
    except BaseException:
        cleanup_image_dir(image_dir_holder)
        raise

    return prompt, target_conv_id, resolved_key, ephemeral, pending_sys_hash
