"""Stateful multi-turn conversation wrappers (`Conversation` and `AsyncConversation`).

Tracks `conversation_id`, message `history`, `cumulative_usage`, and `tool_calls` across turns.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Generator, List, Optional

from .errors import classify_result_error
from .types import (
    ChatResponse,
    Event,
    ResultEvent,
    TextDeltaEvent,
    ToolCall,
    ToolCallEvent,
    ToolResultEvent,
    Usage,
    record_tool_event,
)

if TYPE_CHECKING:
    from .client import Antigravity, AsyncAntigravity


def _add_usage(target: Usage, delta: Usage) -> None:
    target.input_tokens += delta.input_tokens
    target.output_tokens += delta.output_tokens
    target.thinking_tokens += delta.thinking_tokens
    target.cache_read_tokens += delta.cache_read_tokens
    target.total_tokens += delta.total_tokens


class _ConversationStateMixin:
    """Shared state tracking for sync and async conversations."""

    def _init_state(
        self,
        conversation_id: Optional[str],
        model: Optional[str],
        cwd: Optional[str],
    ) -> None:
        self.conversation_id = conversation_id
        self.model = model
        self.cwd = cwd
        self.history: List[Dict[str, Any]] = []
        self.cumulative_usage = Usage()
        self.tool_calls: List[ToolCall] = []
        self._cid_last_usage: Dict[str, Usage] = {}

    def _add_turn_usage(self, cid: Optional[str], usage: Usage) -> None:
        if not cid:
            _add_usage(self.cumulative_usage, usage)
            return
        prev = self._cid_last_usage.get(cid)
        self._cid_last_usage[cid] = usage
        if (
            prev is not None
            and usage.input_tokens >= prev.input_tokens
            and usage.output_tokens >= prev.output_tokens
            and usage.thinking_tokens >= prev.thinking_tokens
            and usage.cache_read_tokens >= prev.cache_read_tokens
            and usage.total_tokens >= prev.total_tokens
        ):
            delta = Usage(
                input_tokens=usage.input_tokens - prev.input_tokens,
                output_tokens=usage.output_tokens - prev.output_tokens,
                thinking_tokens=usage.thinking_tokens - prev.thinking_tokens,
                cache_read_tokens=usage.cache_read_tokens - prev.cache_read_tokens,
                total_tokens=usage.total_tokens - prev.total_tokens,
            )
        else:
            delta = usage
        _add_usage(self.cumulative_usage, delta)

    def _record_chat_turn(self, message: str, response: ChatResponse) -> None:
        if response.conversation_id:
            self.conversation_id = response.conversation_id
        self.history.append({"role": "user", "content": message})
        self.history.append({"role": "assistant", "content": response.text})
        self.tool_calls.extend(response.tool_calls)
        self._add_turn_usage(self.conversation_id or response.conversation_id or None, response.usage)

    def _handle_stream_event(
        self,
        event: Event,
        collected: List[str],
        turn_tools: Dict[int, ToolCall],
        pending_cid: Optional[List[Optional[str]]] = None,
    ) -> Optional[str]:
        if event.conversation_id and pending_cid is not None and not pending_cid[0]:
            pending_cid[0] = event.conversation_id
        if isinstance(event, TextDeltaEvent):
            collected.append(event.text)
            return event.text
        if isinstance(event, (ToolCallEvent, ToolResultEvent)):
            record_tool_event(turn_tools, event)
        elif isinstance(event, ResultEvent):
            event_cid = event.conversation_id or (pending_cid[0] if pending_cid else None) or self.conversation_id
            if event.status and event.status.upper() != "SUCCESS":
                raise classify_result_error(
                    event.status,
                    response="".join(collected) or event.response,
                    raw=event.raw,
                    conversation_id=event_cid,
                )
            if not self.conversation_id and event_cid:
                self.conversation_id = event_cid
            self._add_turn_usage(self.conversation_id or event_cid, event.usage)
            if not collected and event.response:
                collected.append(event.response)
                return event.response
        return None

    def _finalize_stream_turn(
        self,
        message: str,
        collected: List[str],
        turn_tools: Dict[int, ToolCall],
        pending_cid: Optional[List[Optional[str]]] = None,
    ) -> None:
        if not self.conversation_id and pending_cid and pending_cid[0]:
            self.conversation_id = pending_cid[0]
        self.history.append({"role": "user", "content": message})
        self.history.append({"role": "assistant", "content": "".join(collected)})
        self.tool_calls.extend(turn_tools.values())


class Conversation(_ConversationStateMixin):
    """Synchronous conversation session wrapping a persistent Antigravity conversation thread."""

    def __init__(
        self,
        client: "Antigravity",
        conversation_id: Optional[str] = None,
        model: Optional[str] = None,
        cwd: Optional[str] = None,
    ):
        self.client = client
        self._init_state(conversation_id, model, cwd)

    def say(self, message: str, effort: Optional[str] = None) -> ChatResponse:
        """Send a prompt turn to this conversation session."""
        response = self.client.chat(
            prompt=message,
            conversation_id=self.conversation_id,
            model=self.model,
            cwd=self.cwd,
            effort=effort,
        )
        self._record_chat_turn(message, response)
        return response

    def stream(self, message: str, effort: Optional[str] = None) -> Generator[str, None, None]:
        """Stream tokens for a prompt turn in this conversation session."""
        collected: List[str] = []
        turn_tools: Dict[int, ToolCall] = {}
        pending_cid: List[Optional[str]] = [None]
        for event in self.client.stream_events(
            prompt=message,
            conversation_id=self.conversation_id,
            model=self.model,
            cwd=self.cwd,
            effort=effort,
        ):
            chunk = self._handle_stream_event(event, collected, turn_tools, pending_cid)
            if chunk is not None:
                yield chunk
        self._finalize_stream_turn(message, collected, turn_tools, pending_cid)


class AsyncConversation(_ConversationStateMixin):
    """Asynchronous conversation session wrapping a persistent Antigravity conversation thread."""

    def __init__(
        self,
        client: "AsyncAntigravity",
        conversation_id: Optional[str] = None,
        model: Optional[str] = None,
        cwd: Optional[str] = None,
    ):
        self.client = client
        self._init_state(conversation_id, model, cwd)

    async def say(self, message: str, effort: Optional[str] = None) -> ChatResponse:
        """Send a prompt turn asynchronously to this conversation session."""
        response = await self.client.chat(
            prompt=message,
            conversation_id=self.conversation_id,
            model=self.model,
            cwd=self.cwd,
            effort=effort,
        )
        self._record_chat_turn(message, response)
        return response

    async def stream(self, message: str, effort: Optional[str] = None):
        """Stream tokens asynchronously for a prompt turn in this conversation session."""
        collected: List[str] = []
        turn_tools: Dict[int, ToolCall] = {}
        pending_cid: List[Optional[str]] = [None]
        async for event in self.client.stream_events(
            prompt=message,
            conversation_id=self.conversation_id,
            model=self.model,
            cwd=self.cwd,
            effort=effort,
        ):
            chunk = self._handle_stream_event(event, collected, turn_tools, pending_cid)
            if chunk is not None:
                yield chunk
        self._finalize_stream_turn(message, collected, turn_tools, pending_cid)
