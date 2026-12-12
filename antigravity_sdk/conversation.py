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

    def _record_chat_turn(self, message: str, response: ChatResponse) -> None:
        if response.conversation_id:
            self.conversation_id = response.conversation_id
        self.history.append({"role": "user", "content": message})
        self.history.append({"role": "assistant", "content": response.text})
        self.tool_calls.extend(response.tool_calls)
        _add_usage(self.cumulative_usage, response.usage)

    def _handle_stream_event(
        self,
        event: Event,
        collected: List[str],
        turn_tools: Dict[int, ToolCall],
    ) -> Optional[str]:
        if event.conversation_id and not self.conversation_id:
            self.conversation_id = event.conversation_id
        if isinstance(event, TextDeltaEvent):
            collected.append(event.text)
            return event.text
        if isinstance(event, ToolCallEvent):
            turn_tools[event.step_index] = ToolCall(
                name=event.tool_name,
                parameters=event.parameters,
            )
        elif isinstance(event, ToolResultEvent):
            if event.step_index in turn_tools:
                turn_tools[event.step_index].output = event.output
                turn_tools[event.step_index].duration_seconds = event.duration_seconds
            else:
                turn_tools[event.step_index] = ToolCall(
                    name=event.tool_name,
                    output=event.output,
                    duration_seconds=event.duration_seconds,
                )
        elif isinstance(event, ResultEvent):
            if event.status and event.status.upper() != "SUCCESS":
                raise classify_result_error(
                    event.status,
                    response="".join(collected) or event.response,
                    raw=event.raw,
                    conversation_id=self.conversation_id,
                )
            _add_usage(self.cumulative_usage, event.usage)
            if not collected and event.response:
                collected.append(event.response)
                return event.response
        return None

    def _finalize_stream_turn(
        self,
        message: str,
        collected: List[str],
        turn_tools: Dict[int, ToolCall],
    ) -> None:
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
        for event in self.client.stream_events(
            prompt=message,
            conversation_id=self.conversation_id,
            model=self.model,
            cwd=self.cwd,
            effort=effort,
        ):
            chunk = self._handle_stream_event(event, collected, turn_tools)
            if chunk is not None:
                yield chunk
        self._finalize_stream_turn(message, collected, turn_tools)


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
        async for event in self.client.stream_events(
            prompt=message,
            conversation_id=self.conversation_id,
            model=self.model,
            cwd=self.cwd,
            effort=effort,
        ):
            chunk = self._handle_stream_event(event, collected, turn_tools)
            if chunk is not None:
                yield chunk
        self._finalize_stream_turn(message, collected, turn_tools)
