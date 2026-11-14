from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Generator, List, Optional
import uuid

from .types import ChatResponse, Event, ToolCall, Usage

if TYPE_CHECKING:
    from .client import Antigravity, AsyncAntigravity


class Conversation:
    """Synchronous conversation session wrapping a persistent Antigravity conversation thread."""

    def __init__(
        self,
        client: "Antigravity",
        conversation_id: Optional[str] = None,
        model: Optional[str] = None,
        cwd: Optional[str] = None,
    ):
        self.client = client
        self.conversation_id = conversation_id or str(uuid.uuid4())
        self.model = model
        self.cwd = cwd
        self.history: List[Dict[str, Any]] = []
        self.cumulative_usage = Usage()
        self.tool_calls: List[ToolCall] = []

    def say(self, message: str, effort: Optional[str] = None) -> ChatResponse:
        """Send a prompt turn to this conversation session."""
        self.history.append({"role": "user", "content": message})
        response = self.client.chat(
            prompt=message,
            conversation_id=self.conversation_id,
            model=self.model,
            cwd=self.cwd,
            effort=effort,
        )
        if response.conversation_id:
            self.conversation_id = response.conversation_id

        self.history.append({"role": "assistant", "content": response.text})
        self.tool_calls.extend(response.tool_calls)

        self.cumulative_usage.input_tokens += response.usage.input_tokens
        self.cumulative_usage.output_tokens += response.usage.output_tokens
        self.cumulative_usage.thinking_tokens += response.usage.thinking_tokens
        self.cumulative_usage.total_tokens += response.usage.total_tokens

        return response

    def stream(self, message: str, effort: Optional[str] = None) -> Generator[str, None, None]:
        """Stream tokens for a prompt turn in this conversation session."""
        self.history.append({"role": "user", "content": message})
        collected = []
        for token in self.client.stream(
            prompt=message,
            conversation_id=self.conversation_id,
            model=self.model,
            cwd=self.cwd,
            effort=effort,
        ):
            collected.append(token)
            yield token
        self.history.append({"role": "assistant", "content": "".join(collected)})


class AsyncConversation:
    """Asynchronous conversation session wrapping a persistent Antigravity conversation thread."""

    def __init__(
        self,
        client: "AsyncAntigravity",
        conversation_id: Optional[str] = None,
        model: Optional[str] = None,
        cwd: Optional[str] = None,
    ):
        self.client = client
        self.conversation_id = conversation_id or str(uuid.uuid4())
        self.model = model
        self.cwd = cwd
        self.history: List[Dict[str, Any]] = []
        self.cumulative_usage = Usage()
        self.tool_calls: List[ToolCall] = []

    async def say(self, message: str, effort: Optional[str] = None) -> ChatResponse:
        """Send a prompt turn asynchronously to this conversation session."""
        self.history.append({"role": "user", "content": message})
        response = await self.client.chat(
            prompt=message,
            conversation_id=self.conversation_id,
            model=self.model,
            cwd=self.cwd,
            effort=effort,
        )
        if response.conversation_id:
            self.conversation_id = response.conversation_id

        self.history.append({"role": "assistant", "content": response.text})
        self.tool_calls.extend(response.tool_calls)

        self.cumulative_usage.input_tokens += response.usage.input_tokens
        self.cumulative_usage.output_tokens += response.usage.output_tokens
        self.cumulative_usage.thinking_tokens += response.usage.thinking_tokens
        self.cumulative_usage.total_tokens += response.usage.total_tokens

        return response

    async def stream(self, message: str, effort: Optional[str] = None):
        """Stream tokens asynchronously for a prompt turn in this conversation session."""
        self.history.append({"role": "user", "content": message})
        collected = []
        async for token in self.client.stream(
            prompt=message,
            conversation_id=self.conversation_id,
            model=self.model,
            cwd=self.cwd,
            effort=effort,
        ):
            collected.append(token)
            yield token
        self.history.append({"role": "assistant", "content": "".join(collected)})
