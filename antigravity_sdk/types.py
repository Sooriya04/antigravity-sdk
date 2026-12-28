from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


DEFAULT_MODELS: tuple[str, ...] = (
    "gemini-helium-high",
    "gemini-helium-medium",
    "gemini-helium-low",
    "gemini-4-hydrogen-high",
    "gemini-4-hydrogen-medium",
    "gemini-4-hydrogen-low",
)


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    cache_read_tokens: int = 0
    total_tokens: int = 0

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "Usage":
        if not data:
            return cls()
        return cls(
            input_tokens=data.get("input_tokens", 0),
            output_tokens=data.get("output_tokens", 0),
            thinking_tokens=data.get("thinking_tokens", 0),
            cache_read_tokens=data.get("cache_read_tokens", 0),
            total_tokens=data.get("total_tokens", 0),
        )


@dataclass
class ToolCall:
    name: str
    parameters: Dict[str, Any] = field(default_factory=dict)
    output: Optional[str] = None
    duration_seconds: float = 0.0


@dataclass
class Event:
    event_type: str
    conversation_id: Optional[str] = None
    raw: Dict[str, Any] = field(default_factory=dict)


@dataclass
class InitEvent(Event):
    cwd: str = ""
    tools: List[str] = field(default_factory=list)
    permission_mode: str = ""


@dataclass
class TextDeltaEvent(Event):
    text: str = ""
    step_index: int = 0


@dataclass
class ToolCallEvent(Event):
    tool_name: str = ""
    parameters: Dict[str, Any] = field(default_factory=dict)
    step_index: int = 0


@dataclass
class ToolResultEvent(Event):
    tool_name: str = ""
    output: str = ""
    duration_seconds: float = 0.0
    step_index: int = 0


@dataclass
class ResultEvent(Event):
    status: str = "SUCCESS"
    response: str = ""
    duration_seconds: float = 0.0
    num_turns: int = 1
    usage: Usage = field(default_factory=Usage)


@dataclass
class ChatResponse:
    text: str
    conversation_id: str
    usage: Usage = field(default_factory=Usage)
    duration_seconds: float = 0.0
    tool_calls: List[ToolCall] = field(default_factory=list)
    status: str = "SUCCESS"


def record_tool_event(tool_calls_map: Dict[int, ToolCall], event: Event) -> None:
    """Aggregate ToolCallEvent / ToolResultEvent into `tool_calls_map` keyed by step_index."""
    if isinstance(event, ToolCallEvent):
        tool_calls_map[event.step_index] = ToolCall(
            name=event.tool_name,
            parameters=event.parameters,
        )
    elif isinstance(event, ToolResultEvent):
        if event.step_index in tool_calls_map:
            tool_calls_map[event.step_index].output = event.output
            tool_calls_map[event.step_index].duration_seconds = event.duration_seconds
        else:
            tool_calls_map[event.step_index] = ToolCall(
                name=event.tool_name,
                output=event.output,
                duration_seconds=event.duration_seconds,
            )
