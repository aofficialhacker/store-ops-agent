"""Provider-neutral message and tool types. The loop only ever sees these.

A provider adapter (gemini.py today; openai.py / anthropic.py would sit next to it) converts
them to and from its SDK. Anything a provider needs echoed back on the next turn (for
example Gemini's thought signatures) rides along opaquely in `ToolCall.meta` / `Message.meta`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Protocol

Role = Literal["user", "assistant", "tool"]


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema of the tool's input


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict[str, Any]
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class Message:
    role: Role
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)  # assistant only
    tool_call_id: str = ""  # tool only
    tool_name: str = ""  # tool only
    result: dict[str, Any] | None = None  # tool only: what the tool returned
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Message:
        calls = [ToolCall(**c) for c in d.get("tool_calls", [])]
        return cls(**{**d, "tool_calls": calls})


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass
class ModelReply:
    message: Message  # role "assistant": text and/or tool calls
    usage: Usage


class ModelClient(Protocol):
    name: str

    def complete(self, system: str, messages: list[Message], tools: list[ToolSpec]) -> ModelReply:
        """One model turn. Must not execute tools; it only returns what the model asked for."""
        ...
