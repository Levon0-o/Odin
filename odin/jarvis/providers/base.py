"""Provider-neutral contracts adapted from NEXUS JARVIS.

ODIN intentionally ships only its own local checkpoint provider. This interface
keeps the chat/session layer independent of inference implementation without
adding cloud, Ollama, or other model-provider integrations.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

_ALLOWED_ROLES = {"system", "user", "assistant"}


class AIProviderError(RuntimeError):
    """Safe-to-display inference-provider error."""


@dataclass(frozen=True, slots=True)
class AIMessage:
    role: str
    content: str

    def __post_init__(self) -> None:
        if self.role not in _ALLOWED_ROLES:
            raise ValueError(f"Unsupported message role: {self.role}")
        if not isinstance(self.content, str) or not self.content.strip():
            raise ValueError("Message content cannot be empty.")


@dataclass(frozen=True, slots=True)
class AIReply:
    provider: str
    model: str
    content: str


class AIProvider(ABC):
    """Minimal async completion contract with a safe streaming fallback."""

    name: str

    @abstractmethod
    async def complete(
        self,
        messages: Sequence[AIMessage],
        *,
        timeout: float = 60.0,
    ) -> AIReply:
        """Generate one response from a bounded conversation."""
        raise NotImplementedError

    async def stream(
        self,
        messages: Sequence[AIMessage],
        *,
        timeout: float = 60.0,
        on_delta: Callable[[str], Any] | None = None,
    ) -> AIReply:
        """Compatibility stream for backends without token-level generation."""
        reply = await self.complete(messages, timeout=timeout)
        if on_delta and reply.content:
            on_delta(reply.content)
        return reply


def serialize_messages(messages: Sequence[AIMessage]) -> list[dict[str, str]]:
    """Return a validated role/content representation for adapters and tests."""
    if not messages:
        raise ValueError("At least one message is required.")
    if any(not isinstance(message, AIMessage) for message in messages):
        raise TypeError("All messages must be AIMessage instances.")
    return [{"role": message.role, "content": message.content} for message in messages]
