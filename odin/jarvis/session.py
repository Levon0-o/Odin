"""Conversation orchestration for the ODIN JARVIS interface.

The session owns bounded in-memory context and optionally persists it through
ODIN's existing local ConversationStore. Persistence is opt-in and never
created implicitly.
"""
from __future__ import annotations

import math
from typing import Any

from odin.jarvis.providers.base import AIMessage, AIProvider, AIReply


class JarvisConversation:
    """A bounded conversation around an injected ODIN-compatible provider."""

    def __init__(
        self,
        provider: AIProvider,
        *,
        history_limit: int = 40,
        store: Any | None = None,
        conversation_id: int | None = None,
    ) -> None:
        if not callable(getattr(provider, "complete", None)):
            raise TypeError("provider must expose an async complete method.")
        if isinstance(history_limit, bool) or not isinstance(history_limit, int):
            raise TypeError("history_limit must be an integer.")
        if history_limit < 2:
            raise ValueError("history_limit must be at least 2 messages.")
        if conversation_id is not None and store is None:
            raise ValueError("conversation_id requires a conversation store.")

        self.provider = provider
        self.history_limit = history_limit
        self._history: list[AIMessage] = []
        self._store = store
        self._conversation_id: int | None = None

        if store is not None:
            if conversation_id is None:
                self._conversation_id = store.create_conversation()
            else:
                if not store.conversation_exists(conversation_id):
                    raise KeyError(f"Conversation {conversation_id} does not exist.")
                self._conversation_id = int(conversation_id)
                self._history = [
                    AIMessage(item["role"], item["content"])
                    for item in store.load_messages(
                        self._conversation_id,
                        limit=self.history_limit,
                    )
                ]

    @property
    def history(self) -> tuple[AIMessage, ...]:
        """Return an immutable snapshot of the current in-memory context."""
        return tuple(self._history)

    @property
    def conversation_id(self) -> int | None:
        """Return the active saved conversation ID, or None when memory is off."""
        return self._conversation_id

    @property
    def memory_enabled(self) -> bool:
        return self._store is not None

    async def send(self, content: str, *, timeout: float = 60.0) -> AIReply:
        """Generate one response and append the pair only after success."""
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Message cannot be empty.")
        if not math.isfinite(float(timeout)) or timeout <= 0:
            raise ValueError("timeout must be a finite positive number.")

        user_message = AIMessage("user", content.strip())
        request = (*self._history, user_message)
        reply = await self.provider.complete(request, timeout=float(timeout))
        if not isinstance(reply, AIReply):
            raise TypeError("Provider complete() must return an AIReply.")
        if not isinstance(reply.content, str) or not reply.content.strip():
            raise ValueError("Provider returned an empty response.")

        assistant_message = AIMessage("assistant", reply.content.strip())
        if self._store is not None:
            self._store.append_message(
                self._conversation_id, "user", user_message.content
            )
            self._store.append_message(
                self._conversation_id, "assistant", assistant_message.content
            )

        self._history.extend((user_message, assistant_message))
        if len(self._history) > self.history_limit:
            del self._history[: len(self._history) - self.history_limit]
        return reply

    def enable_memory(self, store: Any) -> int:
        """Opt in to local persistence, including the current session context."""
        if self._store is not None:
            raise RuntimeError("Local conversation memory is already enabled.")
        required = ("create_conversation", "append_message", "close")
        if any(not callable(getattr(store, name, None)) for name in required):
            raise TypeError("store does not implement the conversation store contract.")

        conversation_id = store.create_conversation()
        for message in self._history:
            if message.role in {"user", "assistant"}:
                store.append_message(
                    conversation_id, message.role, message.content
                )
        self._store = store
        self._conversation_id = conversation_id
        return conversation_id

    def disable_memory(self) -> None:
        """Close the opted-in store without deleting any saved conversations."""
        store = self._store
        self._store = None
        self._conversation_id = None
        if store is not None:
            store.close()

    def clear(self) -> int | None:
        """Clear active context; saved history remains and a new ID is created."""
        self._history.clear()
        if self._store is None:
            self._conversation_id = None
            return None
        self._conversation_id = self._store.create_conversation()
        return self._conversation_id

    def close(self) -> None:
        """Release the optional local store."""
        self.disable_memory()
