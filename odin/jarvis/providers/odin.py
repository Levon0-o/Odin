"""ODIN's own checkpoint-backed JARVIS inference provider.

This adapter loads only ODIN checkpoints created by this repository. It does
not contact network services, download models, or delegate inference to another
runtime.
"""
from __future__ import annotations

import asyncio
import math
import threading
from collections.abc import Sequence
from pathlib import Path

import torch

from odin.checkpoint import load_checkpoint
from odin.config import ModelConfig
from odin.core.model import OdinModel
from odin.instruction_data import ASSISTANT_END_MARKER
from odin.jarvis.providers.base import (
    AIMessage,
    AIProvider,
    AIProviderError,
    AIReply,
)
from odin.personality import build_chat_prompt, extract_generated_tokens, load_personality
from odin.tokenizer import ByteTokenizer, tokenizer_from_dict


class OdinProvider(AIProvider):
    """Run JARVIS requests directly through a locally trained ODIN checkpoint."""

    name = "odin-local"

    def __init__(
        self,
        checkpoint: str | Path,
        *,
        personality_dir: str | Path = "personality",
        mode: str | None = None,
        device: str = "auto",
        max_new_tokens: int = 128,
        temperature: float = 0.8,
        top_k: int | None = 40,
    ) -> None:
        self.checkpoint_path = Path(checkpoint)
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"ODIN checkpoint not found: {self.checkpoint_path}")
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be at least 1.")
        if not math.isfinite(float(temperature)) or temperature <= 0:
            raise ValueError("temperature must be a finite positive number.")
        if top_k is not None and top_k < 1:
            raise ValueError("top_k must be positive or None.")

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        try:
            self.device = torch.device(device)
        except (TypeError, RuntimeError) as exc:
            raise ValueError(f"Unsupported ODIN inference device: {device!r}") from exc
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is not available.")

        try:
            payload = load_checkpoint(self.checkpoint_path, device="cpu")
            if not isinstance(payload, dict) or not isinstance(payload.get("config"), dict):
                raise ValueError("Checkpoint is missing its model configuration.")
            config = ModelConfig(**payload["config"])
            if not isinstance(payload.get("model"), dict):
                raise ValueError("Checkpoint is missing model weights.")

            tokenizer_data = payload.get("tokenizer")
            self.tokenizer = (
                tokenizer_from_dict(tokenizer_data)
                if tokenizer_data is not None
                else ByteTokenizer()
            )
            if self.tokenizer.vocab_size != config.vocab_size:
                raise ValueError(
                    "Checkpoint tokenizer vocabulary does not match model configuration."
                )

            self.model = OdinModel(config)
            self.model.load_state_dict(payload["model"], strict=True)
            self.model.to(self.device)
            self.model.eval()
            self.config = config
        except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
            raise AIProviderError(f"Could not load ODIN checkpoint: {exc}") from exc

        try:
            self.personality = load_personality(personality_dir, mode=mode)
        except (OSError, ValueError) as exc:
            raise AIProviderError(f"Could not load ODIN personality: {exc}") from exc

        self.max_new_tokens = int(max_new_tokens)
        self.temperature = float(temperature)
        self.top_k = top_k
        self.model_id = self.checkpoint_path.name
        self._generation_lock = threading.Lock()

    def _complete_sync(self, messages: Sequence[AIMessage]) -> AIReply:
        if not messages:
            raise ValueError("At least one message is required.")
        if any(not isinstance(message, AIMessage) for message in messages):
            raise TypeError("All messages must be AIMessage instances.")

        system_messages = [message.content for message in messages if message.role == "system"]
        conversation = [
            {"role": message.role, "content": message.content}
            for message in messages
            if message.role in {"user", "assistant"}
        ]
        if not conversation or not any(item["role"] == "user" for item in conversation):
            raise ValueError("The conversation must contain at least one user message.")

        personality = self.personality
        if system_messages:
            personality += "\n\n[request instructions]\n" + "\n\n".join(system_messages)

        prompt_ids = build_chat_prompt(
            self.tokenizer,
            personality,
            conversation,
            self.config.context_length,
        )
        input_ids = torch.tensor(
            [prompt_ids],
            dtype=torch.long,
            device=self.device,
        )
        stop_ids = self.tokenizer.encode(ASSISTANT_END_MARKER)

        try:
            with self._generation_lock, torch.inference_mode():
                output = self.model.generate(
                    input_ids,
                    max_new_tokens=self.max_new_tokens,
                    temperature=self.temperature,
                    top_k=self.top_k,
                    stop_sequences=[stop_ids],
                )
        except (RuntimeError, ValueError) as exc:
            raise AIProviderError(f"ODIN generation failed: {exc}") from exc

        answer_ids = extract_generated_tokens(output[0].tolist(), len(prompt_ids))
        answer = self.tokenizer.decode(answer_ids).split(ASSISTANT_END_MARKER, 1)[0].strip()
        if not answer:
            answer = "[ODIN generated no visible text.]"

        return AIReply(
            provider=self.name,
            model=self.model_id,
            content=answer,
        )

    async def complete(
        self,
        messages: Sequence[AIMessage],
        *,
        timeout: float = 60.0,
    ) -> AIReply:
        if not math.isfinite(float(timeout)) or timeout <= 0:
            raise ValueError("timeout must be a finite positive number.")
        try:
            return await asyncio.wait_for(
                asyncio.to_thread(self._complete_sync, tuple(messages)),
                timeout=float(timeout),
            )
        except asyncio.TimeoutError as exc:
            raise AIProviderError(
                f"ODIN inference exceeded the {timeout:g}-second timeout."
            ) from exc
        except (TypeError, ValueError) as exc:
            raise AIProviderError(str(exc)) from exc
