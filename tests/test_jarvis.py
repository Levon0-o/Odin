import asyncio
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from odin.checkpoint import save_checkpoint
from odin.config import ModelConfig
from odin.core.model import OdinModel
from odin.jarvis.providers.base import AIMessage, AIProvider, serialize_messages
from odin.jarvis.providers.odin import OdinProvider
from odin.jarvis.voice import (
    AudioClip,
    SpeechResult,
    VoiceError,
    record_microphone,
    transcribe_audio,
)
from odin.tokenizer import ByteTokenizer


class ProviderContractTests(unittest.TestCase):
    def test_message_rejects_unsupported_roles(self):
        with self.assertRaises(ValueError):
            AIMessage("tool", "open calculator")

    def test_message_rejects_empty_content(self):
        with self.assertRaises(ValueError):
            AIMessage("user", "  ")

    def test_serialization_preserves_role_and_content(self):
        messages = [AIMessage("user", "hello"), AIMessage("assistant", "hi")]
        self.assertEqual(
            serialize_messages(messages),
            [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "hi"},
            ],
        )

    def test_serialization_rejects_empty_or_untyped_messages(self):
        with self.assertRaises(ValueError):
            serialize_messages([])
        with self.assertRaises(TypeError):
            serialize_messages([{"role": "user", "content": "hello"}])


class OdinProviderTests(unittest.TestCase):
    def _make_provider(self, folder):
        root = Path(folder)
        personality = root / "personality"
        (personality / "profiles").mkdir(parents=True)
        (personality / "profiles" / "assistant.md").write_text(
            "Answer as a concise assistant.", encoding="utf-8"
        )
        (personality / "identity.md").write_text("I am ODIN.", encoding="utf-8")
        (personality / "behavior.md").write_text("Be clear.", encoding="utf-8")

        config = ModelConfig(
            vocab_size=256,
            context_length=64,
            d_model=16,
            n_heads=4,
            n_layers=1,
            dropout=0.0,
        )
        torch.manual_seed(9)
        model = OdinModel(config)
        tokenizer = ByteTokenizer()
        checkpoint_path = root / "tiny-odin.pt"
        save_checkpoint(
            checkpoint_path,
            {
                "config": config.__dict__,
                "model": model.state_dict(),
                "tokenizer": tokenizer.to_dict(),
            },
        )
        return OdinProvider(
            checkpoint_path,
            personality_dir=personality,
            device="cpu",
            max_new_tokens=3,
            temperature=1.0,
            top_k=8,
        )

    def test_provider_loads_an_odin_checkpoint_and_generates_reply(self):
        with tempfile.TemporaryDirectory() as folder:
            provider = self._make_provider(folder)
            reply = asyncio.run(provider.complete([AIMessage("user", "hello ODIN")]))
            self.assertEqual(reply.provider, "odin-local")
            self.assertEqual(reply.model, "tiny-odin.pt")
            self.assertTrue(reply.content.strip())

    def test_provider_stream_fallback_emits_one_compatibility_chunk(self):
        class FakeProvider(AIProvider):
            name = "fake"

            async def complete(self, messages, *, timeout=60.0):
                return type("Reply", (), {
                    "provider": "fake",
                    "model": "unit-test",
                    "content": "generated",
                })()

        chunks = []
        reply = asyncio.run(
            FakeProvider().stream(
                [AIMessage("user", "hello")],
                on_delta=chunks.append,
            )
        )
        self.assertEqual(reply.content, "generated")
        self.assertEqual(chunks, ["generated"])

    def test_provider_rejects_missing_checkpoint(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(FileNotFoundError):
                OdinProvider(Path(folder) / "missing.pt")

    def test_provider_rejects_invalid_generation_settings(self):
        with tempfile.TemporaryDirectory() as folder:
            provider = self._make_provider(folder)
            with self.assertRaises(ValueError):
                OdinProvider(
                    provider.checkpoint_path,
                    personality_dir=Path(folder) / "personality",
                    device="cpu",
                    temperature=0.0,
                )
            with self.assertRaises(ValueError):
                OdinProvider(
                    provider.checkpoint_path,
                    personality_dir=Path(folder) / "personality",
                    device="cpu",
                    top_k=0,
                )


class VoiceFoundationTests(unittest.TestCase):
    def test_audio_clip_validates_float32_buffer_length(self):
        AudioClip(samples=b"\x00" * 8, sample_rate=16000, frames=2)
        with self.assertRaises(ValueError):
            AudioClip(samples=b"\x00" * 4, sample_rate=16000, frames=2)

    def test_microphone_recording_is_explicit_and_returns_pcm_clip(self):
        class FakeAudio:
            size = 32_000

            def __abs__(self):
                return self

            def max(self):
                return 0.02

            def reshape(self, *_shape):
                return self

            def tobytes(self, order="C"):
                return b"\\x00" * (self.size * 4)

        fake_audio = FakeAudio()
        fake_sd = SimpleNamespace(rec=lambda *args, **kwargs: fake_audio)
        statuses = []
        with patch.dict(sys.modules, {"sounddevice": fake_sd}):
            clip = record_microphone(seconds=2, on_status=statuses.append)
        self.assertEqual(clip.sample_rate, 16_000)
        self.assertEqual(clip.frames, 32_000)
        self.assertEqual(len(clip.samples), 32_000 * 4)
        self.assertTrue(statuses)
        self.assertIn("MIC ACTIVE", statuses[0])

    def test_microphone_rejects_silence(self):
        class SilentAudio:
            size = 32_000

            def __abs__(self):
                return self

            def max(self):
                return 0.0

            def reshape(self, *_shape):
                return self

            def tobytes(self, order="C"):
                return b"\\x00" * (self.size * 4)

        fake_sd = SimpleNamespace(rec=lambda *args, **kwargs: SilentAudio())
        with patch.dict(sys.modules, {"sounddevice": fake_sd}):
            with self.assertRaises(VoiceError):
                record_microphone(seconds=2)

    def test_microphone_duration_is_bounded(self):
        with self.assertRaises(ValueError):
            record_microphone(seconds=1)

    def test_no_third_party_speech_model_is_assumed(self):
        clip = AudioClip(samples=b"\x00" * 4, sample_rate=16_000, frames=1)
        with self.assertRaisesRegex(VoiceError, "third-party pretrained weights"):
            transcribe_audio(clip)

    def test_injected_transcriber_contract(self):
        class FakeTranscriber:
            def transcribe(self, audio):
                return SpeechResult("Hello ODIN", "en", 0.99)

        clip = AudioClip(samples=b"\x00" * 4, sample_rate=16_000, frames=1)
        result = transcribe_audio(clip, FakeTranscriber())
        self.assertEqual(result.text, "Hello ODIN")


if __name__ == "__main__":
    unittest.main()
