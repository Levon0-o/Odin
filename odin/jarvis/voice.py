"""Local voice I/O primitives for ODIN JARVIS.

The recorder and Windows speech output are optional, lazy-loaded integrations.
No pretrained speech-recognition model is bundled. NEXUS's Whisper adapter was
intentionally not copied because it downloads third-party pretrained weights,
which conflicts with ODIN's independence policy. A future ODIN-native speech
recognizer can implement SpeechTranscriber.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


class VoiceError(RuntimeError):
    """Safe-to-display microphone, transcription or speech-output error."""


@dataclass(frozen=True, slots=True)
class AudioClip:
    """Mono float32 PCM audio stored as bytes."""

    samples: bytes
    sample_rate: int
    frames: int

    def __post_init__(self) -> None:
        if not isinstance(self.samples, bytes) or not self.samples:
            raise ValueError("Audio samples must be non-empty bytes.")
        if self.sample_rate < 1 or self.frames < 1:
            raise ValueError("Audio sample rate and frame count must be positive.")
        if len(self.samples) != self.frames * 4:
            raise ValueError("Audio byte length must match mono float32 frame count.")


@dataclass(frozen=True, slots=True)
class SpeechResult:
    text: str
    language: str
    confidence: float


class SpeechTranscriber(Protocol):
    """Contract for a future ODIN-native speech recognition backend."""

    def transcribe(self, audio: AudioClip) -> SpeechResult:
        """Convert captured audio to text without external model services."""
        ...


def record_microphone(
    seconds: int = 7,
    sample_rate: int = 16_000,
    on_status=None,
) -> AudioClip:
    """Record one explicitly requested microphone clip; never listens in background."""
    if not isinstance(seconds, int) or not 2 <= seconds <= 15:
        raise ValueError("Recording duration must be between 2 and 15 seconds.")
    if not isinstance(sample_rate, int) or not 8_000 <= sample_rate <= 48_000:
        raise ValueError("Sample rate must be between 8,000 and 48,000 Hz.")

    try:
        import sounddevice as sd
    except ImportError as exc:
        raise VoiceError(
            "Microphone support is not installed. Install ODIN with the [voice] extra."
        ) from exc

    if on_status:
        on_status(f"MIC ACTIVE · SPEAK NOW · {seconds} SECONDS")
    try:
        audio = sd.rec(
            int(seconds * sample_rate),
            samplerate=sample_rate,
            channels=1,
            dtype="float32",
            blocking=True,
        )
    except Exception as exc:
        raise VoiceError(
            "Microphone could not be opened. Check Windows microphone permissions and the selected input device."
        ) from exc

    if getattr(audio, "size", 0) == 0:
        raise VoiceError("No audio was captured.")
    try:
        peak = float(abs(audio).max())
        frames = int(audio.size)
        samples = audio.reshape(-1).tobytes(order="C")
    except Exception as exc:
        raise VoiceError("Microphone returned an unsupported audio buffer.") from exc
    if peak < 0.003:
        raise VoiceError("No clear audio was captured. Check the microphone and try again.")
    return AudioClip(samples=samples, sample_rate=sample_rate, frames=frames)


def transcribe_audio(
    audio: AudioClip,
    transcriber: SpeechTranscriber | None = None,
) -> SpeechResult:
    """Run a supplied recognizer; fail clearly when no ODIN-native recognizer exists."""
    if not isinstance(audio, AudioClip):
        raise TypeError("audio must be an AudioClip.")
    if transcriber is None:
        raise VoiceError(
            "ODIN speech recognition is not implemented yet. The NEXUS Whisper "
            "backend was excluded because it uses third-party pretrained weights."
        )
    result = transcriber.transcribe(audio)
    if not isinstance(result, SpeechResult) or not result.text.strip():
        raise VoiceError("Speech recognizer returned no valid transcription.")
    return result


def speak_text(text: str, language: str | None = None, rate: int = 178) -> None:
    """Speak text using an installed Windows SAPI voice via optional pyttsx3."""
    if not isinstance(text, str):
        raise TypeError("Speech text must be a string.")
    if not text.strip():
        return
    if not isinstance(rate, int) or not 100 <= rate <= 250:
        raise ValueError("Speech rate must be between 100 and 250 words per minute.")

    try:
        import pyttsx3
    except ImportError as exc:
        raise VoiceError(
            "Speech output is not installed. Install ODIN with the [voice] extra."
        ) from exc

    try:
        engine = pyttsx3.init()
        if language:
            wanted = language.casefold().replace("_", "-")
            aliases = {
                "en": ("en-", "english"),
                "pl": ("pl-", "polish"),
                "ru": ("ru-", "russian"),
                "sv": ("sv-", "swedish"),
            }
            terms = aliases.get(wanted, (wanted + "-", wanted))
            for voice in engine.getProperty("voices"):
                metadata = " ".join(
                    [str(voice.id), str(voice.name)]
                    + [str(item) for item in getattr(voice, "languages", [])]
                ).casefold()
                if any(term in metadata for term in terms):
                    engine.setProperty("voice", voice.id)
                    break
        engine.setProperty("rate", rate)
        engine.say(text)
        engine.runAndWait()
        engine.stop()
    except Exception as exc:
        raise VoiceError(
            "Windows speech output failed. Check that a compatible speech voice is installed."
        ) from exc
