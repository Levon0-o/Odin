# ODIN JARVIS Foundation

## Scope

JARVIS is ODIN's local assistant interface and orchestration layer. The initial
foundation reuses NEXUS JARVIS's provider-neutral contracts and optional voice
I/O patterns, but routes inference only through ODIN's own checkpoint.

This is an integration foundation, not a claim that the current ODIN checkpoint
is already a capable assistant. Response quality remains bounded by the
checkpoint's actual training and evaluation results.

## Independence policy

- Inference uses only checkpoints produced by ODIN.
- No Ollama integration is included.
- No OpenAI-compatible or other hosted inference provider is included.
- No third-party pretrained language or speech model weights are downloaded.
- Voice capture and speech output are optional local operating-system integrations.
- Microphone recording is initiated explicitly; this milestone does not listen
  continuously or install a wake word.

NEXUS's current speech-to-text implementation uses the pretrained Whisper
`tiny` model and downloads its weights on first use. That backend is not
transferred because ODIN's project policy excludes third-party pretrained
weights. The new `SpeechTranscriber` protocol is the integration point for a
future ODIN-native recognizer.

## Reused and adapted from NEXUS

| NEXUS component | ODIN implementation | Notes |
|---|---|---|
| `app/jarvis/providers/base.py` | `odin/jarvis/providers/base.py` | Provider-neutral message, reply, error and streaming contracts |
| `app/jarvis/providers/ollama.py` | Not transferred | Ollama is explicitly excluded |
| `app/jarvis/providers/openai_compatible.py` | Not transferred | Hosted inference is explicitly excluded |
| `app/jarvis/voice.py` | `odin/jarvis/voice.py` | Explicit microphone capture and Windows speech output; no Whisper weights |
| `app/jarvis/voice_commands.py` | Not copied verbatim | NEXUS phrases navigate NEXUS-specific workspaces; ODIN needs its own safe tool contracts |
| `app/ui/jarvis_page.py` | Not copied verbatim | Its provider settings are tightly coupled to Ollama/cloud; ODIN has its own local-only PySide6 interface |

## Components

### ODIN provider

`OdinProvider` loads a checkpoint using ODIN's safe checkpoint loader,
reconstructs the model and its checkpoint-bound tokenizer, loads the selected
ODIN personality, builds the bounded chat prompt, and generates a response.
Its interface is asynchronous so the desktop UI can call it without
blocking its event loop. The model generation itself runs in a worker thread.

The inherited streaming method currently emits one completed response chunk.
Token-level streaming requires a generation iterator in ODIN's own model
runtime and is a later improvement.

### Voice

- `record_microphone` captures one bounded 2–15 second mono float32 clip.
- `speak_text` uses an installed Windows speech voice via optional `pyttsx3`.
- Language matching recognises English, Polish, Russian and Swedish voice labels.
- `SpeechTranscriber` defines the future local recognition boundary.
- No continuous microphone monitoring or wake-word listener is active.

Install optional voice dependencies with:

```powershell
pip install -e ".[voice]"
```

The audio recorder and speaker load their optional dependencies only when used.
They do not load model weights.

## Desktop chat interface (P12)

P12 adds an optional PySide6 desktop chat application and a reusable
conversation-session layer.

### Desktop application

Install the UI dependency and launch the application:

```powershell
python -m pip install -e ".[desktop]"
python -m odin.jarvis.desktop --checkpoint checkpoints/odin-0.pt --device auto
```

The window loads an ODIN checkpoint in a worker thread and runs each inference
request away from the Qt event loop. It uses `OdinProvider` directly; there is
no hosted inference, Ollama service, or external model download. A checkpoint
must already exist and must have been produced by ODIN.

P13 refines the same application into a structured desktop workspace:
- A dedicated sidebar separates session controls, checkpoint selection, and the local-only execution policy.
- The main workspace separates the conversation, message composer, and runtime state.
- User messages align right; ODIN replies align left; system and error notices use separate visual treatments.
- Transcript bubbles are native Qt widgets with plain-text labels, so model and user output is never interpreted as HTML.
- Loading a checkpoint clears the pre-load welcome state before showing the active model status.
- The visual redesign does not change model loading, inference, memory opt-in, or checkpoint formats.

The first desktop slice includes:
- Local checkpoint selection and asynchronous loading.
- A single active chat with bounded in-memory context.
- Background response generation so the interface remains responsive.
- A new-conversation control.
- An explicit local-history checkbox, off by default.

The desktop UI currently displays each completed answer as one response. It
does not claim token-level streaming.

### Conversation session

`JarvisConversation` wraps the provider-neutral contract. It validates user
input, preserves bounded user/assistant context, appends a turn only after a
successful response, and can attach ODIN's existing SQLite `ConversationStore`.
Calling `enable_memory` is an explicit opt-in. Disabling memory closes the store
but does not delete previously saved conversations. Starting a new chat creates
a new saved conversation rather than erasing the old one.

PySide6 is optional and is not required for the core unit tests. Voice I/O
remains separately optional through the `voice` dependency extra.

## Current limitations

The desktop chat UI and opt-in session persistence are now available. The
project still does not include continuous wake-word detection, a speech-to-text
engine, camera/screenshot vision, PC file search, application control, general
tool execution, map/landmark matching or a previous-conversation browser.

Desktop actions must be implemented as individually reviewed tools with
explicit permissions. Free-form model output must never be passed directly to
PowerShell, cmd.exe, Python eval, or another command interpreter.

## Verification

Run the JARVIS unit tests and the full project suite:

```powershell
python -m unittest discover -s tests -p "test_jarvis.py" -v
python -m unittest discover -s tests -v
```
