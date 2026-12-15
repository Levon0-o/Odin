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
| `app/ui/jarvis_page.py` | Not copied verbatim | It is tightly coupled to PySide6 and Ollama/cloud settings; ODIN currently has a CLI runtime |

## Components

### ODIN provider

`OdinProvider` loads a checkpoint using ODIN's safe checkpoint loader,
reconstructs the model and its checkpoint-bound tokenizer, loads the selected
ODIN personality, builds the bounded chat prompt, and generates a response.
Its interface is asynchronous so a future desktop UI can call it without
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

## Current limitations

This milestone does not yet include a desktop chat UI, continuous wake word,
speech-to-text engine, camera/screenshot vision, PC file search, application
control, general tool execution, map/landmark matching or persistent JARVIS
memory. ODIN's existing conversation-history system remains available through
`odin.chat --save-history`.

Desktop actions must be implemented as individually reviewed tools with
explicit permissions. Free-form model output must never be passed directly to
PowerShell, cmd.exe, Python eval, or another command interpreter.

## Verification

Run the JARVIS unit tests and the full project suite:

```powershell
python -m unittest discover -s tests -p "test_jarvis.py" -v
python -m unittest discover -s tests -v
```
