import json
from pathlib import Path


PERSONALITY_FILES = ("identity.md", "behavior.md", "instructions.md")
DEFAULT_MODES = ("assistant", "developer", "operator")


def load_personality(directory="personality", mode=None):
    """Load core instructions and one editable behaviour profile.

    The default mode is read from settings.json. An explicit mode overrides it.
    Missing optional files are ignored; an explicitly selected missing profile
    is an error so a typo cannot silently change ODIN's behaviour.
    """
    root = Path(directory)
    settings_path = root.parent / "config" / "personality.json"
    settings = {}
    if settings_path.is_file():
        try:
            settings = json.loads(settings_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid personality settings at {settings_path}: {exc}") from exc
        if not isinstance(settings, dict):
            raise ValueError("Personality settings must be a JSON object.")

    available_modes = settings.get("available_modes", list(DEFAULT_MODES))
    if (
        not isinstance(available_modes, list)
        or not available_modes
        or any(not isinstance(item, str) or not item for item in available_modes)
    ):
        raise ValueError("available_modes must be a non-empty list of mode names.")

    selected_mode = mode or settings.get("default_mode", "assistant")
    if selected_mode not in available_modes:
        raise ValueError(
            f"Unknown personality mode {selected_mode!r}. "
            f"Available modes: {', '.join(available_modes)}"
        )

    sections = []
    profile_path = root / "profiles" / f"{selected_mode}.md"
    if profile_path.is_file():
        content = profile_path.read_text(encoding="utf-8").strip()
        if content:
            # The selected mode comes first so prompt truncation retains it.
            sections.append(f"[mode: {selected_mode}]\n{content}")
    elif mode is not None or settings:
        raise FileNotFoundError(
            f"Personality profile not found for mode {selected_mode!r}: {profile_path}"
        )

    for filename in PERSONALITY_FILES:
        path = root / filename
        if path.is_file():
            content = path.read_text(encoding="utf-8").strip()
            if content:
                sections.append(f"[{filename}]\n{content}")
    if not sections:
        raise FileNotFoundError(
            f"No personality files found in {root}. Add identity.md or behavior.md."
        )
    return "\n\n".join(sections)


def build_chat_prompt(tokenizer, personality, messages, context_length):
    """Build a bounded prompt, preserving the system prefix and newest messages."""
    if context_length < 8:
        raise ValueError("context_length must be at least 8.")

    system_ids = (
        tokenizer.encode("SYSTEM:\\n")
        + tokenizer.encode(personality.strip())
        + tokenizer.encode("\\n")
    )
    assistant_suffix = tokenizer.encode("ASSISTANT:\\n")
    system_budget = min(max(8, context_length // 2), (context_length * 2) // 3)
    if len(system_ids) > system_budget:
        system_ids = system_ids[:system_budget]

    available = context_length - len(system_ids) - len(assistant_suffix)
    if available < 1:
        raise ValueError("Context length is too small for the system prompt.")

    selected = []
    for message in reversed(messages):
        role = message.get("role")
        if role not in ("user", "assistant"):
            raise ValueError(f"Unsupported conversation role: {role}")
        segment = (
            tokenizer.encode(f"{role.upper()}:\\n")
            + tokenizer.encode(message.get("content", "").strip())
            + tokenizer.encode("\\n")
        )
        if len(segment) <= available:
            selected.append(segment)
            available -= len(segment)
            continue
        if not selected:
            selected.append(segment[:available])
            available = 0
        break

    prompt = list(system_ids)
    for segment in reversed(selected):
        prompt.extend(segment)
    prompt.extend(assistant_suffix)
    return prompt[-context_length:]


def extract_generated_tokens(full_sequence, prompt_length):
    """Return only the newly generated token IDs."""
    return full_sequence[prompt_length:]
