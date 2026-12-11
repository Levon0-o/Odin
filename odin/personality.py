from pathlib import Path


PERSONALITY_FILES = ("identity.md", "behavior.md", "instructions.md")


def load_personality(directory="personality"):
    """Load editable runtime instructions in a stable, documented order."""
    root = Path(directory)
    sections = []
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

    system_ids = tokenizer.encode(f"SYSTEM:\n{personality.strip()}\n")
    assistant_suffix = tokenizer.encode("ASSISTANT:\n")
    system_budget = min(max(8, context_length // 3), context_length // 2)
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
        segment = tokenizer.encode(f"{role.upper()}:\n{message.get('content', '').strip()}\n")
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
