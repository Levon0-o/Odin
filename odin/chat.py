import argparse
from pathlib import Path

import torch

from odin.checkpoint import load_checkpoint
from odin.config import ModelConfig
from odin.core.model import OdinModel
from odin.memory import ConversationStore
from odin.instruction_data import ASSISTANT_END_MARKER
from odin.personality import build_chat_prompt, extract_generated_tokens, load_personality
from odin.tokenizer import ByteTokenizer, tokenizer_from_dict


def run_chat(args, model, cfg, tokenizer, personality, store=None):
    if args.conversation_id is not None:
        if store is None:
            raise ValueError("--conversation-id requires --save-history.")
        history = store.load_messages(args.conversation_id, limit=args.history_limit)
        conversation_id = args.conversation_id
    else:
        history = []
        conversation_id = store.create_conversation() if store else None

    print("ODIN — AUTONOMOUS SYSTEM")
    print(f"Behaviour mode: {args.mode or 'configured default'}")
    print("Type /exit to close or /clear to start a new conversation.")
    print("Response quality depends on the checkpoint's training; the smoke-test model is not a capable assistant.")
    if store:
        print(f"Local history enabled: {store.path}")
        print(f"Conversation ID: {conversation_id}")
        print("History remains on this device; it is not uploaded by ODIN.")

    device = next(model.parameters()).device
    while True:
        try:
            user_text = input("\nYOU> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nODIN session closed.")
            break

        if not user_text:
            continue
        if user_text.lower() in {"/exit", "exit", "quit"}:
            print("ODIN session closed.")
            break
        if user_text.lower() == "/clear":
            history.clear()
            if store:
                conversation_id = store.create_conversation()
                print(f"ODIN> Started a new saved conversation ({conversation_id}).")
            else:
                print("ODIN> Conversation context cleared.")
            continue

        messages = history + [{"role": "user", "content": user_text}]
        prompt_ids = build_chat_prompt(
            tokenizer, personality, messages, cfg.context_length
        )
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        with torch.no_grad():
            output = model.generate(
                input_ids,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k if args.top_k > 0 else None,
                stop_sequences=[tokenizer.encode(ASSISTANT_END_MARKER)],
            )
        answer_ids = extract_generated_tokens(output[0].tolist(), len(prompt_ids))
        answer = tokenizer.decode(answer_ids).split(ASSISTANT_END_MARKER, 1)[0].strip()
        if not answer:
            answer = "[ODIN generated no visible text.]"

        print(f"ODIN> {answer}")
        if getattr(args, "speak_replies", False):
            try:
                from odin.jarvis.voice import VoiceError, speak_text
                speak_text(answer)
            except VoiceError as exc:
                print(f"ODIN voice warning: {exc}")
        history.extend([
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": answer},
        ])
        if store:
            store.append_message(conversation_id, "user", user_text)
            store.append_message(conversation_id, "assistant", answer)
            if len(history) > args.history_limit:
                history = history[-args.history_limit:]


def main():
    parser = argparse.ArgumentParser(description="Chat with a locally trained ODIN checkpoint.")
    parser.add_argument("--checkpoint", default="checkpoints/odin-0.pt")
    parser.add_argument("--personality-dir", default="personality")
    parser.add_argument(
        "--mode",
        choices=("assistant", "developer", "operator"),
        default=None,
        help="Override the default behaviour profile from config/personality.json.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--speak-replies", action="store_true", help="Speak ODIN replies using an installed Windows voice.")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--save-history", action="store_true", help="Opt in to saving chat history locally.")
    parser.add_argument("--memory-db", default="data/odin_memory.sqlite3")
    parser.add_argument("--conversation-id", type=int, default=None, help="Resume a saved conversation.")
    parser.add_argument("--history-limit", type=int, default=40)
    args = parser.parse_args()

    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be at least 1")
    if args.history_limit < 1:
        parser.error("--history-limit must be at least 1")
    if args.conversation_id is not None and not args.save_history:
        parser.error("--conversation-id requires --save-history")

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_file():
        raise SystemExit("Checkpoint not found. Train ODIN first with: python -m odin.train")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = load_checkpoint(checkpoint_path, device)
    cfg = ModelConfig(**checkpoint["config"])
    model = OdinModel(cfg).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    tokenizer_data = checkpoint.get("tokenizer")
    tokenizer = tokenizer_from_dict(tokenizer_data) if tokenizer_data else ByteTokenizer()
    personality = load_personality(args.personality_dir, mode=args.mode)

    if args.save_history:
        with ConversationStore(args.memory_db) as store:
            run_chat(args, model, cfg, tokenizer, personality, store=store)
    else:
        run_chat(args, model, cfg, tokenizer, personality)


if __name__ == "__main__":
    main()
