import argparse
from pathlib import Path

import torch

from odin.checkpoint import load_checkpoint
from odin.config import ModelConfig
from odin.core.model import OdinModel
from odin.personality import build_chat_prompt, extract_generated_tokens, load_personality
from odin.tokenizer import ByteTokenizer, tokenizer_from_dict


def main():
    parser = argparse.ArgumentParser(description="Chat with a locally trained ODIN checkpoint.")
    parser.add_argument("--checkpoint", default="checkpoints/odin-0.pt")
    parser.add_argument("--personality-dir", default="personality")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    args = parser.parse_args()

    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be at least 1")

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
    personality = load_personality(args.personality_dir)
    history = []

    print("ODIN — AUTONOMOUS SYSTEM")
    print("Prototype chat. Type /exit to close or /clear to reset conversation.")
    print("Response quality depends on the checkpoint's training; the smoke-test model is not a capable assistant.")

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
            )
        answer_ids = extract_generated_tokens(output[0].tolist(), len(prompt_ids))
        answer = tokenizer.decode(answer_ids).strip()
        if not answer:
            answer = "[ODIN generated no visible text.]"

        print(f"ODIN> {answer}")
        history.append({"role": "user", "content": user_text})
        history.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()
