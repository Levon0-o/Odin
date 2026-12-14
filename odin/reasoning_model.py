"""Local ODIN checkpoint adapter for structured plan generation.

The adapter uses only an ODIN checkpoint and the project's own model/tokenizer.
It performs no hosted inference, network access, or tool execution.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

import torch

from odin.checkpoint import load_checkpoint
from odin.config import ModelConfig
from odin.core.model import OdinModel
from odin.instruction_data import ASSISTANT_END_MARKER
from odin.reasoning import (
    ReasoningEngine,
    build_plan_prompt,
)
from odin.tokenizer import ByteTokenizer, tokenizer_from_dict


class ReasoningModelError(RuntimeError):
    """The local checkpoint could not be used for plan generation."""


class ContextBudgetError(ReasoningModelError):
    """The prompt leaves too little room for a plan response."""


class OdinCheckpointPlanGenerator:
    """Callable adapter that generates a plan proposal from a local checkpoint.

    Sampling is greedy (top_k=1), so repeated calls with the same checkpoint and
    prompt produce the same token choices. The resulting text is still
    untrusted until ReasoningEngine validates its JSON and requested-task match.
    """

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        device: str | torch.device | None = None,
        max_new_tokens: int = 1024,
        min_new_tokens: int = 32,
    ) -> None:
        if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= 8192:
            raise ValueError("max_new_tokens must be an integer from 1 to 8192.")
        if type(min_new_tokens) is not int or not 1 <= min_new_tokens <= max_new_tokens:
            raise ValueError("min_new_tokens must be an integer from 1 to max_new_tokens.")

        self.device = self._resolve_device(device)
        try:
            checkpoint = load_checkpoint(checkpoint_path, self.device)
        except (OSError, RuntimeError, ValueError) as exc:
            raise ReasoningModelError(f"Could not load ODIN checkpoint: {exc}") from exc

        if not isinstance(checkpoint, dict):
            raise ReasoningModelError("Checkpoint root must be a mapping.")
        if not isinstance(checkpoint.get("config"), dict):
            raise ReasoningModelError("Checkpoint is missing a valid model config.")
        if not isinstance(checkpoint.get("model"), dict):
            raise ReasoningModelError("Checkpoint is missing its model state.")

        try:
            self.config = ModelConfig(**checkpoint["config"])
        except (TypeError, ValueError) as exc:
            raise ReasoningModelError(f"Checkpoint model config is invalid: {exc}") from exc

        tokenizer_data = checkpoint.get("tokenizer")
        try:
            if tokenizer_data is None:
                self.tokenizer = ByteTokenizer()
            elif isinstance(tokenizer_data, dict):
                self.tokenizer = tokenizer_from_dict(tokenizer_data)
            else:
                raise ValueError("tokenizer metadata must be an object.")
        except (TypeError, ValueError, AttributeError) as exc:
            raise ReasoningModelError(f"Checkpoint tokenizer is invalid: {exc}") from exc

        if self.tokenizer.vocab_size != self.config.vocab_size:
            raise ReasoningModelError(
                "Checkpoint tokenizer vocabulary does not match model config "
                f"({self.tokenizer.vocab_size} != {self.config.vocab_size})."
            )

        try:
            self.model = OdinModel(self.config).to(self.device)
            self.model.load_state_dict(checkpoint["model"])
            self.model.eval()
        except (RuntimeError, ValueError, TypeError) as exc:
            raise ReasoningModelError(f"Checkpoint weights are incompatible: {exc}") from exc

        self.max_new_tokens = max_new_tokens
        self.min_new_tokens = min_new_tokens

    @staticmethod
    def _resolve_device(device: str | torch.device | None) -> torch.device:
        if device is None or str(device).lower() == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        try:
            resolved = torch.device(device)
        except (TypeError, RuntimeError) as exc:
            raise ValueError(f"Invalid device: {device!r}") from exc
        if resolved.type not in {"cpu", "cuda"}:
            raise ValueError("ODIN reasoning generation currently supports CPU and CUDA devices.")
        if resolved.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested, but PyTorch cannot access a CUDA device.")
        return resolved

    def __call__(self, prompt: str) -> str:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Reasoning prompt must be a non-empty string.")
        prompt_ids = self.tokenizer.encode(prompt)
        if not prompt_ids:
            raise ReasoningModelError("Reasoning prompt encoded to an empty token sequence.")

        remaining = self.config.context_length - len(prompt_ids)
        if remaining < self.min_new_tokens:
            raise ContextBudgetError(
                "The checkpoint context is too small for this reasoning prompt: "
                f"{len(prompt_ids)} prompt tokens + at least {self.min_new_tokens} "
                f"response tokens exceeds the {self.config.context_length}-token context. "
                "Train or initialize a checkpoint with a larger context_length."
            )
        generation_budget = min(self.max_new_tokens, remaining)
        input_ids = torch.tensor(
            [prompt_ids],
            dtype=torch.long,
            device=self.device,
        )
        with torch.inference_mode():
            output = self.model.generate(
                input_ids,
                max_new_tokens=generation_budget,
                temperature=1.0,
                top_k=1,
                stop_sequences=[self.tokenizer.encode(ASSISTANT_END_MARKER)],
            )

        if output.ndim != 2 or output.shape[0] != 1 or output.shape[1] < len(prompt_ids):
            raise ReasoningModelError("ODIN model returned an invalid generation tensor.")
        generated_ids = output[0, len(prompt_ids):].tolist()
        if not generated_ids:
            raise ReasoningModelError("ODIN model generated no response tokens.")
        generated_text = self.tokenizer.decode(generated_ids)
        return generated_text.split(ASSISTANT_END_MARKER, 1)[0].strip()


class OdinCheckpointTextGenerator(OdinCheckpointPlanGenerator):
    """Generic raw-text adapter for future validated ODIN output contracts.

    The class returns generated text only. Callers must validate the output
    against their own schema and provenance rules before displaying or using it.
    """

    pass


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Ask a local ODIN checkpoint to propose a structured plan."
    )
    parser.add_argument("--checkpoint", required=True, help="Path to a trained ODIN checkpoint.")
    parser.add_argument("--task", required=True, help="Task for which ODIN should propose a plan.")
    parser.add_argument(
        "--device",
        default="auto",
        help="Inference device: auto, cpu, cuda, or cuda:N (default: auto).",
    )
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    args = parser.parse_args(argv)

    try:
        generator = OdinCheckpointPlanGenerator(
            args.checkpoint,
            device=args.device,
            max_new_tokens=args.max_new_tokens,
        )
        proposal = ReasoningEngine(generator).propose(args.task)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"ODIN could not produce a valid plan: {exc}", file=sys.stderr)
        return 2

    print(proposal.plan.to_json())
    if proposal.findings:
        print("\nStructural review:")
        for finding in proposal.findings:
            print(f"- [{finding.severity}] {finding.code}: {finding.message}")
    print(
        "\nNote: structural validation checks format and dependencies. "
        "It does not establish that the model's plan is correct, complete, safe, or feasible."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
