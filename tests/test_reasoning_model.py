import json
import unittest
from unittest.mock import patch

import torch

from odin.instruction_data import ASSISTANT_END_MARKER
from odin.reasoning import PlanValidationError, ReasoningEngine, build_plan_prompt
from odin.reasoning_model import (
    ContextBudgetError,
    OdinCheckpointPlanGenerator,
    ReasoningModelError,
)
from odin.tokenizer import ByteTokenizer


def valid_plan_text():
    return json.dumps({
        "schema_version": 1,
        "task": "Investigate a technical issue",
        "objective": "Identify the likely cause and present a checked result.",
        "acceptance_criteria": ["The result addresses the requested task."],
        "steps": [
            {"id": "understand", "title": "Understand the issue",
             "description": "Record the symptoms and constraints.",
             "expected_output": "A concise problem statement.",
             "kind": "understand", "depends_on": []},
            {"id": "verify", "title": "Verify the result",
             "description": "Check the proposed result against the task.",
             "expected_output": "A verification note.",
             "kind": "verify", "depends_on": ["understand"]},
            {"id": "deliver", "title": "Deliver the result",
             "description": "Present the result and limitations.",
             "expected_output": "A final response.",
             "kind": "deliver", "depends_on": ["verify"]},
        ],
    })


class FakeModel:
    def __init__(self, response):
        self.response = response
        self.loaded_state = None
        self.device = None
        self.eval_called = False
        self.generation_calls = []

    def to(self, device):
        self.device = device
        return self

    def load_state_dict(self, state):
        self.loaded_state = state

    def eval(self):
        self.eval_called = True
        return self

    def generate(self, input_ids, **kwargs):
        self.generation_calls.append(kwargs)
        generated = torch.tensor(
            [ByteTokenizer().encode(self.response)],
            dtype=torch.long,
            device=input_ids.device,
        )
        return torch.cat((input_ids, generated), dim=1)


def fake_checkpoint(*, context_length=8192, vocab_size=256, tokenizer=None):
    return {
        "config": {
            "vocab_size": vocab_size,
            "context_length": context_length,
            "d_model": 128,
            "n_heads": 4,
            "n_layers": 4,
            "dropout": 0.1,
            "rope_theta": 10000.0,
        },
        "model": {"fixture": torch.tensor([1])},
        "tokenizer": tokenizer,
    }


class OdinCheckpointPlanGeneratorTests(unittest.TestCase):
    def make_generator(self, checkpoint=None, response=None, **kwargs):
        fake_model = FakeModel(response if response is not None else valid_plan_text())
        with patch(
            "odin.reasoning_model.load_checkpoint",
            return_value=checkpoint or fake_checkpoint(),
        ), patch("odin.reasoning_model.OdinModel", return_value=fake_model):
            generator = OdinCheckpointPlanGenerator("fixture.pt", device="cpu", **kwargs)
        return generator, fake_model

    def test_loads_local_checkpoint_and_generates_only_continuation(self):
        generator, model = self.make_generator(
            response=valid_plan_text() + ASSISTANT_END_MARKER + "discarded trailing output"
        )
        prompt = build_plan_prompt("Investigate a technical issue")
        output = generator(prompt)
        self.assertEqual(output, valid_plan_text())
        self.assertTrue(model.eval_called)
        self.assertIsNotNone(model.loaded_state)
        self.assertEqual(model.generation_calls[0]["top_k"], 1)
        self.assertEqual(model.generation_calls[0]["temperature"], 1.0)
        self.assertEqual(
            model.generation_calls[0]["stop_sequences"],
            [ByteTokenizer().encode(ASSISTANT_END_MARKER)],
        )

    def test_adapter_integrates_with_reasoning_engine(self):
        generator, _model = self.make_generator()
        proposal = ReasoningEngine(generator).propose("Investigate a technical issue")
        self.assertEqual(proposal.plan.task, "Investigate a technical issue")
        self.assertEqual([step.step_id for step in proposal.plan.steps],
                         ["understand", "verify", "deliver"])

    def test_rejects_context_that_cannot_fit_prompt_and_response(self):
        generator, model = self.make_generator(
            checkpoint=fake_checkpoint(context_length=128),
        )
        with self.assertRaises(ContextBudgetError):
            generator(build_plan_prompt("Investigate a technical issue"))
        self.assertEqual(model.generation_calls, [])

    def test_rejects_tokenizer_vocabulary_mismatch(self):
        with patch(
            "odin.reasoning_model.load_checkpoint",
            return_value=fake_checkpoint(vocab_size=300),
        ):
            with self.assertRaisesRegex(ReasoningModelError, "vocabulary"):
                OdinCheckpointPlanGenerator("fixture.pt", device="cpu")

    def test_rejects_invalid_checkpoint_shape(self):
        with patch("odin.reasoning_model.load_checkpoint", return_value=[]):
            with self.assertRaisesRegex(ReasoningModelError, "root"):
                OdinCheckpointPlanGenerator("fixture.pt", device="cpu")
        with patch("odin.reasoning_model.load_checkpoint", return_value={"config": {}}):
            with self.assertRaisesRegex(ReasoningModelError, "model state"):
                OdinCheckpointPlanGenerator("fixture.pt", device="cpu")

    def test_rejects_invalid_generation_limits(self):
        for value in (0, -1, True, 8193):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.make_generator(max_new_tokens=value)
        with self.assertRaises(ValueError):
            self.make_generator(max_new_tokens=16, min_new_tokens=32)

    def test_rejects_unsupported_device(self):
        with self.assertRaisesRegex(ValueError, "CPU and CUDA"):
            OdinCheckpointPlanGenerator("fixture.pt", device="mps")

    def test_model_output_still_requires_strict_plan_validation(self):
        generator, _model = self.make_generator(response='{"not":"a plan"}')
        with self.assertRaises(PlanValidationError):
            ReasoningEngine(generator).propose("Investigate a technical issue")


if __name__ == "__main__":
    unittest.main()
