import json
import tempfile
import unittest
from pathlib import Path

import torch

from odin.instruction_data import (
    ASSISTANT_END_MARKER,
    get_instruction_batch,
    load_instruction_dataset,
    validate_instruction_record,
)
from odin.tokenizer import ByteTokenizer


class InstructionDatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "instructions.jsonl"
        self.tokenizer = ByteTokenizer()
        self.records = [
            {
                "id": f"example-{index}",
                "source": "synthetic test fixture",
                "license": "CC0-1.0",
                "use_allowed": True,
                "messages": [
                    {"role": "system", "content": "Be clear."},
                    {"role": "user", "content": f"Question {index}?"},
                    {"role": "assistant", "content": f"Answer {index}."},
                ],
            }
            for index in range(20)
        ]
        self.path.write_text(
            "".join(json.dumps(row) + "\n" for row in self.records),
            encoding="utf-8",
        )

    def tearDown(self):
        self.temp.cleanup()

    def test_validation_requires_permission_declaration(self):
        record = dict(self.records[0])
        record["use_allowed"] = False
        with self.assertRaisesRegex(ValueError, "use_allowed"):
            validate_instruction_record(record, 1)

    def test_validation_rejects_reserved_assistant_end_marker(self):
        record = dict(self.records[0])
        record["messages"] = [
            {"role": "user", "content": "Question?"},
            {"role": "assistant", "content": f"Answer {ASSISTANT_END_MARKER} unfinished"},
        ]
        with self.assertRaisesRegex(ValueError, "reserved assistant end marker"):
            validate_instruction_record(record, 1)

    def test_validation_rejects_bad_turn_order(self):
        record = dict(self.records[0])
        record["messages"] = [
            {"role": "assistant", "content": "Not a valid opening."},
            {"role": "user", "content": "Question?"},
        ]
        with self.assertRaisesRegex(ValueError, "expected 'user'"):
            validate_instruction_record(record, 1)

    def test_validation_rejects_duplicate_content_with_different_ids(self):
        duplicate = [dict(self.records[0]), dict(self.records[0])]
        duplicate[1]["id"] = "different-id"
        self.path.write_text(
            "".join(json.dumps(row) + "\n" for row in duplicate),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "duplicate normalized conversation content"):
            load_instruction_dataset(
                self.path, self.tokenizer, context_length=16,
                validation_fraction=0.5, seed=7,
            )

    def test_validation_rejects_duplicate_ids(self):
        duplicate = [self.records[0], self.records[0]]
        self.path.write_text(
            "".join(json.dumps(row) + "\n" for row in duplicate),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "duplicate example id"):
            load_instruction_dataset(
                self.path, self.tokenizer, context_length=16,
                validation_fraction=0.5, seed=7,
            )

    def test_split_is_deterministic_and_masks_only_assistant_turns(self):
        first = load_instruction_dataset(
            self.path, self.tokenizer, context_length=16,
            validation_fraction=0.25, seed=7,
        )
        second = load_instruction_dataset(
            self.path, self.tokenizer, context_length=16,
            validation_fraction=0.25, seed=7,
        )
        train, train_mask, train_starts, val, val_mask, val_starts, info = first
        self.assertTrue(torch.equal(train, second[0]))
        self.assertTrue(torch.equal(val, second[3]))
        self.assertGreater(int(train_mask.sum()), 0)
        self.assertGreater(int(val_mask.sum()), 0)
        self.assertEqual(info["format"], "instruction_jsonl_v1")
        self.assertEqual(info["train_examples"] + info["validation_examples"], 20)

        # The role prefix is excluded from loss, while answer text is supervised.
        decoded = self.tokenizer.decode(train.tolist())
        first_assistant = decoded.find("ASSISTANT:\n")
        self.assertGreaterEqual(first_assistant, 0)
        prefix_end = first_assistant + len("ASSISTANT:\n")
        self.assertTrue(torch.all(train_mask[:prefix_end] == 0))
        self.assertTrue(torch.any(train_mask[prefix_end:].bool()))
        marker_position = decoded.find(ASSISTANT_END_MARKER)
        self.assertGreaterEqual(marker_position, 0)
        marker_end = marker_position + len(ASSISTANT_END_MARKER)
        self.assertTrue(torch.all(train_mask[marker_position:marker_end] == 1))

    def test_batch_contains_supervised_targets_only(self):
        train, train_mask, starts, _, _, _, _ = load_instruction_dataset(
            self.path, self.tokenizer, context_length=16,
            validation_fraction=0.25, seed=7,
        )
        x, y, mask = get_instruction_batch(
            train, train_mask, starts, batch_size=4,
            context_length=16, device="cpu",
        )
        self.assertEqual(tuple(x.shape), (4, 16))
        self.assertEqual(tuple(y.shape), (4, 16))
        self.assertEqual(tuple(mask.shape), (4, 16))
        self.assertTrue(torch.all(mask.any(dim=1)))

    def test_windows_never_cross_conversation_boundaries(self):
        # The aggregate stream is long enough, but no individual example is
        # long enough to make a context window. Concatenation must not hide this.
        with self.assertRaisesRegex(ValueError, "train windows"):
            load_instruction_dataset(
                self.path, self.tokenizer, context_length=256,
                validation_fraction=0.25, seed=7,
            )

    def test_requires_valid_supervised_windows_in_both_splits(self):
        self.path.write_text(
            json.dumps(self.records[0]) + "\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "train windows|validation windows"):
            load_instruction_dataset(
                self.path, self.tokenizer, context_length=16,
                validation_fraction=0.5, seed=1,
            )


if __name__ == "__main__":
    unittest.main()
