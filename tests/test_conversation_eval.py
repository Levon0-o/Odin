import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from odin.conversation_eval import (
    BenchmarkFormatError,
    ConversationCase,
    evaluate_cases,
    load_cases,
    score_response,
    write_report,
)
from odin.jarvis.providers.base import AIMessage, AIProvider, AIReply


class FakeProvider(AIProvider):
    name = "fixture"

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []
        self.model_id = "fixture-model"
        self.device = "cpu"

    async def complete(self, messages, *, timeout=60.0):
        self.calls.append(tuple(messages))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return AIReply(
            provider=self.name,
            model=self.model_id,
            content=reply,
        )


class ConversationBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "benchmark.jsonl"

    def tearDown(self):
        self.temp.cleanup()

    @staticmethod
    def record(case_id="basic", messages=None, expected_any=None):
        return {
            "id": case_id,
            "category": "general",
            "messages": messages or [{"role": "user", "content": "What is 2 + 2?"}],
            "expected_any": expected_any or [["4"]],
        }

    def write_records(self, records):
        self.path.write_text(
            "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in records),
            encoding="utf-8",
        )

    def test_committed_held_out_benchmark_has_twelve_cases(self):
        benchmark = Path(__file__).resolve().parents[1] / "data" / "conversation_eval.v1.jsonl"

        cases = load_cases(benchmark)

        self.assertEqual(len(cases), 12)
        self.assertTrue(any(len(case.messages) > 1 for case in cases))
        self.assertEqual(len({case.case_id for case in cases}), 12)

    def test_loads_single_turn_and_multi_turn_cases(self):
        records = [
            self.record(),
            self.record(
                case_id="follow-up",
                messages=[
                    {"role": "user", "content": "My car is petrol."},
                    {"role": "assistant", "content": "Understood."},
                    {"role": "user", "content": "What fuel does it use?"},
                ],
                expected_any=[["petrol", "gasoline"]],
            ),
        ]
        self.write_records(records)

        cases = load_cases(self.path)

        self.assertEqual(len(cases), 2)
        self.assertEqual(cases[1].messages[-1], AIMessage("user", "What fuel does it use?"))
        self.assertEqual(cases[1].expected_any, (("petrol", "gasoline"),))

    def test_rejects_duplicate_case_ids(self):
        self.write_records([self.record(), self.record()])
        with self.assertRaisesRegex(BenchmarkFormatError, "repeats case id"):
            load_cases(self.path)

    def test_rejects_conversation_that_does_not_end_with_user(self):
        self.write_records([
            self.record(messages=[
                {"role": "user", "content": "Hello."},
                {"role": "assistant", "content": "Hi."},
            ])
        ])
        with self.assertRaisesRegex(BenchmarkFormatError, "must end with a user message"):
            load_cases(self.path)

    def test_rejects_invalid_turn_order(self):
        self.write_records([
            self.record(messages=[
                {"role": "user", "content": "Hello."},
                {"role": "user", "content": "Again."},
            ])
        ])
        with self.assertRaisesRegex(BenchmarkFormatError, "expected 'assistant'"):
            load_cases(self.path)

    def test_rejects_unknown_fields(self):
        record = self.record()
        record["expected_exact"] = "4"
        self.write_records([record])
        with self.assertRaisesRegex(BenchmarkFormatError, "unknown fields"):
            load_cases(self.path)

    def test_scores_case_insensitive_alternative_phrases(self):
        case = ConversationCase(
            case_id="score",
            category="general",
            messages=(AIMessage("user", "Question?"),),
            expected_any=(("anti-lock braking system", "abs"), ("hydraulic",)),
        )

        result = score_response(case, "ABS is a hydraulic braking control system.")

        self.assertEqual(result.expected_groups_total, 2)
        self.assertEqual(result.expected_groups_matched, 2)
        self.assertTrue(result.all_expected_groups_matched)
        self.assertEqual(result.expected_group_coverage, 1.0)

    def test_partial_phrase_coverage_is_not_reported_as_full_match(self):
        case = ConversationCase(
            case_id="partial",
            category="general",
            messages=(AIMessage("user", "Question?"),),
            expected_any=(("air",), ("fuel",)),
        )

        result = score_response(case, "A petrol engine needs air.")

        self.assertEqual(result.expected_groups_matched, 1)
        self.assertEqual(result.expected_group_coverage, 0.5)
        self.assertFalse(result.all_expected_groups_matched)

    def test_evaluation_continues_after_one_provider_failure(self):
        cases = (
            ConversationCase(
                "first", "math", (AIMessage("user", "2 + 2?"),), (("4",),)
            ),
            ConversationCase(
                "second", "math", (AIMessage("user", "3 + 3?"),), (("6",),)
            ),
        )
        provider = FakeProvider(["4", RuntimeError("fixture failure")])

        report = asyncio.run(evaluate_cases(cases, provider))

        self.assertEqual(len(provider.calls), 2)
        self.assertEqual(report.total_cases, 2)
        self.assertEqual(report.successful_cases, 1)
        self.assertEqual(report.expected_group_coverage, 0.5)
        self.assertEqual(report.results[1].error_type, "RuntimeError")

    def test_report_is_written_as_valid_json(self):
        case = ConversationCase(
            "basic", "math", (AIMessage("user", "2 + 2?"),), (("4",),)
        )
        report = asyncio.run(evaluate_cases((case,), FakeProvider(["4"])))
        destination = Path(self.temp.name) / "nested" / "report.json"

        write_report(report, destination)

        payload = json.loads(destination.read_text(encoding="utf-8"))
        self.assertEqual(payload["total_cases"], 1)
        self.assertEqual(payload["expected_group_coverage"], 1.0)
        self.assertIn("metric_scope", payload)


if __name__ == "__main__":
    unittest.main()
