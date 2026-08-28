import copy
import json
import tempfile
import unittest
from collections.abc import Sequence
from pathlib import Path

from budgetrag.agents.prompting import ChatMessage
from budgetrag.agents.qwen import GenerationResult
from budgetrag.baselines.react import ReActConfig, ReActResult, run_react
from budgetrag.baselines.react_jsonl import (
    ReActResultJsonlError,
    iter_react_results_jsonl,
    react_result_from_payload,
    write_react_results_jsonl,
)
from budgetrag.retrieval.corpus import build_sample_documents


class FakeGenerator:
    def __init__(self, raw_outputs: list[str]) -> None:
        self._outputs = iter(raw_outputs)

    def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        max_new_tokens: int,
    ) -> GenerationResult:
        raw_text = next(self._outputs)
        return GenerationResult(raw_text, 100, 10)


class ReActPayloadRestoreTest(unittest.TestCase):
    def setUp(self) -> None:
        self.documents = build_sample_documents(
            ["Johnny Galecki", "Distractor"],
            [
                ["Johnny Galecki appeared in Roseanne."],
                ["This paragraph is unrelated."],
            ],
        )
        self.question = "Who appeared in Roseanne?"
        self.evidence_id = self.documents[0]["sentences"][0]["evidence_id"]
        self.config = ReActConfig(top_k=1)

    def build_answered_result(
        self,
        sample_id: str = "sample-001",
        *,
        config: ReActConfig | None = None,
    ) -> ReActResult:
        answer = json.dumps(
            {
                "action": "answer",
                "answer": "Johnny Galecki",
                "evidence": [self.evidence_id],
            },
            separators=(",", ":"),
        )
        return run_react(
            sample_id,
            self.question,
            self.documents,
            FakeGenerator(
                [
                    '{"action":"search","query":"Roseanne actor"}',
                    answer,
                ]
            ),
            config=config or self.config,
        )

    def build_invalid_result(self) -> ReActResult:
        return run_react(
            "sample-invalid",
            self.question,
            self.documents,
            FakeGenerator(["not json"]),
            config=self.config,
        )

    def build_over_budget_result(self) -> ReActResult:
        return run_react(
            "sample-budget",
            self.question,
            self.documents,
            FakeGenerator(
                [
                    '{"action":"search","query":"Roseanne actor"}',
                    '{"action":"search","query":"another query"}',
                ]
            ),
            config=ReActConfig(top_k=1, max_search_calls=1, max_steps=2),
        )

    def assert_round_trip(self, result: ReActResult) -> None:
        json_data = json.loads(
            json.dumps(result.to_payload(), ensure_ascii=False, allow_nan=False)
        )
        restored = react_result_from_payload(json_data)
        self.assertEqual(restored, result)
        self.assertEqual(restored.to_payload(), result.to_payload())

    def test_round_trips_answered_invalid_and_over_budget_results(self) -> None:
        self.assert_round_trip(self.build_answered_result())
        self.assert_round_trip(self.build_invalid_result())
        self.assert_round_trip(self.build_over_budget_result())

    def test_rejects_unknown_schema_method_and_fields(self) -> None:
        original = self.build_answered_result().to_payload()
        for mutation in (
            lambda value: value.__setitem__("schema_version", 2),
            lambda value: value.__setitem__("method", "fixed_rag"),
            lambda value: value.__setitem__("future_field", "unknown"),
        ):
            payload = copy.deepcopy(original)
            mutation(payload)
            with self.assertRaises(ValueError):
                react_result_from_payload(payload)

    def test_rejects_bool_tokens_and_tampered_redundant_values(self) -> None:
        original = self.build_answered_result().to_payload()
        mutations = (
            lambda value: value["token_usage"]["steps"][0].__setitem__(
                "input", True
            ),
            lambda value: value["token_usage"].__setitem__("total", 999),
            lambda value: value["behavior"].__setitem__("search_calls", 0),
            lambda value: value["prediction"].__setitem__(
                "normalized_answer", "tampered"
            ),
        )
        for mutation in mutations:
            payload = copy.deepcopy(original)
            mutation(payload)
            with self.assertRaises(ValueError):
                react_result_from_payload(payload)

    def test_rejects_trajectory_with_mismatched_document_and_evidence_ids(
        self,
    ) -> None:
        payload = copy.deepcopy(self.build_answered_result().to_payload())
        first_document = payload["trajectory"]["steps"][0]["observation"][
            "documents"
        ][0]
        first_document["doc_id"] = "tampered-document"

        with self.assertRaisesRegex(ValueError, "evidence_id does not match"):
            react_result_from_payload(payload)

    def test_rejects_missing_token_step_and_invalid_termination(self) -> None:
        original = self.build_answered_result().to_payload()

        missing_step = copy.deepcopy(original)
        missing_step["token_usage"]["steps"].pop()
        with self.assertRaises(ValueError):
            react_result_from_payload(missing_step)

        invalid_stop = copy.deepcopy(original)
        invalid_stop["termination"]["runner_stop_reason"] = "unknown"
        with self.assertRaisesRegex(ValueError, "unknown.*stop reason"):
            react_result_from_payload(invalid_stop)

    def test_atomically_writes_and_streams_react_results(self) -> None:
        results = (
            self.build_answered_result("sample-001"),
            self.build_invalid_result(),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "react.jsonl"

            count = write_react_results_jsonl(path, results)
            loaded = tuple(iter_react_results_jsonl(path))
            payloads = [json.loads(line) for line in path.read_text().splitlines()]

        self.assertEqual(count, 2)
        self.assertEqual(loaded, results)
        self.assertEqual(payloads, [result.to_payload() for result in results])

    def test_failed_iteration_preserves_old_file_and_removes_temporary(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "react.jsonl"
            path.write_text("old complete content\n", encoding="utf-8")

            def broken_input():
                yield self.build_answered_result()
                raise RuntimeError("simulated rollout failure")

            with self.assertRaisesRegex(RuntimeError, "rollout failure"):
                write_react_results_jsonl(path, broken_input())

            self.assertEqual(path.read_text(), "old complete content\n")
            self.assertEqual(list(Path(directory).iterdir()), [path])

    def test_reports_exact_line_for_damaged_json(self) -> None:
        valid_line = json.dumps(self.build_answered_result().to_payload())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "react.jsonl"
            for bad_line, expected_message in (
                ("", "blank line"),
                ('{"schema_version":', "invalid JSON"),
                ('{"x":1,"x":2}', "duplicate JSON field"),
                ('{"score":NaN}', "non-standard JSON constant"),
            ):
                with self.subTest(bad_line=bad_line):
                    path.write_text(
                        valid_line + "\n" + bad_line + "\n",
                        encoding="utf-8",
                    )
                    with self.assertRaises(ReActResultJsonlError) as context:
                        tuple(iter_react_results_jsonl(path))
                    self.assertEqual(context.exception.line_number, 2)
                    self.assertIn(expected_message, str(context.exception))

    def test_rejects_duplicate_ids_and_mixed_configs_on_write_and_read(
        self,
    ) -> None:
        first = self.build_answered_result("sample-001")
        duplicate = self.build_answered_result("sample-001")
        mixed = self.build_answered_result(
            "sample-002",
            config=ReActConfig(top_k=1, max_new_tokens=64),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "react.jsonl"
            path.write_text("old complete content\n", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "duplicate ReAct"):
                write_react_results_jsonl(path, [first, duplicate])
            self.assertEqual(path.read_text(), "old complete content\n")

            with self.assertRaisesRegex(ValueError, "same config"):
                write_react_results_jsonl(path, [first, mixed])
            self.assertEqual(path.read_text(), "old complete content\n")

            for second, expected_message in (
                (duplicate, "duplicate ReAct"),
                (mixed, "same config"),
            ):
                with self.subTest(expected_message=expected_message):
                    path.write_text(
                        json.dumps(first.to_payload())
                        + "\n"
                        + json.dumps(second.to_payload())
                        + "\n",
                        encoding="utf-8",
                    )
                    with self.assertRaises(ReActResultJsonlError) as context:
                        tuple(iter_react_results_jsonl(path))
                    self.assertEqual(context.exception.line_number, 2)
                    self.assertIn(expected_message, str(context.exception))

    def test_rejects_empty_or_non_result_without_replacing_target(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "react.jsonl"
            path.write_text("old complete content\n", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "must not be empty"):
                write_react_results_jsonl(path, [])
            self.assertEqual(path.read_text(), "old complete content\n")

            with self.assertRaisesRegex(TypeError, r"results\[0\]"):
                write_react_results_jsonl(
                    path,
                    ["not a result"],  # type: ignore[list-item]
                )
            self.assertEqual(path.read_text(), "old complete content\n")


if __name__ == "__main__":
    unittest.main()
