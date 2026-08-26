import json
import tempfile
import unittest
from pathlib import Path

from budgetrag.baselines.direct import (
    DirectBaselineConfig,
    DirectBaselineResult,
    DirectPredictionErrorCode,
)
from budgetrag.baselines.direct_jsonl import (
    DirectResultJsonlError,
    iter_direct_results_jsonl,
    write_direct_results_jsonl,
)


class DirectBaselineJsonlTest(unittest.TestCase):
    def setUp(self) -> None:
        self.config = DirectBaselineConfig(max_new_tokens=32)

    def build_success(self, sample_id: str) -> DirectBaselineResult:
        return DirectBaselineResult(
            sample_id=sample_id,
            question="Who wrote Hamlet?",
            raw_output=" William Shakespeare ",
            predicted_answer="William Shakespeare",
            normalized_answer="william shakespeare",
            input_token_count=30,
            generated_token_count=4,
            config=self.config,
        )

    def build_empty(self, sample_id: str) -> DirectBaselineResult:
        return DirectBaselineResult(
            sample_id=sample_id,
            question="Who wrote Hamlet?",
            raw_output=" \n",
            predicted_answer=None,
            normalized_answer=None,
            input_token_count=30,
            generated_token_count=1,
            config=self.config,
            error_code=DirectPredictionErrorCode.EMPTY_OUTPUT,
            error_message="model returned an empty answer.",
        )

    def test_atomically_writes_and_streams_success_and_error_results(self) -> None:
        results = (
            self.build_success("sample-001"),
            self.build_empty("sample-002"),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "direct.jsonl"

            count = write_direct_results_jsonl(path, results)
            loaded = tuple(iter_direct_results_jsonl(path))
            payloads = [json.loads(line) for line in path.read_text().splitlines()]

        self.assertEqual(count, 2)
        self.assertEqual(loaded, results)
        self.assertEqual(payloads, [result.to_payload() for result in results])

    def test_failed_iteration_preserves_old_file_and_cleans_temporary_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "direct.jsonl"
            path.write_text("old complete content\n", encoding="utf-8")

            def broken_input():
                yield self.build_success("sample-001")
                raise RuntimeError("simulated generation failure")

            with self.assertRaisesRegex(RuntimeError, "generation failure"):
                write_direct_results_jsonl(path, broken_input())

            self.assertEqual(path.read_text(), "old complete content\n")
            self.assertEqual(list(Path(directory).iterdir()), [path])

    def test_reports_exact_line_for_blank_malformed_or_duplicate_json(self) -> None:
        valid_line = json.dumps(self.build_success("sample-001").to_payload())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "direct.jsonl"
            for bad_line, expected_message in (
                ("", "blank line"),
                ('{"schema_version":', "invalid JSON"),
                ('{"x":1,"x":2}', "duplicate JSON field"),
            ):
                with self.subTest(bad_line=bad_line):
                    path.write_text(
                        valid_line + "\n" + bad_line + "\n",
                        encoding="utf-8",
                    )
                    with self.assertRaises(DirectResultJsonlError) as context:
                        tuple(iter_direct_results_jsonl(path))
                    self.assertEqual(context.exception.line_number, 2)
                    self.assertIn(expected_message, str(context.exception))

    def test_rejects_tampered_redundant_fields_with_line_number(self) -> None:
        payload = self.build_success("sample-001").to_payload()
        payload["token_usage"]["total"] = 999
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "direct.jsonl"
            path.write_text(json.dumps(payload) + "\n", encoding="utf-8")

            with self.assertRaises(DirectResultJsonlError) as context:
                tuple(iter_direct_results_jsonl(path))

        self.assertEqual(context.exception.line_number, 1)
        self.assertIn("total does not match", str(context.exception))

    def test_rejects_duplicate_ids_and_mixed_configs(self) -> None:
        first = self.build_success("sample-001")
        duplicate = self.build_empty("sample-001")
        mixed_config = DirectBaselineResult(
            sample_id="sample-002",
            question="Who wrote Hamlet?",
            raw_output="Shakespeare",
            predicted_answer="Shakespeare",
            normalized_answer="shakespeare",
            input_token_count=30,
            generated_token_count=2,
            config=DirectBaselineConfig(max_new_tokens=16),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "direct.jsonl"
            path.write_text("old complete content\n", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "duplicate Direct sample_id"):
                write_direct_results_jsonl(path, [first, duplicate])
            self.assertEqual(path.read_text(), "old complete content\n")

            with self.assertRaisesRegex(ValueError, "same config"):
                write_direct_results_jsonl(path, [first, mixed_config])
            self.assertEqual(path.read_text(), "old complete content\n")

    def test_rejects_empty_or_non_result_input_without_replacing_target(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "direct.jsonl"
            path.write_text("old complete content\n", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "must not be empty"):
                write_direct_results_jsonl(path, [])
            self.assertEqual(path.read_text(), "old complete content\n")

            with self.assertRaisesRegex(TypeError, r"results\[0\]"):
                write_direct_results_jsonl(
                    path,
                    ["not a result"],  # type: ignore[list-item]
                )
            self.assertEqual(path.read_text(), "old complete content\n")


if __name__ == "__main__":
    unittest.main()
