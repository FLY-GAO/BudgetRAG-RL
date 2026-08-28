import json
import tempfile
import unittest
from pathlib import Path

from budgetrag.baselines.fixed_rag import (
    FixedRAGConfig,
    FixedRAGPredictionErrorCode,
    FixedRAGResult,
)
from budgetrag.baselines.fixed_rag_jsonl import (
    FixedRAGResultJsonlError,
    iter_fixed_rag_results_jsonl,
    write_fixed_rag_results_jsonl,
)
from budgetrag.environment.actions import SearchAction
from budgetrag.environment.observation import build_search_observation
from budgetrag.retrieval.bm25 import BM25Index
from budgetrag.retrieval.corpus import build_document_record


class FixedRAGJsonlTest(unittest.TestCase):
    def setUp(self) -> None:
        self.question = "Who wrote Hamlet?"
        self.config = FixedRAGConfig(top_k=1, max_new_tokens=32)
        document = build_document_record(
            "Hamlet",
            [
                "Hamlet is a tragedy.",
                "It was written by William Shakespeare.",
            ],
        )
        search_results = BM25Index([document]).search(self.question, top_k=1)
        self.observation = build_search_observation(
            SearchAction(self.question),
            search_results,
        )

    def build_success(
        self,
        sample_id: str,
        *,
        config: FixedRAGConfig | None = None,
    ) -> FixedRAGResult:
        return FixedRAGResult(
            sample_id=sample_id,
            question=self.question,
            observation=self.observation,
            raw_output=" William Shakespeare ",
            predicted_answer="William Shakespeare",
            normalized_answer="william shakespeare",
            retrieved_context_token_count=24,
            input_token_count=80,
            generated_token_count=4,
            config=config or self.config,
        )

    def build_empty(self, sample_id: str) -> FixedRAGResult:
        return FixedRAGResult(
            sample_id=sample_id,
            question=self.question,
            observation=self.observation,
            raw_output=" \n",
            predicted_answer=None,
            normalized_answer=None,
            retrieved_context_token_count=24,
            input_token_count=80,
            generated_token_count=1,
            config=self.config,
            error_code=FixedRAGPredictionErrorCode.EMPTY_OUTPUT,
            error_message="model returned an empty answer.",
        )

    def test_atomically_writes_and_streams_success_and_error_results(self) -> None:
        results = (
            self.build_success("sample-001"),
            self.build_empty("sample-002"),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixed-rag.jsonl"

            count = write_fixed_rag_results_jsonl(path, results)
            loaded = tuple(iter_fixed_rag_results_jsonl(path))
            payloads = [json.loads(line) for line in path.read_text().splitlines()]

        self.assertEqual(count, 2)
        self.assertEqual(loaded, results)
        self.assertEqual(payloads, [result.to_payload() for result in results])

    def test_failed_iteration_preserves_old_file_and_cleans_temporary_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixed-rag.jsonl"
            path.write_text("old complete content\n", encoding="utf-8")

            def broken_input():
                yield self.build_success("sample-001")
                raise RuntimeError("simulated generation failure")

            with self.assertRaisesRegex(RuntimeError, "generation failure"):
                write_fixed_rag_results_jsonl(path, broken_input())

            self.assertEqual(path.read_text(), "old complete content\n")
            self.assertEqual(list(Path(directory).iterdir()), [path])

    def test_reports_exact_line_for_invalid_json(self) -> None:
        valid_line = json.dumps(self.build_success("sample-001").to_payload())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixed-rag.jsonl"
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
                    with self.assertRaises(FixedRAGResultJsonlError) as context:
                        tuple(iter_fixed_rag_results_jsonl(path))
                    self.assertEqual(context.exception.line_number, 2)
                    self.assertIn(expected_message, str(context.exception))

    def test_rejects_tampered_redundant_and_nested_fields(self) -> None:
        clean_payload = self.build_success("sample-001").to_payload()
        mutations = (
            (
                "total tokens",
                lambda payload: payload["token_usage"].__setitem__("total", 999),
                "total does not match",
            ),
            (
                "query",
                lambda payload: payload["retrieval"].__setitem__(
                    "query", "different query"
                ),
                "query must equal question",
            ),
            (
                "rank",
                lambda payload: payload["retrieval"]["documents"][0].__setitem__(
                    "rank", 2
                ),
                "ranks must be contiguous",
            ),
            (
                "evidence id",
                lambda payload: payload["retrieval"]["documents"][0][
                    "sentences"
                ][0].__setitem__("evidence_id", "forged:sent:0"),
                "evidence_id does not match",
            ),
            (
                "normalized answer",
                lambda payload: payload["prediction"].__setitem__(
                    "normalized_answer", "wrong"
                ),
                "normalized_answer does not match",
            ),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixed-rag.jsonl"
            for name, mutate, expected_message in mutations:
                with self.subTest(name=name):
                    payload = json.loads(json.dumps(clean_payload))
                    mutate(payload)
                    path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
                    with self.assertRaises(FixedRAGResultJsonlError) as context:
                        tuple(iter_fixed_rag_results_jsonl(path))
                    self.assertEqual(context.exception.line_number, 1)
                    self.assertIn(expected_message, str(context.exception))

    def test_rejects_duplicate_ids_and_mixed_configs_on_write_or_read(self) -> None:
        first = self.build_success("sample-001")
        duplicate = self.build_empty("sample-001")
        mixed = self.build_success(
            "sample-002",
            config=FixedRAGConfig(top_k=1, max_new_tokens=16),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixed-rag.jsonl"
            path.write_text("old complete content\n", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "duplicate Fixed RAG"):
                write_fixed_rag_results_jsonl(path, [first, duplicate])
            self.assertEqual(path.read_text(), "old complete content\n")

            with self.assertRaisesRegex(ValueError, "same config"):
                write_fixed_rag_results_jsonl(path, [first, mixed])
            self.assertEqual(path.read_text(), "old complete content\n")

            path.write_text(
                json.dumps(first.to_payload())
                + "\n"
                + json.dumps(duplicate.to_payload())
                + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(FixedRAGResultJsonlError) as context:
                tuple(iter_fixed_rag_results_jsonl(path))
            self.assertEqual(context.exception.line_number, 2)
            self.assertIn("duplicate Fixed RAG", str(context.exception))

    def test_rejects_empty_or_non_result_input_without_replacing_target(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixed-rag.jsonl"
            path.write_text("old complete content\n", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "must not be empty"):
                write_fixed_rag_results_jsonl(path, [])
            self.assertEqual(path.read_text(), "old complete content\n")

            with self.assertRaisesRegex(TypeError, r"results\[0\]"):
                write_fixed_rag_results_jsonl(
                    path,
                    ["not a result"],  # type: ignore[list-item]
                )
            self.assertEqual(path.read_text(), "old complete content\n")


if __name__ == "__main__":
    unittest.main()
