"""验证Fixed 2-Step结果Payload能够被严格、可信地恢复。"""

from copy import deepcopy
from dataclasses import replace
import json
import tempfile
import unittest
from pathlib import Path

from budgetrag.baselines.fixed_2step import (
    Fixed2StepConfig,
    Fixed2StepErrorCode,
    Fixed2StepResult,
    merge_fixed_2step_observations,
    parse_fixed_2step_query,
)
from budgetrag.baselines.fixed_2step_jsonl import (
    Fixed2StepResultJsonlError,
    fixed_2step_result_from_payload,
    iter_fixed_2step_results_jsonl,
    write_fixed_2step_results_jsonl,
)
from budgetrag.environment.actions import SearchAction
from budgetrag.environment.observation import build_search_observation
from budgetrag.retrieval.bm25 import SearchResult
from budgetrag.retrieval.corpus import build_document_record


QUESTION = "What nationality was the director of Ed Wood?"
SECOND_QUERY = "Tim Burton nationality"
QUERY_OUTPUT = '{"action":"search","query":"Tim Burton nationality"}'
CONFIG = Fixed2StepConfig(
    top_k=1,
    query_max_new_tokens=16,
    answer_max_new_tokens=8,
)


def make_observation(
    query: str,
    title: str,
    sentence: str,
    score: float,
):
    """构造一条最小Observation，让测试专注于Payload恢复而非Retriever。"""
    result: SearchResult = {
        "rank": 1,
        "score": score,
        "document": build_document_record(title, [sentence]),
    }
    return build_search_observation(SearchAction(query), [result])


def make_success_result() -> Fixed2StepResult:
    first = make_observation(
        QUESTION,
        "Ed Wood (film)",
        "The film was directed by Tim Burton.",
        6.0,
    )
    second = make_observation(
        SECOND_QUERY,
        "Tim Burton",
        "Tim Burton is an American filmmaker.",
        8.0,
    )
    return Fixed2StepResult(
        sample_id="sample-success",
        question=QUESTION,
        first_observation=first,
        second_query_raw_output=QUERY_OUTPUT,
        second_query_action=SearchAction(SECOND_QUERY),
        second_observation=second,
        merged_context=merge_fixed_2step_observations(first, second),
        answer_raw_output="  American  ",
        predicted_answer="American",
        normalized_answer="american",
        first_context_token_count=8,
        final_context_token_count=15,
        query_input_token_count=50,
        query_generated_token_count=7,
        answer_input_token_count=90,
        answer_generated_token_count=2,
        config=CONFIG,
        error_code=None,
        error_message=None,
        second_query_parse_error=None,
    )


def make_query_failure_result() -> Fixed2StepResult:
    first = make_observation(
        QUESTION,
        "Ed Wood (film)",
        "The film was directed by Tim Burton.",
        6.0,
    )
    parsed = parse_fixed_2step_query("not JSON")
    return Fixed2StepResult(
        sample_id="sample-query-failure",
        question=QUESTION,
        first_observation=first,
        second_query_raw_output="not JSON",
        second_query_action=None,
        second_observation=None,
        merged_context=None,
        answer_raw_output=None,
        predicted_answer=None,
        normalized_answer=None,
        first_context_token_count=8,
        final_context_token_count=0,
        query_input_token_count=50,
        query_generated_token_count=3,
        answer_input_token_count=0,
        answer_generated_token_count=0,
        config=CONFIG,
        error_code=Fixed2StepErrorCode.SECOND_QUERY_ACTION_PARSE_ERROR,
        error_message=parsed.error_message,
        second_query_parse_error=parsed.action_parse_error,
    )


def make_empty_answer_result() -> Fixed2StepResult:
    first = make_observation(
        QUESTION,
        "Ed Wood (film)",
        "The film was directed by Tim Burton.",
        6.0,
    )
    second = make_observation(
        SECOND_QUERY,
        "Tim Burton",
        "Tim Burton is an American filmmaker.",
        8.0,
    )
    return Fixed2StepResult(
        sample_id="sample-empty-answer",
        question=QUESTION,
        first_observation=first,
        second_query_raw_output=QUERY_OUTPUT,
        second_query_action=SearchAction(SECOND_QUERY),
        second_observation=second,
        merged_context=merge_fixed_2step_observations(first, second),
        answer_raw_output=" \n",
        predicted_answer=None,
        normalized_answer=None,
        first_context_token_count=8,
        final_context_token_count=15,
        query_input_token_count=50,
        query_generated_token_count=7,
        answer_input_token_count=90,
        answer_generated_token_count=1,
        config=CONFIG,
        error_code=Fixed2StepErrorCode.EMPTY_ANSWER,
        error_message="model returned an empty final answer.",
        second_query_parse_error=None,
    )


class Fixed2StepPayloadRestoreTest(unittest.TestCase):
    def test_success_and_expected_failures_round_trip(self) -> None:
        """成功与模型失败都属于实验事实，必须能够无损恢复。"""
        for original in (
            make_success_result(),
            make_query_failure_result(),
            make_empty_answer_result(),
        ):
            with self.subTest(sample_id=original.sample_id):
                restored = fixed_2step_result_from_payload(original.to_payload())

                self.assertEqual(restored, original)
                self.assertEqual(restored.to_payload(), original.to_payload())

    def test_rejects_wrong_version_method_and_unknown_field(self) -> None:
        original = make_success_result().to_payload()

        bad_version = deepcopy(original)
        bad_version["schema_version"] = 2
        with self.assertRaisesRegex(ValueError, "unsupported.*schema version"):
            fixed_2step_result_from_payload(bad_version)

        bad_method = deepcopy(original)
        bad_method["method"] = "fixed_rag"
        with self.assertRaisesRegex(ValueError, "unsupported baseline method"):
            fixed_2step_result_from_payload(bad_method)

        unknown_field = deepcopy(original)
        unknown_field["unexpected"] = "silent format drift"
        with self.assertRaisesRegex(ValueError, "fields mismatch"):
            fixed_2step_result_from_payload(unknown_field)

    def test_rejects_tampered_redundant_values(self) -> None:
        """汇总字段必须由基础记录重算，不能把磁盘中的数字直接当真。"""
        original = make_success_result().to_payload()
        tampered_payloads = []

        bad_search_calls = deepcopy(original)
        bad_search_calls["retrieval"]["search_calls"] = 1
        tampered_payloads.append(bad_search_calls)

        bad_merge_reference = deepcopy(original)
        bad_merge_reference["retrieval"]["merged_context"]["documents"][1][
            "doc_id"
        ] = "forged-document-id"
        tampered_payloads.append(bad_merge_reference)

        bad_diagnostic = deepcopy(original)
        bad_diagnostic["retrieval"]["diagnostics"]["unique_documents"] = 999
        tampered_payloads.append(bad_diagnostic)

        bad_token_total = deepcopy(original)
        bad_token_total["token_usage"]["total"] += 1
        tampered_payloads.append(bad_token_total)

        for payload in tampered_payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "canonical"):
                    fixed_2step_result_from_payload(payload)

    def test_rejects_inconsistent_nested_data_and_loose_integer_type(self) -> None:
        original = make_success_result().to_payload()

        bad_action = deepcopy(original)
        bad_action["second_query_generation"]["action"]["query"] = "other query"
        with self.assertRaisesRegex(ValueError, "raw_output does not match"):
            fixed_2step_result_from_payload(bad_action)

        bad_evidence_id = deepcopy(original)
        bad_evidence_id["retrieval"]["first"]["documents"][0]["sentences"][0][
            "evidence_id"
        ] = "forged-evidence-id"
        with self.assertRaisesRegex(ValueError, "evidence_id does not match"):
            fixed_2step_result_from_payload(bad_evidence_id)

        bool_token_count = deepcopy(original)
        bool_token_count["token_usage"]["query_generation"]["input"] = True
        with self.assertRaisesRegex(TypeError, "must be an integer"):
            fixed_2step_result_from_payload(bool_token_count)

        unknown_nested_field = deepcopy(original)
        unknown_nested_field["prediction"]["confidence"] = 0.99
        with self.assertRaisesRegex(ValueError, "fields mismatch"):
            fixed_2step_result_from_payload(unknown_nested_field)


class Fixed2StepJsonlFileTest(unittest.TestCase):
    def test_atomically_writes_and_streams_success_and_error_results(self) -> None:
        results = (
            make_success_result(),
            make_query_failure_result(),
            make_empty_answer_result(),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixed-2step.jsonl"

            count = write_fixed_2step_results_jsonl(path, results)
            loaded = tuple(iter_fixed_2step_results_jsonl(path))
            payloads = [json.loads(line) for line in path.read_text().splitlines()]

        self.assertEqual(count, 3)
        self.assertEqual(loaded, results)
        self.assertEqual(payloads, [result.to_payload() for result in results])

    def test_write_failure_preserves_old_file_and_cleans_temporary_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixed-2step.jsonl"
            path.write_text("old complete content\n", encoding="utf-8")

            def broken_input():
                yield make_success_result()
                raise RuntimeError("simulated generation failure")

            with self.assertRaisesRegex(RuntimeError, "generation failure"):
                write_fixed_2step_results_jsonl(path, broken_input())
            self.assertEqual(path.read_text(), "old complete content\n")
            self.assertEqual(list(Path(directory).iterdir()), [path])

            with self.assertRaisesRegex(ValueError, "must not be empty"):
                write_fixed_2step_results_jsonl(path, [])
            with self.assertRaisesRegex(TypeError, r"results\[0\]"):
                write_fixed_2step_results_jsonl(
                    path,
                    ["not a result"],  # type: ignore[list-item]
                )
            self.assertEqual(path.read_text(), "old complete content\n")

    def test_reports_exact_line_for_invalid_json_or_payload(self) -> None:
        valid_line = json.dumps(make_success_result().to_payload())
        bad_inputs = (
            ("", "blank line"),
            ('{"schema_version":', "invalid JSON"),
            ('{"x":1,"x":2}', "duplicate JSON field"),
            ('{"score":NaN}', "non-standard JSON constant"),
            (json.dumps({"schema_version": 1}), "fields mismatch"),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixed-2step.jsonl"
            for bad_line, expected_message in bad_inputs:
                with self.subTest(bad_line=bad_line):
                    path.write_text(
                        valid_line + "\n" + bad_line + "\n",
                        encoding="utf-8",
                    )
                    with self.assertRaises(Fixed2StepResultJsonlError) as context:
                        tuple(iter_fixed_2step_results_jsonl(path))
                    self.assertEqual(context.exception.line_number, 2)
                    self.assertEqual(context.exception.path, path)
                    self.assertIn(expected_message, str(context.exception))

    def test_rejects_duplicate_ids_and_mixed_configs_on_write_or_read(self) -> None:
        first = make_success_result()
        duplicate = replace(make_empty_answer_result(), sample_id=first.sample_id)
        mixed = replace(
            make_empty_answer_result(),
            sample_id="sample-mixed-config",
            config=Fixed2StepConfig(
                top_k=2,
                query_max_new_tokens=16,
                answer_max_new_tokens=8,
            ),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixed-2step.jsonl"
            path.write_text("old complete content\n", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "duplicate Fixed 2-Step"):
                write_fixed_2step_results_jsonl(path, [first, duplicate])
            self.assertEqual(path.read_text(), "old complete content\n")

            with self.assertRaisesRegex(ValueError, "same config"):
                write_fixed_2step_results_jsonl(path, [first, mixed])
            self.assertEqual(path.read_text(), "old complete content\n")

            for second, expected_message in (
                (duplicate, "duplicate Fixed 2-Step"),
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
                    with self.assertRaises(Fixed2StepResultJsonlError) as context:
                        tuple(iter_fixed_2step_results_jsonl(path))
                    self.assertEqual(context.exception.line_number, 2)
                    self.assertIn(expected_message, str(context.exception))


if __name__ == "__main__":
    unittest.main()
