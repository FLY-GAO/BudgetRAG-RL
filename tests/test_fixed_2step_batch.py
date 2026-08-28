import unittest
from collections.abc import Sequence

from budgetrag.agents.prompting import ChatMessage
from budgetrag.agents.qwen import GenerationResult
from budgetrag.baselines.fixed_2step import (
    Fixed2StepConfig,
    Fixed2StepErrorCode,
)
from budgetrag.baselines.fixed_2step_batch import (
    Fixed2StepGenerationInput,
    Fixed2StepGold,
    evaluate_fixed_2step_batch,
    run_fixed_2step_batch,
)
from budgetrag.retrieval.corpus import build_document_record


class SequenceFakeGenerator:
    """按真实调用顺序返回预设结果，不需要GPU即可验证批量控制流。"""

    def __init__(
        self,
        outputs: list[GenerationResult],
        text_token_counts: list[int],
    ) -> None:
        self._outputs = iter(outputs)
        self._text_token_counts = iter(text_token_counts)
        self.calls: list[tuple[list[ChatMessage], int]] = []
        self.counted_texts: list[str] = []

    def count_text_tokens(self, text: str) -> int:
        self.counted_texts.append(text)
        return next(self._text_token_counts)

    def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        max_new_tokens: int,
    ) -> GenerationResult:
        self.calls.append((list(messages), max_new_tokens))
        return next(self._outputs)


class Fixed2StepBatchTest(unittest.TestCase):
    def setUp(self) -> None:
        self.config = Fixed2StepConfig(
            top_k=1,
            query_max_new_tokens=16,
            answer_max_new_tokens=8,
        )
        self.inputs = [
            Fixed2StepGenerationInput(
                "sample-001",
                "Which film was directed by Tim Burton?",
                (
                    build_document_record(
                        "Ed Wood",
                        ["Ed Wood is a film directed by Tim Burton."],
                    ),
                    build_document_record(
                        "Tim Burton",
                        ["Tim Burton is an American filmmaker."],
                    ),
                ),
            ),
            Fixed2StepGenerationInput(
                "sample-002",
                "What is the capital of France?",
                (
                    build_document_record(
                        "Paris",
                        ["Paris is the capital of France."],
                    ),
                    build_document_record(
                        "France",
                        ["France is a country in Europe."],
                    ),
                ),
            ),
            Fixed2StepGenerationInput(
                "sample-003",
                "Which artwork was painted by Leonardo da Vinci?",
                (
                    build_document_record(
                        "Mona Lisa",
                        ["The Mona Lisa was painted by Leonardo da Vinci."],
                    ),
                    build_document_record(
                        "Leonardo da Vinci",
                        ["Leonardo da Vinci was an Italian painter."],
                    ),
                ),
            ),
        ]
        self.gold = {
            "sample-001": Fixed2StepGold(
                "Ed Wood",
                (("Ed Wood", 0), ("Tim Burton", 0)),
            ),
            "sample-002": Fixed2StepGold(
                "Paris",
                (("Paris", 0), ("France", 0)),
            ),
            "sample-003": Fixed2StepGold(
                "Mona Lisa",
                (("Mona Lisa", 0), ("Leonardo da Vinci", 0)),
            ),
        }

    def build_generation(self):
        generator = SequenceFakeGenerator(
            [
                GenerationResult(
                    '{"action":"search","query":"Tim Burton nationality"}',
                    50,
                    7,
                ),
                GenerationResult("Ed Wood", 90, 2),
                GenerationResult("not JSON", 40, 3),
                GenerationResult(
                    '{"action":"search","query":"Leonardo da Vinci profession"}',
                    45,
                    6,
                ),
                GenerationResult(" \n", 70, 1),
            ],
            [10, 15, 12, 8, 14],
        )
        generation = run_fixed_2step_batch(
            self.inputs,
            generator,
            config=self.config,
        )
        return generation, generator

    def test_runs_in_order_with_isolated_indexes_and_one_generator(self) -> None:
        generation, generator = self.build_generation()

        self.assertEqual(
            [result.sample_id for result in generation.results],
            [item.sample_id for item in self.inputs],
        )
        self.assertEqual(len(generator.calls), 5)
        self.assertEqual(len(generator.counted_texts), 5)
        self.assertEqual([call[1] for call in generator.calls], [16, 8, 16, 16, 8])
        self.assertIn("Title: Ed Wood", generator.calls[0][0][1]["content"])
        self.assertNotIn("Title: Paris", generator.calls[0][0][1]["content"])
        self.assertIn("Title: Paris", generator.calls[2][0][1]["content"])
        self.assertEqual(generation.results[0].predicted_answer, "Ed Wood")
        self.assertEqual(
            generation.results[1].error_code,
            Fixed2StepErrorCode.SECOND_QUERY_ACTION_PARSE_ERROR,
        )
        self.assertEqual(
            generation.results[2].error_code,
            Fixed2StepErrorCode.EMPTY_ANSWER,
        )

    def test_summarizes_actual_errors_searches_documents_and_tokens(self) -> None:
        generation, _ = self.build_generation()

        self.assertEqual(generation.sample_count, 3)
        self.assertEqual(generation.valid_prediction_count, 1)
        self.assertEqual(generation.error_count, 2)
        self.assertEqual(
            generation.error_counts,
            {
                "second_query_action_parse_error": 1,
                "second_query_answer_not_allowed": 0,
                "empty_answer": 1,
            },
        )
        self.assertEqual(generation.total_search_calls, 5)
        self.assertAlmostEqual(generation.mean_search_calls, 5 / 3)
        self.assertEqual(generation.completed_second_search_count, 2)
        self.assertEqual(generation.duplicate_query_count, 0)
        self.assertEqual(generation.total_retrieved_documents, 5)
        self.assertEqual(generation.total_unique_documents, 5)
        self.assertEqual(generation.total_duplicate_documents, 0)
        self.assertEqual(generation.total_first_context_tokens, 30)
        self.assertEqual(generation.total_final_context_tokens, 29)
        self.assertEqual(generation.total_retrieved_context_tokens, 59)
        self.assertEqual(generation.total_query_input_tokens, 135)
        self.assertEqual(generation.total_query_generated_tokens, 16)
        self.assertEqual(generation.total_answer_input_tokens, 160)
        self.assertEqual(generation.total_answer_generated_tokens, 3)
        self.assertEqual(generation.total_input_tokens, 295)
        self.assertEqual(generation.total_generated_tokens, 19)
        self.assertEqual(generation.total_tokens, 314)
        self.assertAlmostEqual(generation.mean_total_tokens, 314 / 3)

    def test_summary_excludes_gold_raw_outputs_and_predictions(self) -> None:
        generation, _ = self.build_generation()

        payload = generation.to_summary_payload()

        self.assertEqual(payload["method"], "fixed_2step_rag")
        self.assertEqual(payload["config"], self.config.to_payload())
        self.assertEqual(
            payload["sample_ids"],
            [item.sample_id for item in self.inputs],
        )
        self.assertEqual(payload["statistics"]["cost"]["total_search_calls"], 5)
        payload_text = str(payload)
        self.assertNotIn("raw_output", payload_text)
        self.assertNotIn("Tim Burton nationality", payload_text)
        self.assertNotIn("Ed Wood", payload_text)

    def test_evaluates_errors_without_dropping_them_from_denominators(self) -> None:
        generation, _ = self.build_generation()

        evaluation = evaluate_fixed_2step_batch(
            generation,
            self.inputs,
            self.gold,
        )

        self.assertEqual(evaluation.sample_count, 3)
        self.assertEqual(evaluation.valid_prediction_count, 1)
        self.assertEqual(evaluation.error_count, 2)
        self.assertAlmostEqual(evaluation.mean_answer_em, 1 / 3)
        self.assertAlmostEqual(evaluation.mean_answer_f1, 1 / 3)
        self.assertAlmostEqual(evaluation.mean_document_recall, 5 / 6)
        self.assertAlmostEqual(evaluation.mean_evidence_coverage, 5 / 6)
        self.assertAlmostEqual(evaluation.all_gold_documents_rate, 2 / 3)
        self.assertAlmostEqual(evaluation.all_gold_evidence_rate, 2 / 3)
        # 第二条Query解析失败，所以只评价第一次搜索，France证据没有被覆盖。
        self.assertEqual(evaluation.sample_metrics[1].document_recall, 0.5)
        self.assertEqual(evaluation.sample_metrics[1].evidence_coverage, 0.5)
        self.assertEqual(evaluation.sample_metrics[1].f1, 0.0)

    def test_evaluation_summary_combines_quality_and_actual_cost(self) -> None:
        generation, _ = self.build_generation()
        evaluation = evaluate_fixed_2step_batch(
            generation,
            self.inputs,
            self.gold,
        )

        payload = evaluation.to_summary_payload()

        self.assertAlmostEqual(payload["statistics"]["answer"]["mean_em"], 1 / 3)
        self.assertAlmostEqual(
            payload["statistics"]["retrieval"]["mean_document_recall"],
            5 / 6,
        )
        self.assertEqual(payload["statistics"]["cost"]["total_search_calls"], 5)
        payload_text = str(payload)
        self.assertNotIn("raw_output", payload_text)
        self.assertNotIn("Mona Lisa", payload_text)
        self.assertNotIn("France is a country", payload_text)

    def test_rejects_mismatched_order_gold_or_generation_corpus(self) -> None:
        generation, _ = self.build_generation()

        with self.assertRaisesRegex(ValueError, "match result order exactly"):
            evaluate_fixed_2step_batch(
                generation,
                [self.inputs[1], self.inputs[0], self.inputs[2]],
                self.gold,
            )
        with self.assertRaisesRegex(ValueError, "Gold sample IDs mismatch"):
            evaluate_fixed_2step_batch(
                generation,
                self.inputs,
                {
                    key: value
                    for key, value in self.gold.items()
                    if key != "sample-003"
                },
            )
        invalid_gold = dict(self.gold)
        invalid_gold["sample-003"] = "Mona Lisa"  # type: ignore[assignment]
        with self.assertRaisesRegex(TypeError, "Fixed2StepGold"):
            evaluate_fixed_2step_batch(generation, self.inputs, invalid_gold)

        changed_first = Fixed2StepGenerationInput(
            "sample-001",
            "Which film was directed by Tim Burton?",
            (
                build_document_record(
                    "Different document",
                    ["This corpus was not used during generation."],
                ),
            ),
        )
        with self.assertRaisesRegex(ValueError, "outside its input"):
            evaluate_fixed_2step_batch(
                generation,
                [changed_first, *self.inputs[1:]],
                self.gold,
            )

    def test_validates_gold_evidence_shape_and_duplicates(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-empty tuple"):
            Fixed2StepGold("answer", ())
        with self.assertRaisesRegex(TypeError, "sent_id must be an integer"):
            Fixed2StepGold("answer", (("Title", True),))
        with self.assertRaisesRegex(ValueError, "must be unique"):
            Fixed2StepGold("answer", (("Title", 0), ("Title", 0)))

    def test_rejects_empty_duplicate_wrong_or_invalid_inputs(self) -> None:
        generator = SequenceFakeGenerator([], [])

        with self.assertRaisesRegex(ValueError, "must not be empty"):
            run_fixed_2step_batch([], generator, config=self.config)
        with self.assertRaisesRegex(ValueError, "must be unique"):
            run_fixed_2step_batch(
                [self.inputs[0], self.inputs[0]],
                generator,
                config=self.config,
            )
        with self.assertRaisesRegex(TypeError, "Fixed2StepGenerationInput"):
            run_fixed_2step_batch(
                ["not an input"],  # type: ignore[list-item]
                generator,
                config=self.config,
            )
        with self.assertRaisesRegex(ValueError, "doc_ids must be unique"):
            Fixed2StepGenerationInput(
                "sample-004",
                "question",
                (self.inputs[0].documents[0], self.inputs[0].documents[0]),
            )
        self.assertEqual(generator.calls, [])


if __name__ == "__main__":
    unittest.main()
