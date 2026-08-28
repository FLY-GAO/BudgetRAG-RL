import unittest
from collections.abc import Sequence

from budgetrag.agents.prompting import ChatMessage
from budgetrag.agents.qwen import GenerationResult
from budgetrag.baselines.fixed_rag import FixedRAGConfig
from budgetrag.baselines.fixed_rag_batch import (
    FixedRAGGenerationInput,
    FixedRAGGold,
    evaluate_fixed_rag_batch,
    run_fixed_rag_batch,
)
from budgetrag.retrieval.corpus import build_document_record


class SequenceFakeGenerator:
    """逐次返回固定生成结果，同时模拟Tokenizer的Context计数。"""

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


class FixedRAGBatchTest(unittest.TestCase):
    def setUp(self) -> None:
        self.config = FixedRAGConfig(top_k=1, max_new_tokens=4)
        self.inputs = [
            FixedRAGGenerationInput(
                "sample-001",
                "Who wrote Hamlet?",
                (
                    build_document_record(
                        "Hamlet",
                        ["Hamlet was written by William Shakespeare."],
                    ),
                    build_document_record(
                        "William Shakespeare",
                        ["He was an English playwright."],
                    ),
                ),
            ),
            FixedRAGGenerationInput(
                "sample-002",
                "What is the capital of France?",
                (
                    build_document_record(
                        "Paris",
                        ["Paris is the capital of France."],
                    ),
                    build_document_record(
                        "Pacific Ocean",
                        ["It is the largest ocean on Earth."],
                    ),
                ),
            ),
            FixedRAGGenerationInput(
                "sample-003",
                "Who painted the Mona Lisa?",
                (
                    build_document_record(
                        "Mona Lisa",
                        ["The Mona Lisa was painted by Leonardo da Vinci."],
                    ),
                    build_document_record(
                        "Gravity",
                        ["Gravity attracts objects with mass."],
                    ),
                ),
            ),
        ]
        self.gold = {
            "sample-001": FixedRAGGold(
                "Shakespeare",
                (("Hamlet", 0), ("William Shakespeare", 0)),
            ),
            "sample-002": FixedRAGGold("Paris", (("Paris", 0),)),
            "sample-003": FixedRAGGold(
                "Leonardo da Vinci",
                (("Mona Lisa", 0),),
            ),
        }

    def build_results(self):
        generator = SequenceFakeGenerator(
            [
                GenerationResult("William Shakespeare", 100, 4),
                GenerationResult("Paris", 80, 2),
                GenerationResult(" \n", 90, 1),
            ],
            [20, 15, 18],
        )
        return run_fixed_rag_batch(
            self.inputs,
            generator,
            config=self.config,
        ), generator

    def test_runs_in_order_with_per_sample_index_and_one_generator(self) -> None:
        results, generator = self.build_results()

        self.assertEqual(
            [result.sample_id for result in results],
            [item.sample_id for item in self.inputs],
        )
        self.assertEqual(len(generator.calls), 3)
        self.assertEqual(len(generator.counted_texts), 3)
        self.assertTrue(all(call[1] == 4 for call in generator.calls))
        for item, call in zip(self.inputs, generator.calls, strict=True):
            self.assertIn(item.question, call[0][1]["content"])
        self.assertIn("Title: Hamlet", generator.calls[0][0][1]["content"])
        self.assertNotIn("Title: Paris", generator.calls[0][0][1]["content"])
        self.assertFalse(results[2].is_valid)

    def test_evaluates_answer_retrieval_search_and_token_metrics(self) -> None:
        results, _ = self.build_results()
        evaluation = evaluate_fixed_rag_batch(results, self.inputs, self.gold)

        self.assertEqual(evaluation.sample_count, 3)
        self.assertEqual(evaluation.valid_prediction_count, 2)
        self.assertEqual(evaluation.error_count, 1)
        self.assertAlmostEqual(evaluation.mean_answer_em, 1 / 3)
        self.assertAlmostEqual(evaluation.mean_answer_f1, 5 / 9)
        self.assertAlmostEqual(evaluation.mean_document_recall, 5 / 6)
        self.assertAlmostEqual(evaluation.mean_evidence_coverage, 5 / 6)
        self.assertAlmostEqual(evaluation.all_gold_documents_rate, 2 / 3)
        self.assertAlmostEqual(evaluation.all_gold_evidence_rate, 2 / 3)
        self.assertEqual(evaluation.total_search_calls, 3)
        self.assertEqual(evaluation.mean_search_calls, 1.0)
        self.assertEqual(evaluation.total_retrieved_context_tokens, 53)
        self.assertEqual(evaluation.total_input_tokens, 270)
        self.assertEqual(evaluation.total_generated_tokens, 7)
        self.assertEqual(evaluation.total_tokens, 277)
        self.assertAlmostEqual(evaluation.mean_total_tokens, 277 / 3)
        self.assertEqual(evaluation.reached_generation_limit_count, 1)

    def test_summary_has_aggregates_but_not_gold_or_raw_predictions(self) -> None:
        results, _ = self.build_results()
        evaluation = evaluate_fixed_rag_batch(results, self.inputs, self.gold)

        payload = evaluation.to_summary_payload()

        self.assertEqual(payload["method"], "fixed_rag")
        self.assertEqual(payload["config"], self.config.to_payload())
        self.assertEqual(
            payload["sample_ids"],
            [item.sample_id for item in self.inputs],
        )
        self.assertEqual(
            payload["statistics"]["cost"]["total_search_calls"],
            3,
        )
        payload_text = str(payload)
        self.assertNotIn("raw_output", payload_text)
        self.assertNotIn("Leonardo da Vinci", payload_text)
        self.assertNotIn("William Shakespeare", payload_text)
        self.assertNotIn("('Hamlet', 0)", payload_text)

    def test_rejects_empty_duplicate_or_wrong_generation_inputs(self) -> None:
        generator = SequenceFakeGenerator([], [])

        with self.assertRaisesRegex(ValueError, "must not be empty"):
            run_fixed_rag_batch([], generator, config=self.config)
        with self.assertRaisesRegex(ValueError, "must be unique"):
            run_fixed_rag_batch(
                [self.inputs[0], self.inputs[0]],
                generator,
                config=self.config,
            )
        with self.assertRaisesRegex(TypeError, "FixedRAGGenerationInput"):
            run_fixed_rag_batch(
                ["not an input"],  # type: ignore[list-item]
                generator,
                config=self.config,
            )
        self.assertEqual(generator.calls, [])

    def test_rejects_mismatched_order_missing_gold_or_invalid_gold_type(self) -> None:
        results, _ = self.build_results()

        with self.assertRaisesRegex(ValueError, "match result order exactly"):
            evaluate_fixed_rag_batch(
                results,
                [self.inputs[1], self.inputs[0], self.inputs[2]],
                self.gold,
            )
        with self.assertRaisesRegex(ValueError, "Gold sample IDs mismatch"):
            evaluate_fixed_rag_batch(
                results,
                self.inputs,
                {key: value for key, value in self.gold.items() if key != "sample-003"},
            )
        invalid_gold = dict(self.gold)
        invalid_gold["sample-003"] = "Leonardo da Vinci"  # type: ignore[assignment]
        with self.assertRaisesRegex(TypeError, "FixedRAGGold"):
            evaluate_fixed_rag_batch(results, self.inputs, invalid_gold)

    def test_rejects_result_joined_to_a_different_generation_corpus(self) -> None:
        results, _ = self.build_results()
        changed_first = FixedRAGGenerationInput(
            "sample-001",
            "Who wrote Hamlet?",
            (
                build_document_record(
                    "Different document",
                    ["This corpus was not used to generate the result."],
                ),
            ),
        )

        with self.assertRaisesRegex(ValueError, "outside its input"):
            evaluate_fixed_rag_batch(
                results,
                [changed_first, *self.inputs[1:]],
                self.gold,
            )

    def test_validates_gold_evidence_shape_and_duplicates(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-empty tuple"):
            FixedRAGGold("answer", ())
        with self.assertRaisesRegex(TypeError, "sent_id must be an integer"):
            FixedRAGGold("answer", (("Title", True),))
        with self.assertRaisesRegex(ValueError, "must be unique"):
            FixedRAGGold("answer", (("Title", 0), ("Title", 0)))


if __name__ == "__main__":
    unittest.main()
