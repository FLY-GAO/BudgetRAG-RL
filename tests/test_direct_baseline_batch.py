import unittest
from collections.abc import Sequence

from budgetrag.agents.prompting import ChatMessage
from budgetrag.agents.qwen import GenerationResult
from budgetrag.baselines.direct import DirectBaselineConfig
from budgetrag.baselines.direct_batch import (
    DirectGenerationInput,
    evaluate_direct_batch,
    run_direct_batch,
)


class SequenceFakeGenerator:
    """逐次返回固定输出，并记录同一实例收到的全部调用。"""

    def __init__(self, outputs: list[GenerationResult]) -> None:
        self._outputs = iter(outputs)
        self.calls: list[tuple[list[ChatMessage], int]] = []

    def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        max_new_tokens: int,
    ) -> GenerationResult:
        self.calls.append((list(messages), max_new_tokens))
        return next(self._outputs)


class DirectBaselineBatchTest(unittest.TestCase):
    def setUp(self) -> None:
        self.config = DirectBaselineConfig(max_new_tokens=32)
        self.inputs = [
            DirectGenerationInput("sample-001", "Who wrote Hamlet?"),
            DirectGenerationInput("sample-002", "What is the capital of France?"),
            DirectGenerationInput("sample-003", "Who painted the Mona Lisa?"),
        ]

    def build_results(self):
        generator = SequenceFakeGenerator(
            [
                GenerationResult("William Shakespeare", 30, 4),
                GenerationResult("Paris", 29, 2),
                GenerationResult(" \n", 31, 1),
            ]
        )
        return run_direct_batch(
            self.inputs,
            generator,
            config=self.config,
        ), generator

    def test_runs_in_fixed_order_with_one_reused_generator(self) -> None:
        results, generator = self.build_results()

        self.assertEqual(
            [result.sample_id for result in results],
            [item.sample_id for item in self.inputs],
        )
        self.assertEqual(len(generator.calls), 3)
        self.assertTrue(all(call[1] == 32 for call in generator.calls))
        for item, call in zip(self.inputs, generator.calls, strict=True):
            self.assertIn(item.question, call[0][1]["content"])
        self.assertTrue(results[0].is_valid)
        self.assertFalse(results[2].is_valid)

    def test_evaluates_after_generation_and_aggregates_metrics_and_tokens(self) -> None:
        results, _ = self.build_results()
        evaluation = evaluate_direct_batch(
            results,
            {
                "sample-001": "Shakespeare",
                "sample-002": "Paris",
                "sample-003": "Leonardo da Vinci",
            },
        )

        self.assertEqual(evaluation.sample_count, 3)
        self.assertEqual(evaluation.valid_prediction_count, 2)
        self.assertEqual(evaluation.error_count, 1)
        self.assertAlmostEqual(evaluation.mean_answer_em, 1 / 3)
        self.assertAlmostEqual(evaluation.mean_answer_f1, 5 / 9)
        self.assertEqual(evaluation.total_input_tokens, 90)
        self.assertEqual(evaluation.total_generated_tokens, 7)
        self.assertEqual(evaluation.total_tokens, 97)
        self.assertAlmostEqual(evaluation.mean_total_tokens, 97 / 3)
        self.assertEqual(evaluation.reached_generation_limit_count, 0)
        self.assertEqual(
            [metrics.sample_id for metrics in evaluation.sample_metrics],
            [item.sample_id for item in self.inputs],
        )

    def test_summary_payload_has_order_config_and_aggregates_but_no_gold(self) -> None:
        results, _ = self.build_results()
        evaluation = evaluate_direct_batch(
            results,
            {
                "sample-001": "Shakespeare",
                "sample-002": "Paris",
                "sample-003": "Leonardo da Vinci",
            },
        )

        payload = evaluation.to_summary_payload()

        self.assertEqual(payload["method"], "direct_llm")
        self.assertEqual(
            payload["sample_ids"],
            [item.sample_id for item in self.inputs],
        )
        self.assertEqual(payload["config"], self.config.to_payload())
        self.assertEqual(payload["statistics"]["sample_count"], 3)
        self.assertNotIn("gold", str(payload).lower())
        self.assertNotIn("raw_output", str(payload))

    def test_counts_generation_limit_without_changing_answer_metrics(self) -> None:
        config = DirectBaselineConfig(max_new_tokens=4)
        results = run_direct_batch(
            self.inputs[:2],
            SequenceFakeGenerator(
                [
                    GenerationResult("Shakespeare", 20, 4),
                    GenerationResult("Paris", 20, 2),
                ]
            ),
            config=config,
        )
        evaluation = evaluate_direct_batch(
            results,
            {"sample-001": "Shakespeare", "sample-002": "Paris"},
        )

        self.assertEqual(evaluation.reached_generation_limit_count, 1)
        self.assertEqual(evaluation.mean_answer_em, 1.0)
        self.assertEqual(
            evaluation.to_summary_payload()["statistics"]["tokens"][
                "reached_generation_limit_count"
            ],
            1,
        )

    def test_rejects_empty_duplicate_or_wrong_generation_inputs(self) -> None:
        generator = SequenceFakeGenerator([])

        with self.assertRaisesRegex(ValueError, "must not be empty"):
            run_direct_batch([], generator, config=self.config)
        with self.assertRaisesRegex(ValueError, "must be unique"):
            run_direct_batch(
                [self.inputs[0], self.inputs[0]],
                generator,
                config=self.config,
            )
        with self.assertRaisesRegex(TypeError, "DirectGenerationInput"):
            run_direct_batch(
                ["not an input"],  # type: ignore[list-item]
                generator,
                config=self.config,
            )
        self.assertEqual(generator.calls, [])

    def test_rejects_missing_extra_or_invalid_gold_before_scoring(self) -> None:
        results, _ = self.build_results()

        with self.assertRaisesRegex(ValueError, "Gold sample IDs mismatch"):
            evaluate_direct_batch(
                results,
                {
                    "sample-001": "Shakespeare",
                    "sample-002": "Paris",
                },
            )
        with self.assertRaisesRegex(ValueError, "Gold sample IDs mismatch"):
            evaluate_direct_batch(
                results,
                {
                    "sample-001": "Shakespeare",
                    "sample-002": "Paris",
                    "sample-003": "Leonardo da Vinci",
                    "extra": "unexpected",
                },
            )
        with self.assertRaisesRegex(ValueError, "non-empty string"):
            evaluate_direct_batch(
                results,
                {
                    "sample-001": "Shakespeare",
                    "sample-002": "Paris",
                    "sample-003": " ",
                },
            )


if __name__ == "__main__":
    unittest.main()
