import unittest
from collections.abc import Sequence

from budgetrag.agents.prompting import ChatMessage
from budgetrag.agents.qwen import GenerationResult
from budgetrag.baselines.direct import (
    DIRECT_PROMPT_VERSION,
    DirectBaselineConfig,
    DirectPredictionErrorCode,
    render_direct_messages,
    run_direct_baseline,
)


class FakeGenerator:
    def __init__(self, result: GenerationResult) -> None:
        self.result = result
        self.calls: list[tuple[list[ChatMessage], int]] = []

    def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        max_new_tokens: int,
    ) -> GenerationResult:
        self.calls.append((list(messages), max_new_tokens))
        return self.result


class DirectBaselineTest(unittest.TestCase):
    def test_prompt_contains_only_fixed_instruction_and_question(self) -> None:
        question = "Who wrote Hamlet?"

        messages = render_direct_messages(question)

        self.assertEqual([message["role"] for message in messages], ["system", "user"])
        self.assertEqual(messages[1]["content"], f"Question:\n{question}")
        combined = "\n".join(message["content"] for message in messages).lower()
        self.assertNotIn("context", combined)
        self.assertNotIn("supporting facts", combined)
        self.assertNotIn("gold answer", combined)
        self.assertNotIn('"action":"search"', combined)

    def test_keeps_raw_output_and_only_strips_answer_edges(self) -> None:
        generator = FakeGenerator(
            GenerationResult("  The Eiffel Tower! \n", 40, 6)
        )
        config = DirectBaselineConfig(max_new_tokens=32)

        result = run_direct_baseline(
            "sample-001",
            "What structure is in Paris?",
            generator,
            config=config,
        )

        self.assertTrue(result.is_valid)
        self.assertEqual(result.raw_output, "  The Eiffel Tower! \n")
        self.assertEqual(result.predicted_answer, "The Eiffel Tower!")
        self.assertEqual(result.normalized_answer, "eiffel tower")
        self.assertEqual(result.total_token_count, 46)
        self.assertFalse(result.reached_generation_limit)
        self.assertEqual(len(generator.calls), 1)
        self.assertEqual(generator.calls[0][1], 32)
        self.assertNotIn("What structure is in Paris?", generator.calls[0][0][0]["content"])
        self.assertIn("What structure is in Paris?", generator.calls[0][0][1]["content"])

    def test_empty_output_becomes_traceable_model_error(self) -> None:
        generator = FakeGenerator(GenerationResult(" \n", 30, 1))

        result = run_direct_baseline(
            "sample-empty",
            "Who wrote Hamlet?",
            generator,
            config=DirectBaselineConfig(),
        )

        self.assertFalse(result.is_valid)
        self.assertEqual(result.error_code, DirectPredictionErrorCode.EMPTY_OUTPUT)
        self.assertIsNone(result.predicted_answer)
        self.assertIsNone(result.normalized_answer)
        self.assertEqual(
            result.to_payload()["prediction"]["error"],
            {
                "code": "empty_output",
                "message": "model returned an empty answer.",
            },
        )

    def test_payload_records_method_config_and_tokens_without_gold(self) -> None:
        generator = FakeGenerator(GenerationResult("William Shakespeare", 35, 4))
        config = DirectBaselineConfig(max_new_tokens=16)

        result = run_direct_baseline(
            "sample-002",
            "Who wrote Hamlet?",
            generator,
            config=config,
        )
        payload = result.to_payload()

        self.assertEqual(payload["schema_version"], 1)
        self.assertEqual(payload["method"], "direct_llm")
        self.assertEqual(payload["sample_id"], "sample-002")
        self.assertEqual(payload["token_usage"], {"input": 35, "generated": 4, "total": 39})
        self.assertEqual(payload["config"]["prompt_version"], DIRECT_PROMPT_VERSION)
        self.assertNotIn("gold_answer", payload)
        self.assertNotIn("metrics", payload)

    def test_marks_generation_limit_without_calling_it_truncation(self) -> None:
        config = DirectBaselineConfig(max_new_tokens=4)
        result = run_direct_baseline(
            "sample-limit",
            "Who wrote Hamlet?",
            FakeGenerator(GenerationResult("William Shakespeare", 20, 4)),
            config=config,
        )

        self.assertTrue(result.reached_generation_limit)
        with self.assertRaisesRegex(ValueError, "must not exceed"):
            run_direct_baseline(
                "sample-over-limit",
                "Who wrote Hamlet?",
                FakeGenerator(GenerationResult("invalid generator", 20, 5)),
                config=config,
            )

    def test_rejects_invalid_inputs_before_generation(self) -> None:
        generator = FakeGenerator(GenerationResult("unused", 1, 1))

        with self.assertRaisesRegex(ValueError, "question must be a non-empty"):
            run_direct_baseline(
                "sample-003",
                " ",
                generator,
                config=DirectBaselineConfig(),
            )
        with self.assertRaisesRegex(ValueError, "sample_id must be a non-empty"):
            run_direct_baseline(
                " ",
                "Who wrote Hamlet?",
                generator,
                config=DirectBaselineConfig(),
            )
        with self.assertRaisesRegex(ValueError, "max_new_tokens must be positive"):
            DirectBaselineConfig(max_new_tokens=0)
        self.assertEqual(generator.calls, [])


if __name__ == "__main__":
    unittest.main()
