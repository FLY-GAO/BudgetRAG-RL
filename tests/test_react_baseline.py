import json
import unittest
from collections.abc import Sequence
from dataclasses import replace

from budgetrag.agents.prompting import ChatMessage
from budgetrag.agents.qwen import GenerationResult
from budgetrag.baselines.react import ReActConfig, ReActResult, run_react
from budgetrag.environment.episode import TerminationReason
from budgetrag.environment.loop import StepOutcome
from budgetrag.retrieval.corpus import build_sample_documents


class FakeGenerator:
    """按顺序返回Action，专门验证ReAct控制流而不依赖GPU。"""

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


class ReActBaselineTest(unittest.TestCase):
    def setUp(self) -> None:
        self.documents = build_sample_documents(
            ["Johnny Galecki", "Distractor"],
            [
                [
                    "Johnny Galecki appeared in Roseanne.",
                    "He also starred in The Big Bang Theory.",
                ],
                ["This unrelated paragraph is only a distractor."],
            ],
        )
        self.question = "Who appeared in Roseanne and The Big Bang Theory?"
        self.evidence_id = self.documents[0]["sentences"][0]["evidence_id"]
        self.config = ReActConfig(top_k=1)

    @staticmethod
    def generation(
        raw_text: str,
        input_tokens: int,
        output_tokens: int,
    ) -> GenerationResult:
        return GenerationResult(raw_text, input_tokens, output_tokens)

    def assert_standard_payload(self, result: ReActResult) -> dict[str, object]:
        """确认Payload可编码且没有把Gold标签字段混入预测侧。"""
        payload = result.to_payload()
        encoded = json.dumps(
            payload,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
        )
        self.assertNotIn('"gold"', encoded.lower())
        self.assertNotIn('"supporting_facts"', encoded.lower())
        return payload

    def test_immediate_answer_uses_zero_searches_and_one_generation(self) -> None:
        answer = json.dumps(
            {"action": "answer", "answer": "Johnny Galecki", "evidence": []},
            separators=(",", ":"),
        )
        generator = FakeGenerator([self.generation(answer, 80, 12)])

        result = run_react(
            "sample-001",
            self.question,
            self.documents,
            generator,
            config=self.config,
        )

        self.assertTrue(result.is_valid_prediction)
        self.assertEqual(result.predicted_answer, "Johnny Galecki")
        self.assertEqual(result.termination_reason, TerminationReason.ANSWERED)
        self.assertEqual(result.action_count, 1)
        self.assertEqual(result.search_call_count, 0)
        self.assertEqual(result.total_tokens, 92)
        self.assertIsNone(result.failure_code)

        payload = self.assert_standard_payload(result)
        self.assertEqual(payload["schema_version"], 1)
        self.assertEqual(payload["method"], "react_agent")
        self.assertEqual(
            payload["prediction"],
            {
                "answer": "Johnny Galecki",
                "normalized_answer": "johnny galecki",
                "cited_evidence": [],
            },
        )
        self.assertEqual(payload["behavior"]["search_calls"], 0)
        self.assertEqual(payload["token_usage"]["total"], 92)

    def test_search_then_answer_uses_updated_state_and_actual_cost(self) -> None:
        search = '{"action":"search","query":"Roseanne actor"}'
        answer = json.dumps(
            {
                "action": "answer",
                "answer": "Johnny Galecki",
                "evidence": [self.evidence_id],
            },
            separators=(",", ":"),
        )
        generator = FakeGenerator(
            [
                self.generation(search, 90, 8),
                self.generation(answer, 150, 15),
            ]
        )

        result = run_react(
            "sample-001",
            self.question,
            self.documents,
            generator,
            config=self.config,
        )

        self.assertEqual(
            [step.outcome for step in result.loop.trajectory.steps],
            [StepOutcome.SEARCHED, StepOutcome.ANSWERED],
        )
        self.assertEqual(result.search_call_count, 1)
        self.assertEqual(result.retrieved_document_count, 1)
        self.assertEqual(result.unique_document_count, 1)
        self.assertEqual(result.duplicate_document_count, 0)
        self.assertEqual(result.cited_evidence, (self.evidence_id,))
        self.assertEqual(result.total_input_tokens, 240)
        self.assertEqual(result.total_generated_tokens, 23)
        self.assertEqual(result.total_tokens, 263)

        payload = self.assert_standard_payload(result)
        self.assertEqual(payload["trajectory"], result.loop.trajectory.to_payload())
        self.assertEqual(
            payload["token_usage"]["steps"],
            [
                {"step_index": 1, "input": 90, "generated": 8, "total": 98},
                {
                    "step_index": 2,
                    "input": 150,
                    "generated": 15,
                    "total": 165,
                },
            ],
        )
        self.assertEqual(payload["behavior"]["retrieved_documents"], 1)

        # 第二次生成必须看到第一轮Query和Evidence，证明State真正反馈给模型。
        second_prompt = generator.calls[1][0][1]["content"]
        self.assertIn("Roseanne actor", second_prompt)
        self.assertIn(f"evidence_id={self.evidence_id}", second_prompt)

    def test_repeated_search_counts_duplicate_query_and_documents(self) -> None:
        search = '{"action":"search","query":"Roseanne actor"}'
        answer = json.dumps(
            {
                "action": "answer",
                "answer": "Johnny Galecki",
                "evidence": [self.evidence_id],
            },
            separators=(",", ":"),
        )
        generator = FakeGenerator(
            [
                self.generation(search, 90, 8),
                self.generation(search, 140, 8),
                self.generation(answer, 190, 15),
            ]
        )

        result = run_react(
            "sample-001",
            self.question,
            self.documents,
            generator,
            config=self.config,
        )

        self.assertEqual(result.search_call_count, 2)
        self.assertEqual(result.duplicate_query_count, 1)
        self.assertEqual(result.retrieved_document_count, 2)
        self.assertEqual(result.unique_document_count, 1)
        self.assertEqual(result.duplicate_document_count, 1)

    def test_invalid_action_and_over_budget_search_keep_stable_failures(self) -> None:
        invalid = run_react(
            "sample-invalid",
            self.question,
            self.documents,
            FakeGenerator([self.generation("not json", 70, 2)]),
            config=self.config,
        )
        self.assertFalse(invalid.is_valid_prediction)
        self.assertEqual(invalid.search_call_count, 0)
        self.assertEqual(invalid.failure_code, "invalid_json")
        invalid_payload = self.assert_standard_payload(invalid)
        self.assertIsNone(invalid_payload["prediction"]["answer"])
        self.assertEqual(
            invalid_payload["termination"]["failure_code"],
            "invalid_json",
        )

        one_search_config = ReActConfig(
            top_k=1,
            max_search_calls=1,
            max_steps=2,
        )
        over_budget = run_react(
            "sample-budget",
            self.question,
            self.documents,
            FakeGenerator(
                [
                    self.generation(
                        '{"action":"search","query":"Roseanne actor"}',
                        80,
                        8,
                    ),
                    self.generation(
                        '{"action":"search","query":"Big Bang actor"}',
                        130,
                        8,
                    ),
                ]
            ),
            config=one_search_config,
        )
        self.assertFalse(over_budget.is_valid_prediction)
        self.assertEqual(over_budget.search_call_count, 1)
        self.assertEqual(over_budget.failure_code, "search_budget_exceeded")
        self.assertEqual(over_budget.action_count, 2)
        budget_payload = self.assert_standard_payload(over_budget)
        self.assertEqual(budget_payload["behavior"]["search_calls"], 1)
        self.assertEqual(
            budget_payload["termination"]["environment_reason"],
            "search_budget_exceeded",
        )

    def test_config_reserves_answer_step_and_has_stable_payload(self) -> None:
        self.assertEqual(
            self.config.to_payload()["agent"],
            {"max_steps": 4, "max_search_calls": 3},
        )
        with self.assertRaisesRegex(ValueError, "leave one step to answer"):
            ReActConfig(max_search_calls=3, max_steps=3)
        with self.assertRaisesRegex(TypeError, "top_k must be an integer"):
            ReActConfig(top_k=True)

    def test_rejects_generation_and_trajectory_raw_text_mismatch(self) -> None:
        answer = '{"action":"answer","answer":"Johnny Galecki","evidence":[]}'
        result = run_react(
            "sample-001",
            self.question,
            self.documents,
            FakeGenerator([self.generation(answer, 80, 12)]),
            config=self.config,
        )
        mismatched_loop = replace(
            result.loop,
            generations=(self.generation("different output", 80, 12),),
        )

        with self.assertRaisesRegex(ValueError, "raw_text does not match"):
            ReActResult(loop=mismatched_loop, config=self.config)


if __name__ == "__main__":
    unittest.main()
