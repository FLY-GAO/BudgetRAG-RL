import json
import copy
import unittest
from collections.abc import Sequence

from budgetrag.agents.prompting import ChatMessage
from budgetrag.agents.qwen import GenerationResult
from budgetrag.baselines.react import ReActConfig
from budgetrag.baselines.react_batch import (
    ReActGold,
    ReActGenerationInput,
    evaluate_react_batch,
    run_react_batch,
)
from budgetrag.retrieval.corpus import build_document_record


class SequenceFakeGenerator:
    """按全批真实调用顺序返回Action，用于验证Generator复用和动态步数。"""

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


class ReActBatchTest(unittest.TestCase):
    def setUp(self) -> None:
        self.config = ReActConfig(
            top_k=1,
            max_search_calls=2,
            max_steps=3,
            max_new_tokens=32,
        )
        self.inputs = [
            ReActGenerationInput(
                "sample-001",
                "Which film was directed by Tim Burton?",
                (
                    build_document_record(
                        "Ed Wood",
                        ["Ed Wood is a film directed by Tim Burton."],
                    ),
                ),
            ),
            ReActGenerationInput(
                "sample-002",
                "What is the capital of France?",
                (
                    build_document_record(
                        "Paris",
                        ["Paris is the capital of France."],
                    ),
                ),
            ),
            ReActGenerationInput(
                "sample-003",
                "Which artwork was painted by Leonardo da Vinci?",
                (
                    build_document_record(
                        "Mona Lisa",
                        ["The Mona Lisa was painted by Leonardo da Vinci."],
                    ),
                ),
            ),
        ]
        self.gold = {
            "sample-001": ReActGold("Ed Wood", (("Ed Wood", 0),)),
            "sample-002": ReActGold("Paris", (("Paris", 0),)),
            "sample-003": ReActGold("Mona Lisa", (("Mona Lisa", 0),)),
        }

    @staticmethod
    def generation(raw_text: str, input_tokens: int, output_tokens: int):
        return GenerationResult(raw_text, input_tokens, output_tokens)

    def build_generation(self):
        paris_evidence = self.inputs[1].documents[0]["sentences"][0][
            "evidence_id"
        ]
        generator = SequenceFakeGenerator(
            [
                self.generation(
                    '{"action":"answer","answer":"Ed Wood","evidence":[]}',
                    10,
                    2,
                ),
                self.generation(
                    '{"action":"search","query":"France capital"}',
                    20,
                    3,
                ),
                self.generation(
                    json.dumps(
                        {
                            "action": "answer",
                            "answer": "Paris",
                            "evidence": [paris_evidence],
                        },
                        separators=(",", ":"),
                    ),
                    30,
                    4,
                ),
                self.generation("not json", 40, 1),
            ]
        )
        generation = run_react_batch(
            self.inputs,
            generator,
            config=self.config,
        )
        return generation, generator

    def test_runs_in_order_with_dynamic_calls_and_isolated_state(self) -> None:
        generation, generator = self.build_generation()

        self.assertEqual(
            [result.sample_id for result in generation.results],
            [item.sample_id for item in self.inputs],
        )
        # 三个样本分别使用1、2、1次生成，证明不是固定步数批处理。
        self.assertEqual(len(generator.calls), 4)
        self.assertEqual([call[1] for call in generator.calls], [32] * 4)
        self.assertEqual(generation.results[0].predicted_answer, "Ed Wood")
        self.assertEqual(generation.results[1].predicted_answer, "Paris")
        self.assertEqual(generation.results[2].failure_code, "invalid_json")

        second_answer_prompt = generator.calls[2][0][1]["content"]
        self.assertIn('title="Paris"', second_answer_prompt)
        self.assertNotIn('title="Ed Wood"', second_answer_prompt)
        self.assertNotIn('title="Mona Lisa"', second_answer_prompt)

    def test_summarizes_actual_behavior_failures_and_tokens(self) -> None:
        generation, _ = self.build_generation()

        self.assertEqual(generation.sample_count, 3)
        self.assertEqual(generation.valid_prediction_count, 2)
        self.assertEqual(generation.error_count, 1)
        self.assertEqual(generation.error_counts, {"invalid_json": 1})
        self.assertEqual(generation.total_actions, 4)
        self.assertAlmostEqual(generation.mean_actions, 4 / 3)
        self.assertEqual(generation.total_search_calls, 1)
        self.assertAlmostEqual(generation.mean_search_calls, 1 / 3)
        self.assertEqual(generation.total_duplicate_queries, 0)
        self.assertEqual(generation.total_retrieved_documents, 1)
        self.assertEqual(generation.total_unique_documents, 1)
        self.assertEqual(generation.total_duplicate_documents, 0)
        self.assertEqual(generation.total_input_tokens, 100)
        self.assertEqual(generation.total_generated_tokens, 10)
        self.assertEqual(generation.total_tokens, 110)
        self.assertAlmostEqual(generation.mean_total_tokens, 110 / 3)

    def test_summary_contains_no_gold_questions_actions_or_answers(self) -> None:
        generation, _ = self.build_generation()

        payload = generation.to_summary_payload()

        self.assertEqual(payload["method"], "react_agent")
        self.assertEqual(payload["config"], self.config.to_payload())
        self.assertEqual(
            payload["sample_ids"],
            [item.sample_id for item in self.inputs],
        )
        self.assertEqual(
            payload["statistics"]["behavior"]["total_search_calls"],
            1,
        )
        payload_text = str(payload)
        for forbidden in (
            "gold",
            "supporting_facts",
            "France capital",
            "Ed Wood",
            "Paris",
            "not json",
        ):
            self.assertNotIn(forbidden, payload_text)

    def test_rejects_invalid_inputs_before_running_generator(self) -> None:
        generator = SequenceFakeGenerator([])

        with self.assertRaisesRegex(ValueError, "must not be empty"):
            run_react_batch([], generator, config=self.config)
        with self.assertRaisesRegex(TypeError, "sequence"):
            run_react_batch("invalid", generator, config=self.config)  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, "every input"):
            run_react_batch(
                ["invalid"],  # type: ignore[list-item]
                generator,
                config=self.config,
            )
        with self.assertRaisesRegex(ValueError, "sample IDs must be unique"):
            run_react_batch(
                [self.inputs[0], self.inputs[0]],
                generator,
                config=self.config,
            )
        self.assertEqual(generator.calls, [])

    def test_generation_input_rejects_empty_or_duplicate_document_ids(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-empty tuple"):
            ReActGenerationInput("sample", "question", ())

        document = build_document_record("Repeated", ["text"])
        with self.assertRaisesRegex(ValueError, "doc_ids must be unique"):
            ReActGenerationInput(
                "sample",
                "question",
                (document, document),
            )

    def test_evaluates_answer_retrieval_and_citations_separately(self) -> None:
        generation, _ = self.build_generation()

        evaluation = evaluate_react_batch(generation, self.inputs, self.gold)

        # 样本1靠模型参数直接答对，但没有Search或引用Supporting Fact。
        first = evaluation.sample_metrics[0]
        self.assertTrue(first.exact_match)
        self.assertEqual(first.document_recall, 0.0)
        self.assertEqual(first.retrieval_evidence_coverage, 0.0)
        self.assertEqual(first.evidence_f1, 0.0)

        # 样本2搜索、回答、引用均正确，三层质量全部为1。
        second = evaluation.sample_metrics[1]
        self.assertTrue(second.exact_match)
        self.assertEqual(second.document_recall, 1.0)
        self.assertEqual(second.retrieval_evidence_coverage, 1.0)
        self.assertEqual(second.evidence_em, 1.0)
        self.assertEqual(second.evidence_f1, 1.0)

        # 样本3的Invalid Action不被删除，三层指标都按0进入分母。
        third = evaluation.sample_metrics[2]
        self.assertFalse(third.exact_match)
        self.assertEqual(third.document_recall, 0.0)
        self.assertEqual(third.evidence_f1, 0.0)
        self.assertAlmostEqual(evaluation.mean_answer_em, 2 / 3)
        self.assertAlmostEqual(evaluation.mean_answer_f1, 2 / 3)
        self.assertAlmostEqual(evaluation.mean_document_recall, 1 / 3)
        self.assertAlmostEqual(
            evaluation.mean_retrieval_evidence_coverage,
            1 / 3,
        )
        self.assertAlmostEqual(evaluation.mean_evidence_f1, 1 / 3)

    def test_evaluation_summary_adds_quality_without_copying_gold(self) -> None:
        generation, _ = self.build_generation()
        evaluation = evaluate_react_batch(generation, self.inputs, self.gold)

        payload = evaluation.to_summary_payload()

        self.assertAlmostEqual(payload["statistics"]["answer"]["mean_em"], 2 / 3)
        self.assertAlmostEqual(
            payload["statistics"]["retrieval"]["mean_document_recall"],
            1 / 3,
        )
        self.assertAlmostEqual(
            payload["statistics"]["evidence"]["mean_f1"],
            1 / 3,
        )
        payload_text = str(payload)
        self.assertNotIn("supporting_facts", payload_text.lower())
        self.assertNotIn("Mona Lisa", payload_text)
        self.assertNotIn("France capital", payload_text)

    def test_evaluation_rejects_id_order_question_and_gold_mismatches(self) -> None:
        generation, _ = self.build_generation()

        with self.assertRaisesRegex(ValueError, "order exactly"):
            evaluate_react_batch(
                generation,
                [self.inputs[1], self.inputs[0], self.inputs[2]],
                self.gold,
            )
        with self.assertRaisesRegex(ValueError, "Gold sample IDs mismatch"):
            evaluate_react_batch(
                generation,
                self.inputs,
                {"sample-001": self.gold["sample-001"]},
            )
        wrong_question_inputs = list(self.inputs)
        wrong_question_inputs[0] = ReActGenerationInput(
            "sample-001",
            "A changed question",
            self.inputs[0].documents,
        )
        with self.assertRaisesRegex(ValueError, "question does not match"):
            evaluate_react_batch(
                generation,
                wrong_question_inputs,
                self.gold,
            )
        wrong_gold = dict(self.gold)
        wrong_gold["sample-001"] = "not gold"  # type: ignore[assignment]
        with self.assertRaisesRegex(TypeError, "every Gold value"):
            evaluate_react_batch(generation, self.inputs, wrong_gold)  # type: ignore[arg-type]

        outside_gold = dict(self.gold)
        outside_gold["sample-001"] = ReActGold(
            "Ed Wood",
            (("Unknown title", 0),),
        )
        with self.assertRaisesRegex(ValueError, "Gold evidence.*outside"):
            evaluate_react_batch(generation, self.inputs, outside_gold)

    def test_evaluation_rejects_observation_from_changed_corpus(self) -> None:
        generation, _ = self.build_generation()
        changed_inputs = list(self.inputs)
        changed_document = copy.deepcopy(self.inputs[1].documents[0])
        changed_document["sentences"][0]["text"] = "tampered sentence"
        changed_inputs[1] = ReActGenerationInput(
            "sample-002",
            self.inputs[1].question,
            (changed_document,),
        )

        with self.assertRaisesRegex(ValueError, "generation corpus"):
            evaluate_react_batch(generation, changed_inputs, self.gold)

    def test_gold_rejects_empty_duplicate_and_invalid_evidence(self) -> None:
        with self.assertRaisesRegex(ValueError, "Gold answer"):
            ReActGold(" ", (("Title", 0),))
        with self.assertRaisesRegex(ValueError, "Gold evidence must"):
            ReActGold("answer", ())
        with self.assertRaisesRegex(ValueError, "must be unique"):
            ReActGold("answer", (("Title", 0), ("Title", 0)))
        with self.assertRaisesRegex(TypeError, "sent_id must be an integer"):
            ReActGold("answer", (("Title", True),))


if __name__ == "__main__":
    unittest.main()
