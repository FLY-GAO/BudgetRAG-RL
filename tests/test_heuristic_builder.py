import unittest

from budgetrag.environment.loop import StepOutcome
from budgetrag.retrieval.bm25 import BM25Index
from budgetrag.retrieval.corpus import build_document_record
from budgetrag.training.heuristic_builder import (
    HEURISTIC_BUILDER_NAME,
    HeuristicRejectionReason,
    build_one_search_sufficient_trajectory,
)
from budgetrag.training.sft_schema import SFTSource, SFTSplit


class OneSearchHeuristicBuilderTest(unittest.TestCase):
    def setUp(self) -> None:
        self.alpha = build_document_record(
            "Alpha Person",
            [
                "Alpha Person was a scientist.",
                "Alpha collaborated with Beta.",
            ],
        )
        self.beta = build_document_record(
            "Beta Person",
            ["Beta Person was also a scientist."],
        )
        self.distractor = build_document_record(
            "Unrelated Topic",
            ["This document does not answer the question."],
        )
        self.source = SFTSource(
            sample_id="train-example-001",
            split=SFTSplit.TRAIN,
            builder=HEURISTIC_BUILDER_NAME,
            data_revision="hotpotqa-revision",
            prompt_version="react_agent_v1",
        )
        self.question = "What profession do Alpha Person and Beta Person share?"
        self.gold = (("Alpha Person", 0), ("Beta Person", 0))

    def test_builds_search_answer_canonical_trajectory_when_evidence_is_visible(
        self,
    ) -> None:
        result = build_one_search_sufficient_trajectory(
            source=self.source,
            question=self.question,
            gold_answer="scientist",
            gold_evidence=self.gold,
            index=BM25Index([self.alpha, self.beta, self.distractor]),
            top_k=2,
        )

        self.assertTrue(result.is_accepted)
        self.assertIsNotNone(result.canonical_trajectory)
        self.assertEqual(
            [step.outcome for step in result.trajectory.steps],
            [StepOutcome.SEARCHED, StepOutcome.ANSWERED],
        )
        self.assertEqual(result.trajectory.steps[0].action.query, self.question)  # type: ignore[union-attr]
        self.assertEqual(result.trajectory.current_state.final_answer, "scientist")
        self.assertEqual(result.trajectory.current_state.search_calls_used, 1)
        self.assertEqual(result.trajectory.current_state.remaining_search_budget, 1)

    def test_answer_cites_only_visible_gold_sentences_in_stable_order(self) -> None:
        result = build_one_search_sufficient_trajectory(
            source=self.source,
            question=self.question,
            gold_answer="scientist",
            # 倒序并重复，验证构造结果不受Gold标注顺序和重复项影响。
            gold_evidence=(self.gold[1], self.gold[0], self.gold[1]),
            index=BM25Index([self.alpha, self.beta]),
            top_k=2,
        )

        expected = (
            self.alpha["sentences"][0]["evidence_id"],
            self.beta["sentences"][0]["evidence_id"],
        )
        self.assertEqual(result.trajectory.current_state.cited_evidence, expected)
        self.assertNotIn(
            self.alpha["sentences"][1]["evidence_id"],
            result.trajectory.current_state.cited_evidence,
        )

    def test_rejects_incomplete_observation_without_generating_answer(self) -> None:
        result = build_one_search_sufficient_trajectory(
            source=self.source,
            question=self.question,
            gold_answer="scientist",
            gold_evidence=self.gold,
            index=BM25Index([self.alpha, self.beta, self.distractor]),
            top_k=1,
        )

        self.assertFalse(result.is_accepted)
        self.assertIsNone(result.canonical_trajectory)
        self.assertEqual(
            result.rejection_reason,
            HeuristicRejectionReason.INCOMPLETE_EVIDENCE_AFTER_ORIGINAL_QUERY,
        )
        self.assertEqual(result.missing_gold_evidence, (("Beta Person", 0),))
        self.assertEqual(len(result.trajectory.steps), 1)
        self.assertEqual(result.trajectory.steps[0].outcome, StepOutcome.SEARCHED)
        self.assertFalse(result.trajectory.is_terminated)

    def test_gold_changes_do_not_change_the_search_query_or_observation(self) -> None:
        index = BM25Index([self.alpha, self.beta])
        accepted = build_one_search_sufficient_trajectory(
            source=self.source,
            question=self.question,
            gold_answer="scientist",
            gold_evidence=self.gold,
            index=index,
            top_k=2,
        )
        rejected = build_one_search_sufficient_trajectory(
            source=self.source,
            question=self.question,
            gold_answer="hidden answer",
            gold_evidence=(("Missing Gold Title", 0),),
            index=index,
            top_k=2,
        )

        self.assertEqual(
            accepted.trajectory.steps[0],
            rejected.trajectory.steps[0],
        )
        self.assertNotIn("hidden answer", rejected.trajectory.steps[0].raw_text)
        self.assertNotIn("Missing Gold Title", rejected.trajectory.steps[0].raw_text)

    def test_rejects_wrong_builder_and_invalid_gold_coordinates(self) -> None:
        wrong_source = SFTSource(
            sample_id=self.source.sample_id,
            split=SFTSplit.TRAIN,
            builder="another_builder",
            data_revision=self.source.data_revision,
            prompt_version=self.source.prompt_version,
        )
        index = BM25Index([self.alpha])
        with self.assertRaisesRegex(ValueError, "source.builder"):
            build_one_search_sufficient_trajectory(
                source=wrong_source,
                question=self.question,
                gold_answer="scientist",
                gold_evidence=self.gold,
                index=index,
            )
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            build_one_search_sufficient_trajectory(
                source=self.source,
                question=self.question,
                gold_answer="scientist",
                gold_evidence=(),
                index=index,
            )
        with self.assertRaisesRegex(TypeError, "sent_id"):
            build_one_search_sufficient_trajectory(
                source=self.source,
                question=self.question,
                gold_answer="scientist",
                gold_evidence=(("Alpha Person", True),),
                index=index,
            )


if __name__ == "__main__":
    unittest.main()
