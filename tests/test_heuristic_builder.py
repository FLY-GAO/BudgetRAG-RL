import unittest

from budgetrag.environment.loop import StepOutcome
from budgetrag.retrieval.bm25 import BM25Index
from budgetrag.retrieval.corpus import build_document_record
from budgetrag.training.heuristic_builder import (
    HEURISTIC_BUILDER_NAME,
    HeuristicRejectionReason,
    QuerySourceKind,
    build_one_search_sufficient_trajectory,
    derive_second_query_candidates,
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

    def test_derives_question_grounded_candidate_with_exact_span(self) -> None:
        rejected = build_one_search_sufficient_trajectory(
            source=self.source,
            question=self.question,
            gold_answer="scientist",
            gold_evidence=self.gold,
            index=BM25Index([self.alpha, self.beta, self.distractor]),
            top_k=1,
        )

        result = derive_second_query_candidates(rejected)

        self.assertEqual(len(result.candidates), 1)
        candidate = result.candidates[0]
        self.assertEqual(candidate.query, "Beta Person")
        self.assertEqual(candidate.provenance.source_kind, QuerySourceKind.QUESTION)
        self.assertEqual(candidate.provenance.trajectory_step, 0)
        self.assertEqual(
            candidate.provenance.source_text[
                candidate.provenance.start : candidate.provenance.end
            ],
            candidate.query,
        )
        self.assertEqual(result.ungrounded_missing_titles, ())

    def test_derives_bridge_entity_from_visible_observation_sentence(self) -> None:
        clue = build_document_record(
            "Zilpo Road",
            [
                "The byway starts south of Morehead, Kentucky and connects to a highway."
            ],
        )
        hidden_bridge = build_document_record(
            "Morehead, Kentucky",
            ["Morehead is located along US 60, the historic Midland Trail."],
        )
        rejected = build_one_search_sufficient_trajectory(
            source=self.source,
            question="Which highway gives access to Zilpo Road?",
            gold_answer="US 60",
            gold_evidence=(
                ("Zilpo Road", 0),
                ("Morehead, Kentucky", 0),
            ),
            index=BM25Index([clue, hidden_bridge]),
            top_k=1,
        )

        result = derive_second_query_candidates(rejected)

        self.assertEqual(len(result.candidates), 1)
        candidate = result.candidates[0]
        self.assertEqual(candidate.query, "Morehead, Kentucky")
        self.assertEqual(
            candidate.provenance.source_kind,
            QuerySourceKind.OBSERVATION_SENTENCE,
        )
        self.assertEqual(candidate.provenance.trajectory_step, 1)
        self.assertEqual(candidate.provenance.document_title, "Zilpo Road")
        self.assertEqual(
            candidate.provenance.evidence_id,
            clue["sentences"][0]["evidence_id"],
        )

    def test_marks_hidden_missing_title_as_ungrounded(self) -> None:
        rejected = build_one_search_sufficient_trajectory(
            source=self.source,
            question="What profession does Alpha Person have?",
            gold_answer="scientist",
            gold_evidence=(("Secret Person", 0),),
            index=BM25Index([self.alpha]),
            top_k=1,
        )

        result = derive_second_query_candidates(rejected)

        self.assertEqual(result.candidates, ())
        self.assertEqual(result.ungrounded_missing_titles, ("Secret Person",))

    def test_does_not_treat_partial_alias_as_grounded(self) -> None:
        rejected = build_one_search_sufficient_trajectory(
            source=self.source,
            question="What profession do Alpha Person and Beta Person share?",
            gold_answer="scientist",
            gold_evidence=(("Beta Person (scientist)", 0),),
            index=BM25Index([self.alpha]),
            top_k=1,
        )

        result = derive_second_query_candidates(rejected)

        self.assertEqual(result.candidates, ())
        self.assertEqual(
            result.ungrounded_missing_titles,
            ("Beta Person (scientist)",),
        )

    def test_candidate_derivation_requires_rejected_one_search_result(self) -> None:
        accepted = build_one_search_sufficient_trajectory(
            source=self.source,
            question=self.question,
            gold_answer="scientist",
            gold_evidence=self.gold,
            index=BM25Index([self.alpha, self.beta]),
            top_k=2,
        )

        with self.assertRaisesRegex(ValueError, "require a rejected result"):
            derive_second_query_candidates(accepted)


if __name__ == "__main__":
    unittest.main()
