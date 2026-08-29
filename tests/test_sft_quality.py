import unittest

from budgetrag.environment.actions import AnswerAction, SearchAction, serialize_action
from budgetrag.environment.episode import EpisodeState
from budgetrag.environment.loop import step_from_text
from budgetrag.retrieval.bm25 import BM25Index
from budgetrag.retrieval.corpus import build_document_record
from budgetrag.training.heuristic_builder import (
    HEURISTIC_BUILDER_NAME,
    build_one_search_sufficient_trajectory,
    continue_with_second_search,
)
from budgetrag.training.sft_quality import (
    QueryGroundingKind,
    SFTQualityRejectionReason,
    filter_heuristic_sft_trajectory,
)
from budgetrag.training.sft_schema import CanonicalSFTTrajectory, SFTSource, SFTSplit
from budgetrag.trajectories.schema import Trajectory


class FakeChatTemplateTokenizer:
    eos_token_id = 99

    def apply_chat_template(
        self,
        conversation: list[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        return_dict: bool,
    ) -> object:
        if add_generation_prompt:
            return [10, 11, 12]
        return [10, 11, 12, 20, 21, self.eos_token_id, 30]


class SFTQualityFilterTest(unittest.TestCase):
    def setUp(self) -> None:
        self.clue = build_document_record(
            "Zilpo Road",
            ["The road starts near Morehead, Kentucky."],
        )
        self.bridge = build_document_record(
            "Morehead, Kentucky",
            ["Morehead is located along US 60."],
        )
        self.index = BM25Index([self.clue, self.bridge])
        self.source = SFTSource(
            sample_id="train-example-001",
            split=SFTSplit.TRAIN,
            builder=HEURISTIC_BUILDER_NAME,
            data_revision="hotpotqa-revision",
            prompt_version="react_agent_v1",
        )
        self.question = "Which highway is connected to Zilpo Road?"
        self.gold_answer = "US 60"
        self.gold_evidence = (("Zilpo Road", 0), ("Morehead, Kentucky", 0))

    def build_valid_two_search(self) -> CanonicalSFTTrajectory:
        first = build_one_search_sufficient_trajectory(
            source=self.source,
            question=self.question,
            gold_answer=self.gold_answer,
            gold_evidence=self.gold_evidence,
            index=self.index,
            top_k=1,
        )
        completed = continue_with_second_search(
            result=first,
            gold_answer=self.gold_answer,
            gold_evidence=self.gold_evidence,
            index=self.index,
        )
        assert completed.canonical_trajectory is not None
        return completed.canonical_trajectory

    def build_manual_canonical(
        self,
        *,
        first_query: str | None = None,
        second_query: str,
        answer: str,
        evidence_ids: tuple[str, ...],
    ) -> CanonicalSFTTrajectory:
        trajectory = Trajectory(
            sample_id=self.source.sample_id,
            top_k=2,
            initial_state=EpisodeState.start(self.question, 2),
        )
        first_query_value = self.question if first_query is None else first_query
        for query in (first_query_value, second_query):
            step = step_from_text(
                trajectory.current_state,
                serialize_action(SearchAction(query)),
                self.index,
                top_k=2,
            )
            trajectory = trajectory.append(step)
        answer_step = step_from_text(
            trajectory.current_state,
            serialize_action(AnswerAction(answer, evidence_ids)),
            self.index,
            top_k=2,
        )
        return CanonicalSFTTrajectory(self.source, trajectory.append(answer_step))

    def test_accepts_full_quality_two_search_trajectory(self) -> None:
        result = filter_heuristic_sft_trajectory(
            self.build_valid_two_search(),
            gold_answer=self.gold_answer,
            gold_evidence=self.gold_evidence,
            tokenizer=FakeChatTemplateTokenizer(),
        )

        self.assertTrue(result.is_accepted)
        self.assertEqual(result.answer_em, 1.0)
        self.assertEqual(result.evidence_em, 1.0)
        self.assertEqual(len(result.tokenized_examples), 3)
        self.assertEqual(
            [item.source_kind for item in result.query_groundings],
            [
                QueryGroundingKind.ORIGINAL_QUESTION,
                QueryGroundingKind.OBSERVATION_SENTENCE,
            ],
        )

    def test_rejects_answer_mismatch_before_tokenization(self) -> None:
        canonical = self.build_manual_canonical(
            second_query="Morehead, Kentucky",
            answer="wrong highway",
            evidence_ids=(
                self.clue["sentences"][0]["evidence_id"],
                self.bridge["sentences"][0]["evidence_id"],
            ),
        )

        result = filter_heuristic_sft_trajectory(
            canonical,
            gold_answer=self.gold_answer,
            gold_evidence=self.gold_evidence,
            tokenizer=FakeChatTemplateTokenizer(),
        )

        self.assertEqual(
            result.rejection_reason,
            SFTQualityRejectionReason.ANSWER_MISMATCH,
        )
        self.assertEqual(result.tokenized_examples, ())

    def test_rejects_incomplete_citation_evidence(self) -> None:
        canonical = self.build_manual_canonical(
            second_query="Morehead, Kentucky",
            answer=self.gold_answer,
            evidence_ids=(self.clue["sentences"][0]["evidence_id"],),
        )

        result = filter_heuristic_sft_trajectory(
            canonical,
            gold_answer=self.gold_answer,
            gold_evidence=self.gold_evidence,
            tokenizer=FakeChatTemplateTokenizer(),
        )

        self.assertEqual(
            result.rejection_reason,
            SFTQualityRejectionReason.EVIDENCE_MISMATCH,
        )
        self.assertLess(result.evidence_f1, 1.0)

    def test_rejects_ungrounded_and_duplicate_second_queries(self) -> None:
        evidence_ids = (
            self.clue["sentences"][0]["evidence_id"],
            self.bridge["sentences"][0]["evidence_id"],
        )
        ungrounded = self.build_manual_canonical(
            second_query="invented hidden query",
            answer=self.gold_answer,
            evidence_ids=evidence_ids,
        )
        duplicate = self.build_manual_canonical(
            second_query=self.question,
            answer=self.gold_answer,
            evidence_ids=evidence_ids,
        )

        ungrounded_result = filter_heuristic_sft_trajectory(
            ungrounded,
            gold_answer=self.gold_answer,
            gold_evidence=self.gold_evidence,
            tokenizer=FakeChatTemplateTokenizer(),
        )
        duplicate_result = filter_heuristic_sft_trajectory(
            duplicate,
            gold_answer=self.gold_answer,
            gold_evidence=self.gold_evidence,
            tokenizer=FakeChatTemplateTokenizer(),
        )

        self.assertEqual(
            ungrounded_result.rejection_reason,
            SFTQualityRejectionReason.UNGROUNDED_SEARCH_QUERY,
        )
        self.assertEqual(
            duplicate_result.rejection_reason,
            SFTQualityRejectionReason.DUPLICATE_SEARCH_QUERY,
        )

    def test_rejects_first_query_that_is_not_original_question(self) -> None:
        canonical = self.build_manual_canonical(
            first_query="Zilpo Road",
            second_query="Morehead, Kentucky",
            answer=self.gold_answer,
            evidence_ids=(
                self.clue["sentences"][0]["evidence_id"],
                self.bridge["sentences"][0]["evidence_id"],
            ),
        )

        result = filter_heuristic_sft_trajectory(
            canonical,
            gold_answer=self.gold_answer,
            gold_evidence=self.gold_evidence,
            tokenizer=FakeChatTemplateTokenizer(),
        )

        self.assertEqual(
            result.rejection_reason,
            SFTQualityRejectionReason.FIRST_QUERY_NOT_ORIGINAL,
        )

    def test_rejects_overlong_example_without_hiding_template_errors(self) -> None:
        result = filter_heuristic_sft_trajectory(
            self.build_valid_two_search(),
            gold_answer=self.gold_answer,
            gold_evidence=self.gold_evidence,
            tokenizer=FakeChatTemplateTokenizer(),
            max_length=6,
        )

        self.assertEqual(
            result.rejection_reason,
            SFTQualityRejectionReason.EXAMPLE_TOO_LONG,
        )
        self.assertIn("silent truncation is forbidden", result.detail)

    def test_template_protocol_error_is_not_treated_as_data_rejection(self) -> None:
        class BrokenChatTemplateTokenizer(FakeChatTemplateTokenizer):
            def apply_chat_template(
                self,
                conversation: list[dict[str, str]],
                *,
                tokenize: bool,
                add_generation_prompt: bool,
                return_dict: bool,
            ) -> object:
                if add_generation_prompt:
                    return [10, 11, 12]
                # 完整序列不再以前缀序列开头，用来模拟模板/API协议错误。
                return [90, 20, self.eos_token_id]

        with self.assertRaisesRegex(
            ValueError,
            "do not start with generation prompt tokens",
        ):
            filter_heuristic_sft_trajectory(
                self.build_valid_two_search(),
                gold_answer=self.gold_answer,
                gold_evidence=self.gold_evidence,
                tokenizer=BrokenChatTemplateTokenizer(),
            )


if __name__ == "__main__":
    unittest.main()
