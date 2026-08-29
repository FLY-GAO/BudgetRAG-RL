import unittest

from budgetrag.retrieval.corpus import build_document_record
from budgetrag.training.heuristic_builder import (
    HEURISTIC_BUILDER_NAME,
    HeuristicRejectionReason,
)
from budgetrag.training.sft_batch import (
    HeuristicSFTBatchResult,
    HeuristicSFTBatchInput,
    HeuristicSFTOutcomeKind,
    build_heuristic_sft_batch,
    summarize_heuristic_sft_batch,
)
from budgetrag.training.sft_quality import SFTQualityRejectionReason
from budgetrag.training.sft_schema import SFTSource, SFTSplit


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


class HeuristicSFTBatchTest(unittest.TestCase):
    def make_input(
        self,
        sample_id: str,
        *,
        question: str,
        answer: str,
        evidence: tuple[tuple[str, int], ...],
        documents: tuple[dict[str, object], ...],
    ) -> HeuristicSFTBatchInput:
        return HeuristicSFTBatchInput(
            source=SFTSource(
                sample_id=sample_id,
                split=SFTSplit.TRAIN,
                builder=HEURISTIC_BUILDER_NAME,
                data_revision="hotpotqa-revision",
                prompt_version="react_agent_v1",
            ),
            question=question,
            gold_answer=answer,
            gold_evidence=evidence,
            documents=documents,  # type: ignore[arg-type]
        )

    def build_mixed_inputs(self) -> tuple[HeuristicSFTBatchInput, ...]:
        alpha = build_document_record(
            "Alpha Person",
            ["Alpha Person was a scientist."],
        )
        distractor = build_document_record(
            "Unrelated Topic",
            ["This paragraph is irrelevant."],
        )
        clue = build_document_record(
            "Zilpo Road",
            ["The road starts near Morehead, Kentucky."],
        )
        bridge = build_document_record(
            "Morehead, Kentucky",
            ["Morehead is located along US 60."],
        )
        one_search = self.make_input(
            "sample-one-search",
            question="What profession does Alpha Person have?",
            answer="scientist",
            evidence=(("Alpha Person", 0),),
            documents=(alpha, distractor),
        )
        two_search = self.make_input(
            "sample-two-search",
            question="Which highway is connected to Zilpo Road?",
            answer="US 60",
            evidence=(("Zilpo Road", 0), ("Morehead, Kentucky", 0)),
            documents=(clue, bridge),
        )
        build_rejected = self.make_input(
            "sample-build-rejected",
            question="What profession does Alpha Person have?",
            answer="scientist",
            evidence=(("Secret Person", 0),),
            documents=(alpha,),
        )
        return one_search, two_search, build_rejected

    def test_summarizes_accepted_paths_and_build_rejections(self) -> None:
        summary = summarize_heuristic_sft_batch(
            self.build_mixed_inputs(),
            tokenizer=FakeChatTemplateTokenizer(),
            top_k=1,
        )

        self.assertEqual(
            [item.kind for item in summary.outcomes],
            [
                HeuristicSFTOutcomeKind.ACCEPTED,
                HeuristicSFTOutcomeKind.ACCEPTED,
                HeuristicSFTOutcomeKind.BUILD_REJECTED,
            ],
        )
        self.assertEqual(
            summary.outcomes[2].build_rejection_reason,
            HeuristicRejectionReason.NO_GROUNDED_SECOND_QUERY,
        )
        payload = summary.to_payload()
        self.assertEqual(payload["sample_count"], 3)
        self.assertEqual(payload["accepted_count"], 2)
        self.assertEqual(payload["build_rejected_count"], 1)
        self.assertEqual(payload["quality_rejected_count"], 0)
        self.assertEqual(payload["accepted_search_call_counts"], {"1": 1, "2": 1})
        self.assertEqual(payload["accepted_decision_example_count"], 5)
        self.assertEqual(
            payload["build_rejection_counts"],
            {"no_grounded_second_query": 1},
        )
        self.assertEqual(
            payload["accepted_token_lengths"],
            {
                "count": 5,
                "minimum": 7,
                "mean": 7.0,
                "p50": 7,
                "p90": 7,
                "maximum": 7,
            },
        )

    def test_returns_only_accepted_canonical_trajectories_in_batch_order(self) -> None:
        result = build_heuristic_sft_batch(
            self.build_mixed_inputs(),
            tokenizer=FakeChatTemplateTokenizer(),
            top_k=1,
        )

        self.assertEqual(
            [item.source.sample_id for item in result.trajectories],
            ["sample-one-search", "sample-two-search"],
        )
        self.assertEqual(
            [item.kind for item in result.summary.outcomes],
            [
                HeuristicSFTOutcomeKind.ACCEPTED,
                HeuristicSFTOutcomeKind.ACCEPTED,
                HeuristicSFTOutcomeKind.BUILD_REJECTED,
            ],
        )
        self.assertEqual(result.summary.to_payload()["accepted_count"], 2)

    def test_batch_result_rejects_trajectory_and_outcome_mismatch(self) -> None:
        result = build_heuristic_sft_batch(
            self.build_mixed_inputs(),
            tokenizer=FakeChatTemplateTokenizer(),
            top_k=1,
        )

        with self.assertRaisesRegex(ValueError, "must exactly match"):
            HeuristicSFTBatchResult((), result.summary)

    def test_records_quality_rejection_separately_from_build_rejection(self) -> None:
        one_search = self.build_mixed_inputs()[0]

        result = build_heuristic_sft_batch(
            (one_search,),
            tokenizer=FakeChatTemplateTokenizer(),
            top_k=1,
            max_length=6,
        )
        summary = result.summary

        self.assertEqual(result.trajectories, ())
        outcome = summary.outcomes[0]
        self.assertEqual(outcome.kind, HeuristicSFTOutcomeKind.QUALITY_REJECTED)
        self.assertEqual(
            outcome.quality_rejection_reason,
            SFTQualityRejectionReason.EXAMPLE_TOO_LONG,
        )
        self.assertEqual(outcome.decision_example_count, 2)
        self.assertEqual(outcome.completed_token_counts, ())
        payload = summary.to_payload()
        self.assertEqual(payload["build_rejected_count"], 0)
        self.assertEqual(payload["quality_rejected_count"], 1)
        self.assertEqual(payload["accepted_token_lengths"], None)

    def test_does_not_hide_tokenizer_protocol_errors(self) -> None:
        class BrokenTokenizer(FakeChatTemplateTokenizer):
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
                return [90, 20, self.eos_token_id]

        with self.assertRaisesRegex(ValueError, "do not start"):
            summarize_heuristic_sft_batch(
                (self.build_mixed_inputs()[0],),
                tokenizer=BrokenTokenizer(),
                top_k=1,
            )

    def test_rejects_empty_duplicate_and_invalid_batch_parameters(self) -> None:
        sample = self.build_mixed_inputs()[0]
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            summarize_heuristic_sft_batch(
                (),
                tokenizer=FakeChatTemplateTokenizer(),
            )
        with self.assertRaisesRegex(ValueError, "must be unique"):
            summarize_heuristic_sft_batch(
                (sample, sample),
                tokenizer=FakeChatTemplateTokenizer(),
            )
        with self.assertRaisesRegex(ValueError, "top_k"):
            summarize_heuristic_sft_batch(
                (sample,),
                tokenizer=FakeChatTemplateTokenizer(),
                top_k=0,
            )


if __name__ == "__main__":
    unittest.main()
