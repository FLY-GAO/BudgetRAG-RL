import json
import unittest

from budgetrag.environment.episode import EpisodeState, TerminationReason
from budgetrag.environment.loop import (
    EnvironmentStepErrorCode,
    StepOutcome,
    step_from_text,
)
from budgetrag.retrieval.bm25 import BM25Index
from budgetrag.retrieval.corpus import build_document_record


class StepFromTextTest(unittest.TestCase):
    def setUp(self) -> None:
        self.person = build_document_record(
            "Ed Wood",
            ["Ed Wood was an American filmmaker."],
        )
        self.film = build_document_record(
            "Ed Wood (film)",
            ["Ed Wood is a 1994 American biographical film."],
        )
        self.index = BM25Index([self.person, self.film])

    def test_runs_complete_manual_search_observation_answer_loop(self) -> None:
        initial_state = EpisodeState.start("Who was Ed Wood?", max_search_calls=1)
        search_step = step_from_text(
            initial_state,
            '{"action":"search","query":"Ed Wood filmmaker"}',
            self.index,
            top_k=1,
        )

        self.assertEqual(search_step.outcome, StepOutcome.SEARCHED)
        self.assertIsNotNone(search_step.observation)
        assert search_step.observation is not None
        evidence_id = next(iter(search_step.observation.evidence_ids))
        answer_text = json.dumps(
            {
                "action": "answer",
                "answer": "An American filmmaker",
                "evidence": [evidence_id],
            }
        )
        answer_step = step_from_text(
            search_step.next_state,
            answer_text,
            self.index,
            top_k=1,
        )

        self.assertEqual(answer_step.outcome, StepOutcome.ANSWERED)
        self.assertTrue(answer_step.next_state.is_terminated)
        self.assertEqual(
            answer_step.next_state.termination_reason,
            TerminationReason.ANSWERED,
        )
        self.assertEqual(answer_step.next_state.current_step, 2)
        self.assertEqual(answer_step.next_state.search_calls_used, 1)
        self.assertEqual(answer_step.next_state.cited_evidence, (evidence_id,))

    def test_allows_direct_answer_at_zero_budget(self) -> None:
        state = EpisodeState.start("What is 2 + 3?", max_search_calls=0)

        result = step_from_text(
            state,
            '{"action":"answer","answer":"5","evidence":[]}',
            self.index,
            top_k=1,
        )

        self.assertEqual(result.outcome, StepOutcome.ANSWERED)
        self.assertEqual(result.next_state.final_answer, "5")

    def test_converts_parser_failure_to_invalid_action_terminal_state(self) -> None:
        state = EpisodeState.start("Question", max_search_calls=1)

        result = step_from_text(
            state,
            "{'action':'search','query':'Ed Wood'}",
            self.index,
            top_k=1,
        )

        self.assertEqual(result.outcome, StepOutcome.INVALID_ACTION)
        self.assertEqual(result.error_code, "invalid_json")
        self.assertIsNone(result.action)
        self.assertEqual(
            result.next_state.termination_reason,
            TerminationReason.INVALID_ACTION,
        )
        self.assertEqual(result.next_state.current_step, 1)

    def test_converts_unseen_evidence_to_invalid_action_terminal_state(self) -> None:
        state = EpisodeState.start("Question", max_search_calls=1)

        result = step_from_text(
            state,
            '{"action":"answer","answer":"Guess",'
            '"evidence":["hpqa:v1:fake:sent:0"]}',
            self.index,
            top_k=1,
        )

        self.assertEqual(result.outcome, StepOutcome.INVALID_ACTION)
        self.assertEqual(
            result.error_code,
            EnvironmentStepErrorCode.UNKNOWN_EVIDENCE,
        )
        self.assertIsNotNone(result.action)
        self.assertIsNone(result.next_state.final_answer)

    def test_converts_over_budget_search_to_distinct_terminal_state(self) -> None:
        state = EpisodeState.start("Question", max_search_calls=0)

        result = step_from_text(
            state,
            '{"action":"search","query":"Ed Wood"}',
            self.index,
            top_k=1,
        )

        self.assertEqual(result.outcome, StepOutcome.SEARCH_BUDGET_EXCEEDED)
        self.assertEqual(
            result.error_code,
            EnvironmentStepErrorCode.SEARCH_BUDGET_EXCEEDED,
        )
        self.assertEqual(result.next_state.current_step, 1)
        self.assertEqual(result.next_state.search_calls_used, 0)
        self.assertEqual(
            result.next_state.termination_reason,
            TerminationReason.SEARCH_BUDGET_EXCEEDED,
        )

    def test_rejects_programmer_attempt_to_step_terminal_state(self) -> None:
        state = EpisodeState(
            question="Question",
            max_search_calls=0,
            current_step=1,
            final_answer="Answer",
            termination_reason=TerminationReason.ANSWERED,
        )

        with self.assertRaises(ValueError):
            step_from_text(
                state,
                '{"action":"answer","answer":"Again","evidence":[]}',
                self.index,
                top_k=1,
            )


if __name__ == "__main__":
    unittest.main()
