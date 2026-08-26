import unittest
from dataclasses import FrozenInstanceError

from budgetrag.environment.episode import EpisodeState, TerminationReason


class EpisodeStateTest(unittest.TestCase):
    def test_creates_clean_immutable_initial_state(self) -> None:
        state = EpisodeState.start("  Who directed Doctor Strange?  ", 3)

        self.assertEqual(state.question, "Who directed Doctor Strange?")
        self.assertEqual(state.current_step, 0)
        self.assertEqual(state.search_calls_used, 0)
        self.assertEqual(state.remaining_search_budget, 3)
        self.assertTrue(state.can_search)
        self.assertFalse(state.is_terminated)
        with self.assertRaises(FrozenInstanceError):
            state.current_step = 1  # type: ignore[misc]

    def test_zero_budget_waits_for_answer_instead_of_auto_terminating(self) -> None:
        state = EpisodeState.start("What is 2 + 3?", 0)

        self.assertEqual(state.remaining_search_budget, 0)
        self.assertFalse(state.can_search)
        self.assertFalse(state.is_terminated)

    def test_using_last_search_does_not_auto_terminate(self) -> None:
        state = EpisodeState(
            question="Who is Ed Wood?",
            max_search_calls=1,
            search_calls_used=1,
            current_step=1,
            search_history=("Ed Wood",),
            seen_evidence_ids=frozenset({"hpqa:v1:abc:sent:0"}),
        )

        self.assertEqual(state.remaining_search_budget, 0)
        self.assertFalse(state.can_search)
        self.assertFalse(state.is_terminated)

    def test_answered_state_is_terminal_and_keeps_valid_citations(self) -> None:
        evidence_id = "hpqa:v1:abc:sent:0"
        state = EpisodeState(
            question="Who is Ed Wood?",
            max_search_calls=1,
            search_calls_used=1,
            current_step=2,
            search_history=("Ed Wood",),
            seen_evidence_ids=frozenset({evidence_id}),
            final_answer="  An American filmmaker  ",
            cited_evidence=(evidence_id,),
            termination_reason=TerminationReason.ANSWERED,
        )

        self.assertTrue(state.is_terminated)
        self.assertFalse(state.can_search)
        self.assertEqual(state.final_answer, "An American filmmaker")

    def test_rejects_unseen_or_duplicate_cited_evidence(self) -> None:
        with self.assertRaises(ValueError):
            EpisodeState(
                question="Question",
                max_search_calls=0,
                current_step=1,
                final_answer="Answer",
                cited_evidence=("hpqa:v1:fake:sent:0",),
                termination_reason=TerminationReason.ANSWERED,
            )

        evidence_id = "hpqa:v1:abc:sent:0"
        with self.assertRaises(ValueError):
            EpisodeState(
                question="Question",
                max_search_calls=1,
                search_calls_used=1,
                current_step=2,
                search_history=("query",),
                seen_evidence_ids=frozenset({evidence_id}),
                final_answer="Answer",
                cited_evidence=(evidence_id, evidence_id),
                termination_reason=TerminationReason.ANSWERED,
            )

    def test_rejects_invalid_budget_and_counter_values(self) -> None:
        with self.assertRaises(TypeError):
            EpisodeState.start("Question", True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            EpisodeState.start("Question", -1)
        with self.assertRaises(ValueError):
            EpisodeState(
                question="Question",
                max_search_calls=1,
                search_calls_used=2,
                current_step=2,
                search_history=("one", "two"),
            )

    def test_rejects_inconsistent_search_history_and_step(self) -> None:
        with self.assertRaises(ValueError):
            EpisodeState(
                question="Question",
                max_search_calls=1,
                search_calls_used=1,
                current_step=1,
            )
        with self.assertRaises(ValueError):
            EpisodeState(
                question="Question",
                max_search_calls=1,
                search_calls_used=1,
                current_step=0,
                search_history=("query",),
            )

    def test_non_answer_termination_cannot_contain_final_answer(self) -> None:
        with self.assertRaises(ValueError):
            EpisodeState(
                question="Question",
                max_search_calls=0,
                current_step=1,
                final_answer="Answer",
                termination_reason=TerminationReason.INVALID_ACTION,
            )


if __name__ == "__main__":
    unittest.main()
