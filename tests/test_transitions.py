import unittest

from budgetrag.environment.actions import AnswerAction, SearchAction
from budgetrag.environment.episode import EpisodeState, TerminationReason
from budgetrag.environment.transitions import (
    UnknownEvidenceError,
    apply_answer,
    apply_search,
)
from budgetrag.retrieval.bm25 import BM25Index
from budgetrag.retrieval.corpus import build_document_record


class ApplySearchTest(unittest.TestCase):
    def setUp(self) -> None:
        self.person = build_document_record(
            "Ed Wood",
            [
                "Ed Wood was an American filmmaker.",
                "He directed Plan 9 from Outer Space.",
            ],
        )
        self.film = build_document_record(
            "Ed Wood (film)",
            ["Ed Wood is a 1994 American biographical film."],
        )
        self.index = BM25Index([self.person, self.film])

    def test_executes_search_and_updates_every_related_state_field(self) -> None:
        state = EpisodeState.start("Who was Ed Wood?", max_search_calls=2)
        action = SearchAction("Ed Wood filmmaker")

        result = apply_search(state, action, self.index, top_k=1)

        self.assertEqual(result.observation.documents[0].title, "Ed Wood")
        self.assertEqual(result.next_state.current_step, 1)
        self.assertEqual(result.next_state.search_calls_used, 1)
        self.assertEqual(result.next_state.remaining_search_budget, 1)
        self.assertEqual(result.next_state.search_history, (action.query,))
        self.assertEqual(
            result.next_state.seen_evidence_ids,
            result.observation.evidence_ids,
        )

    def test_keeps_previous_state_unchanged(self) -> None:
        state = EpisodeState.start("Who was Ed Wood?", max_search_calls=1)

        apply_search(state, SearchAction("Ed Wood"), self.index, top_k=1)

        self.assertEqual(state.current_step, 0)
        self.assertEqual(state.search_calls_used, 0)
        self.assertEqual(state.search_history, ())
        self.assertEqual(state.seen_evidence_ids, frozenset())

    def test_accumulates_history_and_deduplicates_seen_evidence(self) -> None:
        state = EpisodeState.start("Compare Ed Wood references", max_search_calls=2)
        first = apply_search(
            state,
            SearchAction("Ed Wood filmmaker"),
            self.index,
            top_k=1,
        )
        second = apply_search(
            first.next_state,
            SearchAction("1994 biographical film"),
            self.index,
            top_k=2,
        )

        self.assertEqual(
            second.next_state.search_history,
            ("Ed Wood filmmaker", "1994 biographical film"),
        )
        self.assertEqual(second.next_state.search_calls_used, 2)
        self.assertEqual(second.next_state.remaining_search_budget, 0)
        self.assertFalse(second.next_state.is_terminated)
        self.assertEqual(
            second.next_state.seen_evidence_ids,
            first.observation.evidence_ids | second.observation.evidence_ids,
        )

    def test_rejects_search_without_budget(self) -> None:
        state = EpisodeState.start("Question", max_search_calls=0)

        with self.assertRaises(ValueError):
            apply_search(state, SearchAction("query"), self.index, top_k=1)

    def test_rejects_search_after_termination(self) -> None:
        state = EpisodeState(
            question="Question",
            max_search_calls=1,
            current_step=1,
            final_answer="Answer",
            termination_reason=TerminationReason.ANSWERED,
        )

        with self.assertRaises(ValueError):
            apply_search(state, SearchAction("query"), self.index, top_k=1)


class ApplyAnswerTest(unittest.TestCase):
    def test_allows_direct_answer_with_zero_search_budget(self) -> None:
        state = EpisodeState.start("What is 2 + 3?", max_search_calls=0)

        next_state = apply_answer(state, AnswerAction("5", ()))

        self.assertEqual(next_state.current_step, 1)
        self.assertEqual(next_state.search_calls_used, 0)
        self.assertEqual(next_state.remaining_search_budget, 0)
        self.assertEqual(next_state.final_answer, "5")
        self.assertEqual(next_state.cited_evidence, ())
        self.assertEqual(next_state.termination_reason, TerminationReason.ANSWERED)

    def test_keeps_seen_evidence_and_deduplicates_citations_in_order(self) -> None:
        first_id = "hpqa:v1:abc:sent:0"
        second_id = "hpqa:v1:def:sent:1"
        state = EpisodeState(
            question="Question",
            max_search_calls=1,
            search_calls_used=1,
            current_step=1,
            search_history=("query",),
            seen_evidence_ids=frozenset({first_id, second_id}),
        )

        next_state = apply_answer(
            state,
            AnswerAction("Answer", (second_id, first_id, second_id)),
        )

        self.assertEqual(next_state.cited_evidence, (second_id, first_id))
        self.assertEqual(next_state.seen_evidence_ids, state.seen_evidence_ids)
        self.assertEqual(next_state.search_calls_used, 1)

    def test_reports_every_unseen_evidence_without_modifying_state(self) -> None:
        state = EpisodeState.start("Question", max_search_calls=1)
        action = AnswerAction(
            "Answer",
            ("fake-b", "fake-a", "fake-b"),
        )

        with self.assertRaises(UnknownEvidenceError) as raised:
            apply_answer(state, action)

        self.assertEqual(raised.exception.evidence_ids, ("fake-b", "fake-a"))
        self.assertFalse(state.is_terminated)
        self.assertIsNone(state.final_answer)

    def test_rejects_answer_after_termination(self) -> None:
        state = EpisodeState(
            question="Question",
            max_search_calls=0,
            current_step=1,
            final_answer="First answer",
            termination_reason=TerminationReason.ANSWERED,
        )

        with self.assertRaises(ValueError):
            apply_answer(state, AnswerAction("Second answer", ()))

if __name__ == "__main__":
    unittest.main()
