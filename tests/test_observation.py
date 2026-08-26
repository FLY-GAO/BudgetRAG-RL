import unittest
from dataclasses import FrozenInstanceError
from math import nan

from budgetrag.environment.actions import SearchAction
from budgetrag.environment.observation import (
    ObservedDocument,
    ObservedSentence,
    SearchObservation,
    build_search_observation,
)
from budgetrag.retrieval.bm25 import BM25Index
from budgetrag.retrieval.corpus import build_document_record


class SearchObservationTest(unittest.TestCase):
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

    def test_converts_real_bm25_results_without_index_text(self) -> None:
        action = SearchAction("  Ed Wood filmmaker  ")
        results = BM25Index([self.film, self.person]).search(
            action.query,
            top_k=2,
        )

        observation = build_search_observation(action, results)

        self.assertEqual(observation.query, "Ed Wood filmmaker")
        self.assertEqual([document.rank for document in observation.documents], [1, 2])
        self.assertEqual(observation.documents[0].title, "Ed Wood")
        self.assertEqual(
            observation.documents[0].sentences[0].text,
            "Ed Wood was an American filmmaker.",
        )
        self.assertFalse(hasattr(observation.documents[0], "index_text"))

    def test_collects_every_visible_evidence_id(self) -> None:
        action = SearchAction("Ed Wood")
        results = BM25Index([self.person]).search(action.query, top_k=1)

        observation = build_search_observation(action, results)

        self.assertEqual(
            observation.evidence_ids,
            frozenset(
                sentence["evidence_id"] for sentence in self.person["sentences"]
            ),
        )

    def test_copies_results_into_immutable_nested_objects(self) -> None:
        action = SearchAction("Ed Wood")
        results = BM25Index([self.person]).search(action.query, top_k=1)
        observation = build_search_observation(action, results)

        results[0]["document"]["title"] = "Changed outside observation"

        self.assertEqual(observation.documents[0].title, "Ed Wood")
        with self.assertRaises(FrozenInstanceError):
            observation.documents[0].title = "Changed"  # type: ignore[misc]

    def test_rejects_inconsistent_document_ranks_and_duplicate_documents(self) -> None:
        sentence = ObservedSentence(0, "doc-a:sent:0", "Text")
        document = ObservedDocument(2, 1.0, "doc-a", "A", (sentence,))
        with self.assertRaises(ValueError):
            SearchObservation("query", (document,))

        first = ObservedDocument(1, 1.0, "doc-a", "A", (sentence,))
        second = ObservedDocument(2, 0.5, "doc-a", "A", (sentence,))
        with self.assertRaises(ValueError):
            SearchObservation("query", (first, second))

    def test_rejects_non_finite_score_and_bad_sentence_order(self) -> None:
        sentence_one = ObservedSentence(1, "doc-a:sent:1", "Text")
        with self.assertRaises(ValueError):
            ObservedDocument(1, 1.0, "doc-a", "A", (sentence_one,))

        sentence_zero = ObservedSentence(0, "doc-a:sent:0", "Text")
        with self.assertRaises(ValueError):
            ObservedDocument(1, nan, "doc-a", "A", (sentence_zero,))


if __name__ == "__main__":
    unittest.main()
