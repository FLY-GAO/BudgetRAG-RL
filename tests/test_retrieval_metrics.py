import unittest

from budgetrag.evaluation.retrieval_metrics import retrieval_scores
from budgetrag.retrieval.corpus import build_document_record


class RetrievalScoresTest(unittest.TestCase):
    def setUp(self) -> None:
        self.document_a = build_document_record(
            "Document A",
            ["First gold sentence.", "Second gold sentence."],
        )
        self.document_b = build_document_record(
            "Document B",
            ["Third gold sentence."],
        )
        self.distractor = build_document_record(
            "Distractor",
            ["This sentence is not relevant."],
        )
        self.gold = {
            ("Document A", 0),
            ("Document A", 1),
            ("Document B", 0),
        }

    def test_returns_one_when_all_gold_is_retrieved(self) -> None:
        scores = retrieval_scores(
            [self.document_a, self.document_b],
            self.gold,
        )

        self.assertEqual(scores.document_recall, 1.0)
        self.assertEqual(scores.evidence_coverage, 1.0)
        self.assertTrue(scores.all_gold_documents_retrieved)
        self.assertTrue(scores.all_gold_evidence_covered)

    def test_distinguishes_document_recall_from_evidence_coverage(self) -> None:
        scores = retrieval_scores([self.document_a], self.gold)

        self.assertEqual(scores.document_recall, 0.5)
        self.assertAlmostEqual(scores.evidence_coverage, 2 / 3)
        self.assertFalse(scores.all_gold_documents_retrieved)
        self.assertFalse(scores.all_gold_evidence_covered)

    def test_returns_zero_for_distractor_only_results(self) -> None:
        scores = retrieval_scores([self.distractor], self.gold)

        self.assertEqual(scores.document_recall, 0.0)
        self.assertEqual(scores.evidence_coverage, 0.0)

    def test_requires_exact_sentence_id_for_evidence_coverage(self) -> None:
        scores = retrieval_scores(
            [self.document_a],
            {("Document A", 3)},
        )

        self.assertEqual(scores.document_recall, 1.0)
        self.assertEqual(scores.evidence_coverage, 0.0)
        self.assertTrue(scores.all_gold_documents_retrieved)
        self.assertFalse(scores.all_gold_evidence_covered)

    def test_deduplicates_retrieved_documents_and_gold_evidence(self) -> None:
        scores = retrieval_scores(
            [self.document_a, self.document_a],
            [("Document A", 0), ("Document A", 0)],
        )

        self.assertEqual(scores.document_recall, 1.0)
        self.assertEqual(scores.evidence_coverage, 1.0)

    def test_rejects_empty_gold_evidence(self) -> None:
        with self.assertRaises(ValueError):
            retrieval_scores([self.document_a], [])


if __name__ == "__main__":
    unittest.main()
