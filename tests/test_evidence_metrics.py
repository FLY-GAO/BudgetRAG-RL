import unittest

from budgetrag.evaluation.evidence_metrics import EvidenceScores, evidence_scores


SCOTT = ("Scott Derrickson", 0)
ED_WOOD = ("Ed Wood", 0)
DISTRACTOR = ("Ed Wood (film)", 0)


class EvidenceScoresTest(unittest.TestCase):
    """验证完全匹配、漏检、多检、空集合和严格 ID 匹配。"""

    def test_returns_one_for_exact_match(self) -> None:
        self.assertEqual(
            evidence_scores([SCOTT, ED_WOOD], [SCOTT, ED_WOOD]),
            EvidenceScores(em=1.0, precision=1.0, recall=1.0, f1=1.0),
        )

    def test_penalizes_missing_gold_evidence(self) -> None:
        scores = evidence_scores([SCOTT], [SCOTT, ED_WOOD])

        self.assertEqual(scores.em, 0.0)
        self.assertEqual(scores.precision, 1.0)
        self.assertEqual(scores.recall, 0.5)
        self.assertAlmostEqual(scores.f1, 2 / 3)

    def test_penalizes_extra_evidence(self) -> None:
        scores = evidence_scores(
            [SCOTT, ED_WOOD, DISTRACTOR],
            [SCOTT, ED_WOOD],
        )

        self.assertEqual(scores.em, 0.0)
        self.assertAlmostEqual(scores.precision, 2 / 3)
        self.assertEqual(scores.recall, 1.0)
        self.assertAlmostEqual(scores.f1, 0.8)

    def test_returns_zero_when_nothing_matches(self) -> None:
        self.assertEqual(
            evidence_scores([DISTRACTOR], [SCOTT, ED_WOOD]),
            EvidenceScores(em=0.0, precision=0.0, recall=0.0, f1=0.0),
        )

    def test_handles_empty_sets_like_official_evaluator(self) -> None:
        self.assertEqual(
            evidence_scores([], []),
            EvidenceScores(em=1.0, precision=0.0, recall=0.0, f1=0.0),
        )
        self.assertEqual(
            evidence_scores([], [SCOTT]),
            EvidenceScores(em=0.0, precision=0.0, recall=0.0, f1=0.0),
        )

    def test_deduplicates_repeated_evidence(self) -> None:
        self.assertEqual(
            evidence_scores([SCOTT, SCOTT], [SCOTT]),
            EvidenceScores(em=1.0, precision=1.0, recall=1.0, f1=1.0),
        )

    def test_requires_exact_title_and_sentence_id(self) -> None:
        self.assertEqual(
            evidence_scores([("scott derrickson", 0)], [SCOTT]),
            EvidenceScores(em=0.0, precision=0.0, recall=0.0, f1=0.0),
        )
        self.assertEqual(
            evidence_scores([("Scott Derrickson", 1)], [SCOTT]),
            EvidenceScores(em=0.0, precision=0.0, recall=0.0, f1=0.0),
        )


if __name__ == "__main__":
    unittest.main()
